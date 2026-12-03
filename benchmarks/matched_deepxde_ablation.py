"""Compare DeepXDE's derivative interface with direct PyTorch on its own network."""

import argparse
import json
from pathlib import Path
from statistics import median

import matched


MANIFEST = Path(__file__).with_name("deepxde_ablation.json")


def _manifest(specification):
    manifest = json.loads(matched.MANIFEST.read_text())
    manifest["seeds"] = specification["seeds"]
    manifest["cases"] = [case for case in manifest["cases"] if case["name"] in specification["cases"]]
    for device in ("cpu", "metal"):
        settings = manifest["platforms"][device]
        settings.update(candidate="pinnfit", diagnostics=[], comparators=specification["methods"][1:])
    return manifest


def _worker(args, manifest):
    import matched_adapters

    if args.method == "direct-torch":
        # Preserve the DeepXDE FNN, initialization and optimizer. Replace only the
        # coordinate autodiff calls and their cache with direct torch.autograd.
        args.method = "deepxde"
        original_build = matched_adapters.build

        def direct(_, case, device, dtype):
            arm = original_build("deepxde", case, device, dtype)
            arm.solver.method = "torch"
            return arm

        matched_adapters.build = direct
    spec = next(case for case in manifest["cases"] if case["name"] == args.case)
    matched.worker(args, manifest, spec)


def _summarize(path, manifest):
    from summarize_matched import _absolute_ok, _initial_ok, _paired_ok

    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    metadata = rows[0]
    platform = metadata["platform"]
    limits = (1e-10, 2e-9) if platform == "cpu" else (1e-5, 3e-5)
    results = {(r["case"], r["seed"], r["method"]): r for r in rows if r["kind"] == "result"}
    methods = ("pinnfit", "deepxde", "direct-torch")
    pairs = []
    for spec in manifest["cases"]:
        for seed in manifest["seeds"]:
            p, dde, direct = (results.get((spec["name"], seed, name)) for name in methods)
            qualified = all(_initial_ok(row, *limits) and _absolute_ok(row, spec, manifest["steps"])
                            for row in (p, dde, direct))
            qualified = qualified and all(_paired_ok(row, dde, manifest) for row in (p, direct))
            record = {"case": spec["name"], "seed": seed, "qualified": qualified}
            if qualified:
                difference = dde["warm_s"] - p["warm_s"]
                record.update(
                    pinnfit_over_deepxde_warm=p["warm_s"]/dde["warm_s"],
                    pinnfit_over_direct_warm=p["warm_s"]/direct["warm_s"],
                    direct_over_deepxde_warm=direct["warm_s"]/dde["warm_s"],
                    pinnfit_over_deepxde_total=p["total_s"]/dde["total_s"],
                    wrapper_share_of_warm_saving=(dde["warm_s"]-direct["warm_s"])/difference if difference > 0 else None,
                )
            pairs.append(record)
    qualified = [pair for pair in pairs if pair["qualified"]]
    statistics = {}
    if qualified:
        for key in qualified[0].keys() - {"case", "seed", "qualified"}:
            values = [pair[key] for pair in qualified if pair[key] is not None]
            statistics[key] = median(values) if values else None
    return {"platform": platform, "wheel_sha256": metadata["wheel_sha256"], "planned_pairs": len(pairs),
            "qualified_pairs": len(qualified), "median_ratios": statistics, "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal"))
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.seeds, args.cases, args.methods, args.steps, args.allow_source = None, None, None, None, False
    manifest = _manifest(json.loads(MANIFEST.read_text()))
    if args.summarize:
        matched.emit(_summarize(args.summarize, manifest))
        return 0
    if not args.device:
        parser.error("--device is required for a comparison")
    if args.worker:
        _worker(args, manifest)
        return 0
    if not args.wheel:
        parser.error("--wheel must identify the installed wheel")
    matched.MANIFEST, matched.__file__ = MANIFEST, __file__
    return matched.run(args, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
