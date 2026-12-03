"""Pair pinnfit with additional published-library controls under the full paid clock."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from matched import MANIFEST, emit, verify_wheel, worker


LIBRARIES = {"pina": "pina-mathlab", "torchphysics": "torchphysics", "physicsnemo": "nvidia-physicsnemo"}
VERSIONS = {"pina": "0.3.2.post2611", "torchphysics": "1.1.2", "physicsnemo": "2.3.0"}
CASES = ("poisson2d", "heat1d-large")
SEEDS = (76517, 76519, 76541)


def _worker(args, manifest, spec):
    import matched_adapters

    if args.method in LIBRARIES:
        method = args.method
        # Use the same PyTorch thread and memory setup as the other published controls.
        args.method = "deepxde"

        def published(_, case, device, dtype):
            return matched_adapters.PublishedFit(case, device, method)

        matched_adapters.build = published
    worker(args, manifest, spec)


def compare(args, manifest, specs):
    import numpy as np

    library = args.library
    installed = version(LIBRARIES[library])
    if installed != VERSIONS[library]:
        raise ValueError(f"{library} {VERSIONS[library]} is required, found {installed}")
    emit({"kind": "metadata", "library": library, "library_version": installed, "platform": args.device,
          "seeds": SEEDS, "cases": CASES, "torch": version("torch"), "numpy": version("numpy"),
          "wheel_sha256": verify_wheel(args.wheel)})
    runs, qualified, errors = [], 0, 0
    for number, case in enumerate(CASES):
        for seed in SEEDS:
            with TemporaryDirectory(prefix="pinnfit-published-") as directory:
                measured, gradients = {}, {}
                methods = ("pinnfit", library)
                if (number+seed) % 2:
                    methods = methods[::-1]
                for method in methods:
                    array = Path(directory)/f"{method}.npy"
                    command = [sys.executable, str(Path(__file__)), "--worker", "--library", library,
                               "--method", method, "--device", args.device, "--case", case, "--seed", str(seed),
                               "--gradient", str(array)]
                    try:
                        process = subprocess.run(command, text=True, capture_output=True, timeout=180)
                        if process.returncode:
                            raise RuntimeError(process.stderr[-4000:])
                        row = json.loads(process.stdout)
                        gradients[method] = np.load(array, allow_pickle=False)
                    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
                        errors += 1
                        row = {"status": "error", "reason": str(error)}
                    measured[method] = row
                    emit({"kind": "trial", "case": case, "seed": seed, "method": method, **row})
                if len(gradients) != 2:
                    continue
                a, b = measured["pinnfit"], measured[library]
                field_a, field_b = (x["validation"][-1]["field_relative_l2"] for x in (a, b))
                limit = specs[case]["field_error"]
                loss_diff = abs(a["initial_loss"]/b["initial_loss"] - 1)
                grad_diff = np.linalg.norm(gradients["pinnfit"]-gradients[library])/np.linalg.norm(gradients[library])
                loss_tol, grad_tol = (1e-10, 2e-9) if args.device == "cpu" else (1e-5, 3e-5)
                accepted = bool(loss_diff <= loss_tol and grad_diff <= grad_tol and field_a <= limit
                                and field_b <= limit and field_a <= 1.10*field_b+1e-5)
                qualified += accepted
                ratios = [a[key]/b[key] for key in ("total_s", "warm_s")]
                if accepted:
                    runs.append(ratios)
                emit({"kind": "pair", "case": case, "seed": seed, "qualified": accepted,
                      "initial_loss_difference": loss_diff, "initial_gradient_difference": float(grad_diff),
                      "total_ratio": ratios[0], "warm_ratio": ratios[1]})
    medians = np.median(runs, axis=0).tolist() if runs else [None, None]
    emit({"kind": "complete", "planned_pairs": len(CASES)*len(SEEDS), "qualified_pairs": qualified,
          "errors": errors, "median_total_ratio": medians[0], "median_warm_ratio": medians[1]})
    return int(bool(errors or qualified != len(CASES)*len(SEEDS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal"), required=True)
    parser.add_argument("--library", choices=LIBRARIES, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.allow_source = False
    args.steps = None
    manifest = json.loads(MANIFEST.read_text())
    specs = {row["name"]: row for row in manifest["cases"]}
    if args.worker:
        _worker(args, manifest, specs[args.case])
        return 0
    if not args.wheel:
        parser.error("supply the installed pinnfit wheel")
    return compare(args, manifest, specs)


if __name__ == "__main__":
    raise SystemExit(main())
