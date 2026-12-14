"""Audit the CUDA L-BFGS trial roster, clocks, and same-seed quality gates."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from audit_cpu_lbfgs import assess_pair, audit_trial, performance, require
from compare_cpu_lbfgs import ENVIRONMENTS, digest
from compare_cuda_lbfgs import HERE, METHODS, REFRESH


def audit(path, wheel_sha256):
    meta, *rows, end = map(json.loads, path.read_text().splitlines())
    plan_path = REFRESH[meta["panel"]]
    plan = json.loads(plan_path.read_text())
    require(meta["kind"] == "metadata" and meta["frozen_run"] and meta["device"] == "cuda"
            and meta["precision"] == "float64" and meta["jax_enable_x64"]
            and meta["methods"] == list(METHODS) and meta["seeds"] == plan["seeds"]
            and meta["cases"] == list(plan["cases"]) and meta["iteration_cap"] == plan["iteration_cap"],
            "raw data do not contain the complete frozen CUDA scope")
    for name, expected in meta["inputs_sha256"].items():
        require(digest(plan_path if name == plan_path.name else HERE / name) == expected,
                f"input digest mismatch for {name}")

    environments = meta["environments"]
    releases = json.loads((HERE / "nexde_compare.json").read_text())["published_controls"]
    for method in METHODS:
        versions = environments[ENVIRONMENTS.get(method, "main-env")]
        require(versions["sha256"] == wheel_sha256
                and versions["versions"]["nexde"] == plan["candidate_version"]
                and versions["versions"]["scipy"] == plan["scipy_version"], f"runtime mismatch for {method}")
        if (release := releases.get(method.removesuffix("-native"))) is not None:
            package, version = release
            require(versions["versions"][package] == version, f"release mismatch for {method}")

    results, starting = {}, {}
    for row in rows:
        key = row["case"], row["seed"], row["method"]
        index = {"result": results, "initial_check": starting}[row["kind"]]
        require(key not in index, f"duplicate {row['kind']} for {key}")
        index[key] = row
        if index is results:
            audit_trial(row, plan)
            if row["status"] == "ok":
                peak = row["gpu_allocator_peak_bytes"]
                require(row["precision"] == "float64" and row["gpu_allocator"] and (peak is None or peak > 0),
                        f"invalid CUDA memory or precision evidence for {key}")

    expected = {(case, seed, method) for case in plan["cases"] for seed in plan["seeds"] for method in METHODS}
    require(set(results) == expected and end["kind"] == "complete" and end["trials"] == len(expected)
            and end["errors"] == sum(row["status"] == "error" for row in results.values()),
            "incomplete CUDA trial roster")
    require(set(starting) == {key for key in expected if key[-1] != "nexde" and results[key]["status"] == "ok"
                              and results[(*key[:2], "nexde")]["status"] == "ok"},
            "incomplete paired initial loss and gradient evidence")

    comparisons, methods = [], []
    controls = [m for m in METHODS if not m.startswith("nexde") and not m.endswith("-native")]
    pairs = [("nexde", m) for m in controls]
    pairs += [(m, "deepxde-native") for m in ("nexde-native", "nexde-strong-native")]
    for case in plan["cases"]:
        for method in METHODS:
            trials = [results[case, seed, method] for seed in plan["seeds"]]
            peaks = [row["gpu_allocator_peak_bytes"] for row in trials
                     if row["status"] == "ok" and row["gpu_allocator_peak_bytes"] is not None]
            methods.append({"case": case, "method": method, **performance(trials),
                            "median_gpu_allocator_peak_bytes": median(peaks) if peaks else None})
        for candidate, control in pairs:
            paired = []
            for seed in plan["seeds"]:
                a, b = results[case, seed, candidate], results[case, seed, control]
                matches = [starting[case, seed, m] for m in (candidate, control)
                           if (case, seed, m) in starting]
                if len(matches) < (1 if candidate == "nexde" else 2):
                    require(any(v["status"] == "error" for v in (a, b, results[case, seed, "nexde"])),
                            f"missing initial check for {case}/{seed}/{candidate}/{control}")
                    matches = [{metric: 1. for metric in plan["starting_objective_check"]}]
                paired.append(assess_pair(a, b, matches, plan))
            fixed = [row["fixed_ratios"] for row in paired if "fixed_ratios" in row]
            targets = [row["target_ratio"] for row in paired if "target_ratio" in row]
            comparisons.append({"case": case, "candidate": candidate, "comparator": control,
                                "fixed_qualified": len(fixed), "both_hit_target": len(targets),
                                "median_fixed_ratios": {key: median(row[key] for row in fixed)
                                                        for key in fixed[0]} if fixed else {},
                                "median_target_ratio": median(targets) if targets else None,
                                "fixed_misses": dict(Counter(issue for row in paired for issue in row["fixed_issues"])),
                                "pairs": paired})
    return {"input_sha256": digest(path), "trials": end["trials"], "errors": end["errors"],
            "max_initial_loss_delta": max(row["loss_relative_difference"] for row in starting.values()),
            "max_initial_gradient_delta": max(row["gradient_relative_l2"] for row in starting.values()),
            "methods": methods, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--wheel-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.path, args.wheel_sha256), indent=2, allow_nan=False))
