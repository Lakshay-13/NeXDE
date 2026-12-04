"""Score same-update and independent target pairs from the moving-domain replay."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median


def read(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    metadata, complete = events[0], events[-1]
    if metadata["kind"] != "metadata" or complete["kind"] != "complete":
        raise ValueError("supply a completed moving-quadrature replay")
    expected = set(product(metadata["cases"], metadata["seeds"], metadata["clocks"], metadata["methods"]))
    trials = {(row["case"], row["seed"], row["clock"], row["method"]): row
              for row in events if row["kind"] == "result"}
    if set(trials) != expected or len(trials) != complete["trials"] or len(trials) != len(events)-2:
        raise ValueError("the replay has missing, extra or duplicate trials")
    return metadata, trials


def paired(metadata, trials, case, clock, measure, method, controls):
    ratios, selected = [], Counter()
    for seed in metadata["seeds"]:
        candidate = trials[case, seed, clock, method]
        if candidate["status"] != "ok" or not candidate["target_met"] or candidate[measure] <= 0:
            continue
        if clock == "fixed-work" and not complete_budget(candidate, metadata["steps"]):
            continue
        passing = []
        for name in controls:
            control = trials[case, seed, clock, name]
            if (control["status"] != "ok" or not control["target_met"] or control[measure] <= 0
                    or control["dtype"] != candidate["dtype"]):
                continue
            if clock == "fixed-work":
                loss = control["independent_loss"]
                floor = 1e-12 if candidate["dtype"] == "float64" else 1e-8
                if not complete_budget(control, metadata["steps"]) or candidate["independent_loss"] > loss + max(floor, .05*loss):
                    continue
            passing.append(control)
        if passing:
            fastest = min(passing, key=lambda row: row[measure])
            ratios.append(candidate[measure]/fastest[measure])
            selected[fastest["method"]] += 1
    return {"pairs": len(ratios), "median_ratio": median(ratios) if ratios else None, "controls": dict(selected)}


def complete_budget(row, budget):
    return row["observed_iterations"] == row["updates"] == budget


def summarize(path):
    metadata, trials = read(path)
    controls = [name for name in metadata["methods"] if name != "adaptive"]
    return {"device": metadata["device"], "platform": metadata["platform"], "workloads": {case: {
        "adaptive_fresh": paired(metadata, trials, case, "fixed-work", "validated_total_s", "adaptive", controls),
        "adaptive_optimizer": paired(metadata, trials, case, "fixed-work", "optimizer_s", "adaptive", controls),
        "adaptive_warm": paired(metadata, trials, case, "fixed-work", "seconds_per_warm_iteration", "adaptive", controls),
        "adaptive_target": paired(metadata, trials, case, "target", "validated_total_s", "adaptive", controls),
        "fixed_fine_fresh": paired(metadata, trials, case, "fixed-work", "validated_total_s", "fixed-fine", ("manual-fine",)),
        "fixed_fine_optimizer": paired(metadata, trials, case, "fixed-work", "optimizer_s", "fixed-fine", ("manual-fine",)),
        "fixed_fine_warm": paired(metadata, trials, case, "fixed-work", "seconds_per_warm_iteration", "fixed-fine", ("manual-fine",)),
    } for case in metadata["cases"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.records], indent=2))
