"""Summarize fresh and warm time against the fastest eligible CUDA controls."""

import argparse
import json
from pathlib import Path
from statistics import median


CLOCKS = ("process_wall_s", "total_s", "warm_s", "time_to_target")
PRIOR = "nexde-dev39"


def duration(row, clock):
    if clock == "time_to_target":
        return row[clock]["elapsed_s"] if row[clock] else None
    return row[clock]


def score(records):
    metadata, finish = records[0], records[-1]
    methods = metadata["methods"]
    plan = [tuple(pair) for pair in metadata["plan"]]
    candidates = tuple(method for method in methods if method.startswith("xla-"))
    controls = tuple(method for method in methods if method not in candidates)
    trials = [row for row in records if row["kind"] == "result"]
    runs = {(row["case"], row["seed"], row["method"]): row for row in trials}
    comparisons = [row for row in records if row["kind"] == "pair"]
    pairs = {(row["case"], row["seed"], row["candidate"], row["comparator"]): row
             for row in comparisons}
    expected_runs = {(name, seed, method) for name, seed in plan for method in methods}
    expected_pairs = {(name, seed, method, control) for name, seed in plan
                      for method in candidates for control in controls}
    steps = metadata["steps"]
    if (metadata["kind"] != "metadata" or finish["kind"] != "complete" or steps != 1500
            or not metadata.get("require_observed_updates") or runs.keys() != expected_runs
            or len(plan) != len(set(plan)) or len(methods) != len(set(methods)) or PRIOR not in controls
            or pairs.keys() != expected_pairs or len(comparisons) != len(expected_pairs)
            or len(trials) != len(expected_runs) or finish["trials"] != len(trials)
            or finish["errors"] != sum(row["status"] != "ok" for row in trials)
            or any(row.get("observed_updates") != steps for row in trials if row["status"] == "ok")):
        raise ValueError("incomplete equal-update CUDA comparison")

    result = {}
    for method in candidates:
        details = []
        for name, seed in plan:
            row = runs[name, seed, method]
            for clock in CLOCKS:
                available = []
                if row["status"] == "ok" and duration(row, clock) is not None:
                    for control in controls:
                        if control == PRIOR:
                            continue
                        pair = pairs[name, seed, method, control]
                        check = pair["target_qualified"] if clock == "time_to_target" else (
                            pair.get("initial_matched") and pair["same_updates"] and pair["comparator_within_accuracy"])
                        if check:
                            available.append((runs[name, seed, control], pair))
                if not available:
                    continue
                ref, pair = min(available, key=lambda arm: duration(arm[0], clock))
                prior = runs[name, seed, PRIOR]
                prior_pair = pairs[name, seed, method, PRIOR]
                check = "target_qualified" if clock == "time_to_target" else "qualified"
                old = duration(prior, clock) if prior_pair[check] else None
                elapsed = duration(row, clock)
                details.append({"case": name, "seed": seed, "clock": clock, "control": ref["method"],
                                "qualifies": pair[check],
                                "ratio": elapsed / duration(ref, clock), "previous_ratio": elapsed / old if old else None,
                                "loss": row["final_loss"], "control_loss": ref["final_loss"]})
        summaries = {}
        for clock in CLOCKS:
            qualified = [row for row in details if row["clock"] == clock and row["qualifies"]]
            prior = [row["previous_ratio"] for row in qualified if row["previous_ratio"] is not None]
            summaries[clock] = {"qualified": len(qualified), "planned": len(plan),
                                "ratio": median(row["ratio"] for row in qualified) if qualified else None,
                                "qualified_against_previous": len(prior),
                                "previous_ratio": median(prior) if prior else None}
        result[method] = {"clocks": summaries, "pairs": details}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.records.read_text().splitlines()]
    print(json.dumps(score(records), indent=2, allow_nan=False))
