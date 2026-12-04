"""Compare the same-update Metal projection with the normal route and controls."""

import argparse
import json
from pathlib import Path
from statistics import median

from matched_targets import roster
from metal import PROJECTED, STOCK
from summarize_nexde import HERE, read_records, suite, suite_markdown


def score(records):
    metadata, completion = records[0], records[-1]
    base = json.loads((HERE / "target_suite.json").read_text())
    frozen = json.loads((HERE / "nexde_compare.json").read_text())
    plan = [(case["name"], seed) for case in base["cases"] for seed in frozen["seeds"]]
    controls = {case["name"]: roster(base, "metal", case)[2] for case in base["cases"]}
    expected = {(case, seed, method) for case, seed in plan for method in (STOCK, PROJECTED, *controls[case])}
    pair_keys = {(case, seed, candidate, comparator) for case, seed in plan
                 for candidate in (STOCK, PROJECTED) for comparator in controls[case]}
    pair_keys.update((case, seed, PROJECTED, STOCK) for case, seed in plan)
    trials = [row for row in records if row["kind"] == "result"]
    comparisons = [row for row in records if row["kind"] == "pair"]
    by_run = {(row["case"], row["seed"], row["method"]): row for row in trials}
    by_pair = {(row["case"], row["seed"], row["candidate"], row["comparator"]): row for row in comparisons}
    if (metadata["device"] != "metal" or not metadata["require_observed_updates"]
            or metadata["steps"] != frozen["steps"] or metadata["plan"] != [list(pair) for pair in plan]
            or by_run.keys() != expected or len(trials) != len(expected) or completion["trials"] != len(trials)
            or by_pair.keys() != pair_keys or len(comparisons) != len(pair_keys)
            or completion["errors"] != sum(row["status"] != "ok" for row in trials)
            or any(row.get("observed_updates") != frozen["steps"] for row in trials if row["status"] == "ok")):
        raise ValueError("the complete representative Metal roster with observed update counts is required")

    independent = [row for row in records if row["kind"] != "pair" or row["comparator"] != STOCK]
    panels = {}
    for candidate in (STOCK, PROJECTED):
        def selected(base, device, spec):
            return candidate, (), controls[spec["name"]], None

        panels[candidate] = suite(independent, base=base, frozen=frozen, roster_for=selected)

    paired = []
    for case, seed in plan:
        test = by_run[case, seed, PROJECTED]
        pair = by_pair[case, seed, PROJECTED, STOCK]
        row = {"case": case, "seed": seed, "projected": test.get("readout_projected", False),
               "qualified": pair["qualified"], "target_qualified": pair["target_qualified"]}
        row.update({key: pair.get(key) for key in ("total_ratio", "warm_ratio", "target_ratio")})
        if row["qualified"]:
            row["final_loss"] = [test["final_loss"], by_run[case, seed, STOCK]["final_loss"]]
        paired.append(row)
    active = [row for row in paired if row["projected"] and row["qualified"]]
    detail = {"qualified_active": len(active), "active": sum(row["projected"] for row in paired), "pairs": paired}
    for key in ("total_ratio", "warm_ratio", "target_ratio"):
        values = [row[key] for row in active if row[key] is not None]
        detail[key] = median(values) if values else None
    return {"against_independent": panels, "against_installed": detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = score(read_records(args.records))
    if args.markdown:
        for label, data in result["against_independent"].items():
            print(suite_markdown({**data, "device": label}), "")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    raise SystemExit(main())
