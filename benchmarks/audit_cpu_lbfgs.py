"""Recompute quality gates and matched CPU L-BFGS results from the raw traces."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from compare_cpu_lbfgs import HERE, PLAN, digest


MEASURES = ("process_wall_s", "warm_s", "host_peak_rss_bytes", "attempted_iterations",
            "accepted_iterations", "optimizer_value_gradient_calls", "final_loss", "final_l2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def target_met(row, target):
    return row["field_relative_l2"] <= target["field_l2"] and row["common_loss"] <= target["loss"]


def audit_trial(row, plan):
    key = row["case"], row["seed"], row["method"]
    if row["status"] != "ok":
        require(row["status"] == "error" and row["reason"], f"Invalid failed trial for {key}")
        return
    target = plan["cases"][row["case"]]
    checks = row["validation"]
    require(len(checks) >= 2 and tuple(checks[0][k] for k in
            ("iterations", "accepted_iterations", "optimizer_value_gradient_calls")) == (0, 0, 0),
            f"Missing initial validation for {key}")
    require(all(c["target_met"] == target_met(c, target)
                and all(math.isfinite(c[k]) and c[k] >= 0 for k in ("field_relative_l2", "common_loss", "elapsed_s"))
                and 0 <= c["accepted_iterations"] <= c["iterations"] <= plan["iteration_cap"]
                and c["optimizer_value_gradient_calls"] >= c["accepted_iterations"]
                for c in checks), f"Invalid independent validation for {key}")
    for previous, current in zip(checks, checks[1:]):
        require(current["elapsed_s"] > previous["elapsed_s"]
                and all(current[k] >= previous[k] for k in
                        ("iterations", "accepted_iterations", "optimizer_value_gradient_calls")),
                f"Nonmonotonic progress for {key}")
    tail = checks[-1]
    fields = ("attempted_iterations", "accepted_iterations", "optimizer_value_gradient_calls", "final_loss", "final_l2")
    columns = ("iterations", "accepted_iterations", "optimizer_value_gradient_calls", "common_loss", "field_relative_l2")
    require(all(row[a] == tail[b] for a, b in zip(fields, columns))
            and row["time_to_target"] == next((c for c in checks if target_met(c, target)), None)
            and row["audit_value_gradient_calls"] == 1 + len(checks), f"Reported endpoint differs for {key}")
    blocks = row["training_blocks_s"]
    require(len(blocks) == len(checks) - 1 and all(math.isfinite(t) and t > 0 for t in blocks)
            and math.isclose(row["first_block_s"], blocks[0], rel_tol=1e-12)
            and (math.isclose(row["warm_s"], sum(blocks[1:]), rel_tol=1e-12) if len(blocks) > 1 else row["warm_s"] is None)
            and math.isfinite(row["process_wall_s"]) and row["host_peak_rss_bytes"] > 0
            and row["process_wall_s"] >= row["elapsed_to_final_s"] >= tail["elapsed_s"] > sum(blocks),
            f"Invalid timing or peak RAM for {key}")


def assess_pair(a, b, starting_checks, plan):
    result = {"seed": a["seed"], "fixed_issues": [], "target_issues": []}
    if a["status"] != "ok" or b["status"] != "ok":
        result["fixed_issues"] = result["target_issues"] = ["worker error"]
        return result
    for check in starting_checks:
        if not all(0 <= check[k] <= limit for k, limit in plan["starting_objective_check"].items()):
            result["fixed_issues"] = result["target_issues"] = ["initial objective or gradient mismatch"]
            return result
    if a["accepted_iterations"] != b["accepted_iterations"] or a["accepted_iterations"] != plan["iteration_cap"]:
        result["fixed_issues"].append("accepted iteration budget")
    if not all(trial["validation"][-1]["target_met"] for trial in (a, b)):
        result["fixed_issues"].append("endpoint target")
    tolerance = plan["paired_final_quality"]
    if a["final_l2"] > tolerance["field_multiplier"] * b["final_l2"] + tolerance["field_floor"]:
        result["fixed_issues"].append("paired held-out field error")
    margin = max(tolerance["loss_relative"] * b["final_loss"], tolerance["loss_floor"])
    if a["final_loss"] > b["final_loss"] + margin:
        result["fixed_issues"].append("paired final loss")
    if not result["fixed_issues"]:
        result["fixed_ratios"] = {k: a[k] / b[k] for k in ("process_wall_s", "warm_s", "host_peak_rss_bytes")}
    if a["time_to_target"] is None or b["time_to_target"] is None:
        result["target_issues"].append("no common target hit")
    else:
        result["target_ratio"] = a["time_to_target"]["elapsed_s"] / b["time_to_target"]["elapsed_s"]
    return result


def performance(trials):
    ok = [trial for trial in trials if trial["status"] == "ok"]
    def aggregate(values):
        selected = [value for value in values if value is not None]
        return median(selected) if selected else None

    hits = [trial["time_to_target"] for trial in ok if trial["time_to_target"] is not None]
    return {"completed": len(ok), "target_hits": len(hits),
            "medians": {column: aggregate(trial[column] for trial in ok) for column in MEASURES},
            "target_medians": {column: aggregate(hit[column] for hit in hits) for column in
                ("elapsed_s", "accepted_iterations", "optimizer_value_gradient_calls")}}


def audit(path):
    plan = json.loads(PLAN.read_text())
    meta, *rows, end = map(json.loads, path.read_text().splitlines())
    require(meta["kind"] == "metadata" and meta["frozen_run"] and meta["methods"] == plan["methods"]
            and meta["seeds"] == plan["seeds"] and meta["cases"] == list(plan["cases"]),
            "Raw data do not contain the complete frozen scope")
    for name, expected in meta["input_sha256"].items():
        require(digest(PLAN if name == PLAN.name else HERE / name) == expected, f"Source digest mismatch for {name}")
    for label, runtime in meta["environments"].items():
        abi = "cp313" if label == "main-env" else "cp311"
        require(runtime["sha256"] == plan["wheel_sha256"][abi] and runtime["versions"]["scipy"] == plan["scipy_version"]
                and runtime["versions"]["nexde"] == plan["candidate_version"], f"Runtime mismatch for {label}")

    results, starting = {}, {}
    for row in rows:
        key = row["case"], row["seed"], row["method"]
        index = {"result": results, "initial_check": starting}[row["kind"]]
        require(key not in index, f"Duplicate {row['kind']} row for {key}")
        index[key] = row
        if index is results:
            audit_trial(row, plan)
    expected = {(case, seed, method) for case in plan["cases"] for seed in plan["seeds"] for method in plan["methods"]}
    require(set(results) == expected and end["kind"] == "complete" and end["trials"] == len(results)
            and end["errors"] == sum(row["status"] == "error" for row in results.values()), "Incomplete trial roster")
    expected_starting = {key for key in expected if key[-1] != "nexde" and results[key]["status"] == "ok"
                         and results[(*key[:2], "nexde")]["status"] == "ok"}
    require(set(starting) == expected_starting, "Incomplete initial loss/gradient comparisons")

    comparisons, methods = [], []
    for case in plan["cases"]:
        for method in plan["methods"]:
            methods.append({"case": case, "method": method,
                            **performance([results[case, seed, method] for seed in plan["seeds"]])})
        controls = [m for m in plan["methods"] if not m.startswith("nexde") and not m.endswith("-native")]
        pairs = [(a, b) for a in ("nexde", "nexde-xla") for b in controls]
        pairs += [(a, "deepxde-native") for a in ("nexde-native", "nexde-xla-native")]
        for candidate, comparator in pairs:
            measurements = []
            for seed in plan["seeds"]:
                key = case, seed
                a, b = results[(*key, candidate)], results[(*key, comparator)]
                checks = [starting[(*key, method)] for method in (candidate, comparator) if method != "nexde"
                          and (*key, method) in starting]
                if len(checks) != (1 if candidate == "nexde" else 2):
                    require(any(item["status"] == "error" for item in (a, b, results[(*key, "nexde")])),
                            f"Missing initial comparison for {key}/{candidate}/{comparator}")
                    checks = [{metric: math.inf for metric in plan["starting_objective_check"]}]
                measurements.append(assess_pair(a, b, checks, plan))
            fixed = [row["fixed_ratios"] for row in measurements if "fixed_ratios" in row]
            hits = [row["target_ratio"] for row in measurements if "target_ratio" in row]
            comparisons.append({"case": case, "candidate": candidate, "comparator": comparator,
                                "fixed_qualified": len(fixed), "both_hit_target": len(hits),
                                "median_fixed_ratios": {key: median(row[key] for row in fixed) for key in fixed[0]} if fixed else {},
                                "median_target_ratio": median(hits) if hits else None,
                                "fixed_misses": dict(Counter(issue for row in measurements for issue in row["fixed_issues"])),
                                "pairs": measurements})
    return {"input_sha256": digest(path), "trials": end["trials"], "errors": end["errors"],
            "max_initial_loss_delta": max((row["loss_relative_difference"] for row in starting.values()), default=None),
            "max_initial_gradient_delta": max((row["gradient_relative_l2"] for row in starting.values()), default=None),
            "methods": methods, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=PLAN.with_name("runs.jsonl"))
    print(json.dumps(audit(parser.parse_args().path), indent=2, allow_nan=False))
