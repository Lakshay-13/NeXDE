"""Summarize paid and warm timing, accuracy, and memory for the frozen suite."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

import numpy as np

from matched import MANIFEST
from matched_adapters import allowed


def _initial_ok(row, limit, gradient_limit):
    return (row is not None and row.get("status") == "ok"
            and row.get("initial_loss_difference", float("inf")) <= limit
            and row.get("initial_gradient_difference", float("inf")) <= gradient_limit)


def _absolute_ok(row, spec, steps):
    if row["steps"] != steps or row["total_s"] <= 0 or row["warm_s"] <= 0:
        return False
    final = row["validation"][-1]
    fields_ok = (final["field_relative_l2"] <= spec["field_error"]
                 and max(final["field_relative_by_component"]) <= spec["field_error"])
    coefficients = final["coefficient_relative_error"]
    return fields_ok and ("coefficient_error" not in spec
                          or (bool(coefficients) and max(coefficients.values()) <= spec["coefficient_error"]))


def _paired_ok(candidate, comparator, manifest):
    a, b = candidate["validation"][-1], comparator["validation"][-1]
    factor, floor = manifest["paired_relative_error_multiplier"], manifest["paired_relative_error_floor"]
    if a["field_relative_l2"] > factor*b["field_relative_l2"] + floor:
        return False
    if any(x > factor*y + floor for x, y in zip(a["field_relative_by_component"], b["field_relative_by_component"])):
        return False
    a_coefficients, b_coefficients = a["coefficient_relative_error"], b["coefficient_relative_error"]
    return a_coefficients.keys() == b_coefficients.keys() and all(
        error <= factor*b_coefficients[k] + floor for k, error in a_coefficients.items())


def _same_updates(candidate, comparator, *, require_observed=False):
    steps = candidate.get("steps")
    dtype = candidate.get("dtype")
    if (type(steps) is not int or steps < 1 or steps != comparator.get("steps")
            or candidate["seed"] != comparator["seed"] or candidate["case"] != comparator["case"]
            or dtype is None or dtype != comparator.get("dtype")):
        return False
    if ("readout_accepted_steps" in candidate) != ("readout_accepted_steps" in comparator):
        return False
    for row in (candidate, comparator):
        validation = row.get("validation")
        observed = row.get("observed_updates", None if require_observed else steps)
        if not validation or validation[-1].get("updates") != steps or type(observed) is not int or observed != steps:
            return False
    return True


def _matched_final_loss(candidate, comparator, manifest):
    dtype = candidate.get("dtype")
    floor = manifest["final_loss_absolute_tolerance"].get(dtype)
    loss, reference = candidate.get("final_loss"), comparator.get("final_loss")
    if (floor is None or dtype != comparator.get("dtype") or loss is None or reference is None
            or not (isfinite(loss) and isfinite(reference)) or min(loss, reference) < 0):
        return False
    tolerance = max(floor, manifest["final_loss_relative_tolerance"] * reference)
    return loss <= reference + tolerance


def _median(values):
    return float(np.median(values)) if values else None


def summarize(records, manifest):
    meta = [r for r in records if r["kind"] == "metadata"]
    completed = [r for r in records if r["kind"] == "complete"]
    if len(meta) != 1 or len(completed) > 1:
        raise ValueError("each input must be the output of one benchmark run")
    meta = meta[0]
    device = meta["platform"]
    settings = manifest["platforms"][device]
    seeds = manifest["seeds"]
    result = {}
    for row in records:
        if row["kind"] != "result":
            continue
        key = row["case"], row["seed"], row["method"]
        if key in result:
            raise ValueError(f"duplicate result {key}")
        result[key] = row
    limits = (1e-10, 2e-9) if settings["dtype"] == "float64" else (1e-5, 3e-5)
    output, blocks, roster_ok = [], [], True
    for spec in manifest["cases"]:
        name = spec["name"]
        comparators = [m for m in settings["comparators"] if allowed(m, spec, settings)]
        methods = [settings["candidate"], *settings["diagnostics"], *comparators]
        counter = {}
        for method in methods:
            method_rows = [result.get((name, seed, method)) for seed in seeds]
            counter[method] = {
                "qualified": sum(_initial_ok(r, *limits) and _absolute_ok(r, spec, manifest["steps"])
                                 for r in method_rows),
                "errors": sum(r is not None and r["status"] == "error" for r in method_rows),
                "missing": sum(r is None for r in method_rows),
            }
        roster_ok &= all(not status["missing"] and not status["errors"] for status in counter.values())
        ratios, warm, eligible, paid_candidate, paid_control = [], [], [], [], []
        candidate_mem, control_mem, candidate_gpu, control_gpu, errors, coefficient_errors = [], [], [], [], [], []
        qualified = 0
        for seed in seeds:
            p = result.get((name, seed, settings["candidate"]))
            comparisons = [result.get((name, seed, method)) for method in comparators]
            others = [r for r in comparisons if _initial_ok(r, *limits) and _absolute_ok(r, spec, manifest["steps"])]
            if not _initial_ok(p, *limits) or not others:
                ratios.append(None)
                continue
            baseline = min(others, key=lambda row: row["total_s"])
            ratios.append(p["total_s"]/baseline["total_s"])
            if p["warm_s"] > 0 and baseline["warm_s"] > 0:
                warm.append(p["warm_s"]/baseline["warm_s"])
            paid_candidate.append(p["total_s"])
            paid_control.append(baseline["total_s"])
            candidate_mem.append(p["host_peak_rss_bytes"])
            control_mem.append(baseline["host_peak_rss_bytes"])
            if p["device_peak_allocated_bytes"] is not None:
                candidate_gpu.append(p["device_peak_allocated_bytes"])
            if baseline["device_peak_allocated_bytes"] is not None:
                control_gpu.append(baseline["device_peak_allocated_bytes"])
            final = p["validation"][-1]
            errors.append(final["field_relative_l2"])
            coefficient_errors.extend(final["coefficient_relative_error"].values())
            eligible.append(baseline["method"])
            qualified += _absolute_ok(p, spec, manifest["steps"]) and _paired_ok(p, baseline, manifest)
        blocks.append(ratios)
        output.append({"case": name, "points": spec["points"], "accuracy_pairs": qualified,
                       "planned_pairs": len(seeds), "comparator_selection": dict(Counter(eligible)),
                       "total_ratio": _median([r for r in ratios if r is not None]), "warm_ratio": _median(warm),
                       "candidate_total_s": _median(paid_candidate), "comparator_total_s": _median(paid_control),
                       "candidate_host_bytes": _median(candidate_mem), "comparator_host_bytes": _median(control_mem),
                       "candidate_device_bytes": _median(candidate_gpu), "comparator_device_bytes": _median(control_gpu),
                       "candidate_max_field_error": max(errors, default=None),
                       "candidate_max_coefficient_error": max(coefficient_errors, default=None),
                       "methods": dict(counter)})
    median, upper = None, None
    if all(ratio is not None for ratios in blocks for ratio in ratios):
        matrix = np.array(blocks).T
        ids = np.random.default_rng(766108).integers(len(seeds), size=(10000, len(seeds)))
        median = float(np.median(matrix))
        upper = float(np.quantile(np.median(matrix[ids], axis=(1, 2)), .95))
    full = bool(completed and meta["frozen_run"] and roster_ok)
    accuracy = sum(row["accuracy_pairs"] for row in output)
    planned = len(seeds)*len(manifest["cases"])
    return {"platform": device, "completed_roster": full, "accuracy_pairs": accuracy, "planned_pairs": planned,
            "median_total_ratio": median, "upper_total_ratio": upper, "gates_met": bool(
                full and upper is not None and upper <= manifest["maximum_total_ratio"] and accuracy == planned),
            "wheel_sha256": meta.get("wheel_sha256"), "cases": output}


def markdown(summary):
    def fmt(number, precision=3):
        return "—" if number is None else f"{number:.{precision}f}"

    def both(a, b, scale=1):
        return " / ".join(fmt(x / scale if x is not None else None, 2) for x in (a, b))

    lines = [f"### {summary['platform']}", "",
             (f"{summary['accuracy_pairs']}/{summary['planned_pairs']} qualified pairs. "
              f"Median total ratio {fmt(summary['median_total_ratio'])}. "
              f"One-sided 95% upper ratio {fmt(summary['upper_total_ratio'])}. "
              f"Gate {'passed' if summary['gates_met'] else 'open or missed'}."), "",
             "| Workload | Points | Qualified pairs | Fastest eligible control | Total ratio | Warm ratio | Paid seconds candidate / control | Peak host MiB candidate / control | Peak device MiB candidate / control | Max field error | Max coefficient error |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["cases"]:
        methods = ", ".join(f"{name} × {count}" for name, count in row["comparator_selection"].items()) or "—"
        lines.append(f"| {row['case']} | {row['points']} | {row['accuracy_pairs']}/{row['planned_pairs']} | {methods} | "
                     f"{fmt(row['total_ratio'])} | {fmt(row['warm_ratio'])} | "
                     f"{both(row['candidate_total_s'], row['comparator_total_s'])} | "
                     f"{both(row['candidate_host_bytes'], row['comparator_host_bytes'], 2**20)} | "
                     f"{both(row['candidate_device_bytes'], row['comparator_device_bytes'], 2**20)} | "
                     f"{fmt(row['candidate_max_field_error'], 5)} | {fmt(row['candidate_max_coefficient_error'], 5)} |")
    lines += ["", "| Workload | Method coverage and absolute accuracy |", "|---|---|"]
    for row in summary["cases"]:
        values = []
        for name, status in row["methods"].items():
            suffix = f", {status['errors']} errors, {status['missing']} missing" if status["errors"] or status["missing"] else ""
            values.append(f"{name} {status['qualified']}/{row['planned_pairs']}{suffix}")
        lines.append(f"| {row['case']} | {' · '.join(values)} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    for path in args.paths:
        with path.open(encoding="utf-8") as file:
            report = summarize([json.loads(l) for l in file if l.strip()], manifest)
        print(markdown(report) if args.markdown else json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
