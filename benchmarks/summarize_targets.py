"""Summarize fixed-budget and time-to-target pairs without hiding missed targets."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np

from matched_targets import LIMITS, MANIFEST, roster
from summarize_matched import _absolute_ok, _initial_ok, _paired_ok


def _metrics(test, compare, time):
    selected = min(compare, key=time)
    return {"method": selected["method"], "ratio": time(test)/time(selected),
            "candidate_s": time(test), "control_s": time(selected),
            "candidate_rss": test["host_peak_rss_bytes"], "control_rss": selected["host_peak_rss_bytes"],
            "candidate_device": test["device_peak_allocated_bytes"], "control_device": selected["device_peak_allocated_bytes"],
            "control_accuracy": selected["validation"][-1]}


def _pair(test, controls, spec, steps, limits, manifest):
    result = {"candidate": test["method"] if test else None,
              "qualification": {row["method"]: {"initial": _initial_ok(row, *limits),
                                                   "target_update": (row.get("time_to_target") or {}).get("updates"),
                                                   "final": row["status"] == "ok" and _absolute_ok(row, spec, steps)}
                                for row in ([test] if test else []) + controls}}
    if not _initial_ok(test, *limits):
        return {**result, "reason": "missing or inaccurate initial candidate objective"}
    initial = [row for row in controls if _initial_ok(row, *limits)]
    final = [row for row in initial if _absolute_ok(row, spec, steps)]
    result["candidate_accuracy"] = test["validation"][-1]
    result["fixed_qualified"] = False
    if final and _absolute_ok(test, spec, steps):
        result["fixed_total"] = _metrics(test, final, lambda row: row["total_s"])
        selected = next(row for row in final if row["method"] == result["fixed_total"]["method"])
        result["fixed_qualified"] = _paired_ok(test, selected, manifest)
        if result["fixed_qualified"]:
            result["warm"] = _metrics(test, [row for row in final if _paired_ok(test, row, manifest)],
                                      lambda row: row["warm_s"])
    matched = [row for row in initial if row["time_to_target"] is not None]
    if matched and test["time_to_target"] is not None:
        result["target"] = _metrics(test, matched, lambda row: row["time_to_target"]["elapsed_s"])
        control = next(row for row in matched if row["method"] == result["target"]["method"])
        result["target"].update(candidate_hit=test["time_to_target"], control_hit=control["time_to_target"])
    return result


def _suite(pairs_by_case, expected, metric, full, maximum):
    samples = [[pair[metric]["ratio"] if metric in pair and (metric == "target" or pair["fixed_qualified"])
                else None for pair in case] for case in pairs_by_case]
    values = [r for case in samples for r in case if r is not None]
    upper = None
    if full and len(values) == expected:
        blocks = np.asarray(samples).T
        draw = np.random.default_rng(513889).integers(len(blocks), size=(10000, len(blocks)))
        upper = float(np.quantile(np.median(blocks[draw], axis=(1, 2)), .95))
    return {"qualified": len(values), "planned": expected, "median_ratio": median(values) if values else None,
            "upper_ratio": upper, "passes_15_percent": upper is not None and upper <= maximum}


def summarize(records, manifest):
    metadata = [row for row in records if row["kind"] == "metadata"]
    complete = [row for row in records if row["kind"] == "complete"]
    if len(metadata) != 1 or len(complete) > 1:
        raise ValueError("supply JSONL from one target run")
    meta = metadata[0]
    device = meta["platform"]
    limits = LIMITS[manifest["platforms"][device]["dtype"]]
    indexed = {}
    for row in records:
        if row["kind"] != "result":
            continue
        key = row["case"], row["seed"], row["method"]
        if key in indexed:
            raise ValueError(f"duplicate result {key}")
        indexed[key] = row
    expected = len(meta["seeds"]) * len(meta["cases"])
    full = bool(complete and not complete[0]["errors"] and meta["frozen_run"])
    output, pairs_by_case = [], []
    for spec in manifest["cases"]:
        name = spec["name"]
        if name not in meta["cases"]:
            continue
        candidate, diagnostics, methods, _ = roster(manifest, device, spec)
        pairs, other_pairs = [], {method: [] for method in diagnostics}
        for seed in meta["seeds"]:
            rows = {method: indexed.get((name, seed, method)) for method in (candidate, *diagnostics, *methods)}
            full &= all(row is not None and row["status"] == "ok" for row in rows.values())
            controls = [rows[m] for m in methods if rows[m] is not None]
            pairs.append({"seed": seed, **_pair(rows[candidate], controls, spec, manifest["steps"], limits, manifest)})
            for method in diagnostics:
                other_pairs[method].append({"seed": seed, **_pair(rows[method], controls, spec, manifest["steps"],
                                                                  limits, manifest)})
        output.append({"case": name, "points": spec["points"], "candidate": candidate,
                       "pairs": pairs, "diagnostics": other_pairs})
        pairs_by_case.append(pairs)
    return {"metadata": meta, "completed_roster": full, "cases": output,
            **{clock: _suite(pairs_by_case, expected, clock, full, manifest["maximum_total_ratio"])
               for clock in ("fixed_total", "warm", "target")}}


def markdown(summary):
    def short(value):
        return "—" if value is None else f"{value:.3f}"

    def cell(pairs, metric):
        values = [p[metric] for p in pairs if metric in p and (metric == "target" or p["fixed_qualified"])]
        if not values:
            return f"— (0/{len(pairs)})"
        choices = ", ".join(f"{name} ×{count}" for name, count in Counter(x["method"] for x in values).items())
        return f"{short(median(x['ratio'] for x in values))} ({len(values)}/{len(pairs)} · {choices})"

    lines = [f"### {summary['metadata']['platform']}", "",
             "| Workload | Points | Route | Fixed total | Warm fit | Total to target |", "|---|---:|---|---|---|---|"]
    for row in summary["cases"]:
        for method, pairs in [(row["candidate"], row["pairs"]), *row["diagnostics"].items()]:
            clocks = " | ".join(cell(pairs, metric) for metric in ("fixed_total", "warm", "target"))
            lines.append(f"| {row['case']} | {row['points']} | {method} | {clocks} |")
    lines.append("")
    for title, clock in (("Fixed total", "fixed_total"), ("Warm fit", "warm"), ("Total to target", "target")):
        data = summary[clock]
        lines.append(f"- {title} median {short(data['median_ratio'])}. One-sided upper ratio {short(data['upper_ratio'])}. "
                     f"Qualified pairs {data['qualified']}/{data['planned']}.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    rows = [json.loads(line) for line in args.record.read_text().splitlines() if line]
    summary = summarize(rows, manifest)
    print(markdown(summary) if args.markdown else json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
