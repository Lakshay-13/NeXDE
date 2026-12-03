"""Summarize qualified directional refinement pairs and disclose all trial arms."""

import argparse
from pathlib import Path
from statistics import median

from summarize_curved_quadrature import _median, read


def _eligible(row, clock, fixed_steps):
    return (row["status"] == "ok" and row["target_met"]
            and (clock == "target" or row["updates"] == fixed_steps))


def _region(row):
    return (row.get("quadrature") or {}).get("regions", {}).get("residual")


def _paired(records, methods, metadata, case, clock):
    baseline_ratios, fixed_ratios = [], []
    for seed in metadata["seeds"]:
        def row(name):
            return records[case, seed, clock, name]

        def eligible(arm):
            return _eligible(arm, clock, metadata["steps"])

        candidate = row("adaptive")
        if not eligible(candidate):
            continue
        elapsed = candidate["validated_total_s"]
        previous = row("adaptive-dev25")
        if eligible(previous):
            baseline_ratios.append(elapsed/previous["validated_total_s"])
        fixed = [row(name) for name in methods if name.startswith("fixed-")]
        times = [arm["validated_total_s"] for arm in fixed if eligible(arm)]
        if times:
            fixed_ratios.append(elapsed/min(times))
    return baseline_ratios, fixed_ratios


def _ratio(ratios, count):
    return f"{median(ratios):.3f} ({len(ratios)}/{count})" if ratios else "—"


def summarize(metadata, methods, records):
    count = len(metadata["seeds"])
    print(f"## {metadata['device']}\n")
    print("| Case | Clock | dev26 / dev25 (paired) | dev26 / fastest fixed (paired) |")
    print("|---|---|---:|---:|")
    for case in metadata["cases"]:
        for clock, arms in methods.items():
            baseline, fixed = _paired(records, arms, metadata, case, clock)
            print(f"| {case} | {clock} | {_ratio(baseline, count)} | {_ratio(fixed, count)} |")
    for case in metadata["cases"]:
        print(f"\n### {case}\n")
        print("| Clock | Arm | Fresh s | Validated s | Warm s | Warm updates | Fit loss | Common loss | "
              "Held-out L2 | Nodes | Host MiB | Device MiB | Accuracy hits | Estimator hits |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for clock, arms in methods.items():
            for arm in arms:
                rows = [records[case, seed, clock, arm] for seed in metadata["seeds"]]
                checks = [region for row in rows if (region := _region(row)) is not None]
                fields = (("total_s", ".4f", 1), ("validated_total_s", ".4f", 1),
                          ("warm_optimizer_s", ".5f", 1), ("warm_updates", ".0f", 1),
                          ("final_training_loss", ".6g", 1), ("independent_loss", ".6g", 1),
                          ("field_relative_l2", ".3g", 1), ("training_nodes", ".0f", 1),
                          ("host_peak_rss_bytes", ".1f", 2**20), ("device_peak_allocated_bytes", ".1f", 2**20))
                values = [_median(rows, name, pattern, scale) for name, pattern, scale in fields]
                hits = sum(_eligible(row, clock, metadata["steps"]) for row in rows)
                estimate_hits = f"{sum(check['target_met'] for check in checks)}/{len(checks)}" if checks else "—"
                print("| " + " | ".join([clock, arm, *values, f"{hits}/{count}", estimate_hits]) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    print("# Directional curved quadrature results\n")
    print("Per-arm values are medians over successful executions. The paired ratios use independently "
          "qualified arms. Estimator hits count final reports for fits that refreshed their rule.")
    for record in parser.parse_args().records:
        print()
        summarize(*read(record))


if __name__ == "__main__":
    main()
