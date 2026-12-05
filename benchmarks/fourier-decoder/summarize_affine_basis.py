"""Render the installed Metal Fourier and import startup replays."""

import argparse
import json
from pathlib import Path
from statistics import median

from summarize_linear_trunk import read
from summarize_device_sharing import FIELDS, MIB, peak, saving, summary


def fourier(path):
    meta, runs, pairs = read(path)
    candidate = "dev64-single"
    references = ("dev63-single", "mlx-single")
    labels = {candidate: "NeXDE dev64", references[0]: "NeXDE dev63", references[1]: "Compiled MLX"}
    qualified = [key for key, value in pairs.items() if value["qualified"]]
    gap = max((abs(runs[case, seed, left]["final_loss"]/runs[case, seed, right]["final_loss"] - 1)
               for case, seed, left, right in qualified), default=0)
    print("## Periodic Fourier at 1,500 Adam updates\n")
    print(f"The replay completed {sum(row['status'] == 'ok' for row in runs.values())} of {len(runs)} fresh processes. "
          f"{len(qualified)} of {len(pairs)} pairs met the initial, final-loss, and independent field checks. "
          f"The largest final-loss difference among qualifying pairs was {gap:.4%}.\n")
    print("Positive values denote time saved by NeXDE dev64. The changes use median same-seed ratios.\n")
    print("| Training rows | Reference | Qualified | Total | Warm | Time to target |")
    print("|---:|---|---:|---:|---:|---:|")
    for side, dtype in meta["cases"]:
        case = f"grid-{side}-{dtype}"
        for other in references:
            available = [pairs[case, seed, candidate, other] for seed in meta["seeds"]]
            clocks = [saving([value[field] for value in available if value[gate]])
                      for field, gate in zip(FIELDS, ("qualified", "qualified", "target_qualified"), strict=True)]
            passed = sum(value["qualified"] for value in available)
            print(f"| {4*side*side:,} | {labels[other]} | {passed}/{len(available)} | {' | '.join(clocks)} |")
    print("\nEach entry below is the median over the completed seeds.\n")
    print("| Training rows | Arm | Total s | Warm s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for side, dtype in meta["cases"]:
        for method in (candidate, *references):
            group = [runs[f"grid-{side}-{dtype}", seed, method] for seed in meta["seeds"]]
            valid = [row for row in group if row["status"] == "ok"]
            values = [summary([row[field] for row in valid], ".3f") for field in ("total_s", "warm_s")]
            values.extend((
                summary([(row["time_to_target"] or {}).get("elapsed_s") for row in valid], ".3f"),
                summary([row["final_loss"] for row in valid], ".9g"),
                summary([row["validation"][-1]["field_relative_l2"] for row in valid], ".3%"),
                summary([row["host_peak_rss_bytes"]/MIB for row in valid], ".1f"),
                summary([peak(row) for row in valid], ".1f"),
            ))
            print(f"| {4*side*side:,} | {labels[method]} | {' | '.join(values)} |")


def imports(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    meta, done = rows[0], rows[-1]
    assert meta["kind"] == "metadata" and done["kind"] == "complete"
    assert done["processes"] == 2*len(meta["cases"])*meta["repetitions"] == len(rows) - 2
    labels = {"namespace": "Bare import", "trainer": "Trainer and expressions", "problem": "Solver and conditions",
              "legacy": "Legacy pinnfit imports", "agent-tools": "Agent capabilities"}
    print("\n## Public import startup\n")
    print("Each command used 24 paired fresh processes. Times in each cell give dev63 / dev64 in milliseconds.\n")
    print("| Python command | Time inside Python | Total process time | NeXDE modules loaded |")
    print("|---|---:|---:|---:|")
    for case in meta["cases"]:
        data = tuple([row for row in rows if row.get("case") == case and row.get("route") == arm]
                     for arm in ("baseline", "candidate"))
        assert all(len(trials) == meta["repetitions"] for trials in data)
        timing = tuple(" / ".join(f"{1000*median(row[field] for row in arm):.2f}" for arm in data)
                       for field in ("import_s", "total_s"))
        modules = " / ".join(f"{median(row['modules'] for row in arm):g}" for arm in data)
        print(f"| {labels[case]} | {timing[0]} | {timing[1]} | {modules} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fourier", type=Path)
    parser.add_argument("imports", type=Path)
    args = parser.parse_args()
    fourier(args.fourier)
    imports(args.imports)
