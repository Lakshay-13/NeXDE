"""Render installed-wheel Fourier timings, objective values, and accuracy."""

import argparse
import json
from pathlib import Path

from summarize_device_sharing import FIELDS, LABELS, MIB, peak, saving, summary


def read(path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    meta, done = data[0], data[-1]
    assert meta["kind"] == "metadata" and meta["frozen_run"] and done["kind"] == "complete"
    runs = {(r["case"], r["seed"], r["method"]): r for r in data if r["kind"] == "result"}
    pairs = {(r["case"], r["seed"], r["candidate"], r["comparator"]): r for r in data if r["kind"] == "pair"}
    cases = tuple(f"grid-{side}-{dtype}" for side, dtype in meta["cases"])
    assert runs.keys() == {(case, seed, arm) for case in cases for seed in meta["seeds"] for arm in meta["arms"]}
    assert len(runs) == done["trials"] and sum(r["status"] != "ok" for r in runs.values()) == done["errors"]
    assert len(pairs) == done["pairs"] and sum(r["qualified"] for r in pairs.values()) == done["qualified"]
    assert tuple(meta["seeds"]) == (108427, 108433, 108439)
    for (_, _, method), row in runs.items():
        if row["status"] == "ok":
            count = 2 if method.endswith("-shared") else 1
            assert row["observed_updates"] == row["steps"] == 1500
            assert row["route"] == meta["device"] and len(row["active_devices"]) == count
    return meta, runs, pairs


def ratios(seeds, available, metric):
    gate = "target_qualified" if metric == "target_ratio" else "qualified"
    samples = []
    for seed in seeds:
        eligible = [row[metric] for row in available if row["seed"] == seed and row[gate]]
        if eligible:
            samples.append(max(eligible))
    value = saving(samples)
    return f"**{value}**" if len(samples) == len(seeds) and max(samples) <= .85 else value


def report(panels):
    total_runs = total_pairs = qualified = completed = 0
    deltas = []
    for _, runs, pairs in panels:
        total_runs += len(runs)
        completed += sum(row["status"] == "ok" for row in runs.values())
        total_pairs += len(pairs)
        for (case, seed, ours, other), row in pairs.items():
            if row["qualified"]:
                qualified += 1
                deltas.append(abs(runs[case, seed, ours]["final_loss"]/runs[case, seed, other]["final_loss"] - 1))
    print(f"NeXDE dev63 completed {completed} of {total_runs} fresh processes. "
          f"{qualified} of {total_pairs} same-seed comparisons passed the final-loss and independent accuracy checks "
          f"at 1,500 observed Adam updates. The largest absolute qualified final-loss difference was "
          f"{max(deltas, default=0):.4%}.")
    print("\n## Same-update time savings\n")
    print("Positive values indicate less time for dev63. Each cell gives the median paired saving for "
          "total time, warm fitting, and time to the independent 4% held-out target. The strongest compiled "
          "control can vary by clock and seed. Bold values reached 15% in every observed seed.\n")
    print("| Device | Grid | NeXDE devices | Qualified vs. compiled | vs. fastest compiled | vs. matching dev62 |")
    print("|---|---|---:|---:|---:|---:|")
    for label, (meta, _, pairs) in zip(LABELS, panels, strict=True):
        seeds = meta["seeds"]
        for side, dtype in meta["cases"]:
            for arm in (a for a in meta["arms"] if a.startswith("dev63-")):
                rows = [row for (case, _, name, _), row in pairs.items() if (case, name) == (f"grid-{side}-{dtype}", arm)]
                independent = [row for row in rows if row["comparator"].startswith(("jax-", "mlx-"))]
                previous = [row for row in rows if row["comparator"].startswith("dev62-")]
                ok = len({row["seed"] for row in independent if row["qualified"]})
                compiled, native = (" / ".join(ratios(seeds, group, clock) for clock in FIELDS)
                                    for group in (independent, previous))
                count = 2 if arm.endswith("-shared") else 1
                print(f"| {label} | {side}² {dtype} | {count} | {ok}/{len(seeds)} | {compiled} | {native} |")
    print("\n## Timings, final losses, held-out errors, and memory\n")
    print("Each row gives medians over completed seeds. Device memory is the largest active allocator peak "
          "within each run when available. The raw files retain each observed count, clock, and loss.\n")
    print("| Device | Grid | Arm | Completed | Total s | Warm s | Target s | Final loss | Held-out L2 | Host MiB | Device MiB |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, (meta, runs, _) in zip(LABELS, panels, strict=True):
        seeds = meta["seeds"]
        for side, dtype in meta["cases"]:
            for arm in meta["arms"]:
                rows = [runs[f"grid-{side}-{dtype}", seed, arm] for seed in seeds]
                rows = [row for row in rows if row["status"] == "ok"]
                metrics = [summary([row[name] for row in rows], ".3f") for name in ("total_s", "warm_s")]
                metrics.extend((
                    summary([(r["time_to_target"] or {}).get("elapsed_s") for r in rows], ".3f"),
                    summary([r["final_loss"] for r in rows], ".9g"),
                    summary([r["validation"][-1]["field_relative_l2"] for r in rows], ".3%"),
                    summary([r["host_peak_rss_bytes"]/MIB for r in rows], ".1f"),
                    summary([peak(r) for r in rows], ".1f"),
                ))
                print(f"| {label} | {side}² {dtype} | {arm} | {len(rows)}/{len(seeds)} | {' | '.join(metrics)} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apple_cpu", type=Path)
    parser.add_argument("linux_cpu", type=Path)
    parser.add_argument("metal", type=Path)
    parser.add_argument("cuda", type=Path)
    report([read(path) for path in vars(parser.parse_args()).values()])
