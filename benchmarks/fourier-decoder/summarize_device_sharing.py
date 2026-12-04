"""Render per-arm measurements and strongest eligible paired controls."""

import argparse
import json
from pathlib import Path
from statistics import median

MIB = 1024*1024
LABELS = ("Apple CPU-XLA", "Linux CPU-XLA", "Apple Metal", "NVIDIA CUDA")
FIELDS = ("total_ratio", "warm_ratio", "target_ratio")


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    meta, done = rows[0], rows[-1]
    assert meta["kind"] == "metadata" and meta["frozen_run"] and done["kind"] == "complete"
    runs = {(r["case"], r["seed"], r["method"]): r for r in rows if r["kind"] == "result"}
    pairs = {(r["case"], r["seed"], r["candidate"], r["comparator"]): r for r in rows if r["kind"] == "pair"}
    expected = {(f"grid-{size}-{dtype}", seed, arm)
                for size, dtype in meta["cases"] for seed in meta["seeds"] for arm in meta["arms"]}
    assert runs.keys() == expected and len(runs) == done["trials"]
    assert sum(r["status"] != "ok" for r in runs.values()) == done["errors"]
    assert all(r["observed_updates"] == r["steps"] == 1500 for r in runs.values() if r["status"] == "ok")
    comparisons = [("native-single", arm) for arm in meta["arms"] if arm.startswith(("jax", "mlx"))]
    if "native-shared" in meta["arms"]:
        comparisons += [("native-shared", arm) for arm in meta["arms"] if arm != "native-shared"]
    assert pairs.keys() == {(f"grid-{size}-{dtype}", seed, left, right)
                            for size, dtype in meta["cases"] for seed in meta["seeds"] for left, right in comparisons}
    return meta, runs, pairs


def display(value, fmt):
    return "—" if value is None else format(value, fmt)


def summary(values, fmt):
    values = [value for value in values if value is not None]
    return display(median(values) if values else None, fmt)


def saving(values):
    return "—" if not values else f"{(1-median(values))*100:+.1f}%"


def peak(row):
    values = [value for value in row["per_device_peak_allocated_bytes"] if value is not None]
    return max(values)/MIB if values else None


def render(panels):
    all_pairs = [row for _, _, pairs in panels for row in pairs.values()]
    all_runs = [row for _, runs, _ in panels for row in runs.values()]
    ok = sum(row["status"] == "ok" for row in all_runs)
    qualified = sum(row["qualified"] for row in all_pairs)
    deltas = []
    for _, runs, pairs in panels:
        for (case, seed, native, other), pair in pairs.items():
            if pair["qualified"]:
                ours = runs[case, seed, native]["final_loss"]
                theirs = runs[case, seed, other]["final_loss"]
                deltas.append(abs(ours/theirs-1))
    print(f"NeXDE 0.9.4.dev62 completed {ok} of {len(all_runs)} frozen runs and "
          f"qualified {qualified} of {len(all_pairs)} same-seed comparisons. "
          f"The largest absolute paired final-loss difference was {max(deltas):.4%} among qualified pairs.")
    print()
    print("## Same-update savings by device and grid size\n")
    print("Positive percentages mean lower time for NeXDE. Each cell lists the median saving in total time, "
          "warm fitting, and time to the common 4% held-out field target. The fastest control can vary by "
          "seed and clock. Logical CPU devices share one host.\n")
    print("| Device | Grid | NeXDE devices | Qualified vs. compiled | vs. fastest compiled total / warm / target | vs. one native device total / warm / target |")
    print("|---|---|---:|---:|---:|---:|")
    for label, (meta, _, pairs) in zip(LABELS, panels, strict=True):
        for side, dtype in meta["cases"]:
            case = f"grid-{side}-{dtype}"
            for native in [arm for arm in meta["arms"] if arm.startswith("native")]:
                clocks = [[], [], []]
                solo = [[], [], []]
                qualified_seeds = 0
                for seed in meta["seeds"]:
                    compiled = [pair for (name, value, left, right), pair in pairs.items()
                                if (name, value, left) == (case, seed, native) and right.startswith(("jax", "mlx"))]
                    qualified_seeds += any(p["qualified"] for p in compiled)
                    fixed, target = [p for p in compiled if p["qualified"]], [p for p in compiled if p["target_qualified"]]
                    for i, (metric, eligible) in enumerate(zip(FIELDS, (fixed, fixed, target), strict=True)):
                        if eligible:
                            clocks[i].append(max(p[metric] for p in eligible))
                    local = pairs.get((case, seed, native, "native-single"), {})
                    for i, metric in enumerate(FIELDS):
                        if local.get("target_qualified" if i == 2 else "qualified"):
                            solo[i].append(local[metric])
                size = f"{side}² {dtype}"
                count = 2 if native.endswith("shared") else 1
                scores, local = (" / ".join(map(saving, item)) for item in (clocks, solo))
                print(f"| {label} | {size} | {count} | {qualified_seeds}/{len(meta['seeds'])} | {scores} | {local} |")
    print()
    print("## Timings, final loss, held-out error, and memory\n")
    print("Each row gives medians over completed seeds. Total time includes process startup, preparation, "
          "compilation, fitting, and validation. Warm fit starts after the first 50 updates. Device memory "
          "reports the maximum active device peak within a run when the runtime exposes it.\n")
    print("| Device | Grid | Arm | Completed | Rows per device | Total s | Warm s | Target s | Final loss | Held-out L2 | Host MiB | Device MiB |")
    print("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, (meta, runs, _) in zip(LABELS, panels, strict=True):
        for side, dtype in meta["cases"]:
            case = f"grid-{side}-{dtype}"
            for method in meta["arms"]:
                rows = [runs[case, seed, method] for seed in meta["seeds"] if runs[case, seed, method]["status"] == "ok"]
                split = " / ".join(map(str, rows[0]["rows_per_device"])) if rows else "—"
                seconds = [summary([r[key] for r in rows], ".3f") for key in ("total_s", "warm_s")]
                target = summary([(r["time_to_target"] or {}).get("elapsed_s") for r in rows], ".3f")
                loss = summary([r["final_loss"] for r in rows], ".9g")
                error = summary([r["validation"][-1]["field_relative_l2"] for r in rows], ".3%")
                rss = summary([r["host_peak_rss_bytes"]/MIB for r in rows], ".1f")
                device = summary([peak(r) for r in rows], ".1f")
                print(f"| {label} | {side}² {dtype} | {method} | {len(rows)}/{len(meta['seeds'])} | {split} | "
                      f"{seconds[0]} | {seconds[1]} | {target} | {loss} | {error} | {rss} | {device} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apple_cpu", type=Path)
    parser.add_argument("linux_cpu", type=Path)
    parser.add_argument("metal", type=Path)
    parser.add_argument("cuda", type=Path)
    render([read(path) for path in vars(parser.parse_args()).values()])
