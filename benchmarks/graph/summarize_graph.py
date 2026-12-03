"""Generate the graph benchmark's method summaries and frozen paired score."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

FILES = {"Apple CPU": "apple-cpu.jsonl", "Linux CPU": "linux-cpu.jsonl",
         "Apple Metal": "apple-metal.jsonl", "NVIDIA CUDA": "linux-cuda.jsonl"}
EXACT = {"jax", "mlx"}


def median_of(rows, extract):
    values = [value for run in rows if (value := extract(run)) is not None]
    return median(values) if values else None


def display(value, mantissa=False):
    return "—" if value is None else format(value, ".3g" if mantissa else ".3f")


def match(first, second, spec):
    if second["method"] not in EXACT:
        return True
    a = [first["initial_loss"], *first["initial_gradient_signature"]]
    b = [second["initial_loss"], *second["initial_gradient_signature"]]
    dtype = first["dtype"]
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=spec["initial_rtol"][dtype],
                                               abs_tol=spec["initial_atol"][dtype])
                                    for x, y in zip(a, b))


def score(candidate, challenger, rules, target):
    a, b = (row["fresh"] for row in (candidate, challenger))
    return (a["heldout_relative_l2"] <= target and
            a["heldout_relative_l2"] <= rules["relative_error_factor"]*b["heldout_relative_l2"]
            + rules["relative_error_slack"] and
            a["final_training_loss"] <= rules["paired_loss_factor"]*b["final_training_loss"]
            + rules["paired_loss_slack"])


def to_target(run):
    checkpoint = run["fresh"]["time_to_target"]
    return None if checkpoint is None else checkpoint["elapsed"]


def load_cases(root, devices):
    for label in devices:
        path = FILES[label]
        rows = [json.loads(line) for line in (root / path).read_text().splitlines()]
        keys = [(row["case"], row["seed"], row["method"]) for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate trials in {path}")
        yield label, path, rows


def method_summary(rows, target):
    okay = [row for row in rows if row["status"] == "ok"]
    hit = [row for row in okay if row["fresh"]["heldout_relative_l2"] <= target]
    fresh = median_of(okay, lambda r: r["fresh"]["total_seconds"])
    warm = median_of(okay, lambda r: r["warm"]["fit_seconds"])
    loss = median_of(okay, lambda r: r["fresh"]["final_training_loss"])
    error = median_of(okay, lambda r: 100*r["fresh"]["heldout_relative_l2"])
    arrival = median_of(okay, to_target)
    arrivals = sum(to_target(row) is not None for row in okay)
    rss = median_of(okay, lambda r: r["process_peak_bytes"] / 1048576)
    device = median_of(okay, lambda r: None if r["device_allocator_peak_bytes"] is None else
                       r["device_allocator_peak_bytes"] / 1048576)
    return [display(fresh), display(warm), display(loss, True), display(error),
            f"{len(hit)}/{len(rows)}", f"{display(arrival)} ({arrivals}/{len(rows)})",
            display(rss, True), display(device, True)]


def pairs_for(rows, platform, case, spec):
    primary = spec["native_primary"][platform][case]
    target = spec["cases"][case]["target"]
    for seed in spec["seeds"]:
        seed_rows = [row for row in rows if row["case"] == case and row["seed"] == seed and row["status"] == "ok"]
        candidate = next((row for row in seed_rows if row["method"] == primary), None)
        peers = ([] if candidate is None else [row for row in seed_rows if
                 not row["method"].startswith("nexde") and row["fresh"]["heldout_relative_l2"] <= target
                 and match(candidate, row, spec)])
        if not peers:
            yield seed, candidate, None, None, None, None, False
            continue
        peer = min(peers, key=lambda row: row["fresh"]["total_seconds"])
        fastest_warm = min(peers, key=lambda row: row["warm"]["fit_seconds"])
        time_peers = [to_target(row) for row in peers if to_target(row) is not None]
        fresh = candidate["fresh"]["total_seconds"]/peer["fresh"]["total_seconds"]
        warm = candidate["warm"]["fit_seconds"]/fastest_warm["warm"]["fit_seconds"]
        arrival = to_target(candidate)
        to_common = arrival/min(time_peers) if arrival is not None and time_peers else None
        yield seed, candidate, peer, fresh, warm, to_common, score(candidate, peer, spec, target)


def row(*fields):
    print("| " + " | ".join(map(str, fields)) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", action="append", choices=FILES,
                        help="show only this device (repeat for multiple devices)")
    args = parser.parse_args()
    root = args.directory
    spec = json.loads((root / "suite.json").read_text())
    overview = []
    details = []
    print("## Fixed 180-update results\n")
    print("Medians across the successful processes. Target time includes preparation, compilation, fit and validation up to the first 30-step check at the shared target. Its count includes all attempted runs. Device memory shows framework allocator peaks when available.\n")
    row("Device", "Vertices", "Method", "Fresh s", "Warm fit s", "Final common loss", "Held-out L2 %", "Final target", "Target s (hits)", "RSS MiB", "Allocator MiB")
    row(*(["---"]*11))
    for label, path, rows in load_cases(root, args.device or FILES):
        if not rows:
            raise ValueError(f"empty benchmark results in {path}")
        platform = rows[0]["platform"]
        paired = []
        observed = {}
        for case, settings in spec["cases"].items():
            family = [run for run in rows if run["case"] == case]
            num = next((run["training_nodes"] for run in family if run["status"] == "ok"), None)
            for method in spec["routes"][platform]:
                group = [run for run in family if run["method"] == method]
                if group:
                    row(label, num, method, *method_summary(group, settings["target"]))
            members = list(pairs_for(rows, platform, case, spec))
            paired.extend(members)
            observed[case] = median_of(members, lambda x: x[3])
            details.extend((label, num, *member) for member in members)
        overall = median_of(paired, lambda x: x[3])
        warm = median_of(paired, lambda x: x[4])
        arrival = median_of(paired, lambda x: x[5])
        qualified = sum(member[6] for member in paired)
        limit = spec["fresh_ratio_target"]
        passes = qualified == len(paired) and overall is not None and overall <= limit
        passes = passes and all(ratio is not None and ratio <= limit for ratio in observed.values())
        overview.append((label, qualified, len(paired), overall, warm, arrival, "Met" if passes else "Missed", path))
    print("\n## Paired score against the fastest eligible control\n")
    print("Ratios are nexde divided by the best eligible control for each metric. Lower is faster. The frozen score uses the full-work fresh ratio and the paired post-fit accuracy gate. Warm fit and time to a common field error are shown independently.\n")
    row("Device", "Accuracy pairs", "Median fresh ratio", "Median warm ratio", "Median target ratio", "15% fresh gate", "Raw runs")
    row(*(["---"]*7))
    for label, qualified, total, fresh, warm, target, verdict, path in overview:
        row(label, f"{qualified}/{total}", display(fresh), display(warm),
            display(target), verdict, f"[JSONL]({path})")
    print("\n### Individual fresh pairs\n")
    row("Device", "Vertices", "Seed", "nexde route", "Control", "Fresh ratio", "Warm ratio", "Target ratio", "Accuracy")
    row(*(["---"]*9))
    for label, num, seed, candidate, opponent, fresh, warm, target, qualified in details:
        row(label, num, seed, candidate["method"] if candidate else "—", opponent["method"] if opponent else "—",
            display(fresh), display(warm), display(target), "Met" if qualified else "Missed")


if __name__ == "__main__":
    main()
