"""Report every curved quadrature arm and select the fastest accurate controls."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    metadata, complete = rows[0], rows[-1]
    if metadata["kind"] != "metadata" or complete["kind"] != "complete":
        raise ValueError("supply a completed curved quadrature benchmark")
    trials = {(row["case"], row["seed"], row["clock"], row["method"]): row
              for row in rows if row["kind"] == "result"}
    methods = {"fixed-work": metadata["methods"], "target": [*metadata["methods"], "fixed-readout"]}
    expected = {(case, seed, clock, method) for clock, controls in methods.items()
                for case in metadata["cases"] for seed in metadata["seeds"] for method in controls}
    if set(trials) != expected or len(trials) != complete["trials"] or len(trials) != len(rows) - 2:
        raise ValueError("missing, unexpected or duplicate benchmark trial")
    return metadata, methods, trials


def _median(rows, name, pattern, scale=1.):
    values = [row[name]/scale for row in rows if row["status"] == "ok" and row[name] is not None]
    return format(median(values), pattern) if values else "—"


def _score(metadata, trials, controls, case, clock):
    ratios, labels = [], []
    for seed in metadata["seeds"]:
        def eligible(row):
            return (row["status"] == "ok" and row["target_met"]
                    and (clock == "target" or row["updates"] == metadata["steps"]))

        adaptive = trials[case, seed, clock, "adaptive"]
        candidates = [trials[case, seed, clock, name] for name in controls if name != "adaptive"]
        passing = [trial for trial in candidates if eligible(trial)]
        if passing and eligible(adaptive):
            fastest = min(passing, key=lambda trial: trial["validated_total_s"])
            ratios.append(adaptive["validated_total_s"]/fastest["validated_total_s"])
            labels.append(fastest["method"])
    return {"paired": len(ratios), "median_ratio": median(ratios) if ratios else None,
            "fastest_controls": dict(Counter(labels))}


def summarize(path):
    metadata, methods, trials = read(path)
    print(f"## {metadata['device']}\n")
    print("Times and losses are medians over successful executions. Target hits use independent volume validation.")
    for case in metadata["cases"]:
        print(f"\n### {case}\n")
        print("| Clock | Method | Validated s | Warm optimizer s | Fit loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for clock, controls in methods.items():
            for name in controls:
                rows = [trials[case, seed, clock, name] for seed in metadata["seeds"]]
                fields = (("validated_total_s", ".4f", 1), ("warm_optimizer_s", ".4f", 1),
                          ("final_training_loss", ".5g", 1), ("independent_loss", ".5g", 1),
                          ("field_relative_l2", ".3%", 1), ("training_nodes", ".0f", 1),
                          ("host_peak_rss_bytes", ".1f", 2**20), ("device_peak_allocated_bytes", ".1f", 2**20))
                values = [_median(rows, key, pattern, scale) for key, pattern, scale in fields]
                hits = sum(row.get("target_met", False) for row in rows)
                print("| " + " | ".join([clock, name, *values, f"{hits}/{len(rows)}"]) + " |")
        print()
        for clock, controls in methods.items():
            score = _score(metadata, trials, controls, case, clock)
            ratio = score["median_ratio"]
            if ratio is not None:
                labels = ", ".join(f"{label} ×{count}" for label, count in score["fastest_controls"].items())
                print(f"- {clock} adaptive / fastest qualifying control {ratio:.3f} across {score['paired']} pairs ({labels}).")
            else:
                print(f"- {clock} has no accuracy-qualified pair.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    for index, path in enumerate(parser.parse_args().records):
        if index:
            print()
        summarize(path)


if __name__ == "__main__":
    main()
