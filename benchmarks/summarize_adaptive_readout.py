"""Report matched readout clocks, field errors, losses, and memory."""

import argparse
import json
from pathlib import Path
from statistics import median

from summarize_curved_quadrature import _median
from summarize_matched import _matched_final_loss


LOSS_RULE = json.loads(Path(__file__).with_name("nexde_compare.json").read_text())


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    metadata, complete = rows[0], rows[-1]
    if metadata["kind"] != "metadata" or complete["kind"] != "complete":
        raise ValueError(f"incomplete adaptive readout record {path}")
    trials = {(row["case"], row["seed"], row["clock"], row["method"]): row for row in rows[1:-1]}
    expected = {(case, seed, clock, method)
                for case in metadata["cases"] for seed in metadata["seeds"]
                for clock, methods in metadata["methods"].items() for method in methods}
    if set(trials) != expected or len(trials) != complete["trials"] or len(trials) != len(rows) - 2:
        raise ValueError(f"missing, unexpected, or duplicate adaptive readout trial in {path}")
    if sum(row["status"] == "error" for row in trials.values()) != complete["errors"]:
        raise ValueError(f"inconsistent completion error count in {path}")
    return metadata, trials


def _eligible(row, clock, updates):
    return (row["status"] == "ok" and row["target_met"]
            and (clock == "target" or row["updates"] == updates))


def _ratios(metadata, trials, case, clock):
    fixed, lbfgs = [], []
    updates = metadata["readout_steps"]
    for seed in metadata["seeds"]:
        def row(method):
            return trials[case, seed, clock, method]

        candidate = row("adaptive-readout")
        if not _eligible(candidate, clock, updates):
            continue
        controls = [row(method) for method in metadata["methods"][clock] if method.startswith("fixed-")]
        eligible = [item for item in controls if _eligible(item, clock, updates)]
        elapsed = candidate["validated_total_s"]
        if eligible:
            fastest = min(eligible, key=lambda item: item["validated_total_s"])
            same_loss = _matched_final_loss({**candidate, "final_loss": candidate["independent_loss"]},
                                            {**fastest, "final_loss": fastest["independent_loss"]}, LOSS_RULE)
            if clock == "target" or same_loss:
                fixed.append(elapsed/fastest["validated_total_s"])
        if clock == "target" and _eligible(row("adaptive-lbfgs"), clock, updates):
            lbfgs.append(elapsed/row("adaptive-lbfgs")["validated_total_s"])
    return fixed, lbfgs


def _show(ratios, count):
    return f"{median(ratios):.3f} ({len(ratios)}/{count})" if ratios else "—"


def summarize(metadata, trials):
    count = len(metadata["seeds"])
    print(f"## {metadata['device']}\n")
    print("| Case | Clock | Adaptive / fastest fixed (pairs) | Adaptive readout / adaptive L-BFGS (pairs) |")
    print("|---|---|---:|---:|")
    for case in metadata["cases"]:
        for clock in metadata["methods"]:
            fixed, lbfgs = _ratios(metadata, trials, case, clock)
            print(f"| {case} | {clock} | {_show(fixed, count)} | {_show(lbfgs, count)} |")
    for case in metadata["cases"]:
        print(f"\n### {case}\n")
        print("| Clock | Method | Fresh s | Validated s | Warm s | Warm updates | Updates | "
              "Final loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for clock, methods in metadata["methods"].items():
            for method in methods:
                rows = [trials[case, seed, clock, method] for seed in metadata["seeds"]]
                fields = (("total_s", ".4f", 1), ("validated_total_s", ".4f", 1), ("warm_optimizer_s", ".5f", 1),
                          ("warm_updates", ".0f", 1), ("updates", ".0f", 1), ("final_training_loss", ".6g", 1),
                          ("independent_loss", ".6g", 1), ("field_relative_l2", ".3g", 1),
                          ("training_nodes", ".0f", 1), ("host_peak_rss_bytes", ".1f", 2**20),
                          ("device_peak_allocated_bytes", ".1f", 2**20))
                values = [_median(rows, key, pattern, scale) for key, pattern, scale in fields]
                hits = sum(_eligible(row, clock, metadata["readout_steps"]) for row in rows)
                print("| " + " | ".join([clock, method, *values, f"{hits}/{count}"]) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    print("# Adaptive readout results\n")
    print("Per-arm values are medians over successful executions. Paired ratios require both independent gates.")
    for path in parser.parse_args().records:
        print()
        summarize(*read(path))


if __name__ == "__main__":
    main()
