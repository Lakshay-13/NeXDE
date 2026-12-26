"""Audit all extra CUDA trials without mixing them into the primary comparisons."""

import json

from audit import ROOT, SEEDS, WORK, compare, read, require, table


def audit(folder, cases, candidate, baseline):
    report = []
    pairs = []
    data = read(folder/"trials.jsonl.gz", partial=True)
    require(len(data) == len(cases), "unexpected diagnostic cases")
    for name, steps in cases:
        records = data["linux", "cuda", name, steps]
        require(len(records) == 6, "expected six launches per workload")
        lines, _ = table(records)
        report.extend([f"### {name} at {steps} steps", "", *lines, ""])
        for seed in SEEDS:
            a, b = records[candidate, seed], records[baseline, seed]
            row = compare(a, b)
            if "fresh" in row:
                row.update(max_gradient_delta=max(abs(x-y) for x,y in zip(a["gradient"], b["gradient"], strict=True)),
                           loss_difference=a["final_loss"]-b["final_loss"],
                           field_difference=a["validation"][-1]["field_relative_l2"] -
                                            b["validation"][-1]["field_relative_l2"])
            pairs.append(row)
    (folder/"pairs.json").write_text(json.dumps(pairs, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    lines = ["# CUDA startup and repeatability", "",
             "These diagnostics are separate from the [primary results](RESULTS.md). They retain the same "
             "clocks, model, quality gates and update counts. See the primary report for the column definitions.", "",
             "## Compiled PyTorch Adam with empty compiler caches", "",
             "[Design](CACHES.md) · [Per-seed ratios](isolated/pairs.json) · [Records](isolated/trials.jsonl.gz)", ""]
    lines.extend(audit(ROOT/"isolated", WORK[:2], "nexde-cuda-torch", "base-default"))
    lines.extend(["## CUDA-XLA and shared SciPy with fixed compiler settings", "",
                  "[Design](XLA.md) · [Per-seed deltas](xla-fixed/pairs.json) · [Records](xla-fixed/trials.jsonl.gz)", ""])
    lines.extend(audit(ROOT/"xla-fixed", WORK[2:4], "candidate", "base"))
    (ROOT/"CUDA_CHECKS.md").write_text("\n".join(lines))
