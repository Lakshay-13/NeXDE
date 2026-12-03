"""Summarize paired installed-wheel release replays from the retained JSONL."""

import argparse
import json
from pathlib import Path
from statistics import median


DEVICES = (
    ("Apple CPU", "apple-cpu", "apple-cpu"),
    ("Apple Metal", "apple-metal", "apple-metal"),
    ("Linux CPU", "linux-cpu", "linux-cpu"),
    ("NVIDIA CUDA", "linux-cuda", "linux-cuda-mlx"),
)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def graph_section(root):
    spec = json.loads((root / "suite.json").read_text())
    print("## Native mesh replay against dev21\n")
    print("Each row reports three paired seeds. Fresh time includes startup, preparation, fit and validation. "
          "Calls count evaluations of the loss and gradient during the fresh optimizer blocks.\n")
    print("| Device | Nodes | dev21 fresh s | dev22 fresh s | Fresh change | dev21 warm s | dev22 warm s | "
          "dev21 calls | dev22 calls | Accuracy pairs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, filename, _ in DEVICES:
        baseline = read(root / f"{filename}-dev21.jsonl")
        release = read(root / f"{filename}.jsonl")
        for case, config in spec["cases"].items():
            old = {r["seed"]: r for r in baseline if r["case"] == case and r["status"] == "ok"}
            new = {r["seed"]: r for r in release if r["method"] == "nexde" and r["case"] == case and r["status"] == "ok"}
            pairs = [(old[seed], new[seed]) for seed in spec["seeds"] if seed in old and seed in new]
            if not pairs:
                print(f"| {label} | {case} | — | — | — | — | — | — | — | 0/3 |")
                continue
            eligible = []
            for before, after in pairs:
                a, b = before["fresh"], after["fresh"]
                eligible.append(a["heldout_relative_l2"] <= config["target"]
                                and b["heldout_relative_l2"] <= config["target"]
                                and b["heldout_relative_l2"] <= spec["relative_error_factor"]*a["heldout_relative_l2"]
                                + spec["relative_error_slack"]
                                and b["final_training_loss"] <= spec["paired_loss_factor"]*a["final_training_loss"]
                                + spec["paired_loss_slack"])
            cells = [median(pair[i][phase][metric] for pair in pairs) for phase, metric in
                     (("fresh","total_seconds"), ("warm","fit_seconds"), ("fresh","objective_evaluations"))
                     for i in (0,1)]
            ratio = median(new_run["fresh"]["total_seconds"]/old_run["fresh"]["total_seconds"]
                           for old_run, new_run in pairs)
            print(f"| {label} | {pairs[0][0]['training_nodes']:,} | {cells[0]:.3f} | {cells[1]:.3f} | "
                  f"{(ratio-1)*100:+.1f}% | {cells[2]:.3f} | {cells[3]:.3f} | {cells[4]:.0f} | "
                  f"{cells[5]:.0f} | {sum(eligible)}/{len(spec['seeds'])} |")


def workflows_section(root):
    print("\n## Public beam and coupled inverse replays\n")
    print("The solver used 4,096 beam or 2,048 inverse collocation points in the unchanged packaged objective. "
          "The reported field error uses a separate analytic grid.\n")
    print("| Device | Problem | dev21 fresh s | dev22 fresh s | Fresh change | dev21 field L2 | dev22 field L2 | "
          "dev21 objective | dev22 objective | Accuracy pairs |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, _, filename in DEVICES:
        rows = read(root / f"{filename}-standard.jsonl")
        for case in ("beam", "inverse-field"):
            by_seed = {}
            for record in rows:
                if record["case"] == case and record["status"] == "ok":
                    by_seed.setdefault(record["seed"], {})[record["label"]] = record
            pairs = [(row["dev21"], row["dev22"]) for row in by_seed.values() if row.keys() >= {"dev21", "dev22"}]
            if not pairs:
                print(f"| {label} | {case} | — | — | — | — | — | — | — | 0/3 |")
                continue
            passed = sum(a["target_met"] and b["target_met"]
                         and b["heldout_relative_l2"] <= 1.10*a["heldout_relative_l2"]+2e-5 for a,b in pairs)
            fields = [median(pair[i][field] for pair in pairs) for field in
                      ("fresh_seconds","heldout_relative_l2","objective_loss") for i in (0,1)]
            ratio = median(b["fresh_seconds"]/a["fresh_seconds"] for a,b in pairs)
            print(f"| {label} | {case} | {fields[0]:.3f} | {fields[1]:.3f} | {(ratio-1)*100:+.1f}% "
                  f"| {fields[2]:.3g} | {fields[3]:.3g} | {fields[4]:.3g} | {fields[5]:.3g} | {passed}/3 |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    graph_section(args.records)
    workflows_section(args.records)
