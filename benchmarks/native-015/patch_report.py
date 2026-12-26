"""Recheck 0.15.1 without relabeling measurements of the earlier build."""

from hashlib import sha256
import json
from unittest.mock import patch

from audit import (LABELS, ROOT, SCOPES, SEEDS, WORK, arms, decision, read,
                   render, require)
from checks import verify_state
from summary import controls


def main():
    folder = ROOT / "patch"
    archive = folder / "trials.jsonl.gz"
    primary = read(archive, partial=True, expected_version="0.15.1")
    previous = read(ROOT / "trials.jsonl.gz")
    require(len(primary) == len(SCOPES)*len(WORK), "unexpected patch scope")
    for host in SCOPES:
        for name, steps in WORK:
            key = host, "cpu", name, steps
            arms_needed = {(arm, seed) for arm in arms("core", steps) for seed in SEEDS}
            require(set(primary[key]) == arms_needed, f"missing or extra trials in {key}")
            primary[key].update({k: v for k, v in previous[key].items() if k not in arms_needed})

    report = {host: decision(primary, host) for host in SCOPES}
    report["sha256"] = sha256(archive.read_bytes()).hexdigest()
    report["controls"] = controls(primary)
    report["checkpoints"] = verify_state(folder)
    (folder / "release.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    with patch.dict(LABELS, {"candidate": "NeXDE 0.15.1", "candidate-native": "NeXDE 0.15.1 Armijo"}):
        render(primary, folder)
    path = folder / "RESULTS.md"
    text = path.read_text().replace("(PROTOCOL.md)", "(../PROTOCOL.md)")
    text = text.replace("# Measured performance by workload", """# NeXDE 0.15.1 CPU measurements

[Release decision](release.json) · [Plan](../PATCH.md) · [96 new runs](trials.jsonl.gz) · [Reference runs](../trials.jsonl.gz)

The plan counted 42 runs per host in error. The unchanged core driver schedules 12 Adam and 36 L-BFGS runs per CPU. We include all 96 runs. Each host ran fresh comparisons between 0.14.2 and 0.15.1. All external and CPU-XLA
controls come from the original study on the same hosts, using the same fixtures,
workers, dependency versions and numerical checks. These controls were measured in
a separate session. The published release decision uses only new version pairs.
The earlier [0.15.0 tables](../RESULTS.md) retain all unsuccessful comparisons.""")
    text = text.replace(" The torch CUDA pair compares versions on that route. All other Adam comparisons use the default CPU, Metal or CUDA MLX route.", "")
    text = text.replace("CPU trials and CUDA L-BFGS use float64. GPU Adam uses float32. CUDA L-BFGS uses CUDA-XLA.", "All trials use float64 on CPU.")
    path.write_text(text)
    print(json.dumps(report, indent=2))
    require(all(report[h]["passed"] for h in SCOPES), "the patch missed its CPU release gate")


if __name__ == "__main__":
    main()
