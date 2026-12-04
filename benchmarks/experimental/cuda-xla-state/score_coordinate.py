"""Score the frozen first-layer reduction replay at a fixed optimizer budget."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
sys.path.insert(0, str(BENCHMARKS))
from summarize_nexde import suite, suite_markdown  # noqa: E402

CASES = ("caputo", "condition-bundle", "inverse-field", "index1-dae")
BASE = "xla-dynamic-capture"
CANDIDATE = "xla-coordinate-reduce-capture"
CONTROLS = ("jax-jet-ad-cuda", "jax-jet-ad-cuda-capture")


def score(records):
    plan = json.loads((HERE / "coordinate-confirm-plan.json").read_text())
    target = json.loads((BENCHMARKS / "target_suite.json").read_text())
    target["cases"] = [item for item in target["cases"] if item["name"] in CASES]
    metadata = records[0]
    methods = [BASE, CANDIDATE, *CONTROLS]
    expected = {(case, seed, method) for case in CASES for seed in plan["seeds"] for method in methods}
    trials = [row for row in records if row["kind"] == "result"]
    if (metadata["kind"] != "metadata" or not metadata.get("frozen") or metadata["cases"] != list(CASES)
            or metadata["seeds"] != plan["seeds"] or metadata["steps"] != plan["steps"]
            or metadata["methods"] != methods or records[-1]["kind"] != "complete"
            or records[-1]["trials"] != len(expected) or len(trials) != len(expected)
            or {(row["case"], row["seed"], row["method"]) for row in trials} != expected):
        raise ValueError("expected the complete frozen coordinate-reduction replay")
    for trial in trials:
        if trial["status"] == "ok" and trial.get("observed_updates") != plan["steps"]:
            raise ValueError(f'{trial["method"]} did not finish the declared optimizer budget')

    results = {}
    for label, controls, diagnostics in (
        ("Compiled JAX controls", CONTROLS, (BASE,)), ("Earlier dynamic loop", (BASE,), ())
    ):
        measured = [{**metadata, "device": f"NVIDIA CUDA XLA · {label}"}]
        measured.extend(row for row in records[1:] if row["kind"] != "pair" or row["comparator"] in controls)
        results[label] = suite(measured, base=target, frozen=plan,
                               roster_for=lambda *_: (CANDIDATE, diagnostics, controls, None))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.records.read_text().splitlines()])
    if args.markdown:
        print("\n\n".join(suite_markdown(record) for record in result.values()))
    else:
        print(json.dumps(result, allow_nan=False, indent=2))
