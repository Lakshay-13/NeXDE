"""Score the frozen CUDA command-buffer comparison using the shared suite rules."""

import argparse
import json
from pathlib import Path
import sys


BENCHMARKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCHMARKS))
from summarize_nexde import suite, suite_markdown  # noqa: E402


CANDIDATE = "xla-dynamic-capture"
STOCK = "xla-current"
CONTROLS = ("jax-jet-ad-cuda", "jax-jet-ad-cuda-capture")


def score(records):
    target = json.loads((BENCHMARKS / "target_suite.json").read_text())
    plan = json.loads((BENCHMARKS / "nexde_compare.json").read_text())
    metadata = records[0]
    expected_cases = [item["name"] for item in target["cases"]]
    expected_runs = len(expected_cases) * len(plan["seeds"]) * (2 + len(CONTROLS))
    if (metadata["kind"] != "metadata" or not metadata.get("frozen") or metadata["cases"] != expected_cases
            or metadata["seeds"] != plan["seeds"] or metadata["steps"] != plan["steps"]
            or metadata["methods"] != [STOCK, CANDIDATE, *CONTROLS]
            or records[-1]["kind"] != "complete" or records[-1]["trials"] != expected_runs):
        raise ValueError("expected the complete frozen command-buffer replay")
    for trial in records:
        if trial["kind"] == "result" and trial["status"] == "ok" and trial.get("observed_updates") != plan["steps"]:
            raise ValueError(f'{trial["method"]} did not complete the declared optimizer budget')

    # Supply the stock XLA diagnostic from this four-arm CUDA replay.
    external = [row for row in records[1:] if row["kind"] != "pair" or row["comparator"] in CONTROLS]
    measured = [{**metadata, "device": "NVIDIA CUDA XLA"}, *external]
    return suite(measured, base=target, frozen=plan,
                 roster_for=lambda *_: (CANDIDATE, (STOCK,), CONTROLS, None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    data = score([json.loads(line) for line in args.records.read_text().splitlines()])
    print(suite_markdown(data) if args.markdown else json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
