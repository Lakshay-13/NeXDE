"""Score the installed CUDA replay with the representative paired rules."""

import argparse
import json
from pathlib import Path
import sys


BENCHMARKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCHMARKS))
from summarize_nexde import cuda_markdown, read_records, scoped_cuda, suite, suite_markdown  # noqa: E402
from installed import EXTERNAL, PRIOR  # noqa: E402


CANDIDATE = "xla-default"


def score(records):
    metadata, terminal = records[0], records[-1]
    frozen = json.loads((BENCHMARKS / "nexde_compare.json").read_text())
    base = json.loads((BENCHMARKS / "target_suite.json").read_text())
    expected_plan = [(case["name"], seed) for case in base["cases"] for seed in frozen["seeds"]]
    methods = (CANDIDATE, PRIOR, *EXTERNAL)
    trials = [row for row in records if row["kind"] == "result"]
    pairs = [row for row in records if row["kind"] == "pair"]
    keys = {(row["case"], row["seed"], row["method"]) for row in trials}
    pair_keys = {(row["case"], row["seed"], row["candidate"], row["comparator"]) for row in pairs}
    expected_keys = {(case, seed, method) for case, seed in expected_plan for method in methods}
    expected_pairs = {(case, seed, CANDIDATE, ref) for case, seed in expected_plan for ref in methods[1:]}
    if (not metadata.get("require_observed_updates") or metadata["steps"] != frozen["steps"]
            or metadata["plan"] != [list(pair) for pair in expected_plan] or tuple(metadata["methods"]) != methods
            or len(trials) != len(expected_keys) or keys != expected_keys or terminal["trials"] != len(trials)
            or len(pairs) != len(expected_pairs) or pair_keys != expected_pairs
            or terminal["errors"] != sum(row["status"] != "ok" for row in trials)
            or any(row.get("observed_updates") != frozen["steps"] for row in trials if row["status"] == "ok")):
        raise ValueError("expected the complete installed CUDA comparison with observed update counts")

    def compare(label, controls):
        header = {**metadata, "device": label}
        selected = [row for row in records[1:] if row["kind"] != "pair" or row["comparator"] in controls]
        return suite([header, *selected], base=base, frozen=frozen,
                     roster_for=lambda *_: (CANDIDATE, (), controls, None))

    return {"external": compare("NVIDIA CUDA XLA against external controls", EXTERNAL),
            "prior": compare("NVIDIA CUDA XLA against the previous wheel", (PRIOR,)),
            "methods": scoped_cuda(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = score(read_records(args.records))
    if args.markdown:
        print(suite_markdown(result["external"]))
        print("\n" + suite_markdown(result["prior"]))
        print("\n" + cuda_markdown(result["methods"]))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
