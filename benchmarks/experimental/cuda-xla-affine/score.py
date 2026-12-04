"""Score the installed static CUDA comparison with the existing paired rules."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


BENCHMARKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCHMARKS))
from summarize_nexde import suite, suite_markdown  # noqa: E402
from summarize_targets import _suite  # noqa: E402


STOCK, STATIC, MLX = "nexde-dev37-xla", "nexde-static-xla", "nexde-cuda-mlx"
CONTROLS = ("jax-jet-ad-cuda", "jax-shared-untuned", "pinnx", "mlx-jet-ad")
METHODS = (STOCK, STATIC, MLX, *CONTROLS)
XLA_METHODS = (STOCK, STATIC, *CONTROLS[:2])
CLOCKS = ("fixed_total", "warm", "target")


def score(records):
    metadata, terminal = records[0], records[-1]
    plan = [tuple(pair) for pair in metadata["plan"]]
    frozen = json.loads((BENCHMARKS / "nexde_compare.json").read_text())
    base = json.loads((BENCHMARKS / "target_suite.json").read_text())
    methods = tuple(metadata["methods"])
    expected = {(case, seed, method) for case, seed in plan for method in methods}
    trials = [row for row in records if row["kind"] == "result"]
    if (metadata["kind"] != "metadata" or methods not in (METHODS, XLA_METHODS)
            or not metadata.get("require_observed_updates") or metadata["steps"] != frozen["steps"]
            or terminal["kind"] != "complete" or terminal["trials"] != len(expected)
            or len(trials) != len(expected) or len(plan) != len(set(plan))
            or {(row["case"], row["seed"], row["method"]) for row in trials} != expected):
        raise ValueError("expected the complete installed static CUDA comparison")
    if any(row["status"] == "ok" and row.get("observed_updates") != frozen["steps"] for row in trials):
        raise ValueError("a completed trial reported a different optimizer budget")

    representative = (methods == METHODS
                      and set(plan) == {(row["name"], seed) for row in base["cases"] for seed in frozen["seeds"]})
    diagnostics = (MLX, STOCK) if MLX in methods else (STOCK,)
    available_controls = tuple(method for method in CONTROLS if method in methods)
    seeds_by_case = defaultdict(list)
    for case, seed in plan:
        seeds_by_case[case].append(seed)

    def compare(label, main, diagnostics, controls):
        label = f"NVIDIA CUDA · {label}"
        measured = [row for row in records[1:] if row["kind"] != "pair" or row["comparator"] in controls]
        details = []
        for case, seeds in seeds_by_case.items():
            relevant = [row for row in measured if row["kind"] == "complete" or row["case"] == case]
            scope = {**base, "cases": [row for row in base["cases"] if row["name"] == case]}
            result = suite([{**metadata, "device": label, "seeds": seeds}, *relevant], base=scope, frozen=frozen,
                           roster_for=lambda *_: (main, diagnostics, controls, None))
            details.extend(result["pairs"])
        summaries = {}
        for clock in CLOCKS:
            pairs = [[{clock: row[clock], "fixed_qualified": True} if row.get(clock, {}).get("qualifies") else {}
                      for row in details if row["case"] == case and row["method"] == main] for case in seeds_by_case]
            summaries[clock] = _suite(pairs, len(plan), clock, representative and terminal["errors"] == 0,
                                       frozen["maximum_total_ratio"])
        return {"device": label, "summary": summaries, "pairs": details}

    return {
        "representative": representative,
        "external": compare("external controls", STATIC, diagnostics, available_controls),
        "prior": compare("dev37 CUDA XLA", STATIC, (), (STOCK,)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.records.read_text().splitlines()])
    if args.markdown:
        print("\n\n".join(suite_markdown(result[name]) for name in ("external", "prior")))
    else:
        print(json.dumps(result, allow_nan=False, indent=2))
