"""Re-score the original CUDA panel with verified supplemental beam trials."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
sys.path.insert(0, str(BENCHMARKS))
sys.path.insert(0, str(HERE.parent / "cuda-xla-coupled"))
from score_installed import score  # noqa: E402


spec = spec_from_file_location("beam_extension", HERE / "replay.py")
replay_plan = module_from_spec(spec)
spec.loader.exec_module(replay_plan)
CASE, CANDIDATE, CONTROL, SEEDS = replay_plan.CASE, replay_plan.CANDIDATE, replay_plan.CONTROL, replay_plan.SEEDS
IDENTITY = ("dtype", "steps", "widths", "observed_updates", "initial_loss", "final_loss", "validation")
SHARED_INPUTS = ("installed.py", "compare_nexde.py", "matched_adapters.py", "target_suite.json", "nexde_compare.json")


def results(records):
    return {(row["case"], row["seed"], row["method"]): row for row in records if row["kind"] == "result"}


def combine(original, replay):
    first, second = original[0], replay[0]
    if any(first[name] != second[name] for name in ("wheel", "wheel_sha256", "gpu", "steps")):
        raise ValueError("the supplemental run must use the original wheel, device and update budget")
    if any(first["versions"][name] != version for name, version in second["versions"].items()):
        raise ValueError("the installed solver and runtimes differ")
    if any(first["inputs_sha256"][name] != second["inputs_sha256"][name] for name in SHARED_INPUTS):
        raise ValueError("the original and supplemental inputs differ")
    if (second["case"] != CASE or second["seeds"] != list(SEEDS) or not second["require_observed_updates"]
            or replay[-1] != {"kind": "complete", "trials": 6, "errors": 0}):
        raise ValueError("the three supplemental pairs must all finish")
    old, retry = results(original), results(replay)
    pairs = {row["seed"]: row for row in replay if row["kind"] == "pair"}
    expected = {(CASE, seed, method) for seed in SEEDS for method in (CANDIDATE, CONTROL)}
    if (retry.keys() != expected or pairs.keys() != set(SEEDS) or len(replay) != 11
            or any(row["status"] != "ok" or row["observed_updates"] != second["steps"] for row in retry.values())
            or any(row["case"] != CASE or row["candidate"] != CANDIDATE or row["comparator"] != CONTROL
                   or not row["qualified"] for row in pairs.values())):
        raise ValueError("a supplemental comparison is missing or failed the original matching checks")
    failed = {(CASE, seed, CONTROL) for seed in SEEDS}
    if ({key for key, row in old.items() if row["status"] != "ok"} != failed
            or any("timed out" not in old[key]["reason"] for key in failed)):
        raise ValueError("only the three original timeouts may be supplemented")

    comparison = {}
    for seed in SEEDS:
        candidate = old[CASE, seed, CANDIDATE]
        repeat = retry[CASE, seed, CANDIDATE]
        control = retry[CASE, seed, CONTROL]
        if any(candidate[key] != repeat[key] for key in IDENTITY):
            raise ValueError(f"the repeated NeXDE numerics differ at seed {seed}")
        paired = {**pairs[seed], "total_ratio": candidate["total_s"] / control["total_s"],
                  "warm_ratio": candidate["warm_s"] / control["warm_s"]}
        if paired["target_qualified"]:
            paired["target_ratio"] = candidate["time_to_target"]["elapsed_s"] / control["time_to_target"]["elapsed_s"]
        comparison[seed] = paired
    completed = [first]
    for row in original[1:-1]:
        key = (row["case"], row["seed"], row.get("method", row.get("comparator")))
        if key not in failed:
            completed.append(row)
        elif row["kind"] == "pair":
            completed.append(comparison[row["seed"]])
        else:
            completed.append(retry[key])
    return [*completed, {**original[-1], "errors": 0}]


def primary_controls(panel):
    return {(row["case"], row["seed"], clock): row[clock]["comparator"]
            for row in panel["external"]["pairs"] for clock in ("fixed_total", "warm", "target") if clock in row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("supplement", type=Path)
    args = parser.parse_args()
    original_bytes, supplemental_bytes = args.original.read_bytes(), args.supplement.read_bytes()
    original, supplemental = (list(map(json.loads, raw.splitlines())) for raw in (original_bytes, supplemental_bytes))
    initial = score(original)
    recovered = score(combine(original, supplemental))
    before, after = primary_controls(initial), primary_controls(recovered)
    output = {"original_sha256": sha256(original_bytes).hexdigest(),
              "supplement_sha256": sha256(supplemental_bytes).hexdigest(),
              "original_external_summary": initial["external"]["summary"],
              "supplemented_external_summary": recovered["external"]["summary"],
              "selected_controls_changed": sum(before.get(key) != after.get(key) for key in before.keys() | after.keys())}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
