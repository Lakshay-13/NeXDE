"""Check whether eager execution reduces Metal's setup on three small systems."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

import compare_nexde as matched  # noqa: E402
from compare_representative_schedules import Run  # noqa: E402
from matched_targets import roster as original_roster  # noqa: E402


CASES = ("damped-oscillator", "condition-bundle", "index1-dae")
SEEDS = (98117, 98123, 98129)
EAGER = "nexde-metal-eager"


def roster(manifest, device, case):
    main, diagnostics, references, anchor = original_roster(manifest, device, case)
    return EAGER, (main, *diagnostics), references, anchor


def worker():
    from matched_adapters import PublicFit
    import matched_adapters

    default_arm = matched._arm

    def arm(method, case, device, dtype, controls, rates):
        if method != EAGER:
            return default_arm(method, case, device, dtype, controls, rates)
        if device != "metal":
            raise ValueError("eager startup comparison requires Apple Metal")
        original = matched_adapters.Trainer

        def eager(model, terms, **options):
            return original(model, terms, **{**options, "compile": False})

        matched_adapters.Trainer = eager
        try:
            candidate, peak = default_arm("nexde", case, device, dtype, controls, rates)
        finally:
            matched_adapters.Trainer = original
        if not isinstance(candidate, PublicFit) or candidate.trainer.compiled:
            raise RuntimeError("the requested Metal fit requires eager execution")
        return candidate, peak

    matched._arm = arm
    return matched.main()


def replay(args):
    config = json.loads(matched.FROZEN.read_text())
    manifest = json.loads((HERE / "target_suite.json").read_text())
    manifest["cases"] = [case for case in manifest["cases"] if case["name"] in CASES]
    assert tuple(case["name"] for case in manifest["cases"]) == CASES
    source = Path(__file__).resolve()
    default_emit = matched.emit

    def emit(row):
        if row["kind"] == "metadata":
            row["scope"] = "Metal startup development"
            row["inputs_sha256"][str(source.relative_to(HERE))] = sha256(source.read_bytes()).hexdigest()
        default_emit(row)

    matched.emit, matched.roster, matched.__file__ = emit, roster, str(source)
    return matched._run(Run("metal", args.wheel, args.timeout), {**config, "seeds": SEEDS}, manifest,
                        {case["name"]: case for case in manifest["cases"]})


def summarize(path):
    from summarize_nexde import read_records, suite, suite_markdown

    records = read_records(path)
    if records[0].get("scope") != "Metal startup development" or tuple(records[0]["seeds"]) != SEEDS:
        raise ValueError("the records must use the predeclared development roster")
    base = json.loads((HERE / "target_suite.json").read_text())
    base["cases"] = [case for case in base["cases"] if case["name"] in CASES]
    result = suite(records, base=base, roster_for=roster)
    print(suite_markdown(result))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--timeout", type=float, default=180.)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.summary is not None:
        return summarize(args.summary)
    if args.wheel is None or args.timeout <= 0:
        parser.error("supply --wheel and a positive timeout")
    return replay(args)


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", PYTORCH_ENABLE_MPS_FALLBACK="0", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
