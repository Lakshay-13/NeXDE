"""Run or score the frozen one-thread Linux CPU-XLA confirmation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "linux-cpu-xla-plan.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=ROOT / "source" / "benchmarks")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    bench = args.benchmarks.resolve()
    sys.path.insert(0, str(bench))
    import compare_nexde as compare
    from summarize_nexde import read_records, suite, suite_markdown

    plan = json.loads(PLAN.read_text())
    frozen = json.loads((bench / "nexde_compare.json").read_text())
    full = json.loads((bench / "target_suite.json").read_text())
    specs = {case["name"]: case for case in full["cases"]}
    assert list(specs) == plan["cases"] and frozen["seeds"] == plan["seeds"] and frozen["steps"] == plan["steps"]
    assert list(full["platforms"]["cpu"]["references"]) == plan["controls"]
    assert digest(bench / "target_suite.json") == plan["target_suite_sha256"]
    assert digest(bench / "nexde_compare.json") == plan["comparison_sha256"]

    def compiled_cpu(manifest, device, case):
        platform = manifest["platforms"][device]
        return "nexde-xla", (), platform["references"], platform["anchor"]

    if args.score:
        records = read_records(args.score)
        meta, end = records[0], records[-1]
        assert meta["cpu_profile"] == "cpu-xla" and meta["wheel_sha256"] == plan["wheel_sha256"]
        assert meta["inputs_sha256"][PLAN.name] == digest(PLAN)
        assert end == {"kind": "complete", "trials": plan["planned_processes"], "errors": 0}
        result = suite(records, base=full, frozen=frozen, roster_for=compiled_cpu)
        print(suite_markdown(result))
        return
    if not args.wheel:
        parser.error("supply the measured wheel")
    if not sys.platform.startswith("linux") or os.environ.get("JAX_PLATFORMS") != "cpu":
        parser.error("run on Linux with JAX_PLATFORMS=cpu")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and digest(args.wheel) == plan["wheel_sha256"]
    emit = compare.emit

    def emit_with_plan(row):
        if row["kind"] == "metadata":
            row["cpu_profile"] = "cpu-xla"
            row["inputs_sha256"][PLAN.name] = digest(PLAN)
            row["inputs_sha256"][Path(__file__).name] = digest(Path(__file__))
        emit(row)

    compare.emit = emit_with_plan
    compare.roster = compiled_cpu
    settings = argparse.Namespace(device="cpu", library=None, wheel=args.wheel, case=None,
                                  seed=None, dev_steps=None, timeout=300.)
    raise SystemExit(compare._run(settings, frozen, full, specs))


if __name__ == "__main__":
    main()

