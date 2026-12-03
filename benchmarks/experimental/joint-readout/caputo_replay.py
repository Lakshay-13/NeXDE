"""Replay the frozen Caputo case with eight native readout updates."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as staged  # noqa: E402


HERE = staged.matched.HERE
PLAN = {"case": "caputo", "adam_prefix": 0, "readout_updates": 8, "metal_compile": False}


def roster(manifest, device, case):
    from matched_targets import roster as original_roster

    original, diagnostics, references, anchor = original_roster(manifest, device, case)
    return staged.CANDIDATE, (original, *diagnostics), references, anchor


def worker():
    matched = staged.matched
    if sys.argv[sys.argv.index("--method") + 1] != staged.CANDIDATE:
        return matched.main()
    default_emit = matched.emit

    def emit(row):
        # Warm readout time starts after its first update.
        row["warm_s"] = row["warm_adam_and_readout_s"] = row["readout_warm_s"]
        default_emit(row)

    staged.WARMUP, staged.REFINEMENT = PLAN["adam_prefix"], PLAN["readout_updates"]
    matched.emit = emit
    device = sys.argv[sys.argv.index("--device") + 1]
    if device == "metal":
        from eager_metal import worker as eager_worker

        return eager_worker()
    return staged.worker()


def replay(args):
    from compare_representative_schedules import GPU_DRIVER, Run

    matched = staged.matched
    config = json.loads(matched.FROZEN.read_text())
    manifest = json.loads((HERE / "target_suite.json").read_text())
    specs = {case["name"]: case for case in manifest["cases"]}
    case = PLAN["case"]
    physical = runpy.run_path(str(GPU_DRIVER))["physical_gpu"]() if args.device == "cuda" else None
    source = Path(__file__).resolve()
    scripts = source, Path(staged.__file__).resolve(), source.with_name("eager_metal.py"), GPU_DRIVER
    default_emit, default_trial = matched.emit, matched._trial

    def emit(row):
        if row["kind"] == "metadata":
            row["nonlocal_schedule"] = PLAN
            row["selected_gpu"] = physical
            row["inputs_sha256"].update({str(path.relative_to(HERE)): sha256(path.read_bytes()).hexdigest()
                                         for path in scripts})
        default_emit(row)

    def trial(run, method, name, seed, gradient):
        if method == staged.CANDIDATE:
            run = replace(run, dev_steps=PLAN["readout_updates"])
        return default_trial(run, method, name, seed, gradient)

    matched._trial, matched.emit, matched.roster, matched.__file__ = trial, emit, roster, str(source)
    return matched._run(Run(args.device, args.wheel, args.timeout, case=case), config, manifest, specs)


def summarize(path, markdown):
    from summarize_nexde import suite, suite_markdown

    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if rows[0].get("nonlocal_schedule") != PLAN or rows[-1]["kind"] != "complete":
        raise ValueError("the records must contain a complete predeclared Caputo run")
    base = json.loads((HERE / "target_suite.json").read_text())
    base["cases"] = [case for case in base["cases"] if case["name"] == PLAN["case"]]
    result = suite(rows, base=base, roster_for=roster)
    print(suite_markdown(result).replace("Fixed-budget total", "Fresh total")
          if markdown else json.dumps(result, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"))
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--timeout", type=float, default=300.)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    if args.summary is not None:
        return summarize(args.summary, args.markdown)
    if args.device is None or args.wheel is None or args.timeout <= 0:
        parser.error("supply --device, --wheel and a positive timeout")
    return replay(args)


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", PYTORCH_ENABLE_MPS_FALLBACK="0",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
