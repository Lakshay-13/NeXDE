"""Replay the full Adam suite and its predeclared staged inverse schedule."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
READOUT = HERE / "experimental" / "joint-readout"
GPU_DRIVER = HERE / "experimental" / "gpu-readout" / "replay.py"
sys.path.insert(0, str(HERE))

import compare_nexde as adam  # noqa: E402
from matched_targets import roster  # noqa: E402


READOUT_CASES = ("inverse-diffusion", "inverse-field")
READOUT_METHOD = "nexde-readout"
WARMUP, REFINEMENT = 200, 20


@dataclass(frozen=True)
class Run:
    device: str
    wheel: Path
    timeout: float = 300.
    library: str | None = None
    case: str | None = None
    seed: int | None = None
    dev_steps: int | None = None


def measured_roster(manifest, device, case):
    main, diagnostics, references, anchor = roster(manifest, device, case)
    if case["name"] in READOUT_CASES:
        diagnostics = (*diagnostics, READOUT_METHOD)
    return main, diagnostics, references, anchor


def staged_roster(manifest, device, case):
    main, diagnostics, references, anchor = roster(manifest, device, case)
    if case["name"] in READOUT_CASES:
        return READOUT_METHOD, (main, *diagnostics), references, anchor
    return main, diagnostics, references, anchor


def worker():
    method = sys.argv[sys.argv.index("--method") + 1]
    if method != READOUT_METHOD:
        return adam.main()
    device = sys.argv[sys.argv.index("--device") + 1]
    path = READOUT / ("eager_metal.py" if device == "metal" else "compare.py")
    sys.path.insert(0, str(READOUT))
    return runpy.run_path(str(path))["worker"]()


def replay(args):
    config = json.loads(adam.FROZEN.read_text())
    manifest = json.loads((HERE / "target_suite.json").read_text())
    cases = {case["name"]: case for case in manifest["cases"]}
    assert all(name in cases for name in READOUT_CASES)
    physical = runpy.run_path(str(GPU_DRIVER))["physical_gpu"]() if args.device == "cuda" else None
    driver = Path(__file__).resolve()
    inputs = (driver, HERE / "summarize_nexde.py", HERE / "summarize_targets.py", GPU_DRIVER,
              READOUT / "compare.py", READOUT / "eager_metal.py")
    hashes = {str(path.relative_to(HERE)): sha256(path.read_bytes()).hexdigest() for path in inputs}
    initial_trial, initial_emit = adam._trial, adam.emit

    def trial(run, method, name, seed, gradient):
        if method == READOUT_METHOD:
            run = replace(run, dev_steps=WARMUP + REFINEMENT)
        return initial_trial(run, method, name, seed, gradient)

    def emit(row):
        if row["kind"] == "metadata":
            row["staged_schedule"] = {
                "cases": READOUT_CASES, "adam_updates": WARMUP, "readout_updates": REFINEMENT,
                "metal_compile": False, "other_cases": "original primary Adam route",
            }
            row["selected_gpu"] = physical
            row["inputs_sha256"].update(hashes)
        initial_emit(row)

    adam._trial, adam.emit, adam.roster, adam.__file__ = trial, emit, measured_roster, str(driver)
    return adam._run(Run(args.device, args.wheel, args.timeout), config, manifest, cases)


def summarize(path, markdown=False):
    from summarize_nexde import read_records, suite, suite_markdown

    records = read_records(path)
    expected = {
        "cases": list(READOUT_CASES), "adam_updates": WARMUP, "readout_updates": REFINEMENT,
        "metal_compile": False, "other_cases": "original primary Adam route",
    }
    if records[0].get("staged_schedule") != expected:
        raise ValueError("the records use a different staged schedule")
    original, staged = suite(records), suite(records, roster_for=staged_roster)
    if markdown:
        print("## Original primary Adam routes")
        print()
        print(suite_markdown(original))
        print()
        print("## Staged inverse routes")
        print()
        print(suite_markdown(staged).replace("Fixed-budget total", "Fresh total"))
    else:
        print(json.dumps({"original_adam": original, "staged_inverse": staged}, indent=2))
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
    if args.wheel is None or args.device is None or args.timeout <= 0:
        parser.error("supply --device, --wheel and a positive timeout")
    return replay(args)


if __name__ == "__main__":
    os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="0", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      NVIDIA_TF32_OVERRIDE="0", MLX_ENABLE_TF32="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
