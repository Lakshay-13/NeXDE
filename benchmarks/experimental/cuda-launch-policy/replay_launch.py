"""Replay the frozen CUDA suite with both MLX launch policies."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys

import compare_representative_schedules as staged


matched = staged.adam
SUFFIX = "-direct"
ROUTE = {"disabled_graph_value": "0", "time_to_target_validation_every": 100,
         "comparators": ["mlx-ad", "mlx-jet-ad", "pinnx", "mlx-ad-direct", "mlx-jet-ad-direct"],
         "selection": "fastest eligible external implementation for each seed, workload, and clock",
         "inverse_updates": [staged.WARMUP, staged.REFINEMENT]}


def worker():
    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    os.environ.pop("MLX_USE_CUDA_GRAPHS", None)
    if method.endswith(SUFFIX):
        os.environ["MLX_USE_CUDA_GRAPHS"] = ROUTE["disabled_graph_value"]
        sys.argv[index] = method.removesuffix(SUFFIX)
    return staged.worker()


def measured_roster(manifest, device, spec):
    main, other, controls, anchor = staged.measured_roster(manifest, device, spec)
    selected, _, _, _ = staged.staged_roster(manifest, device, spec)
    direct = selected + SUFFIX
    return main, (*other, direct), (*controls, *(m + SUFFIX for m in controls if m.startswith("mlx-"))), anchor


def direct_roster(manifest, device, spec):
    main, other, controls, anchor = measured_roster(manifest, device, spec)
    return other[-1], (main, *other[:-1]), controls, anchor


def replay(args):
    config = json.loads(matched.FROZEN.read_text())
    manifest = json.loads((matched.HERE / "target_suite.json").read_text())
    if config["validation_every"] != ROUTE["time_to_target_validation_every"]:
        raise ValueError("the matched validation cadence changed")
    specs = {case["name"]: case for case in manifest["cases"]}
    gpu = runpy.run_path(str(staged.GPU_DRIVER))["physical_gpu"]()
    source = Path(__file__).resolve()
    metadata_paths = (source, staged.GPU_DRIVER, Path(staged.__file__),
                      matched.HERE / "summarize_nexde.py", matched.HERE / "summarize_targets.py",
                      staged.READOUT / "compare.py")
    real_trial, real_emit = matched._trial, matched.emit

    def run_trial(run, method, name, seed, gradient):
        if method.removesuffix(SUFFIX) == staged.READOUT_METHOD:
            run = replace(run, dev_steps=staged.WARMUP + staged.REFINEMENT)
        return real_trial(run, method, name, seed, gradient)

    def emit(row):
        if row["kind"] == "metadata":
            row["launch_policy"] = ROUTE
            row["selected_gpu"] = gpu
            row["inputs_sha256"].update({p.name: sha256(p.read_bytes()).hexdigest() for p in metadata_paths})
        real_emit(row)

    matched._trial, matched.emit, matched.roster = run_trial, emit, measured_roster
    matched.__file__ = str(source)
    return matched._run(staged.Run("cuda", args.wheel, args.timeout), config, manifest, specs)


def summarize(path, markdown):
    from summarize_nexde import read_records, suite, suite_markdown

    all_rows = read_records(path)
    if all_rows[0].get("launch_policy") != ROUTE or all_rows[0]["device"] != "cuda":
        raise RuntimeError("records do not use the declared CUDA launch replay")
    original = [row for row in all_rows if not any(row.get(key, "").endswith(SUFFIX)
                for key in ("method", "candidate", "comparator"))]
    stock_results = [row for row in original if row["kind"] == "result"]
    original[-1] = {**original[-1], "errors": sum(row["status"] != "ok" for row in stock_results),
                    "trials": len(stock_results)}
    scores = {"Default launch, original controls": suite(original, roster_for=staged.staged_roster),
              "Default launch, both control launches": suite(all_rows, roster_for=staged.staged_roster),
              "Direct launch, both control launches": suite(all_rows, roster_for=direct_roster)}
    if markdown:
        for name, score in scores.items():
            print(f"## {name}\n\n{suite_markdown(score)}\n")
    else:
        print(json.dumps(scores, indent=2))
    return 0


def main():
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      TORCHINDUCTOR_FORCE_DISABLE_CACHES="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wheel", type=Path)
    mode.add_argument("--summary", type=Path)
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--timeout", type=float, default=240.)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    return replay(args) if args.wheel else summarize(args.summary, args.markdown)


if __name__ == "__main__":
    raise SystemExit(main())
