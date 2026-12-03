"""Time public posterior prediction against an independent NumPy calculation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import runpy
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np


CASES = {"inverse-ode": ((1, 1), 1, 1440, 2),
         "coupled-field": ((2, 24, 24, 2), 2, 260, 128)}
SEEDS = (106517, 106531, 106543)
ROUTES = ("cpu-xla", "metal", "cuda-mlx", "cuda-xla")


def worker(args):
    from nexde import HardConstraint, MLP, Posterior, coordinate

    widths, chains, draws, rows = CASES[args.case]
    model = MLP(widths, device=args.device, hard_constraints=(HardConstraint(0, .8, coordinate(0)),))
    backend = model.backend
    rng = np.random.default_rng(args.seed)
    points = rng.uniform(-.8, .8, (rows, widths[0])).astype(backend.dtype_name)
    points[0, 0] = 0.
    arrays = tuple(rng.normal(0., .2, (chains, draws, *p.shape)).astype(backend.dtype_name)
                   for p in model.parameters)
    posterior = Posterior(arrays, (1.,)*chains, (0.,)*chains, model, True)
    expected = points.astype(np.float64)
    for layer, (weight, bias) in enumerate(zip(arrays[::2], arrays[1::2])):
        expected = expected @ weight.astype(np.float64) + bias[..., None, :].astype(np.float64)
        if layer < len(widths)-2:
            expected = np.tanh(expected)
    expected[..., 0] = .8 + points[:, 0] * expected[..., 0]
    elapsed = []
    for _ in range(4):
        clock = perf_counter()
        prediction = posterior.predict(points)
        backend.synchronize()
        elapsed.append(perf_counter() - clock)
        if prediction.shape != (chains, draws, rows, widths[-1]):
            raise RuntimeError("prediction returned a different shape")
        np.testing.assert_allclose(prediction, expected, rtol=2e-5, atol=8e-7)
        np.testing.assert_equal(prediction[..., 0, 0], np.asarray(.8, dtype=backend.dtype_name))
    memory = {}
    if backend.kind == "mlx":
        memory["device_peak_allocated_bytes"] = backend.xp.get_peak_memory()
    elif backend.jax_device.platform == "gpu":
        memory["device_peak_allocated_bytes"] = backend.jax_device.memory_stats().get("peak_bytes_in_use")
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print(json.dumps({"dtype": backend.dtype_name, "device": backend.device, "cold_prediction_s": elapsed[0],
                      "warm_prediction_s": median(elapsed[1:]), "all_prediction_s": elapsed,
                      "absolute_prediction_error": np.max(np.abs(prediction - expected)).item(),
                      "host_peak_rss_bytes": host, **memory}))


def run(parent):
    import compare_nexde as matched

    common = matched.HERE / "experimental/joint-readout/compare_cache_wheels.py"
    reference, candidate = parent.reference, parent.candidate
    check = runpy.run_path(str(common))["verify"]
    versions = {arm: check(*data) for arm, data in (("reference", reference), ("candidate", candidate))}
    before, new = versions.values()
    if before["python"] != new["python"] or any(before["versions"][k] != new["versions"][k]
                                               for k in before["versions"] if k != "nexde"):
        raise RuntimeError("matched trials need the same Python and array runtime versions")
    if parent.device.startswith("cuda-"):
        selector = matched.HERE / "experimental/gpu-readout/replay.py"
        gpu = runpy.run_path(str(selector))["physical_gpu"]()
    else:
        gpu = None
    src = Path(__file__).resolve()
    matched.emit({"kind": "metadata", "cases": CASES, "seeds": SEEDS, "route": parent.device,
                  "gpu": gpu, "wheels": versions, "source_sha256": sha256(src.read_bytes()).hexdigest(),
                  "accuracy_rtol": 2e-5, "accuracy_atol": 8e-7})
    trials = 0
    for i, case in enumerate(CASES):
        for j, seed in enumerate(SEEDS):
            order = [("reference", reference[0]), ("candidate", candidate[0])]
            if (i+j) % 2:
                order.reverse()
            rows = {}
            for label, python in order:
                command = [str(python), str(src), "--worker", "--device", parent.device, "--case", case,
                           "--seed", str(seed)]
                t = perf_counter()
                proc = subprocess.run(command, text=True, capture_output=True, check=True, timeout=90)
                elapsed = perf_counter() - t
                data = json.loads(proc.stdout)
                if data["device"] != parent.device:
                    raise RuntimeError("the worker changed execution devices")
                rows[label] = data = {"kind": "result", "arm": label, "case": case, "seed": seed,
                                      "fresh_process_s": elapsed, **data}
                matched.emit(data)
                trials += 1
            ratios = {f"{name}_ratio": rows["candidate"][name]/rows["reference"][name]
                      for name in ("fresh_process_s", "cold_prediction_s", "warm_prediction_s")}
            matched.emit({"kind": "pair", "case": case, "seed": seed, "qualified": True, **ratios})
    matched.emit({"kind": "complete", "trials": trials, "pairs": trials//2})
    return 0


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MLX_ENABLE_TF32="0",
                      NVIDIA_TF32_OVERRIDE="0", JAX_ENABLE_COMPILATION_CACHE="false",
                      CUDA_CACHE_DISABLE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=ROUTES)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--seed", type=int)
    for name in ("reference", "candidate"):
        parser.add_argument(f"--{name}", type=Path, metavar=("PYTHON", "WHEEL"), nargs=2)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return 0
    if args.reference is None or args.candidate is None or any(
            not value.is_absolute() for value in (*args.reference, *args.candidate)):
        parser.error("provide absolute paths to the reference and candidate interpreters and wheels")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
