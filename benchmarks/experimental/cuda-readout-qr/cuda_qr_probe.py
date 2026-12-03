"""Numerical and synchronized CUDA timing check for augmented QR."""
import hashlib
import json
import math
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from nexde._readout import _DampedQR
from nexde.backend import Backend
import nexde_cuda_qr_trial


CASES = (
    (256, 17, 1e-4, False),
    (1024, 34, 1e-7, True),
    (2048, 34, 1e-4, False),
    (4096, 17, 1e-12, True),
    (8192, 64, 1e-7, False),
    (9, 17, 1e-4, True),
)
REPEATS = 12


def solve(matrix, rhs):
    return nexde_cuda_qr_trial.solve(matrix.T, rhs)


def run():
    from nexde import __version__

    backend = Backend("cuda-mlx", "float32")
    rng = np.random.default_rng(84211)
    identity = Path(nexde_cuda_qr_trial.__file__).resolve()
    print(json.dumps({"kind": "metadata", "device": mx.device_info(backend.mlx_device),
                      "platform": platform.platform(), "mlx": mx.__version__,
                      "nexde": __version__, "repeats": REPEATS, "seed": 84211,
                      "extension_sha256": hashlib.sha256(identity.read_bytes()).hexdigest(),
                      "case_gate": {"objective_ratio_max": 1.0003, "stable_delta_relative_max": .00003}}))
    ok = True
    with backend.scope():
        for rows, cols, damping, ill_conditioned in CASES:
            matrix = rng.standard_normal((rows, cols)).astype(np.float32)
            matrix /= np.linalg.norm(matrix, axis=0)
            if ill_conditioned:
                matrix[:, -1] = matrix[:, 0]
                matrix[:, -2] = 1e-5 * matrix[:, -3] + matrix[:, 1]
            residual = -(matrix @ rng.standard_normal(cols).astype(np.float32))
            if ill_conditioned:
                residual += .03 * rng.standard_normal(rows).astype(np.float32)
            augmented = np.concatenate((matrix, math.sqrt(damping) * np.eye(cols, dtype=np.float32)))
            target = np.concatenate((-residual, np.zeros(cols, np.float32)))
            expected = np.linalg.lstsq(augmented.astype(np.float64), target.astype(np.float64),
                                       rcond=None)[0]
            objective = lambda x: float(np.linalg.norm(augmented.astype(np.float64) @ x - target))
            a, r = mx.array(matrix), mx.array(residual)
            aug, rhs = mx.array(augmented), mx.array(target)
            control = _DampedQR(backend, rows, cols, True)
            backend.evaluate(a, r, aug, rhs)
            timings = {"control": [], "candidate": []}
            for index in range(REPEATS + 1):
                order = ("control", "candidate") if index % 2 else ("candidate", "control")
                for name in order:
                    start = perf_counter()
                    if name == "candidate":
                        value, info = solve(aug, rhs)
                        value = value[:cols]
                        backend.evaluate(value, info)
                    else:
                        standard = control(a, r, damping)
                        backend.evaluate(standard)
                    timings[name].append(perf_counter() - start)
            got, status = np.asarray(value), np.asarray(info)
            ratio = objective(got) / objective(expected)
            standard_ratio = objective(np.asarray(standard)) / objective(expected)
            delta = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
            passed = bool((status == 0).all() and np.isfinite(got).all() and ratio <= 1.0003
                          and (ill_conditioned or delta <= .00003))
            ok &= passed
            print(json.dumps({"kind": "result", "rows": rows, "columns": cols,
                              "ill_conditioned": ill_conditioned, "damping": damping,
                              "reference_augmented_residual": objective(expected),
                              "objective_ratio": ratio, "control_objective_ratio": standard_ratio,
                              "delta_rel_l2": delta, "info": status.tolist(), "passed": passed,
                              "timings_s": timings, "control_warm_s": median(timings["control"][1:]),
                              "candidate_warm_s": median(timings["candidate"][1:])}))
    print(json.dumps({"kind": "complete", "cases": len(CASES), "passed": ok}))
    return not ok


if __name__ == "__main__":
    raise SystemExit(run())
