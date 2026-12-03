"""Screen reusable thin QR factors for damped affine readout on CUDA."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import compare_nexde as matched


CASES = ("condition-bundle", "inverse-field", "index1-dae")
SEEDS = (100621, 100667, 100703)
PREFIXES = (0, 200)
ARMS = ("standard", "reuse-qr")
STEPS = 20
GATES = {"minimum_target_saving": .05, "max_fresh_ratio": 1., "max_warm_ratio": 1.,
         "require_all_final_accuracy_and_target_pairs": True}


class ReusableQR:
    def __init__(self, backend, compiled, evaluator):
        self.xp = backend.xp
        self.backend = backend
        self.evaluator = evaluator
        self.compiled = compiled
        self.matrix = None

    def _project(self, matrix, vector):
        xp = self.xp
        return matrix - 2 * vector[:, None] * (vector @ matrix)[None, :]

    def _factorize(self, jacobian):
        xp = self.xp
        rows, width = jacobian.shape
        row_ids, column_ids = xp.arange(rows), xp.arange(width)
        project = self.backend.compile(self._project, self.compiled)

        def reflect(matrix, pivot):
            column = xp.where(row_ids >= pivot, xp.take(matrix, pivot, axis=1), 0)
            leading = xp.take(column, pivot, axis=0)
            norm = xp.sqrt(column @ column)
            diagonal = xp.where(leading >= 0, -norm, norm)
            vector = xp.where(row_ids == pivot, column - diagonal, column)
            length = xp.sqrt(vector @ vector)
            unit = vector / xp.where(length > 0, length, 1.)
            return project(matrix, unit), unit

        reflect = self.backend.compile(reflect, self.compiled)
        matrix, vectors = jacobian, []
        for pivot in range(width):
            matrix, reflector = reflect(matrix, xp.array(pivot, dtype=xp.int32))
            vectors.append(reflector)
        orthogonal = (row_ids[:, None] == column_ids[None, :]).astype(jacobian.dtype)
        for reflector in reversed(vectors):
            orthogonal = project(orthogonal, reflector)
        triangle = matrix[:width]
        self.backend.evaluate(triangle, orthogonal)
        self.matrix = jacobian
        self.triangle, self.orthogonal = triangle, orthogonal
        self.small = self.evaluator(self.backend, width, width, self.compiled)

    def __call__(self, jacobian, residual, damping):
        rows, width = jacobian.shape
        if rows < 4 * width or width > 64:
            if self.matrix is not jacobian:
                self.matrix = jacobian
                self.fallback = self.evaluator(self.backend, rows, width, self.compiled)
            return self.fallback(jacobian, residual, damping)
        if self.matrix is not jacobian:
            self._factorize(jacobian)
        # The discarded orthogonal residual is constant in this damped solve.
        return self.small(self.triangle, self.orthogonal.T @ residual, damping)


def worker():
    from nexde._readout import ReadoutLeastSquares, _DampedQR

    method_index = sys.argv.index("--method") + 1
    arm, prefix = sys.argv[method_index].rsplit("-", 1)
    prefix = int(prefix)
    standard = ReadoutLeastSquares.advance
    applied = 0

    def advance(self, parameters, lr):
        nonlocal applied
        if self._affine and self._qr is None and self.backend.device == "cuda-mlx":
            self._qr = ReusableQR(self.backend, self.compiled, _DampedQR)
            applied += 1
        return standard(self, parameters, lr)

    if arm == "reuse-qr":
        ReadoutLeastSquares.advance = advance

    root = matched.HERE / "experimental" / "joint-readout"
    sys.path.insert(0, str(root))
    screen = runpy.run_path(str(root / "screen.py"))
    ordinary = matched.emit

    def report(row):
        ordinary({**row, "cached_readout_objects": applied})

    matched.emit = report
    sys.argv[method_index] = screen["method_name"](prefix)
    return screen["worker"]()


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(matched.FROZEN.read_text())
    manifest = matched.HERE / "target_suite.json"
    work = {spec["name"]: spec for spec in json.loads(manifest.read_text())["cases"]}
    source = Path(__file__).resolve()
    driver = matched.HERE / "experimental" / "gpu-readout" / "replay.py"
    physical = runpy.run_path(str(driver))["physical_gpu"]()
    paths = (source, Path(matched.__file__), manifest, matched.FROZEN, driver,
             matched.HERE / "experimental" / "joint-readout" / "screen.py",
             matched.HERE / "experimental" / "joint-readout" / "compare.py",
             matched.HERE / "target_cases.py", matched.HERE / "matched_adapters.py")
    matched.emit({"kind": "metadata", "scope": "development", "nexde": version("nexde"), "mlx": version("mlx"),
                  "gpu": physical, "wheel_sha256": matched.verify_wheel(args.wheel),
                  "cases": CASES, "seeds": SEEDS, "adam_prefixes": PREFIXES, "readout_updates": STEPS,
                  "gates": GATES, "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}})
    matched.__file__ = str(source)
    runs = errors = 0
    for i, case in enumerate(CASES):
        for j, seed in enumerate(SEEDS):
            for prefix in PREFIXES:
                order = ARMS if (i+j+prefix//200) % 2 == 0 else ARMS[::-1]
                with TemporaryDirectory(prefix="nexde-qr-cache-") as directory:
                    rows, gradients = {}, {}
                    for arm in order:
                        method = f"{arm}-{prefix}"
                        location = Path(directory, method + ".npy")
                        trial = SimpleNamespace(device="cuda", dev_steps=prefix+STEPS, timeout=90.)
                        row = matched._trial(trial, method, case, seed, location)
                        matched.emit(row)
                        runs += 1
                        rows[arm] = row
                        if row["status"] == "ok":
                            gradients[method] = np.load(location, allow_pickle=False)
                        else:
                            errors += 1
                    if len(gradients) == len(ARMS):
                        matched.emit(matched._pair(rows["reuse-qr"], rows["standard"], gradients, work[case], config))
    matched.emit({"kind": "complete", "trials": runs, "errors": errors})
    return int(errors > 0)


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
