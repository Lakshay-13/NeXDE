"""Deterministic independent fits with optional local concurrency."""

from collections.abc import Sequence
from dataclasses import dataclass, field as dataclass_field, replace
from functools import cached_property
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
from statistics import mean, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from ._checkpoint import write_new
from .backend import _configure_cuda_xla_allocator
from .mesh import MeshData
from .prediction import SolutionSlice, _bind_prediction, _predict_bundle
from .solver import FieldModel, load_model


EXECUTORS = ("auto", "serial", "process", "ray")


def repeat_seeds(count, seed, seeds):
    if seeds is not None:
        return seeds
    chosen = [seed]
    used = {seed}
    sequences = np.random.SeedSequence(seed)
    while len(chosen) < count:
        for stream in sequences.spawn(count - len(chosen)):
            child = int(stream.generate_state(1, dtype=np.uint32)[0])
            if child not in used:
                chosen.append(child)
                used.add(child)
    return tuple(chosen)


def _summary(values):
    values = [float(value) for value in values if value is not None]
    return ({"mean": mean(values), "std": pstdev(values), "min": min(values), "max": max(values)}
            if values else None)


@dataclass(frozen=True)
class RepeatRun:
    """A fitted seed, with its original report and resumable checkpoint."""

    seed: int
    report: dict
    history: tuple
    _checkpoint: bytes = dataclass_field(repr=False)
    _template: object = dataclass_field(default=None, repr=False, compare=False)

    def load_model(self, *, device: str | None = None, dtype: str | None = None) -> FieldModel:
        """Load the fitted model on the original or an explicitly selected device."""
        route = self.report["device"] if device is None else device
        return load_model(BytesIO(self._checkpoint), device=route, dtype=dtype, model=self._template)

    @cached_property
    def model(self) -> FieldModel:
        """Lazily restore the model on the training device."""
        return self.load_model()

    def predict(self, points: ArrayLike | MeshData | Sequence[MeshData]) -> np.ndarray | tuple[np.ndarray, ...]:
        return self.model.predict(points)

    __call__ = predict

    def bind(self, **coordinates: float) -> SolutionSlice:
        """Fix inputs for this fitted seed."""
        if "grid_shape" in self.report:
            raise ValueError("Fourier operator predictions need complete input grids")
        if "mesh_vertex_counts" in self.report:
            raise ValueError("mesh operator predictions need complete input meshes")
        return _bind_prediction(self.report["coordinate_order"], self.predict, coordinates)

    def predict_bundle(self, points: ArrayLike, **parameters: ArrayLike) -> np.ndarray:
        """Evaluate parameter combinations for this fitted seed."""
        return _predict_bundle(self.report, self.predict, points, parameters)

    def save(self, path: str | Path) -> None:
        """Write this run's training checkpoint to a new file."""
        write_new(path, lambda file: file.write(self._checkpoint))


@dataclass(frozen=True)
class RepeatResult:
    """Independent fits in seed order, plus distribution summaries."""

    runs: tuple[RepeatRun, ...]
    executor: str
    workers: int
    elapsed_seconds: float

    def __len__(self) -> int:
        return len(self.runs)

    def __getitem__(self, index: int | slice) -> RepeatRun | tuple[RepeatRun, ...]:
        return self.runs[index]

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(run.seed for run in self.runs)

    @property
    def report(self) -> dict:
        reports = [run.report for run in self.runs]
        first = reports[0]
        validations = [report["validation"] for report in reports]
        targets = [row["target_met"] for row in validations if row["target_met"] is not None]
        return {"version": 1, "status": "completed", "repeats": len(self),
                "executor": self.executor, "workers": self.workers, "elapsed_seconds": self.elapsed_seconds,
                "device": first["device"], "dtype": first["dtype"], "coordinate_order": first["coordinate_order"],
                **({"parameter_order": first["parameter_order"]} if "parameter_order" in first else {}),
                **({"stochastic": first["stochastic"]} if "stochastic" in first else {}),
                **({name: first[name] for name in ("grid_shape", "mesh_vertex_counts", "mesh_time_counts", "moving_meshes",
                                                  "temporal_modes", "input_fields", "devices")
                    if name in first}),
                "fields": first["fields"], "seeds": self.seeds,
                "validation": {"target_met": all(targets) if targets else None,
                               "relative_l2_error": _summary(row["relative_l2_error"] for row in validations),
                               "absolute_field_rms": _summary(row["absolute_field_rms"] for row in validations)},
                "coefficient_summary": {name: _summary(row["coefficients"][name] for row in reports)
                                        for name in first.get("coefficients", ())},
                "runs": reports}

    def predict(self, points: ArrayLike | MeshData | Sequence[MeshData]) -> np.ndarray | tuple[np.ndarray, ...]:
        """Stack repeats, returning one stacked array for each mesh in a mesh batch."""
        predictions = [run.predict(points) for run in self.runs]
        if isinstance(predictions[0], tuple):
            return tuple(np.stack(values) for values in zip(*predictions, strict=True))
        return np.stack(predictions)

    __call__ = predict

    def bind(self, **coordinates: float) -> SolutionSlice:
        """Fix inputs for every fitted seed and keep the leading repeat axis."""
        if "grid_shape" in self.runs[0].report:
            raise ValueError("Fourier operator predictions need complete input grids")
        if "mesh_vertex_counts" in self.runs[0].report:
            raise ValueError("mesh operator predictions need complete input meshes")
        return _bind_prediction(self.runs[0].report["coordinate_order"], self.predict, coordinates)

    def predict_bundle(self, points: ArrayLike, **parameters: ArrayLike) -> np.ndarray:
        """Evaluate a parameter grid with a leading seed axis."""
        return np.stack([run.predict_bundle(points, **parameters) for run in self.runs])

    def save(self, directory: str | Path) -> None:
        """Write a new directory with a resumable checkpoint for every seed."""
        folder = Path(directory)
        folder.mkdir()
        made = []
        try:
            for run in self.runs:
                path = _seed_checkpoint(folder, run.seed)
                run.save(path)
                made.append(path)
            data = json.dumps(self.report, indent=2, allow_nan=False).encode()
            write_new(folder / "repeat.json", lambda file: file.write(data))
        except BaseException:
            for path in made:
                path.unlink(missing_ok=True)
            folder.rmdir()
            raise


def _seed_checkpoint(directory, seed):
    return Path(directory) / f"seed-{seed}.npz"


def _run_one(problem, settings, resume, seed, *, report_device=None, solve_one=None):
    if solve_one is None:
        from .problem import _solve_one as solve_one

    run = solve_one(problem, {**settings, "seed": seed}, resume)
    report = run.report.copy()
    if report_device is not None:
        report["device"] = report_device
    return RepeatRun(seed, report, run.history, run.trainer._checkpoint_bytes())


def _workers(settings, count):
    if settings.get("devices") is not None:
        return "serial", 1
    limit = settings["workers"]
    if limit is None:
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        limit = min(4, cpus) if settings["device"] in ("cpu", "cpu-xla") else 1
    engine = settings["executor"]
    if engine == "auto":
        engine = ("serial" if limit == 1 else "ray" if sys.platform == "win32" and find_spec("ray") is not None
                  else "process")
    if engine == "process" and sys.platform == "win32":
        limit = min(limit, 61)
    return engine, 1 if engine == "serial" else min(limit, count)


def _run_parallel(problem, settings, jobs, engine, workers, solve_one):
    # A small package-owned process gives spawn a stable entry point in notebooks and scripts.
    import cloudpickle

    with TemporaryDirectory(prefix="nexde-repeats-") as directory:
        input_file, result_file = Path(directory) / "in.pkl", Path(directory) / "out.pkl"
        # Local callback modules can be imported by reference from a script directory
        # or from paths added by a notebook. Resolve relative entries before spawn.
        paths = tuple(dict.fromkeys(os.path.abspath(entry) for entry in sys.path if isinstance(entry, str)))
        request = cloudpickle.dumps((problem, settings, jobs, engine, workers, solve_one))
        input_file.write_bytes(pickle.dumps((paths, request), protocol=pickle.HIGHEST_PROTOCOL))
        env = os.environ.copy()
        if workers > 1:
            for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
                env.setdefault(name, "1")
            if settings["device"].partition(":")[0] == "cuda-xla":
                _configure_cuda_xla_allocator(env)
        process = subprocess.run(
            [sys.executable, "-m", f"{__package__}._repeat_worker", str(input_file), str(result_file)],
            capture_output=True, check=False, env=env,
        )
        if process.returncode or not result_file.is_file():
            details = process.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"{engine} repeat execution failed: {details[-2000:] or process.returncode}")
        return pickle.loads(result_file.read_bytes())


def run_repeats(problem, settings, resume, seeds, *, solve_one=None) -> RepeatResult:
    engine, workers = _workers(settings, len(seeds))
    if resume is not None:
        folder = Path(resume)
        if not folder.is_dir():
            raise ValueError("repeat resume needs a directory of per-seed checkpoints")
        checkpoints = tuple(_seed_checkpoint(folder, seed).resolve() for seed in seeds)
        missing = [path.name for path in checkpoints if not path.is_file()]
        if missing:
            raise ValueError(f"repeat resume is missing checkpoints {missing}")
    else:
        checkpoints = (None,) * len(seeds)
    jobs = tuple(zip(seeds, checkpoints))
    start = perf_counter()
    if engine == "serial":
        rows = tuple(_run_one(problem, settings, checkpoint, seed, solve_one=solve_one)
                     for seed, checkpoint in jobs)
    else:
        rows = _run_parallel(problem, settings, jobs, engine, workers, solve_one)
    if any(row.report.get("backend") == "torch" for row in rows):
        if problem.model is not None or problem.models is not None:
            from .nn import _materialize
            rows = tuple(replace(row, _template=_materialize(problem.model, problem.models, problem.fields, row.seed))
                         for row in rows)
    return RepeatResult(rows, engine, workers, perf_counter()-start)
