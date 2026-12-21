"""Opt-in installation step for a trusted local XLA executable cache."""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .backend import normalize_device
from .problem import Problem, example


def _private_cache(directory):
    path = Path(directory).expanduser().absolute()
    if path.is_symlink():
        raise ValueError("use a private cache directory, not a symlink")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise ValueError("XLA cache must be private to the current user (mode 0700)")
    if any(p.is_symlink() for p in path.iterdir()):
        raise ValueError("XLA cache must not contain symlinks")
    return path.resolve()


def precompile(problem: str | Mapping = "poisson", *, device: str = "cpu-xla",
               cache_dir: str | Path | None = None, dtype: str | None = None,
               seed: int | None = None, steps: int = 1) -> dict:
    """Prime a local JAX cache with a disposable fit in a fresh Python process.

    Specify the same JAX_COMPILATION_CACHE_DIR before subsequent fits. Only use
    a trusted directory. Its contents may be executed by JAX.
    """
    device = normalize_device(device)
    if device.partition(":")[0] not in ("cpu-xla", "cuda-xla"):
        raise ValueError("precompile needs cpu-xla or cuda-xla[:index]")
    if not isinstance(problem, (str, Mapping)):
        raise TypeError("precompile needs an example name or JSON problem mapping")
    definition = example(problem) if isinstance(problem, str) else dict(problem)
    if not isinstance(definition.get("training", {}), Mapping):
        raise ValueError("training must be a mapping")
    options = dict(definition.get("training", {}), device=device, steps=steps, compile=True)
    if seed is not None:
        options["seed"] = seed
    if dtype is not None:
        options["dtype"] = dtype
    definition["training"] = options
    cfg = Problem.from_dict(definition).training
    if (any(cfg[k] is not None for k in ("repeats", "seeds", "workers", "devices"))
            or cfg["optimizer"] == "readout"):
        raise ValueError("precompile requires a single Adam or L-BFGS fit on one device")
    path = _private_cache(cache_dir or os.environ.get("JAX_COMPILATION_CACHE_DIR") or Path.home()/".cache/nexde/xla")
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(path),
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0", JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
               JAX_ENABLE_COMPILATION_CACHE="true", JAX_RAISE_PERSISTENT_CACHE_ERRORS="true")
    start = perf_counter()
    try:
        proc = subprocess.run([sys.executable, "-m", "nexde", "solve", "-"], env=env, timeout=300,
                              input=json.dumps(definition, allow_nan=False), text=True, capture_output=True)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("XLA preparation exceeded 300 seconds") from exc
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"XLA preparation failed (exit {proc.returncode}) {proc.stderr[-500:]}") from exc
    # A short fit may legitimately stop before the requested accuracy target.
    if (proc.returncode not in (0, 3) or report.get("status") != "completed"
            or not report.get("compile") or report.get("device") != device):
        raise RuntimeError(report.get("message", "XLA preparation did not run on the requested device"))
    entries = [p.stat().st_size for p in path.glob("*-cache") if p.is_file()]
    if not entries or not sum(entries):
        raise RuntimeError("JAX wrote no executable cache entries")
    return {"version": 1, "status": "completed", "device": device, "dtype": report["dtype"],
            "seed": report["seed"], "iterations": report["iterations"], "seconds": perf_counter()-start,
            "cache_dir": str(path), "cache_entries": len(entries), "cache_bytes": sum(entries)}
