"""Three fresh-process pairs. See tensor-protocol.md for the frozen workload."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def run(cache, *args):
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(cache))
    start = perf_counter()
    proc = subprocess.run([sys.executable, "-m", "nexde", *args], capture_output=True, env=env,
                          text=True, timeout=300)
    elapsed = perf_counter()-start
    if proc.returncode not in (0, 3):
        raise RuntimeError(proc.stderr + proc.stdout)
    report = json.loads(proc.stdout)
    assert report["status"] == "completed" and report["device"] == "cpu-xla"
    return elapsed, report


def main(path):
    if path.exists():
        raise FileExistsError(path)
    rows = []
    metadata = dict(versions={k: version(k) for k in ("nexde", "jax", "jaxlib", "numpy")},
                    python=platform.python_version(), platform=platform.platform(),
                    files={k: sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                           for k in ("startup.py", "tensor-protocol.md")}, records=rows)
    base = ["poisson", "--device", "cpu-xla", "--seed", "7"]
    for i in range(3):
        with TemporaryDirectory() as tmp:
            primed = Path(tmp)/"primed"
            elapsed, result = run(primed, "precompile", *base)
            row = dict(prepare=elapsed, cache_bytes=result["cache_bytes"], cache_entries=result["cache_entries"])
            for label in (["cold", "prepared"] if i%2 == 0 else ["prepared", "cold"]):
                cache = primed if label == "prepared" else Path(tmp)/"empty"
                elapsed, report = run(cache, "demo", *base, "--compile", "--steps", "80")
                assert report["iterations"] == 80 and report["compile"] and report["seed"] == 7
                row[label] = dict(seconds=elapsed, fit=report["training_seconds"],
                                  loss=report["final_training_loss"], error=report["validation"]["relative_l2_error"])
            for k in ("loss", "error"):
                np.testing.assert_allclose(row["cold"][k], row["prepared"][k], rtol=1e-7, atol=1e-9)
            rows.append(row)
            path.write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
            print(i, row, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
