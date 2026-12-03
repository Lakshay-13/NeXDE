"""Replay scalar equations through the installed dev15 and dev17 optimizers."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import compare_nexde as base


CASES = {"cpu": ("poisson1d", "heat1d-4096"), "metal": ("clamped-beam", "caputo")}
SEEDS = (100751, 100753)


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("old", "new"):
        parser.add_argument(f"--{arm}-python", type=Path, required=True)
        parser.add_argument(f"--{arm}-wheel", type=Path, required=True)
    args = parser.parse_args()
    arms = {"old": (args.old_python, args.old_wheel), "new": (args.new_python, args.new_wheel)}
    manifest = base.HERE / "target_suite.json"
    cases = {c["name"]: c for c in json.loads(manifest.read_text())["cases"]}
    settings = json.loads(base.FROZEN.read_text())
    code = "from importlib.metadata import version; print(version('nexde'))"
    versions = {label: subprocess.check_output([str(py), "-I", "-c", code], text=True).strip()
                for label, (py, _) in arms.items()}
    base.emit({"kind": "metadata", "workloads": CASES, "seeds": SEEDS, "versions": versions,
               "wheel_sha256": {label: sha256(wheel.read_bytes()).hexdigest()
                                for label, (_, wheel) in arms.items()},
               "sha256": {f.name: sha256(f.read_bytes()).hexdigest()
                          for f in (Path(__file__), Path(base.__file__), base.FROZEN, manifest)}})
    trials = failures = 0
    for device, workloads in CASES.items():
        for i, name in enumerate(workloads):
            for j, seed in enumerate(SEEDS):
                order = ("old", "new") if (i+j) % 2 == 0 else ("new", "old")
                rows, gradients = {}, {}
                with TemporaryDirectory(prefix="nexde-scalar-replay-") as temporary:
                    for label in order:
                        python, _ = arms[label]
                        location = Path(temporary, label + ".npy")
                        cmd = [str(python), str(Path(base.__file__).resolve()), "--worker", "--device", device,
                               "--case", name, "--seed", str(seed), "--method", "nexde",
                               "--gradient", str(location), "--started", repr(perf_counter())]
                        done = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
                        rows[label] = {"kind": "result", "device": device, "case": name, "seed": seed,
                                       **json.loads(done.stdout), "method": label}
                        gradients[label] = np.load(location, allow_pickle=False)
                        base.emit(rows[label])
                        trials += 1
                a, b = rows["new"], rows["old"]
                pair = base._pair(a, b, gradients, cases[name], settings)
                exact = (a["final_loss"] == b["final_loss"] and a["validation"] == b["validation"]
                         and np.array_equal(gradients["new"], gradients["old"]))
                failures += not exact or not pair["qualified"]
                base.emit({**pair, "exact_validation_loss_and_gradient": bool(exact)})
    base.emit({"kind": "complete", "trials": trials, "failed_pairs": failures})
    return int(failures != 0)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MLX_ENABLE_TF32="0")
    raise SystemExit(main())
