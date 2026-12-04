"""Compare a projected readout on Metal with the installed and compiled controls."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_nexde as matched
from matched_targets import roster


HERE = Path(__file__).resolve().parent
PLAN = tuple((name, seed) for name in ("clamped-beam", "caputo", "condition-bundle") for seed in (146197, 146199))
PLAN += (("heat1d-4096", 146197),)
STOCK, PROJECTED = "nexde", "nexde-projected"


def worker():
    index = sys.argv.index("--method") + 1
    if sys.argv[index] == PROJECTED:
        from projection import install_projection

        actual = False
        emit = matched.emit

        def mark():
            nonlocal actual
            actual = True

        def record(row):
            emit({**row, "readout_projected": actual})

        matched.emit = record
        install_projection(lambda t: t.backend.device == "metal" and t.compiled and t.optimizer == "adam", mark)
        sys.argv[index] = STOCK
    return matched.main()


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=100.)
    args = parser.parse_args()
    if not sys.platform.startswith("darwin") or args.timeout <= 0:
        parser.error("use Apple Metal and a positive timeout")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      VECLIB_MAXIMUM_THREADS="1")
    args.device, args.dev_steps = "metal", None
    manifest_path = matched.HERE / "target_suite.json"
    manifest, config = [json.loads(path.read_text()) for path in (manifest_path, matched.FROZEN)]
    specs = {row["name"]: row for row in manifest["cases"]}
    paths = (Path(__file__), HERE / "METAL_PLAN.md", HERE / "projection.py", matched.FROZEN,
             manifest_path, Path(matched.__file__), matched.HERE / "matched_adapters.py")
    matched.emit(dict(kind="metadata", plan=PLAN, device=args.device, steps=config["steps"],
                      candidates=(STOCK, PROJECTED), require_observed_updates=True,
                      processor=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                        text=True, timeout=10).strip(),
                      versions=matched._versions(("nexde", "mlx", "numpy")), wheel=args.wheel.name,
                      wheel_sha256=matched.verify_wheel(args.wheel),
                      inputs_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in paths}))
    matched.__file__ = __file__
    errors = trials = 0
    with TemporaryDirectory(prefix="nexde-metal-project-") as scratch:
        for index, (case, seed) in enumerate(PLAN):
            spec = specs[case]
            _, _, independent, _ = roster(manifest, args.device, spec)
            methods = (STOCK, PROJECTED, *independent)
            offset = index % len(methods)
            methods = methods[offset:] + methods[:offset]
            rows, gradients = {}, {}
            for method in reversed(methods) if index % 2 else methods:
                path = Path(scratch) / f"{method}.npy"
                row = matched._trial(args, method, case, seed, path)
                if row["status"] == "ok":
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
                rows[method] = row
                matched.emit(row)
                trials += 1
            for candidate, controls in ((STOCK, independent), (PROJECTED, (STOCK, *independent))):
                for ref in controls:
                    matched.emit(matched._pair(rows[candidate], rows[ref], gradients, spec, config,
                                              require_observed=True))
    matched.emit(dict(kind="complete", trials=trials, errors=errors))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
