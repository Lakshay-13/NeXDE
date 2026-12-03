"""Compare the default CUDA MLX route with a shared matrix-product prototype."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_nexde as matched
import trial_packed_jets as packed

PACKED = "nexde-packed-mlx"
METHODS = (PACKED, "nexde", "mlx-jet-ad", "pinnx")
CASES = ("poisson2d-4096", "heat1d-4096", "inverse-diffusion")
SEEDS = (80329, 91591)


def worker():
    index = sys.argv.index("--method") + 1
    if sys.argv[index] != PACKED:
        return matched.main()
    from nexde import MLP, Trainer
    from nexde.solver import _TermGroup

    def evaluate(trainer, parameters, weights=None):
        groups = trainer.groups
        if (type(trainer.model) is not MLP or not trainer.backend.device.startswith("cuda-mlx")
                or len(groups) < 2
                or not all(type(g) is _TermGroup and g.operator is None and not g.shared_points for g in groups)
                or len({group.stack.ndim for group in groups}) != 1):
            raise RuntimeError("expected grouped CUDA MLX jets")
        return packed.shared_loss_and_gradient(trainer, parameters, weights)

    Trainer._loss_and_gradient = evaluate
    sys.argv[index] = "nexde"
    return matched.main()


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    args.device, args.dev_steps, args.timeout = "cuda", None, 180
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("select one GPU with CUDA_VISIBLE_DEVICES")
    target = matched.HERE / "target_suite.json"
    specs = {row["name"]: row for row in json.loads(target.read_text())["cases"]}
    config = json.loads(matched.FROZEN.read_text())
    paths = Path(__file__), Path(packed.__file__), Path(matched.__file__), matched.FROZEN, target
    matched.emit({"kind": "metadata", "scope": "shared dense GEMMs with MLX array tanh derivatives",
                  "cases": CASES, "seeds": SEEDS, "methods": METHODS, "frozen_run": False,
                  "wheel_sha256": matched.verify_wheel(args.wheel),
                  "versions": matched._versions(("nexde", "mlx", "numpy", "pinnx")),
                  "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    matched.__file__ = __file__
    counter = errors = 0
    with TemporaryDirectory(prefix="nexde-mlx-jet-packing-") as temp:
        for i, case in enumerate(CASES):
            for j, seed in enumerate(SEEDS):
                offset = (i+j) % len(METHODS)
                order = METHODS[offset:] + METHODS[:offset]
                if j % 2:
                    order = order[::-1]
                rows, directions = {}, {}
                for method in order:
                    path = Path(temp)/(method + ".npy")
                    rows[method] = row = matched._trial(args, method, case, seed, path)
                    matched.emit(row)
                    counter += 1
                    if row["status"] == "ok":
                        directions[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                for method in METHODS[1:]:
                    matched.emit(matched._pair(rows[PACKED], rows[method], directions, specs[case], config))
    matched.emit({"kind": "complete", "trials": counter, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
