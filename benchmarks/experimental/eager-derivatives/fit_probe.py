"""Measure fit time and verify the full Adam state with ordered Metal stencils."""

from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np

from strict_activation import metal_activation


HERE = Path(__file__).resolve().parent
# For a scratch copy, point NEXDE_BENCHMARKS to the checkout's benchmarks folder.
BENCHMARKS = Path(os.environ.get("NEXDE_BENCHMARKS", HERE.parents[1])).resolve()
sys.path.insert(0, str(BENCHMARKS / "experimental/apple-warm-fit"))
import warm_probe as probe


METHODS = ("mlx-eager-array", "mlx-eager-stencil", "nexde", "mlx-jet-ad")
CASES = ("poisson1d", "poisson2d-4096", "heat1d-8192", "clamped-beam", "damped-oscillator",
         "inverse-diffusion", "index1-dae")
DEVELOPMENT_SEED = 108043


def _state_hash(trainer):
    names = ("parameter", "adam_m", "adam_v")
    blocks = (trainer.model._state(), trainer.m, trainer.v)
    hashes = {}
    for name, arrays in zip(names, blocks, strict=True):
        digest = sha256()
        for array in arrays:
            data = np.asarray(trainer.backend.host(array))
            digest.update(repr((data.shape, data.dtype.str)).encode())
            digest.update(data.tobytes())
        hashes[name] = digest.hexdigest()
    return hashes


def worker(args, cfg, spec):
    import matched_adapters

    original = probe.matched._arm
    original_emit = probe.matched.emit
    started = {}

    def arm(method, case, device, dtype, controls, rates):
        if method not in METHODS[:2]:
            return original(method, case, device, dtype, controls, rates)

        previous = matched_adapters.Trainer

        def public_eager(*args, **kwargs):
            return previous(*args, **{**kwargs, "compile": False})

        matched_adapters.Trainer = public_eager
        try:
            fit, peak = original("nexde", case, device, dtype, controls, rates)
        finally:
            matched_adapters.Trainer = previous
        groups = []
        if method == "mlx-eager-stencil":
            for group in fit.trainer.groups:
                plan = group.plan
                if group.operator is None and 1 < len(plan.keys) <= 16:
                    group.accelerator = metal_activation(fit.backend.xp, plan)
                    groups.append(plan.keys)
            if not groups:
                raise RuntimeError("the candidate did not exercise a native stencil")
        started.update(trainer=fit.trainer, groups=groups)
        return fit, peak

    def emit(row):
        if started:
            with started["trainer"].backend.scope():
                row = {**row, "state_sha256": _state_hash(started["trainer"]), "stencil_groups": started["groups"]}
        original_emit(row)

    probe.matched._arm, probe.matched.emit = arm, emit
    probe.matched._worker(args, cfg, spec)


def main():
    probe.CASES = {"metal": CASES}
    probe.METHODS = {"metal": METHODS}
    probe.SEED = DEVELOPMENT_SEED
    probe.__file__ = __file__
    probe._worker = worker
    base_emit = probe.matched.emit

    def emit(row):
        if row.get("kind") == "metadata":
            for path in (HERE / "strict_activation.py", BENCHMARKS / "experimental/apple-warm-fit/warm_probe.py"):
                row["sources"][path.name] = sha256(path.read_bytes()).hexdigest()
        base_emit(row)

    probe.matched.emit = emit
    return probe.main()


if __name__ == "__main__":
    raise SystemExit(main())
