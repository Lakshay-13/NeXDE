"""Replay one frozen workload with alternate thin CUDA-XLA contractions."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import compare as runner


ARMS = ("cartesian", "rowwise", "forward-reduction", "all-reductions", "jax-jvp")


def enable(arm):
    from nexde._operator import OperatorJets, _product
    from nexde.jets import pullback

    if arm == "rowwise":
        old_bind = OperatorJets.__init__

        def bind(self, *args, **kwargs):
            old_bind(self, *args, **kwargs)
            self.cartesian = None

        OperatorJets.__init__ = bind
        return

    def forward(self, cartesian, bias):
        xp = self.xp
        trunk, _, products = cartesian
        fields = []
        for index, key in zip(self.factors[0].projected, self._cartesian_keys):
            values = xp.sum(products[key][:, :, None, :]*trunk[index][:, None, :, :], axis=-1)
            fields.append(xp.moveaxis(values, 0, -1).reshape(-1, self.outputs))
        fields[0] = fields[0] + bias
        values = xp.stack(fields)
        return values if self.cartesian.rows is None else values[:, self.cartesian.rows, :]

    def transpose(self, adjoint, stored, tapes, cartesian):
        xp = self.xp
        field_bar = adjoint if self.cartesian.restore is None else adjoint[:, self.cartesian.restore, :]
        direction = xp.moveaxis(field_bar.reshape(len(adjoint), *self.cartesian.shape, self.outputs), -1, 1)
        trunk, factors, products = cartesian
        trunk_bars, contracted = [], {key: [] for key in factors}
        for bar, index, key in zip(direction, self.factors[0].projected, self._cartesian_keys):
            trunk_bars.append(xp.sum(bar[..., None]*products[key][:, :, None, :], axis=-3))
            contracted[key].append(xp.sum(bar[..., None]*trunk[index][:, None, :, :], axis=-2))
        branches = [{} for _ in self.cartesian.branches]
        for key, parts in factors.items():
            fused_bar = sum(contracted[key])
            for i, (local, bars) in enumerate(zip(key, branches)):
                contribution = fused_bar if len(parts) == 1 else fused_bar*_product((*parts[:i], *parts[i+1:]))
                bars.setdefault(local, []).append(contribution)
        trunk_factor = self.factors[0]
        zero = xp.zeros_like(trunk_bars[0])
        result = xp.stack([sum(trunk_bars[i] for i in sources) if sources else zero for sources in trunk_factor.sources])
        gradient = list(pullback(xp.swapaxes(result, 1, 2).reshape(stored[0].shape), tapes[0], trunk_factor.plan,
                                 xp, accelerator=trunk_factor.accelerator))
        for factor, tape, bars, values, rows in zip(self.factors[1:], tapes[1:], branches, stored[1:],
                                                   self.cartesian.branches):
            zero = xp.zeros_like(next(iter(bars.values()))[0])
            result = xp.stack([sum(bars[local]) if local in bars else zero for local in range(len(factor.plan.keys))])
            if rows is not None:
                result = result[:, :, rows.order, :]
                if rows.copies > 1:
                    result = xp.sum(result.reshape(len(result), self.outputs, -1, rows.copies, self.rank), axis=3)
            result = xp.swapaxes(result, 1, 2).reshape(values.shape)
            gradient.extend(pullback(result, tape, factor.plan, xp, accelerator=factor.accelerator))
        return (*gradient, xp.sum(adjoint[0], axis=0))

    OperatorJets._cartesian_forward = forward
    if arm == "all-reductions":
        OperatorJets._cartesian_pullback = transpose


def run_arm(spec, seed, arm, gradient):
    method = "jax-jvp" if arm == "jax-jvp" else "nexde-xla"
    env = {**os.environ, "CUDA_CACHE_DISABLE": "1", "NEXDE_ADAPTIVE_CUDA_ARM": arm}
    started = perf_counter()
    worker = [sys.executable, __file__, "--worker", "--device", "cuda", "--case", spec["name"], "--seed", str(seed),
              "--method", method, "--gradient", str(gradient), "--started", repr(started)]
    try:
        result = subprocess.run(worker, env=env, capture_output=True, text=True, timeout=180, check=False)
        if result.returncode:
            raise RuntimeError(result.stderr[-6000:])
        data = json.loads(result.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        data = {"status": "error", "reason": str(error)}
    return {"kind": "result", "case": spec["name"], "device": "cuda", "method": arm, "seed": seed, **data}


def main():
    if "--worker" in sys.argv:
        arm = os.environ["NEXDE_ADAPTIVE_CUDA_ARM"]
        if arm in ("rowwise", "forward-reduction", "all-reductions"):
            enable(arm)
        return runner.main()

    import numpy as np

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    args = cli.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or "," in visible:
        cli.error("select one CUDA device in CUDA_VISIBLE_DEVICES")
    plan = json.loads(runner.PLAN.read_text())
    spec, = (case for case in plan["cases"] if case["name"] == "adaptive-poisson-6144")
    inventory = subprocess.check_output(["nvidia-smi", "-i", visible,
                                         "--query-gpu=name,driver_version,memory.used,utilization.gpu",
                                         "--format=csv,noheader"], text=True, timeout=10).strip()
    files = (*runner.INPUTS, Path(__file__), Path(__file__).with_name("CUDA_CONTRACTION_PLAN.md"))
    runner.emit({"kind": "metadata", "plan": spec, "seeds": plan["seeds"], "steps": plan["steps"], "arms": ARMS,
                 "gpu": inventory, "wheel_sha256": runner.verify_wheel(args.wheel),
                 "versions": runner._versions(("nexde", "numpy", "jax", "jaxlib")),
                 "inputs_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-cuda-contraction-") as tmp:
        for index, seed in enumerate(plan["seeds"]):
            results, gradients = {}, {}
            order = ARMS[index:]+ARMS[:index]
            for arm in order:
                gradient = Path(tmp)/f"{arm}.npy"
                row = results[arm] = run_arm(spec, seed, arm, gradient)
                runner.emit(row)
                if row["status"] == "ok":
                    gradients[arm] = np.load(gradient, allow_pickle=False)
                else:
                    errors += 1
            for arm in ARMS[:-1]:
                for reference in ("cartesian", "jax-jvp"):
                    if arm != reference:
                        runner.emit(runner._pair(results[arm], results[reference], gradients,
                                                 spec, plan, require_observed=True))
    runner.emit({"kind": "complete", "trials": len(plan["seeds"])*len(ARMS), "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
