"""Check ordered CUDA stencils against eager MLX and the public Poisson fit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from nexde import Trainer, device_info, example, solve
from nexde.backend import Backend
from nexde.jets import JetPlan, _affine_bias, hidden, hidden_pullback
from nexde.solver import _TermGroup

from check_precision import PLANS, difference
from cuda_stencils import cuda_activation


def check_stencils(backend, directory):
    xp = backend.xp
    rng = np.random.default_rng(108019)
    rows = []
    with backend.scope():
        for label, dimension, axes in PLANS:
            plan = JetPlan.from_derivatives(axes, dimension)
            for points, width in ((7, 5), (1024, 32)):
                linear = rng.normal(size=(len(plan.keys), points, width)).astype(np.float32)
                linear[0] *= 2.3
                linear[0].flat[:7] = [0., -0., 1e-7, -1e-7, 50., -50., 16.]
                linear = backend.array(linear)
                bias = backend.array(rng.normal(size=width).astype(np.float32))
                adjoint = backend.array(rng.normal(size=linear.shape).astype(np.float32))
                reference_input = _affine_bias(linear, bias, xp)
                expected, tape = hidden(reference_input, plan, xp)
                expected_bar = hidden_pullback(reference_input, tape, adjoint, plan, xp)
                kernel = cuda_activation(xp, plan, directory)
                if kernel is None:
                    raise RuntimeError(f"missing compiled stencil for {label}")
                actual = kernel.forward(linear, bias)
                actual_bar = kernel.pullback(linear, actual, adjoint)
                backend.evaluate(expected, expected_bar, actual, actual_bar)
                row = {"kind": "stencil", "plan": label, "points": points, "width": width,
                       "forward": difference(actual, expected), "pullback": difference(actual_bar, expected_bar)}
                print(json.dumps(row, allow_nan=False), flush=True)
                rows.append(row)
    return rows


def _model_hashes(fit):
    trainer = fit.trainer
    result = {}
    with trainer.backend.scope():
        collections = (trainer.model._state(), trainer.m, trainer.v)
        for key, arrays in zip(("parameter", "adam_m", "adam_v"), collections, strict=True):
            digest = sha256()
            for array in arrays:
                digest.update(trainer.backend.host(array).tobytes())
            result[key] = digest.hexdigest()
    return result


def check_poisson(directory):
    rows = []
    used = []
    old_prepare = Trainer._prepare_terms

    def prepare(trainer, terms):
        terms, groups = old_prepare(trainer, terms)
        if trainer.backend.device == "cuda-mlx" and not trainer.compiled:
            for group in groups:
                if type(group) is _TermGroup and group.operator is None and len(group.plan.keys) > 1:
                    kernel = cuda_activation(trainer.backend.xp, group.plan, directory)
                    if kernel is not None:
                        group.accelerator = kernel
                        used.append(group.plan.keys)
        return terms, groups

    for seed in (19, 27):
        reference = solve(example("poisson"), device="cuda-mlx", compile=False, seed=seed)
        used.clear()
        Trainer._prepare_terms = prepare
        try:
            candidate = solve(example("poisson"), device="cuda-mlx", compile=False, seed=seed)
        finally:
            Trainer._prepare_terms = old_prepare
        exact = _model_hashes(reference) == _model_hashes(candidate)
        field = [fit.report["validation"]["relative_l2_error"] for fit in (reference, candidate)]
        loss = [fit.report["final_training_loss"] for fit in (reference, candidate)]
        row = {"kind": "public_poisson", "seed": seed, "state_identical": exact, "held_out_l2": field,
               "training_loss": loss, "stencils": used.copy(),
               "passed": bool(used and exact and field[0] == field[1] < .02 and loss[0] == loss[1])}
        print(json.dumps(row, allow_nan=False), flush=True)
        rows.append(row)
    return rows


def _check_files(directory, report):
    built = json.loads(report.read_text())
    for name, record in built["programs"].items():
        data = (directory / f"{name}.ptx").read_bytes()
        if sha256(data).hexdigest() != record["ptx_sha256"]:
            raise RuntimeError(f"unexpected checksum for {name}")
    return sha256(report.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx_dir", type=Path)
    parser.add_argument("compile_report", type=Path)
    args = parser.parse_args()
    from nexde import __version__
    backend = Backend("cuda-mlx", dtype="float32")
    info = device_info("cuda-mlx")
    if backend.device != "cuda-mlx" or not info["available"] or not backend.xp.cuda.is_available():
        raise RuntimeError("an active NVIDIA device and the MLX CUDA runtime are required")
    print(json.dumps({"kind": "metadata", "nexde": __version__, "device": backend.device,
                      "dtype": backend.dtype_name, "compile_report_sha256": _check_files(args.ptx_dir, args.compile_report)}),
          flush=True)
    stencils = check_stencils(backend, args.ptx_dir)
    fits = check_poisson(args.ptx_dir)
    exact = sum(all(row[k]["unequal_bits"] == 0 for k in ("forward", "pullback")) for row in stencils)
    passed = exact == len(stencils) and all(row["passed"] for row in fits)
    print(json.dumps({"kind": "complete", "exact_stencils": exact, "stencil_trials": len(stencils),
                      "exact_poisson": sum(row["passed"] for row in fits), "passes": passed}), flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
