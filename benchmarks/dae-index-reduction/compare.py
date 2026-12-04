"""Compare a semi-explicit index-three DAE at a fixed Adam budget."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_cuda_xla
import compare_nexde as matched


ROOT = Path(__file__).resolve().parent
SEEDS = (109081, 109091, 109093)
CASES = {f"circle-{points}": {"points": points, "field_error": .02} for points in (256, 4096)}
CANDIDATES = {
    "cpu": ("nexde", "nexde-xla"),
    "metal": ("nexde",),
    "cuda": ("nexde", "nexde-cuda-xla"),
}
CONTROLS = {
    "cpu": ("jax-jvp", "jax-jet-ad", "pinnx"),
    "metal": ("mlx-ad", "mlx-jet-ad"),
    "cuda": ("mlx-ad", "mlx-jet-ad", "pinnx", "jax-jvp-cuda", "jax-jet-ad-cuda",
             "jax-shared-default", "jax-shared-untuned"),
}


def case(spec, seed, device, *, lower):
    from matched_cases import MatchedCase, _weights
    from nexde import HardConstraint, Problem, Term, coordinate, example, field

    dtype = np.float64 if device == "cpu" else np.float32
    training, validating = (np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2))
    points = training.uniform(.003, .797, (spec["points"], 1)).astype(dtype)
    validation = validating.uniform(.001, .799, (383, 1)).astype(dtype)
    t = validation[:, 0].astype(np.float64)
    reference = np.column_stack((np.cos(t), np.sin(t), -np.sin(t), np.cos(t), np.ones_like(t)))
    widths = (1, 32, 32, 5)
    weights = _weights(widths, np.random.default_rng(seed + 70001), dtype)
    if lower:
        problem = Problem.from_dict(example("dae-index3"))
        equations, constraints = problem.equations, problem.hard_constraints
    else:
        x, y, vx, vy, lam = map(field, range(5))
        radius = x*x + y*y
        equations = (x.d(0)-vx, y.d(0)-vy, vx.d(0)+lam*x, vy.d(0)+lam*y, radius-1,
                     2*(x*vx+y*vy), 2*(vx*vx+vy*vy-lam*radius))
        constraints = tuple(HardConstraint(i, value, coordinate(0)) for i, value in enumerate((1., 0., 0., 1., 1.)))
    return MatchedCase((Term(points, equations),), widths, weights, {}, constraints, validation, reference, {})


def worker(args, cfg):
    import target_cases

    target_cases.target_case = lambda spec, seed, device: case(spec, seed, device, lower=args.method.startswith("nexde"))
    matched.main = lambda: matched._worker(args, cfg, CASES[args.case])
    if args.method == "nexde-cuda-xla":
        return compare_cuda_xla._worker()
    if args.method.startswith("jax-shared-"):
        sys.path.insert(0, str(ROOT.parent / "experimental" / "cuda-xla-effort"))
        from shared_control import main as shared_worker

        args.method = "jax-jet-ad-cuda"
        return shared_worker()
    if args.method.endswith("-cuda"):
        sys.path.insert(0, str(ROOT.parent / "experimental" / "cuda-affine-mse"))
        from replay_wheels import _configure_independent_controls

        _configure_independent_controls()
    return matched._worker(args, cfg, CASES[args.case])


def run(args, cfg):
    candidates, controls = CANDIDATES[args.device], CONTROLS[args.device]
    effort = ROOT.parent / "experimental" / "cuda-xla-effort"
    files = (matched.FROZEN, *(matched.HERE / name for name in
             ("compare_nexde.py", "compare_cuda_xla.py", "matched_adapters.py", "matched_cases.py",
              "pinnx_control.py", "matched_targets.py", "summarize_matched.py")),
             ROOT.parent / "experimental" / "cuda-affine-mse" / "replay_wheels.py",
             effort / "compare.py", effort / "shared_control.py")
    hardware = (subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version,compute_cap",
         "--format=csv,noheader"], text=True, timeout=10).strip() if args.device == "cuda"
        else subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=10).strip()
        if sys.platform == "darwin" else platform.processor() or platform.machine())
    matched.emit(dict(kind="metadata", device=args.device, platform=platform.platform(), hardware=hardware,
                      candidates=candidates, controls=controls, cases=CASES, seeds=SEEDS, steps=cfg["steps"],
                      wheel=args.wheel.name, wheel_sha256=matched.verify_wheel(args.wheel),
                      versions=matched._versions(("nexde", "numpy", "jax", "jaxlib", "mlx", "pinnx")),
                      inputs_sha256={**{file.name: sha256(file.read_bytes()).hexdigest() for file in files},
                                     "dae-index-reduction/compare.py": sha256(Path(__file__).read_bytes()).hexdigest()},
                      require_observed_updates=True))
    matched.__file__ = __file__
    methods = (*candidates, *controls)
    errors = trials = 0
    with TemporaryDirectory(prefix="nexde-dae-compare-") as scratch:
        for i, (name, spec) in enumerate(CASES.items()):
            for j, seed in enumerate(SEEDS):
                offset = (i + j) % len(methods)
                order = methods[offset:] + methods[:offset]
                rows, gradients = {}, {}
                for method in reversed(order) if j % 2 else order:
                    path = Path(scratch, f"{method}.npy")
                    row = matched._trial(args, method, name, seed, path)
                    if row["status"] == "ok":
                        if row.get("observed_updates") != cfg["steps"]:
                            raise RuntimeError(f"{method} reported a different optimizer budget")
                        gradients[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    rows[method] = row
                    matched.emit(row)
                    trials += 1
                for candidate in candidates:
                    for control in controls:
                        matched.emit(matched._pair(rows[candidate], rows[control], gradients, spec, cfg,
                                                   require_observed=True))
    matched.emit(dict(kind="complete", trials=trials, errors=errors))
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=CANDIDATES, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, default=150.)
    args = parser.parse_args()
    args.dev_steps = None
    cfg = json.loads(matched.FROZEN.read_text())
    if args.worker:
        return worker(args, cfg)
    if args.wheel is None or args.timeout <= 0:
        parser.error("supply an installed wheel and a positive timeout")
    if args.device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.startswith("GPU-") or "," in visible:
            parser.error("select one physical NVIDIA GPU by UUID")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1", NVIDIA_TF32_OVERRIDE="0")
    return run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
