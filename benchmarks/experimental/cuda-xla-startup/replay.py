"""Compare installed CUDA wheels and compiler choices with fused value prediction."""

import argparse
from functools import partial, wraps
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
EFFORT = HERE.parent / "cuda-xla-effort"
sys.path.insert(0, str(EFFORT))
import compare as effort  # noqa: E402
from shared_control import SharedInspection  # noqa: E402


PRIOR = "nexde-dev39"
VENDOR = {"xla_gpu_enable_triton_gemm": False}
POLICIES = ("xla-untuned", "xla-vendor", "xla-vendor-untuned", "xla-vendor-split")
CANDIDATES = ("xla-default", *POLICIES)
CONTROLS = (PRIOR, "jax-default", "jax-shared-untuned", "jax-fused-default",
            "jax-shared-fused-untuned", "jax-shared-fused-vendor")
DEVELOPMENT_CONTROLS = (*CONTROLS, "jax-fused-vendor", "jax-shared-fused-vendor-untuned")
DISPATCH_CANDIDATES = ("xla-vendor", "xla-vendor-host-zero", "xla-vendor-shared", "xla-vendor-shared-host-zero")
DISPATCH_CONTROLS = (PRIOR, "jax-fused-default", "jax-fused-vendor", "jax-shared-fused-vendor",
                     "jax-shared-fused-vendor-untuned")
INSTALLED_CONTROLS = (*DISPATCH_CONTROLS, "pinnx", "mlx-jet-ad")
PILOT_WORKLOADS = ("poisson1d", "heat1d-4096", "clamped-beam", "caputo")
DEVELOPMENT_WORKLOADS = (*PILOT_WORKLOADS, "poisson2d-8192", "inverse-diffusion",
                         "condition-bundle", "index1-dae")


def limit_inspection_autotuning():
    import jax

    original = jax.jit

    @wraps(original)
    def jit(function=None, *args, **kwargs):
        if function is None:
            return partial(jit, *args, **kwargs)
        if getattr(function, "__name__", None) in ("_loss_and_gradient", "evaluate"):
            options = kwargs.pop("compiler_options", None) or {}
            kwargs["compiler_options"] = {**options, **effort.UNTUNED}
        return original(function, *args, **kwargs)

    jax.jit = jit


def share_captured_optimizer():
    from nexde import Trainer
    from nexde.backend import Backend

    original_steps, original_compile = Trainer._compile_steps, Backend.compile

    def compile_graph(backend, function, enabled):
        if enabled and backend.device.startswith("cuda-xla") and function.__name__ == "block":
            options = {"xla_gpu_enable_command_buffer": effort.compact_probe.COMMANDS}
            return backend.jax.jit(function, compiler_options=options)
        return original_compile(backend, function, enabled)

    def compile_steps(trainer):
        original_steps(trainer)
        if trainer._full_training_block is not None:
            trainer._full_training_block = None
            with trainer.backend.scope():
                trainer._inspection_corrections = trainer.backend.array([(0., 1.)] * 50)

    Backend.compile, Trainer._compile_steps = compile_graph, compile_steps


def stage_zero_moments():
    import numpy as np
    from nexde import Trainer

    original = Trainer.__init__

    @wraps(original)
    def initialize(trainer, model, *args, **kwargs):
        xp = model.backend.xp
        zeros_like = xp.zeros_like
        state = {id(parameter) for parameter in model._state()}

        def zeros(parameter, *shape, **options):
            if id(parameter) in state and not shape and not options:
                return model.backend.array(np.zeros(parameter.shape, dtype=parameter.dtype))
            return zeros_like(parameter, *shape, **options)

        xp.zeros_like = zeros
        try:
            return original(trainer, model, *args, **kwargs)
        finally:
            xp.zeros_like = zeros_like

    Trainer.__init__ = initialize


def record_optimizer_route():
    from nexde.backend import Backend

    original_compile, emit = Backend.compile, effort.matched.emit
    route = None

    def compile_graph(backend, function, enabled, **kwargs):
        nonlocal route
        if enabled and function.__name__ == "block":
            options = kwargs.get("compiler_options") or {}
            route = "captured_shared" if "xla_gpu_enable_command_buffer" in options else "dynamic"
        elif enabled and function.__name__ == "full_block":
            route = "static_full"
        return original_compile(backend, function, enabled, **kwargs)

    Backend.compile = compile_graph
    effort.matched.emit = lambda row: emit({**row, "adam_loop": route})


def work():
    from matched_adapters import ArrayAD
    import matched_adapters

    position = sys.argv.index("--method") + 1
    method = sys.argv[position]
    if method == "xla-default" and os.environ.get("NEXDE_RECORD_ADAM_DISPATCH") == "1":
        record_optimizer_route()
    if method in ("pinnx", "mlx-jet-ad"):
        with TemporaryDirectory(prefix="nexde-startup-mlx-ptx-") as cache:
            os.environ["MLX_PTX_CACHE_DIR"] = cache
            return effort.matched.main()
    effort.POLICIES.update({
        "vendor": ("UNKNOWN", VENDOR, False),
        "vendor-untuned": ("UNKNOWN", {**VENDOR, **effort.UNTUNED}, False),
    })
    if method == PRIOR:
        sys.argv[position] = "xla-default"
    elif method == "xla-vendor-split":
        limit_inspection_autotuning()
        sys.argv[position] = "xla-vendor"
    elif method in DISPATCH_CANDIDATES[1:]:
        if "-shared" in method:
            share_captured_optimizer()
        if method.endswith("-host-zero"):
            stage_zero_moments()
        sys.argv[position] = "xla-vendor"
    elif method.startswith(("jax-fused-", "jax-shared-")):
        base = SharedInspection if method.startswith("jax-shared-") else ArrayAD
        if "-fused-" in method:
            class FusedPrediction(base):
                def __init__(self, case, device, control, dtype):
                    super().__init__(case, device, control, dtype)
                    self.network = self.backend.compile(self.network, True)

            matched_adapters.ArrayAD = FusedPrediction
        else:
            matched_adapters.ArrayAD = base
        policy = method.split("-fused-", 1)[-1] if "-fused-" in method else method.removeprefix("jax-shared-")
        sys.argv[position] = "jax-" + policy
    return effort.worker()


def main():
    if "--worker" in sys.argv:
        return work()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--reference-wheel", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES, action="append", default=[])
    format_choice = parser.add_mutually_exclusive_group()
    format_choice.add_argument("--dispatch-pilot", action="store_true")
    format_choice.add_argument("--installed", action="store_true")
    args, remaining = parser.parse_known_args()
    if (len(args.policy) > 2 or len(args.policy) != len(set(args.policy))
            or ((args.dispatch_pilot or args.installed) and args.policy)):
        parser.error("choose up to two distinct pilot policies for development")
    sys.argv[1:] = remaining
    check = "import sys; from pathlib import Path; from compare_nexde import verify_wheel; verify_wheel(Path(sys.argv[1]))"
    subprocess.run([args.reference_python, "-c", check, args.reference_wheel], check=True, timeout=30)
    reference_sha256 = sha256(args.reference_wheel.read_bytes()).hexdigest()
    if args.installed:
        cases = tuple((case, 80329 if case == "inverse-diffusion" else 80317)
                      for case in DEVELOPMENT_WORKLOADS)
        candidates, controls = ("xla-default",), INSTALLED_CONTROLS
        os.environ["NEXDE_RECORD_ADAM_DISPATCH"] = "1"
    elif args.dispatch_pilot:
        cases = tuple((case, 113137) for case in PILOT_WORKLOADS)
        candidates, controls = DISPATCH_CANDIDATES, DISPATCH_CONTROLS
    elif args.policy:
        cases = tuple((case, 80329 if case == "inverse-diffusion" and seed == 113099 else seed)
                      for case in DEVELOPMENT_WORKLOADS for seed in (113099, 113111))
        candidates = ("xla-default", *args.policy)
        controls = DEVELOPMENT_CONTROLS
    else:
        cases = tuple((case, 113093) for case in PILOT_WORKLOADS)
        candidates = CANDIDATES
        controls = CONTROLS
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = cases, candidates, controls
    effort.METHODS = (*candidates, *controls)
    effort.POLICIES.update({
        "vendor": ("UNKNOWN", VENDOR, False),
        "vendor-untuned": ("UNKNOWN", {**VENDOR, **effort.UNTUNED}, False),
        "vendor-split": ("UNKNOWN", VENDOR, False),
    })
    paths = (Path(effort.__file__), EFFORT / "shared_control.py", HERE / "PLAN.md")
    effort.__file__ = __file__
    original_trial = effort.matched._trial
    emit = effort.matched.emit

    def trial(setting, method, case, seed, direction):
        python = args.reference_python if method == PRIOR else None
        return original_trial(setting, method, case, seed, direction, python=python)

    def record(row):
        if row.get("kind") == "metadata":
            row.update(reference_sha256=reference_sha256, reference_wheel=args.reference_wheel.name,
                       split_inspection_options=effort.UNTUNED)
            if args.installed:
                row["versions"].update(effort.matched._versions(("mlx", "pinnx")))
            row["inputs_sha256"].update({path.name: sha256(path.read_bytes()).hexdigest() for path in paths})
        emit(row)

    effort.matched._trial, effort.matched.emit = trial, record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
