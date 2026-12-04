"""Screen CUDA optimizer compiler choices without changing the solver objective."""

from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
sys.path.insert(0, str(STARTUP))
import replay as startup  # noqa: E402


LIMITS = {"xla_gpu_autotune_max_solutions": 16, "xla_gpu_cudnn_gemm_max_plans": 8}
NO_CUDNN_FUSION = {**LIMITS, "xla_gpu_cudnn_gemm_fusion_level": 0}
POLICIES = {
    "xla-capped": (LIMITS, None),
    "xla-capped-triton": (NO_CUDNN_FUSION, None),
    "xla-captured-triton": (NO_CUDNN_FUSION, True),
    "xla-captured-vendor": (LIMITS, False),
}
CANDIDATES = ("xla-default", *POLICIES)
CONTROLS = ("jax-fused-default", "jax-shared-fused-vendor", "jax-shared-fused-vendor-untuned")
PLAN = (("inverse-diffusion", 80329), ("inverse-field", 146181), ("index1-dae", 146181),
        ("damped-oscillator", 146181), ("condition-bundle", 146181),
        ("heat1d-4096", 146181), ("clamped-beam", 146181))


def apply_policy(limits, captured_triton):
    from nexde import Trainer
    from nexde.backend import Backend
    from nexde.solver import _XLA_BLOCK_UPDATES

    original_compile = Backend.compile
    original_steps = Trainer._compile_steps

    def compile_graph(backend, function, enabled, *, compiler_options=None):
        name = getattr(function, "__name__", None)
        options = compiler_options
        if enabled and backend.device.startswith("cuda-xla") and name in ("_loss_and_gradient", "block", "full_block"):
            options = {**(compiler_options or {}), **limits}
            if name == "block" and captured_triton is not None:
                options.update(xla_gpu_enable_command_buffer=startup.effort.compact_probe.COMMANDS,
                               xla_gpu_enable_triton_gemm=captured_triton)
        return original_compile(backend, function, enabled, compiler_options=options)

    def compile_steps(trainer):
        original_steps(trainer)
        if trainer._full_training_block is not None:
            trainer._full_training_block = None
            with trainer.backend.scope():
                trainer._inspection_corrections = trainer.backend.array([(0., 1.)] * _XLA_BLOCK_UPDATES)

    Backend.compile = compile_graph
    if captured_triton is not None:
        Trainer._compile_steps = compile_steps


def worker():
    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    if method in POLICIES:
        apply_policy(*POLICIES[method])
        sys.argv[index] = "xla-default"
    return startup.work()


def main():
    if "--worker" in sys.argv:
        return worker()
    effort = startup.effort
    sources = (Path(effort.__file__), STARTUP / "replay.py",
               startup.EFFORT / "shared_control.py", HERE / "PLAN.md")
    effort.__file__ = __file__
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = PLAN, CANDIDATES, CONTROLS
    effort.METHODS = (*CANDIDATES, *CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            row["optimizer_compiler_options"] = POLICIES
            row["inputs_sha256"].update({path.parent.name + "/" + path.name: sha256(path.read_bytes()).hexdigest()
                                         for path in sources})
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
