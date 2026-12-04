"""Screen the remaining inverse, coupled, and bundle CUDA XLA costs."""

from functools import partial, wraps
from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
sys.path.insert(0, str(STARTUP))
from replay import effort, work as startup_worker  # noqa: E402


CANDIDATES = ("xla-default", "xla-vendor-predict", "xla-fast-inspection", "xla-extended-capture")
CONTROLS = ("jax-fused-default", "jax-fused-vendor", "jax-shared-fused-vendor",
            "jax-shared-fused-vendor-untuned")
PLAN = (("inverse-diffusion", 80329), ("inverse-diffusion", 146111), ("inverse-field", 80317),
        ("inverse-field", 146111), ("index1-dae", 80317), ("index1-dae", 146111),
        ("damped-oscillator", 146111), ("condition-bundle", 146111))


def stage_vendor_programs(*, inspection):
    import jax

    original_jit = jax.jit

    @wraps(original_jit)
    def jit(function=None, *args, **kwargs):
        if function is None:
            return partial(jit, *args, **kwargs)
        name = getattr(function, "__name__", None)
        if name == "evaluate" or (inspection and name == "_loss_and_gradient"):
            options = kwargs.pop("compiler_options", None) or {}
            kwargs["compiler_options"] = {**options, "xla_gpu_enable_triton_gemm": False,
                                          "xla_gpu_autotune_level": 0}
        return original_jit(function, *args, **kwargs)

    jax.jit = jit


def extend_capture():
    from nexde import MLP

    def prefer(self):
        return (self.backend._cuda_vendor_gemm and type(self) is MLP and self.feature_map is None
                and self.adaptive_activation is None and all(name == "tanh" for name in self.activations))

    MLP._prefers_cuda_vendor_gemm = prefer


def worker():
    slot = sys.argv.index("--method") + 1
    method = sys.argv[slot]
    if method in ("xla-vendor-predict", "xla-fast-inspection"):
        stage_vendor_programs(inspection=method == "xla-fast-inspection")
        sys.argv[slot] = "xla-default"
    elif method == "xla-extended-capture":
        extend_capture()
        sys.argv[slot] = "xla-default"
    return startup_worker()


def main():
    if "--worker" in sys.argv:
        return worker()
    sources = (Path(effort.__file__), STARTUP / "replay.py", HERE / "PLAN.md")
    effort.__file__ = __file__
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = PLAN, CANDIDATES, CONTROLS
    effort.METHODS = (*CANDIDATES, *CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row.get("kind") == "metadata":
            row["inputs_sha256"].update({f.parent.name + "/" + f.name: sha256(f.read_bytes()).hexdigest()
                                         for f in sources})
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
