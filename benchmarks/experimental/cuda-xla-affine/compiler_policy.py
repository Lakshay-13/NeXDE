"""Measure GEMM compiler policies with the installed static CUDA loop."""

from functools import partial, wraps
from hashlib import sha256
from pathlib import Path
import sys


DIRECTORY = Path(__file__).resolve().parents[1] / "cuda-xla-effort"
sys.path.insert(0, str(DIRECTORY))
import compare as effort  # noqa: E402


CANDIDATES = ("xla-default", "xla-untuned", "xla-no-triton", "xla-cublas-classic", "xla-inspection-untuned")
CONTROLS = ("jax-default", "jax-shared-untuned", "jax-no-triton", "jax-cublas-classic")
CASES = tuple((case, 113071) for case in ("poisson1d", "heat1d-4096", "clamped-beam", "caputo"))


def untuned_inspection():
    import jax

    original = jax.jit

    @wraps(original)
    def jit(function=None, *args, **kwargs):
        if function is None:
            return partial(jit, *args, **kwargs)
        if getattr(function, "__name__", None) == "_loss_and_gradient":
            options = kwargs.pop("compiler_options", None) or {}
            kwargs["compiler_options"] = {**options, **effort.UNTUNED}
        return original(function, *args, **kwargs)

    jax.jit = jit


def main():
    no_triton = {"xla_gpu_enable_triton_gemm": False}
    effort.POLICIES.update({
        "no-triton": ("UNKNOWN", no_triton, False),
        "cublas-classic": ("UNKNOWN", {**no_triton, "xla_gpu_enable_cublaslt": False}, False),
        "inspection-untuned": ("UNKNOWN", {}, False),
    })
    if "--worker" in sys.argv:
        slot = sys.argv.index("--method") + 1
        method = sys.argv[slot]
        if method == "xla-inspection-untuned":
            untuned_inspection()
        if method == "jax-shared-untuned":
            from shared_control import main as shared_worker

            return shared_worker()
        return effort.worker()

    original_script = Path(effort.__file__)
    effort.__file__ = __file__
    effort.CANDIDATES, effort.CONTROLS, effort.CASES = CANDIDATES, CONTROLS, CASES
    effort.METHODS = (*CANDIDATES, *CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row.get("kind") == "metadata":
            paths = (original_script, DIRECTORY / "shared_control.py")
            row["inputs_sha256"].update({file.name: sha256(file.read_bytes()).hexdigest() for file in paths})
            row["inspection_compiler_options"] = effort.UNTUNED
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
