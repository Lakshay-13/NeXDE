"""Confirm the installed CUDA loop against a prior wheel and compiled controls."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


EXPERIMENTS = Path(__file__).resolve().parents[1]
BUILTIN_MLX = "nexde-cuda-mlx"
SHARED_JAX = "jax-shared-untuned"


def main():
    predecessor = EXPERIMENTS / "cuda-counted-loop" / "compare.py"
    effort = EXPERIMENTS / "cuda-xla-effort"
    spec = spec_from_file_location("counted_cuda_comparison", predecessor)
    counted = module_from_spec(spec)
    spec.loader.exec_module(counted)
    counted.BEFORE, counted.AFTER = "nexde-dev37-xla", "nexde-static-xla"
    xla_controls_only = "--xla-controls-only" in sys.argv
    if xla_controls_only:
        sys.argv.remove("--xla-controls-only")
    counted.CANDIDATES = (counted.AFTER,) if xla_controls_only else (counted.AFTER, BUILTIN_MLX)
    counted.CONTROLS = (counted.JAX, SHARED_JAX)
    if not xla_controls_only:
        counted.CONTROLS += ("pinnx", "mlx-jet-ad")
    counted.METHODS = (counted.BEFORE, *counted.CANDIDATES, *counted.CONTROLS)
    if "--worker" in sys.argv:
        slot = sys.argv.index("--method") + 1
        method = sys.argv[slot]
        with TemporaryDirectory(prefix="nexde-cuda-control-ptx-") as cache:
            os.environ["MLX_PTX_CACHE_DIR"] = cache
            if method == BUILTIN_MLX:
                sys.argv[slot] = "nexde"
                return counted.matched.main()
            if method == SHARED_JAX:
                sys.path.insert(0, str(effort))
                from shared_control import main as shared_worker

                return shared_worker()
            return counted.worker()

    counted.__file__ = __file__
    emit = counted.matched.emit

    def record(row):
        if row.get("kind") == "metadata":
            paths = (predecessor, effort / "shared_control.py", effort / "compare.py")
            row["inputs_sha256"].update({f"{p.parent.name}/{p.name}": sha256(p.read_bytes()).hexdigest()
                                         for p in paths})
            row["compiler_options"] = {SHARED_JAX: {"xla_gpu_autotune_level": 0}}
            row["ambient_xla_flags"] = os.environ.get("XLA_FLAGS")
        emit(row)

    counted.matched.emit = record
    return counted.main()


if __name__ == "__main__":
    raise SystemExit(main())
