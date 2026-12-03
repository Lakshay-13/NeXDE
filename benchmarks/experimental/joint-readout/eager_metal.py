"""Repeat the inverse comparison with an eager NeXDE Metal candidate."""

from hashlib import sha256
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402


def worker():
    if sys.argv[sys.argv.index("--method") + 1] == compare.CANDIDATE:
        import nexde
        import pinnfit

        class EagerTrainer(nexde.Trainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **{**kwargs, "compile": False})
                if self.backend.device != "metal" or self.compiled:
                    raise RuntimeError("the staged arm requires eager Metal execution")

        # The candidate's Adam adapter uses the historical import.
        nexde.Trainer = pinnfit.Trainer = EagerTrainer
    return compare.worker()


def main():
    if "--device" in sys.argv:
        if sys.argv[sys.argv.index("--device") + 1] != "metal":
            raise SystemExit("this replay uses Apple Metal")
    else:
        sys.argv.extend(("--device", "metal"))
    base_script = Path(compare.__file__).read_bytes()
    emit = compare.matched.emit

    def annotated(row):
        if row["kind"] == "metadata":
            row["candidate_compile"] = False
            row["sources_sha256"]["compare.py"] = sha256(base_script).hexdigest()
        emit(row)

    compare.matched.emit = annotated
    compare.__file__ = __file__
    return compare.main()


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", JAX_ENABLE_COMPILATION_CACHE="false",
                      PYTORCH_ENABLE_MPS_FALLBACK="0", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
