"""Check a two-update Caputo fit using the readout trainer from initialization."""

from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caputo_replay as benchmark  # noqa: E402


benchmark.PLAN = {**benchmark.PLAN, "readout_updates": 2, "direct_trainer": True}


def worker():
    import matched_adapters

    staged = benchmark.staged
    matched = staged.matched
    default_arm, default_emit = matched._arm, matched.emit
    clocks = {}

    def build(method, case, device, dtype, controls, rates):
        if method != staged.CANDIDATE:
            return default_arm(method, case, device, dtype, controls, rates)
        original = matched_adapters.Trainer

        def readout(model, terms, **options):
            return original(model, terms, **{**options, "optimizer": "readout",
                                             "compile": False if device == "metal" else options.get("compile")})

        matched_adapters.Trainer = readout
        try:
            arm, peak = default_arm("nexde", case, device, dtype, controls, rates)
        finally:
            matched_adapters.Trainer = original

        def fit(steps, rate):
            if steps != benchmark.PLAN["readout_updates"]:
                raise ValueError("the direct readout replay requires its predeclared update count")
            for key in ("readout_first_s", "readout_warm_s"):
                start = perf_counter()
                arm.trainer.fit(1)
                clocks[key] = perf_counter() - start
            clocks["readout_accepted_steps"] = arm.trainer._readout.accepted

        arm.fit = fit
        return arm, peak

    def emit(row):
        if clocks:
            row.update(clocks)
            row["warm_s"] = clocks["readout_warm_s"]
        default_emit(row)

    matched._arm, matched.emit = build, emit
    return matched.main()


if __name__ == "__main__":
    import os

    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", PYTORCH_ENABLE_MPS_FALLBACK="0",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    if "--worker" in sys.argv:
        raise SystemExit(worker())

    source = Path(benchmark.__file__)
    matched = benchmark.staged.matched
    default_emit = matched.emit

    def emit(row):
        if row["kind"] == "metadata":
            row["inputs_sha256"][str(source.relative_to(benchmark.HERE))] = sha256(source.read_bytes()).hexdigest()
        default_emit(row)

    matched.emit = emit
    benchmark.__file__ = __file__
    raise SystemExit(benchmark.main())
