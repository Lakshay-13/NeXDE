"""Report which phases trigger CUDA XLA compilation in an installed wheel."""

from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cuda-xla-effort"))
import compare as effort  # noqa: E402
from matched_adapters import PublicFit  # noqa: E402
from nexde import MLP, Trainer  # noqa: E402


def mark(event, phase, elapsed=None):
    print("NEXDE_PHASE", json.dumps({"event": event, "phase": phase, "elapsed_s": elapsed}),
          file=sys.stderr, flush=True)


def observe(cls, name, phase):
    original = getattr(cls, name)
    observed = False

    @wraps(original)
    def wrapped(instance, *args, **kwargs):
        nonlocal observed
        if observed:
            return original(instance, *args, **kwargs)
        observed = True
        mark("start", phase)
        start = perf_counter()
        result = original(instance, *args, **kwargs)
        if name != "__init__":
            instance.synchronize()
        mark("finish", phase, perf_counter() - start)
        return result

    setattr(cls, name, wrapped)


def main():
    observe(MLP, "__init__", "model")
    observe(Trainer, "__init__", "trainer")
    observe(PublicFit, "initial", "inspection")
    observe(PublicFit, "fit", "first_fit")
    observe(PublicFit, "prediction", "first_validation")
    effort.POLICIES["no-triton"] = ("UNKNOWN", {"xla_gpu_enable_triton_gemm": False}, False)
    return effort.worker()


if __name__ == "__main__":
    raise SystemExit(main())
