"""Trace the installed CUDA and independent JAX fits at equal warm updates."""

import ctypes
from functools import wraps
import os
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda-xla-startup"))
import replay as startup  # noqa: E402
from matched_adapters import ArrayAD, PublicFit  # noqa: E402


def main():
    runtime = ctypes.CDLL(os.environ["NEXDE_PROFILE_CUDART"])
    start, stop = runtime.cudaProfilerStart, runtime.cudaProfilerStop
    for function in (start, stop):
        function.argtypes = ()
        function.restype = ctypes.c_int

    def profiled(fit, updates):
        @wraps(fit)
        def run(self, steps, rate):
            if updates(self) != 150:
                return fit(self, steps, rate)
            self.synchronize()
            if start():
                raise RuntimeError("cudaProfilerStart failed")
            try:
                return fit(self, steps, rate)
            finally:
                self.synchronize()
                if stop():
                    raise RuntimeError("cudaProfilerStop failed")
        return run

    PublicFit.fit = profiled(PublicFit.fit, lambda fit: fit.trainer.iteration)
    ArrayAD.fit = profiled(ArrayAD.fit, lambda fit: fit.iteration)
    return startup.work()


if __name__ == "__main__":
    raise SystemExit(main())
