"""Capture a single synchronized warm 50-update step block."""
import ctypes
import os
from functools import wraps

from matched_adapters import ArrayAD, PublicFit
from compact_probe import worker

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
            fit(self, steps, rate)
            self.synchronize()
        finally:
            if stop():
                raise RuntimeError("cudaProfilerStop failed")
    return run


PublicFit.fit = profiled(PublicFit.fit, lambda fit: fit.trainer.iteration)
ArrayAD.fit = profiled(ArrayAD.fit, lambda fit: fit.iteration)
raise SystemExit(worker())
