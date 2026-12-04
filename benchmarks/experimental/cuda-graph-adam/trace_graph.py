"""Trace one warmed 50-update block of a measured CUDA solver."""

import ctypes
from functools import wraps
import os

from captured_adam import CapturedFit, worker
from matched_adapters import ArrayAD

runtime = ctypes.CDLL(os.environ["NEXDE_PROFILE_CUDART"])
start, stop = runtime.cudaProfilerStart, runtime.cudaProfilerStop
for function in (start, stop):
    function.argtypes = ()
    function.restype = ctypes.c_int


def trace(fit):
    @wraps(fit)
    def run(self, updates, rate):
        if self.completed_updates != 150:
            return fit(self, updates, rate)
        if updates != 50:
            raise RuntimeError("expect exactly 50 warmed updates")
        self.synchronize()
        if start():
            raise RuntimeError("cudaProfilerStart failed")
        try:
            return fit(self, updates, rate)
        finally:
            self.synchronize()
            if stop():
                raise RuntimeError("cudaProfilerStop failed")

    return run


CapturedFit.fit = trace(CapturedFit.fit)
ArrayAD.fit = trace(ArrayAD.fit)
raise SystemExit(worker())
