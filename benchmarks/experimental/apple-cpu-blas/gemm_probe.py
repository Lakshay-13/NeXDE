"""Compare NumPy, legacy CBLAS, and current CBLAS on dense jet shapes."""

import ctypes
import json
import random
from statistics import median
from time import perf_counter

import numpy as np


SHAPES = (
    ("forward-256", 512, 32, 32, False, False),
    ("forward-1024", 3072, 32, 32, False, False),
    ("forward-4096", 20480, 32, 32, False, False),
    ("hidden-adjoint", 20480, 32, 32, False, True),
    ("weight-gradient-4096", 32, 32, 20480, True, False),
    ("value-readout", 4096, 1, 32, False, False),
    ("coordinate-forward", 4096, 32, 2, False, False),
    ("weight-gradient-small", 32, 32, 512, True, False),
)
ROW_MAJOR, NO_TRANS, TRANS = 101, 111, 112


def measure(cblas, dtype, shape):
    name, m, n, k, transpose_a, transpose_b = shape
    scalar = ctypes.c_float if dtype is np.float32 else ctypes.c_double
    prefix = "s" if dtype is np.float32 else "d"
    rng = np.random.default_rng(146081)
    a = rng.normal(size=(k, m) if transpose_a else (m, k)).astype(dtype)
    b = rng.normal(size=(n, k) if transpose_b else (k, n)).astype(dtype)
    left, right = (a.T if transpose_a else a), (b.T if transpose_b else b)
    target = left @ right
    output = np.empty_like(target)
    kernels = {"numpy": lambda: np.matmul(left, right, out=output)}
    for label, suffix in (("legacy", ""), ("modern", "$NEWLAPACK")):
        call = getattr(cblas, f"cblas_{prefix}gemm{suffix}")
        integer, pointer = ctypes.c_int, ctypes.c_void_p
        call.argtypes = [integer] * 6 + [scalar, pointer, integer, pointer, integer, scalar, pointer, integer]
        call.restype = None
        args = (ROW_MAJOR, TRANS if transpose_a else NO_TRANS, TRANS if transpose_b else NO_TRANS,
                m, n, k, 1., a.ctypes.data, a.shape[1], b.ctypes.data, b.shape[1], 0., output.ctypes.data, n)
        kernels[label] = lambda call=call, args=args: call(*args)
    loops = max(25, min(360, 6_000_000 // max(1, m*n*k)))
    times = {label: [] for label in kernels}
    errors = {}
    for label, kernel in kernels.items():
        kernel()
        errors[label] = float(np.max(np.abs(output - target)))
    for repeat in range(5):
        order = list(kernels)
        random.Random(repeat).shuffle(order)
        for label in order:
            kernel = kernels[label]
            start = perf_counter()
            for _ in range(loops):
                kernel()
            times[label].append(1e6 * (perf_counter() - start) / loops)
    return {"shape": name, "dimensions": [m, n, k], "transposed": [transpose_a, transpose_b],
            "repeat": 5, "loops": loops, "dtype": np.dtype(dtype).name, "numpy": np.__version__,
            "median_us": {key: median(values) for key, values in times.items()}, "max_abs_error": errors}


def main():
    cblas = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    for dtype in (np.float32, np.float64):
        for shape in SHAPES:
            print(json.dumps(measure(cblas, dtype, shape)), flush=True)


if __name__ == "__main__":
    main()
