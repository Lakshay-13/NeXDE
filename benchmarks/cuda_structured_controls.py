"""Compare the installed tensor solver with both compiled CUDA controls."""
import argparse
import os
from pathlib import Path

import structured_matrix_benchmark as benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.device = "cuda"
    benchmark.ARMS["cuda"] = ("tensor", "mlx", "jax")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_ENABLE_COMPILATION_CACHE="false")
    return benchmark.run(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
