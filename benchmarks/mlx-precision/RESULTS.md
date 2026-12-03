# Full float32 in MLX

MLX can use TF32 matrix multiplication for float32 inputs. On the RTX PRO 5000 Blackwell, the installed 0.9.3.dev34 coupled heat fit exhausted its L-BFGS line search at update 176 with the default MLX setting. The reported loss agreed with a fresh evaluation at the same parameters. The GPU gradient differed by 63.6% in relative L2 from a float64 CPU evaluation at those parameters. With full float32, a separate 128 × 128 test reduced the matrix error from `2.98e-4` to `1.48e-7`, and the coupled heat fit finished with a loss of `5.56e-5` and independent field errors of 0.097% and 0.533%. [MLX precision documentation](https://ml-explore.github.io/mlx/build/html/usage/precision.html)

NeXDE 0.9.3.dev35 requests full float32 inside the MLX solver scope. The regression sets TF32 in the caller, measures a public prediction against a float64 matrix reference, and checks that the caller still has its setting afterward. The earlier wheel failed this check on CUDA. The new installed wheel passed the Metal and CUDA checks and the full Linux suite without the TF32 environment switches. [Regression](../../tests/test_solver.py)

The first Linux attempt also encountered a CUDA illegal-address error during the Burgers validation, after which the shared CUDA context failed subsequent tests. Isolated Burgers replays passed on both wheels. The final Linux suite set `XLA_PYTHON_CLIENT_PREALLOCATE=false` so that MLX, PyTorch, and JAX could share GPU memory. The isolated trigger for the initial illegal-address error remains open. [CUDA runtime error reference](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html)

The replay uses installed wheels, 1,500 updates, the original accuracy limits, and development seeds 93119 and 93131. The older wheel and compiled MLX control use the environment switch for full float32. The candidate uses its default settings. The compiled control uses the analytic coordinate jet for the clamped beam and reverse autodiff on the other four cases. Warm times exclude the first update block. Fresh times include initialization, compilation, training, validation and the final loss check. [Workload and timing protocol](../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite) · [Replay driver](probe_mlx_precision.py)

| GPU | Workload | Fresh time, s | Warm fit, s | Time to target, s | Final loss | Held-out field L2 | Peak memory, host and device MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Apple Metal | poisson2d-4096 | 1.071 / 3.769 | 0.871 / 1.740 | 0.430 / 2.497 | 0.012557 / 0.012621 | 0.679% / 0.681% | (71.9, 211.7) / (79.1, 200.3) |
| Apple Metal | heat1d-4096 | 0.954 / 2.489 | 0.758 / 1.286 | 0.369 / 1.506 | 0.0046005 / 0.0046334 | 1.158% / 1.162% | (72.0, 186.5) / (78.6, 163.5) |
| Apple Metal | inverse-diffusion | 0.692 / 1.745 | 0.507 / 0.799 | 0.282 / 1.104 | 0.0022929 / 0.0023193 | 0.118% / 0.119% | (71.0, 40.0) / (76.1, 42.9) |
| Apple Metal | clamped-beam | 0.594 / 3.414 | 0.408 / 1.456 | 0.185 / 1.998 | 5.7694e-06 / 5.7695e-06 | 0.023% / 0.023% | (70.4, 67.5) / (82.1, 118.6) |
| Apple Metal | caputo | 0.527 / 1.595 | 0.348 / 0.499 | 0.200 / 1.146 | 4.3085e-06 / 4.3085e-06 | 0.191% / 0.191% | (69.6, 61.3) / (72.3, 66.3) |
| NVIDIA CUDA | poisson2d-4096 | 1.508 / 2.394 | 0.782 / 1.586 | 0.941 / 1.254 | 0.012434 / 0.012619 | 0.674% / 0.681% | (937.4, 86.8) / (1021.9, 89.6) |
| NVIDIA CUDA | heat1d-4096 | 1.455 / 2.183 | 0.766 / 1.386 | 0.854 / 1.130 | 0.004561 / 0.0045403 | 1.151% / 1.152% | (958.3, 75.6) / (1043.1, 67.4) |
| NVIDIA CUDA | inverse-diffusion | 1.410 / 1.767 | 0.697 / 0.974 | 0.846 / 0.991 | 0.0023624 / 0.0023667 | 0.121% / 0.121% | (960.7, 14.8) / (999.4, 16.9) |
| NVIDIA CUDA | clamped-beam | 1.246 / 2.654 | 0.555 / 1.713 | 0.699 / 0.987 | 5.7695e-06 / 5.7694e-06 | 0.023% / 0.023% | (957.4, 24.1) / (1049.7, 56.9) |
| NVIDIA CUDA | caputo | 1.170 / 1.338 | 0.514 / 0.618 | 0.691 / 0.772 | 4.3085e-06 / 4.3086e-06 | 0.191% / 0.191% | (939.8, 27.4) / (942.0, 30.6) |

Each pair is NeXDE / compiled MLX. The memory cell lists host and device peaks for each implementation. All 20 device and seed pairs qualified against the compiled control. The paired median fresh ratio was 0.317 on Metal and 0.667 on CUDA. The CUDA Caputo runs saved 12.0–13.1% fresh time. [Metal trials](metal.jsonl) · [CUDA trials](cuda.jsonl)

Against 0.9.3.dev34 with full float32 enabled, all 20 runs reproduced the final training loss exactly. The median warm ratio was 1.002 on Metal and 1.026 on CUDA. The observed fresh ratios were 0.599 and 1.039. These figures use the five selected workloads. The larger mesh and strict CUDA inverse comparisons have their own gates and results. [Mesh replay](../graph/message-blocks/RESULTS.md) · [Strict inverse replay](../published-cpu-dev27.md)
