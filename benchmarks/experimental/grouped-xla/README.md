# Grouped CUDA XLA fitting

The CUDA XLA Adam trainer concatenates compatible collocation groups for its dense matrix products. Each group keeps its own derivative plan, residuals, losses, and weights. The last layer projects only the derivative slots required by each residual and restores zeros for unused slots before the reverse pass. The 0.9.4.dev5 preview uses this path for forward dense fits with at least two groups and a sparse readout. Deterministic kernels or disabled autotuning select separate matrix products.

The installed-wheel experiments ran 1,500 identical Adam updates in each arm. CUDA used an RTX PRO 5000 Blackwell in float32. Apple CPU used an M3 Max in float64. Each trial ran in a fresh process with persistent compilation caches disabled. The paired checks cover the initial loss and gradient, independent field accuracy, and coefficients where applicable. [Frozen timing and accuracy rules](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

## NVIDIA CUDA

The sparse development wheel used 16.0% less paired fresh time, 9.2% less warm time, and 16.3% less time to the common target than the installed CUDA XLA wheel. All eight pairs cleared the fixed-budget accuracy checks against the installed XLA wheel. PINNx also qualified on all eight pairs. The sparse wheel used 29.1% less warm time than PINNx. The compiled MLX autodiff control completed a fresh run sooner on all eight pairs.

The rows give medians across two development seeds. Time ratios give the candidate divided by the listed control. Loss, independent error, and peak device allocation describe the sparse candidate.

| Case | Fresh vs XLA | Warm vs XLA | Target vs XLA | Warm vs PINNx | Fresh vs MLX AD | Final loss | Held-out L₂ (%) | Peak device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poisson2d-4096 | 0.805 | 0.880 | 0.803 | 0.406 | 2.714 | 0.0066138 | 0.511 | 130.0 |
| poisson2d-8192 | 0.796 | 0.895 | 0.793 | 0.677 | 2.613 | 0.0069585 | 0.528 | 130.0 |
| heat1d-8192 | 0.933 | 0.914 | 0.934 | 0.736 | 2.992 | 0.0043695 | 1.036 | 130.0 |
| inverse-diffusion | 0.881 | 0.965 | 0.880 | 0.841 | 3.105 | 0.0021805 | 0.131 | 160.2 |

Both development wheels used the existing compiler settings for the main comparisons. A CUDA experiment disabled Triton GEMM and kernel autotuning. The sparse arm reduced fresh time 30.3% relative to the installed XLA wheel and used 9.65× its warm fit time. The raw records retain both clocks. [XLA autotuning documentation](https://openxla.org/xla/determinism) · [Dense CUDA trials](dense-cuda.jsonl) · [Sparse CUDA trials](sparse-cuda.jsonl)

## Forward preview wheel

The installed version 0.9.4.dev4 used grouping in all six forward CUDA runs. All six achieved matched accuracy against the prior CUDA XLA wheel, and median fresh time fell 19.5%. It used 33.7% less warm time than PINNx. Relative to the fastest eligible external control per pair, the median ratios were 3.008 for a fresh fit and 0.663 for warm fitting. Each table cell gives fresh seconds, warm seconds, and final common loss. [Preview wheel CUDA records](forward-cuda.jsonl)

| Workload | NeXDE preview XLA | NeXDE 0.9.3 XLA | Compiled MLX AD | Compiled MLX jet AD | PINNx |
|---|---:|---:|---:|---:|---:|
| poisson2d-4096 | 6.358 / 0.199 / 0.0066138 | 8.032 / 0.229 / 0.0065968 | 2.394 / 1.542 / 0.0066241 | 2.114 / 1.401 / 0.0066051 | 20.453 / 0.509 / 0.0065631 |
| poisson2d-8192 | 6.392 / 0.244 / 0.0069585 | 7.937 / 0.274 / 0.0068868 | 2.445 / 1.601 / 0.0069895 | 2.281 / 1.551 / 0.0070005 | 20.062 / 0.368 / 0.0070348 |
| heat1d-8192 | 6.510 / 0.218 / 0.0043695 | 6.692 / 0.239 / 0.0044546 | 2.143 / 1.322 / 0.0044711 | 2.006 / 1.261 / 0.004435 | 18.437 / 0.299 / 0.0044269 |

The installed 0.9.4.dev5 wheel used grouping in both default-compiler 8,192-point Poisson runs. Both passed the paired accuracy checks. Median fresh time was 18.9% lower than the prior CUDA XLA wheel, and warm time was 34.8% lower than PINNx. The compiled MLX controls completed the fresh fits sooner. [Final wheel CUDA records](safe-cuda.jsonl)

## Frozen inverse diffusion

The development wheel reached the absolute field and coefficient targets on all three previously frozen seeds. On seed 80329, its coefficient error was 69.14 ppm, compared with 56.39 ppm on the installed XLA wheel and 12.46 ppm on the compiled MLX autodiff control. Its field error and common loss remained comparable. The strict paired coefficient check against MLX AD missed. [Per-seed times and loss](sparse-cuda-frozen-inverse.jsonl)

| Seed | Sparse XLA (ppm) | Installed XLA (ppm) | CUDA MLX (ppm) | Compiled MLX AD (ppm) | Compiled MLX jet AD (ppm) | PINNx (ppm) |
|---|---:|---:|---:|---:|---:|---:|
| 80311 | 815.15 | 805.97 | 804.84 | 815.63 | 818.19 | 816.17 |
| 80317 | 147.22 | 143.89 | 146.51 | 146.75 | 145.79 | 144.24 |
| 80329 | 69.14 | 56.39 | 34.87 | 12.46 | 55.49 | 112.06 |

## Apple CPU

Sparsity recovered part of the regression from joining derivative groups on CPU. The released CPU XLA route used less warm time than both grouped CPU variants. The CUDA guard selects the established CPU path. The table reports the benchmark medians across five workloads and two seeds per workload.

| Configuration | Accuracy pairs vs installed XLA | Fresh vs installed XLA | Warm vs installed XLA | Warm vs JAX JVP |
|---|---:|---:|---:|---:|
| Dense packing | 10/10 | 1.149 | 1.227 | 0.945 |
| Sparse packing | 10/10 | 1.044 | 1.082 | 0.832 |
| CUDA guard | 10/10 | 0.995 | 0.982 | 0.767 |

[Dense Apple CPU trials](dense-mac-cpu.jsonl) · [Sparse Apple CPU trials](sparse-mac-cpu.jsonl) · [Apple CPU trials with the CUDA guard](guarded-mac-cpu.jsonl)


## Linux CPU

The same sparse build passed all ten paired accuracy checks on an Intel Xeon w7-2475X. Relative to the installed CPU XLA wheel, median fresh and warm ratios were 1.128 and 1.198. The largest regression was on 4,096-point heat. [Linux CPU raw runs](grouped-sparse-linux-cpu.jsonl)

| Case | Fresh vs installed XLA | Warm vs installed XLA | Warm vs JAX JVP |
|---|---:|---:|---:|
| poisson2d-4096 | 1.109 | 1.199 | 0.872 |
| poisson2d-8192 | 1.128 | 1.171 | 0.830 |
| heat1d-4096 | 1.167 | 1.267 | 0.902 |
| heat1d-8192 | 1.148 | 1.205 | 0.886 |
| clamped-beam | 1.004 | 1.003 | 0.618 |

## Installed wheel verification

The forward-only wheel solved the packaged Poisson problem through `nexde.solve` on CUDA XLA. The seed-101 fit achieved 0.0162% relative L₂ error against `sin(πx)` on 201 independent points. The inverse guard selected separate matrix products for the frozen inverse seed and reproduced 56.39 ppm final coefficient error, the same result as the installed CUDA XLA reference.

The default CUDA XLA repeat check reached the analytic field target on both seeds with both wheels. A repeated serial-versus-two-process check gave maximum prediction differences of 0.00623 for 0.9.3 and 0.00439 for 0.9.4.dev4 on a later run. An earlier measured retry gave identical predictions in both wheels. The stricter repeat tolerance was 0.00002.

With deterministic kernels and autotuning disabled, the initial 0.9.4.dev4 trial produced identical serial and parallel predictions and missed the 2% field target on seed 101 with 3.54% error. The 0.9.4.dev5 dispatch guard selected separate products under those settings. It passed both field checks and gave identical serial and two-worker predictions. The held-out field errors were 0.4372% and 0.0096%. [OpenXLA compilation and execution determinism](https://openxla.org/xla/determinism)

The final installed suites passed 299 tests on Apple silicon and 322 on Linux. The 0.9.4.dev5 wheel also reached 0.0162% relative error in the public CUDA XLA Poisson example. The record includes the CPU XLA and Metal example checks, repeat diagnostics, and wheel hashes. [Installed-wheel verification](verification.json)

## Reproduce the comparisons

Build the release or development wheel in a separate environment from the 0.9.3 wheel. The two environments must use the same JAX, JAXLIB, and NumPy versions. The CUDA controls also need MLX and PINNx in the reference environment. The raw records list the exact versions and wheel hashes. The archived patches reproduce the dense, sparse, and CUDA-guard development variants from the 0.9.3 source. Decompress a patch into git apply and set the package version to the one in the corresponding record before building. [0.9.3 source](https://github.com/Lakshay-13/NeXDE/tree/v0.9.3) · [Archived patches](patches/)

Select one NVIDIA device with `CUDA_VISIBLE_DEVICES`. Then run the paired replay from the repository root.

```sh
export PYTHONPATH=benchmarks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_CACHE_DISABLE=1 NVIDIA_TF32_OVERRIDE=0 MLX_ENABLE_TF32=0

"$NEXDE_CANDIDATE_PYTHON" benchmarks/experimental/grouped-xla/compare_sparse_grouped.py \
  --device cuda \
  --candidate "$NEXDE_CANDIDATE_PYTHON" "$NEXDE_CANDIDATE_WHEEL" \
  --reference "$NEXDE_REFERENCE_PYTHON" "$NEXDE_REFERENCE_WHEEL" \
  --case poisson2d-4096 --case poisson2d-8192 --case heat1d-8192
```

For the frozen inverse replay, use the sparse experimental wheel and pass `--case inverse-diffusion --frozen-seeds`. The original `compare_grouped_wheels.py` driver runs the dense replay. Both drivers accept `--device cpu` for the CPU experiments.
