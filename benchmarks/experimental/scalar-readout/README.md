# Fused scalar-output derivatives on CPU

For each sample, the scalar readout cotangent multiplies the same readout weights before the preceding tanh pullback. The fused C++ pass computes the products where they are used and avoids a temporary array of hidden-width value and derivative cotangents. The path applies to large NumPy batches with a sparse scalar readout and at most two first-partial axes and second-order derivative slots.

## Apple CPU

Eight paired development fits ran on an Apple M3 Max with CPython 3.13.8, float64, one BLAS thread, 1,500 matched Adam updates, and two seeds per case. The harness used the representative suite’s matched equations, network shapes, initial weights, points and accuracy gates. It compared the installed 0.9.3.dev36 code with the installed 0.9.3.dev35 wheel and compiled JAX JVP. Version 0.9.3 contains the same solver code as the 0.9.3.dev36 test wheel.

All eight fused runs matched the previous native results exactly in final loss and held-out checks. All eight pairs also passed the gates against JAX. Relative to the previous wheel, median fresh time fell 8.1%, warm time fell 8.2%, and time to target fell 8.1%. JAX remained faster on fixed-budget fresh and warm time for every seed. The fused route reached the shared target first on seven of eight seeds.

Table entries are medians across the two paired seeds. Time columns are candidate divided by control. Loss, field error and peak RSS give candidate / JAX.

| Case | Fresh vs old wheel | Warm vs old wheel | Fresh vs JAX | Warm vs JAX | Target vs JAX | Common final loss | Held-out relative L₂ (%) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poisson2d-4096 | 0.902 | 0.899 | 1.154 | 1.665 | 0.719 | 0.03021 / 0.0302 | 1.515 / 1.515 | 75.5 / 321.4 |
| poisson2d-8192 | 0.933 | 0.933 | 1.369 | 1.633 | 1.087 | 0.03559 / 0.03554 | 1.802 / 1.800 | 108.1 / 343.3 |
| heat1d-4096 | 0.909 | 0.909 | 1.024 | 1.454 | 0.620 | 0.004738 / 0.004738 | 1.160 / 1.160 | 68.8 / 315.9 |
| heat1d-8192 | 0.913 | 0.912 | 1.312 | 1.630 | 0.817 | 0.005007 / 0.005007 | 1.246 / 1.246 | 99.2 / 329.9 |

## Linux CPU

The Intel Xeon w7-2475X replay used CPython 3.12.3 and the same model, precision, threads, training schedule, seeds, and checks. All eight pairs reproduced final losses and held-out checks exactly against the earlier native wheel and passed the JAX accuracy gates. Median times declined 18.2% for a fresh fit, 18.4% for warm fitting, and 17.0% to the common target compared with the previous wheel. JAX remained faster on all three clocks for all eight pairs.

| Case | Fresh vs old wheel | Warm vs old wheel | Fresh vs JAX | Warm vs JAX | Target vs JAX | Common final loss | Held-out relative L₂ (%) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poisson2d-4096 | 0.795 | 0.789 | 3.093 | 4.845 | 1.790 | 0.03021 / 0.03018 | 1.515 / 1.513 | 69.9 / 1000.2 |
| poisson2d-8192 | 0.835 | 0.839 | 4.783 | 6.548 | 3.324 | 0.03552 / 0.03583 | 1.800 / 1.811 | 98.7 / 1005.5 |
| heat1d-4096 | 0.795 | 0.793 | 2.485 | 3.974 | 1.346 | 0.004738 / 0.004738 | 1.160 / 1.160 | 65.9 / 994.0 |
| heat1d-8192 | 0.821 | 0.820 | 4.094 | 5.855 | 2.083 | 0.005008 / 0.005009 | 1.246 / 1.246 | 88.8 / 1084.1 |

## CUDA readout experiment

A CUDA MLX prototype fused the scalar output projection into the native tanh reverse kernel on an RTX PRO 5000 Blackwell. All eight float32 pairs passed the held-out accuracy checks against the installed CUDA MLX route. Each ran 1,500 matched updates on one of two seeds. The kernel added a fresh compilation cost, with a median fresh ratio of 1.635. Median warm and target ratios were 1.015 and 2.077. This development result includes the original CUDA MLX route and a compiled MLX control.

Time ratios are prototype divided by installed route. Loss, field error and peak device memory give prototype / installed route.

| Case | Fresh ratio | Warm ratio | Target ratio | Common final loss | Held-out relative L₂ (%) | Peak device memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| poisson2d-4096 | 1.635 | 0.995 | 1.975 | 0.01407 / 0.01407 | 0.899 / 0.899 | 78.3 / 76.5 |
| poisson2d-8192 | 1.603 | 0.935 | 2.012 | 0.01587 / 0.01587 | 1.024 / 1.024 | 149.7 / 164.4 |
| heat1d-4096 | 1.630 | 0.984 | 2.093 | 0.00556 / 0.00556 | 1.202 / 1.202 | 67.2 / 76.4 |
| heat1d-8192 | 1.664 | 1.021 | 2.142 | 0.005463 / 0.005463 | 1.170 / 1.170 | 136.7 / 145.7 |

Use the 0.9.3.dev35 Linux wheel and the [CUDA experiment environment](../packed-derivatives/README.md#reproduce). Include the shared driver on the Python module search path.

```sh
PYTHONPATH=benchmarks:benchmarks/experimental/packed-derivatives python \
  benchmarks/experimental/scalar-readout/try_fused_cuda_readout.py --wheel "$NEXDE_BASELINE_WHEEL"
```

[CUDA raw measurements](cuda-fused-readout.jsonl)

## Reproduce the CPU replay

Run from the repository root with the two versions installed in separate environments. Give both environments the same NumPy and JAX versions. The runner checks each installed copy against the wheel and launches separate processes for every arm. The raw records include the setup, synchronized fit blocks, held-out checks, final losses, peak host memory, wheel and runner hashes, and pairing decisions.

```sh
PYTHONPATH=benchmarks OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=false \
  ./candidate/bin/python benchmarks/experimental/scalar-readout/compare_readout_wheels.py \
  --reference ./reference/bin/python ./reference/nexde-0.9.3.dev35-platform.whl \
  --candidate ./candidate/bin/python ./candidate/nexde-0.9.3-platform.whl
```

[Apple raw measurements](apple-scalar-readout.jsonl) · [Linux raw measurements](linux-scalar-readout.jsonl) · [Accuracy and timing protocol](../../nexde-protocol.md) · [Representative suite](../../representative-dev35.md)
