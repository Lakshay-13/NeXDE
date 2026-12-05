# The Metal Fourier basis and public import startup in NeXDE dev64

The fixed periodic input basis folds the trainable lift into the local and spectral affine maps. For each prescribed input function the solver builds a real matrix of spatial derivatives and modal responses once. The training step applies the matrix and its transpose, and the analytic decoder uses the resulting mixed derivatives. The solver limits the materialized basis to 16 MiB. [Frozen replay plan](AFFINE_BASIS_PLAN.md) · [Raw data and provenance](../data/affine-basis-dev64/)

On an Apple M3 Max, dev64 used 22.9% less warm time than compiled MLX at 4,096 rows and 14.3% less at 9,216 rows. Total time fell by 24.8% and 25.4% on those cases. At 16,384 rows it used 7.1% less total time and 10.1% more warm time. Against dev63, all four grid sizes used 22.5–31.8% less warm time.

The package namespace loads a module when its public objects are requested. A fresh bare-import process took a median 18.5 ms on this machine, down from 84.3 ms. Trainer imports took 67.1 ms, down from 84.1 ms. The paired results also cover the high-level solver, the compatibility namespace, and agent capability discovery.

## Periodic Fourier at 1,500 Adam updates

The replay completed 36 of 36 fresh processes. 24 of 24 pairs met the initial, final-loss, and independent field checks. The largest final-loss difference among qualifying pairs was 0.0676%.

Positive values denote time saved by NeXDE dev64. The changes use median same-seed ratios.

| Training rows | Reference | Qualified | Total | Warm | Time to target |
|---:|---|---:|---:|---:|---:|
| 1,024 | NeXDE dev63 | 3/3 | +19.6% | +22.5% | +18.5% |
| 1,024 | Compiled MLX | 3/3 | +24.7% | +23.1% | +25.4% |
| 4,096 | NeXDE dev63 | 3/3 | +22.3% | +23.0% | +22.1% |
| 4,096 | Compiled MLX | 3/3 | +24.8% | +22.9% | +25.4% |
| 9,216 | NeXDE dev63 | 3/3 | +16.9% | +31.8% | +8.6% |
| 9,216 | Compiled MLX | 3/3 | +25.4% | +14.3% | +28.8% |
| 16,384 | NeXDE dev63 | 3/3 | +25.9% | +30.4% | +22.7% |
| 16,384 | Compiled MLX | 3/3 | +7.1% | -10.1% | +14.7% |

Each entry below is the median over the completed seeds.

| Training rows | Arm | Total s | Warm s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | NeXDE dev64 | 2.971 | 0.678 | 2.301 | 7.93935442e-07 | 0.074% | 78.7 | 9.2 |
| 1,024 | NeXDE dev63 | 3.719 | 0.877 | 2.864 | 7.94472783e-07 | 0.074% | 82.9 | 13.4 |
| 1,024 | Compiled MLX | 3.942 | 0.881 | 3.080 | 7.94072605e-07 | 0.074% | 83.0 | 8.4 |
| 4,096 | NeXDE dev64 | 2.867 | 0.686 | 2.198 | 7.89171281e-07 | 0.072% | 84.0 | 30.5 |
| 4,096 | NeXDE dev63 | 3.565 | 0.891 | 2.700 | 7.89163835e-07 | 0.072% | 84.1 | 45.0 |
| 4,096 | Compiled MLX | 3.815 | 0.888 | 2.946 | 7.89316459e-07 | 0.072% | 84.0 | 28.7 |
| 9,216 | NeXDE dev64 | 3.102 | 0.885 | 2.244 | 7.89116086e-07 | 0.072% | 94.8 | 70.6 |
| 9,216 | NeXDE dev63 | 3.717 | 1.300 | 2.456 | 7.89094202e-07 | 0.072% | 84.4 | 103.4 |
| 9,216 | Compiled MLX | 4.156 | 1.032 | 3.147 | 7.89029684e-07 | 0.072% | 84.9 | 71.2 |
| 16,384 | NeXDE dev64 | 3.720 | 1.469 | 2.292 | 7.89052876e-07 | 0.072% | 107.0 | 121.5 |
| 16,384 | NeXDE dev63 | 5.018 | 2.115 | 2.966 | 7.89358523e-07 | 0.072% | 86.0 | 179.4 |
| 16,384 | Compiled MLX | 4.155 | 1.334 | 2.853 | 7.89474939e-07 | 0.072% | 85.3 | 119.3 |

## Public import startup

Each command used 24 paired fresh processes. Times in each cell give dev63 / dev64 in milliseconds.

| Python command | Time inside Python | Total process time | NeXDE modules loaded |
|---|---:|---:|---:|
| Bare import | 60.93 / 1.43 | 84.33 / 18.46 | 45 / 1 |
| Trainer and expressions | 60.55 / 44.49 | 84.06 / 67.10 | 45 / 28 |
| Solver and conditions | 60.66 / 54.31 | 84.33 / 77.73 | 45 / 35 |
| Legacy pinnfit imports | 60.76 / 57.81 | 84.35 / 81.14 | 46 / 38 |
| Agent capabilities | 60.61 / 58.35 | 84.33 / 81.66 | 45 / 41 |

## Installed verification

The macOS wheel passed 658 tests with 137 skips. Its focused suite passed 31 tests, including the fixed-basis transpose, public imports, CLI, and MCP. The installed wheel reproduced the old `pinnrun` weights and `pinnfit` optimizer checkpoint predictions exactly. The CPython 3.11 source install passed with NumPy 1.26.4, and the JAX 0.4.38 Fourier check passed 19 tests with one Metal skip. The two-worker Metal replay matched serial loss and predictions. [Installed hardware and compatibility records](../data/affine-basis-dev64/apple-installed.json)

## Reproduce

Install the recorded dev63 and dev64 wheels in separate environments with the same NumPy and MLX versions. Fresh process times include observed compilation with the host's Metal caches. [MLX compilation behavior](https://ml-explore.github.io/mlx/build/html/usage/compile.html)

```sh
"$DEV64_PYTHON" benchmarks/fourier-decoder/compare_affine_basis.py \
  --wheel "$DEV64_WHEEL" --baseline-wheel "$DEV63_WHEEL" --baseline-python "$DEV63_PYTHON" > affine.jsonl
"$DEV64_PYTHON" benchmarks/import_startup.py \
  --wheel "$DEV64_WHEEL" --baseline-wheel "$DEV63_WHEEL" --baseline-python "$DEV63_PYTHON" > import-startup.jsonl
python benchmarks/fourier-decoder/summarize_affine_basis.py affine.jsonl import-startup.jsonl
```
