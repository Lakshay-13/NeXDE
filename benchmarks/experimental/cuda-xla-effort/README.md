# CUDA XLA compilation policies at equal Adam updates

Two installed-wheel experiments used NeXDE 0.9.4.dev36, JAX and JAXLIB 0.10.2, NumPy 2.4.6, and an RTX PRO 5000 Blackwell on driver 580.95.05. Every trial reported exactly 1,500 Adam updates. Within each pair the float32 model, starting weights, collocation data, and step sizes matched. The score requires the initial objective and gradient, final common loss, and independent field and coefficient errors to match within the frozen tolerances. [Equal-update rules](../../equal-updates.md) · [Frozen workloads](../../target_suite.json)

## Replay against shared compilation

The 96-trial replay included an independent JAX optimizer that can get the initial loss and gradient from the same compiled executable it uses for fitting. Both solvers kept a fixed correction-table shape. The selected control is the fastest eligible independent JAX implementation for each workload, seed, and clock. It could use default compilation, disable autotuning, or use the shared executable with or without loop capture. Each of the six workloads ran two seeds. [Raw timing, loss, error, and memory records](shared.jsonl)

| NeXDE configuration | Matched full-budget pairs | Fresh process ratio | Through final validation ratio | Warm fit ratio | Time-to-target ratio |
|---|---:|---:|---:|---:|---:|
| Default | 11/12 | 1.723 | 1.795 | 1.018 | 1.873 |
| Autotuning disabled | 12/12 | 0.706 | 0.687 | 1.286 | 0.681 |
| Autotuning disabled, loop capture | 12/12 | 0.697 | 0.681 | 1.146 | 0.672 |

Ratios are medians across matched workload-seed pairs. Fresh process includes interpreter startup, compilation, all optimizer updates, final validation, and process exit. The through-validation clock ends after measuring the final objective. Warm fitting sums the 29 blocks after the first and excludes the interim validation passes. Time to target includes startup and records the first passing independent field and coefficient check. All 12 pairs per configuration qualified for the target clock.

With autotuning disabled and loop capture enabled, NeXDE used 30.3% less fresh process time and 14.6% more warm fit time at the median. Eight pairs reached the 15% fresh-time threshold. The beam used 1.4% more process time and the Caputo ODE used 9.1% more at their paired medians. Final common losses differed by at most 1.73% against the fastest fresh JAX control. The default NeXDE configuration missed the paired final coefficient gate on inverse diffusion at seed 108601 despite matching final loss. Its coefficient error was 119.4 ppm. Its comparison controls had errors of 74.6 or 92.8 ppm. The raw records retain all five failed pairings.

The per-workload entries give NeXDE with autotuning disabled and loop capture enabled, followed by the fastest eligible JAX control for that clock. Times and losses are medians across two seeds. Loss and held-out L2 use the fresh-process control.

| Workload | Fresh process s | Warm fit s | Target s | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| 1D Poisson | 2.274 / 3.320 | 0.094 / 0.101 | 1.913 / 2.915 | 6.875e-4 / 6.822e-4 | 0.0112% / 0.0112% |
| 2D Poisson, 8,192 points | 2.885 / 4.285 | 0.395 / 0.300 | 2.321 / 3.609 | 1.1614e-2 / 1.1577e-2 | 0.954% / 0.952% |
| 1D heat, 4,096 points | 2.735 / 3.973 | 0.298 / 0.160 | 2.220 / 3.480 | 3.711e-3 / 3.756e-3 | 0.962% / 0.972% |
| Inverse diffusion | 2.357 / 3.309 | 0.086 / 0.100 | 2.020 / 2.910 | 2.674e-3 / 2.678e-3 | 0.114% / 0.114% |
| Clamped beam | 3.731 / 3.679 | 0.087 / 0.080 | 3.289 / 3.248 | 1.92144e-5 / 1.92145e-5 | 0.0589% / 0.0589% |
| Caputo ODE | 3.493 / 3.203 | 0.101 / 0.084 | 3.066 / 2.801 | 3.87696e-6 / 3.87696e-6 | 0.192% / 0.192% |

The median setup times were 1.89 s for the loop-capture candidate and 4.52 s for default NeXDE. Median peak host RSS was 968 MiB and 1,473 MiB respectively. Maximum device allocations were 129 MiB and 160 MiB. The shared, untuned JAX controls used median host RSS of 1,269–1,279 MiB and up to 130 MiB of device allocation. These are six selected workloads against compiled JAX. The CUDA performance gate across the representative suite remains open.

## Initial policy screen

The 72-trial screen used six compiler policies per implementation and one seed per workload. All 216 pairs passed the common-loss and final accuracy gates. The largest same-seed final common-loss difference was 1.26%. The screened compiler options were applied through the JAX APIs used by the runners. [JAX compiler settings](https://docs.jax.dev/en/latest/201/controlling-xla.html) · [OpenXLA compiler options](https://github.com/openxla/xla/blob/main/xla/xla.proto) · [Raw screen](effort.jsonl)

| NeXDE configuration | Fresh process ratio | Through final validation ratio | Warm fit ratio | Time-to-target ratio |
|---|---:|---:|---:|---:|
| Default | 1.573 | 1.625 | 0.997 | 1.658 |
| Autotuning disabled | 0.610 | 0.587 | 1.291 | 0.582 |
| O1, autotuning disabled | 0.618 | 0.600 | 1.291 | 0.588 |
| O0, autotuning disabled | 0.612 | 0.591 | 1.309 | 0.584 |
| O1, autotuning disabled, loop capture | 0.625 | 0.601 | 1.125 | 0.599 |
| PTX optimization disabled, autotuning disabled | 0.781 | 0.780 | 3.435 | 0.607 |

## Reproduce

Use the recorded Linux wheel and exact dependency versions. Set `WHEEL` to its path and set the GPU UUID for the card under test. The measured screen uses per-JIT options and the global `JAX_OPTIMIZATION_LEVEL` setting. Both arms retain identical seeds, data, precision and validation. The raw metadata and [checksums](SHA256SUMS) record the wheel and benchmark files. The replay's host environment set `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`.

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID CUDA_HOME=/path/to/cuda
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-effort
python "$probe/compare.py" --wheel "$WHEEL" > effort.jsonl
python "$probe/shared_control.py" --wheel "$WHEEL" > shared.jsonl
```
