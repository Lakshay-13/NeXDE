# CUDA XLA compilation at equal optimizer updates

The first screen paired the installed dev44 Linux wheel with three compiled JAX controls on seven workloads. Two follow-ups focused on the inverse problems, index-one DAE, and oscillator with the dev45 Linux wheel. All ran on the RTX PRO 5000 Blackwell with JAX 0.10.2. Each fit used the same float32 initialization, collocation and optimizer schedule as its control. All 116 runs completed 1,500 observed full-batch Adam updates. All 213 candidate-control comparisons passed the starting objective and gradient, final common loss, and independent field and coefficient checks. [First screen plan](PLAN.md) · [Static loop plan](STATIC_PLAN.md) · [Loss inspection plan](INSPECTION_PLAN.md)

Ratios divide the NeXDE clock by the fastest eligible compiled JAX clock for each case and seed. Fresh time includes startup, compilation, fitting and final validation. Warm time excludes the first synchronized training block. Target time ends at the first passing held-out check. Ratios greater than one indicate more time for NeXDE. [Qualification rules](../../equal-updates.md)

## Seven-workload compiler screen

| NeXDE optimizer policy | Fresh ratio | Warm ratio | Target ratio |
|---|---:|---:|---:|
| Installed dev44 defaults | 2.155 | 0.820 | 2.294 |
| Capped GEMM search | 2.088 | 0.864 | 2.219 |
| Capped Triton, no cuDNN GEMM fusion | 2.113 | 0.827 | 2.188 |
| Captured Triton | 2.087 | 0.963 | 2.218 |
| Captured vendor GEMM | 0.830 | 1.011 | 0.847 |

Captured vendor GEMM used 59.9% less median fresh time than installed dev44 and 14.6% more warm time. Median host peak fell from 1,414.7 to 969.0 MiB. Its largest absolute final common-loss difference from the installed default was 0.646%. Compiled JAX still led warm time for inverse field, oscillator, condition bundle and beam. [Every raw clock, loss, error and memory result](pilot.jsonl)

## Four-workload static loop screen

| NeXDE optimizer policy | Fresh ratio | Warm ratio | Target ratio |
|---|---:|---:|---:|
| Installed dev45 defaults | 2.333 | 0.766 | 2.421 |
| Static vendor GEMM | 0.951 | 0.888 | 0.993 |
| Static vendor GEMM with command buffers | 0.987 | 1.016 | 1.036 |
| Static vendor GEMM without autotuning | 1.010 | 2.783 | 0.979 |
| Captured vendor GEMM | 0.852 | 1.037 | 0.871 |

| Workload | Static vendor fresh / warm | Captured vendor fresh / warm | Final common loss, static / captured / installed |
|---|---:|---:|---:|
| Inverse diffusion | 0.938 / 0.852 | 0.833 / 0.834 | 0.0026710972 / 0.0026647116 / 0.0026820465 |
| Inverse field | 0.964 / 0.924 | 0.860 / 1.040 | 0.011543106 / 0.011543107 / 0.011543118 |
| Index-one DAE | 0.917 / 0.853 | 0.843 / 1.074 | 1.7191313e-5 / 1.7191313e-5 / 1.7191331e-5 |
| Damped oscillator | 0.991 / 1.000 | 0.860 / 1.035 | 0.00028948652 / 0.00028948652 / 0.00028948567 |

The plain static vendor policy used 57.9% less median fresh time than installed dev45 and 18.0% more warm time. It used 4.9% less fresh and 11.2% less warm time than the fastest compiled JAX controls. Captured vendor led the fresh clock, and the installed default led the warm clock. The preview retains its existing optimizer policy. These targeted screens leave the representative CUDA qualification open. [Raw static loop records](static.jsonl) · [Representative CUDA results and failed controls](../../representative-dev43-cuda-xla.md)

## Loss inspection and first optimizer block

| NeXDE compiler policy | Fresh ratio vs JAX | Warm ratio vs JAX | Target ratio vs JAX | Median setup s | Median first block s |
|---|---:|---:|---:|---:|---:|
| Installed dev45 defaults | 2.351 | 0.775 | 2.453 | 4.123 | 0.418 |
| Vendor GEMM only for loss inspection | 2.398 | 0.761 | 2.534 | 1.479 | 3.096 |
| Eager JAX loss inspection | 5.878 | 0.769 | 6.153 | 8.203 | 3.160 |
| Vendor GEMM only for the fixed-size optimizer loop | 2.414 | 0.897 | 2.514 | 4.228 | 0.365 |

Vendor GEMM for loss inspection moved most of the first-use cost from setup to the first training block. Fresh time increased by 2.0% at the paired median. Applying vendor GEMM only to the optimizer kept the expensive inspection and added 14.6% to median warm time. The 48 comparisons all matched final loss and held-out accuracy. [Raw inspection and first-block timings](inspection.jsonl)

## Reproduce

Use the installed Linux wheels and dependency versions in the metadata rows. Set `CUDA_VISIBLE_DEVICES` to the target NVIDIA GPU and `CUDA_HOME` to the CUDA installation. The raw records include the input and wheel digests.

```sh
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH="benchmarks:benchmarks/experimental/cuda-xla-state"
probe=benchmarks/experimental/cuda-xla-autotuning
python "$probe/replay.py" --wheel "$DEV44_WHEEL" --timeout 100 > pilot.jsonl
python "$probe/static.py" --wheel "$DEV45_WHEEL" --timeout 100 > static.jsonl
python "$probe/inspection.py" --wheel "$DEV45_WHEEL" --timeout 100 > inspection.jsonl
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```
