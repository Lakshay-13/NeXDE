# CUDA XLA startup for inverse and coupled fits

All 64 runs on an NVIDIA RTX PRO 5000 Blackwell completed 1,500 observed float32 Adam updates. Starting weights, points, optimizer schedule and validation matched within each seed. The four independent compiled JAX controls were eligible by initial objective and gradient, completed updates, and independent error. The fastest eligible control was selected separately for each clock and compared using the full pair checks. [Frozen workloads](PLAN.md) · [All results, losses, error and memory](pilot.jsonl)

Extending the captured optimizer to multi-field and trainable-coefficient fits used 69.7% less fresh time and 27.8% more warm time than the installed dev41 default at the paired median. Vendor GEMM on prediction alone used 18.6% less fresh time and produced identical final losses to dev41 on all eight workload-seed combinations. Against the fastest JAX control, extended capture used 13.2% less fresh time and 2.3% more warm time. It missed the 15% fresh goal in this screen and made five of eight warm pairs slower than the selected control.

| NeXDE configuration | Selected fixed-budget pairs | Fresh ratio | Warm ratio | Target ratio | Peak host RSS / GPU allocation |
|---|---:|---:|---:|---:|---:|
| Installed dev41 | 8/8 | 2.901 | 0.786 | 3.036 | 1,520 / 160 MiB |
| Vendor prediction | 8/8 | 2.362 | 0.782 | 2.459 | 1,488 / 130 MiB |
| Vendor prediction and inspection | 8/8 | 2.319 | 0.784 | 2.407 | 1,521 / 130 MiB |
| Extended captured optimizer | 8/8 | 0.868 | 1.023 | 0.882 | 992 / 130 MiB |

Extended capture passed 31 of its 32 individual fixed-budget JAX pairings. On inverse diffusion at seed 80329, the final common losses matched while relative coefficient errors of 49.0 and 34.0 ppm fell outside the paired tolerance against the non-selected `jax-fused-vendor` control. Across the four independent JAX policies, the maximum host RSS ranged from 938 to 1,547 MiB and peak GPU allocation from 64 to 160 MiB. The runner keeps the compiler changes experimental.

Fresh and warm times show installed dev41, extended capture, and fastest eligible JAX. Time to target and final common loss show extended capture and the corresponding selected JAX control. Common loss uses the fresh control.

| Workload | Seed | Fresh s | Warm s | Target s | Final common loss |
|---|---:|---:|---:|---:|---:|
| Inverse diffusion | 80329 | 6.443 / 1.762 / 2.038 | 0.071 / 0.086 / 0.101 | 1.690 / 1.936 | 0.0026647116 / 0.0026590726 |
| Inverse diffusion | 146111 | 6.339 / 1.778 / 2.068 | 0.075 / 0.085 / 0.100 | 1.698 / 1.880 | 0.0027754318 / 0.0029646736 |
| Inverse field | 80317 | 6.424 / 1.831 / 2.036 | 0.093 / 0.123 / 0.113 | 1.742 / 1.928 | 0.0067379894 / 0.0067379894 |
| Inverse field | 146111 | 6.307 / 1.811 / 2.057 | 0.094 / 0.119 / 0.114 | 1.722 / 1.948 | 0.009740321 / 0.0097403089 |
| Index-one DAE | 80317 | 5.172 / 1.662 / 1.926 | 0.069 / 0.093 / 0.097 | 1.575 / 1.818 | 2.6777707e-5 / 2.6777776e-5 |
| Index-one DAE | 146111 | 5.208 / 1.708 / 1.903 | 0.070 / 0.095 / 0.093 | 1.637 / 1.809 | 3.4350291e-5 / 3.435024e-5 |
| Damped oscillator | 146111 | 5.489 / 1.751 / 2.045 | 0.078 / 0.101 / 0.091 | 1.652 / 1.882 | 0.00015420602 / 0.00015420619 |
| Condition bundle | 146111 | 1.649 / 1.679 / 1.925 | 0.095 / 0.094 / 0.092 | 1.603 / 1.823 | 0.00052498031 / 0.00052498066 |

Run with the installed dev41 Linux wheel and the dependencies in the raw metadata. Use the GPU UUID for the selected card. The script controls fresh-process compilation caching, TF32 and observability of Adam steps. [Replay](replay.py)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID CUDA_HOME=/path/to/cuda
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
python benchmarks/experimental/cuda-xla-coupled/replay.py --wheel "$DEV41_WHEEL" > pilot.jsonl
```

## Installed dev43 verification

Dev43 compiles value prediction with vendor GEMM for eligible tanh models on Blackwell, including coupled fields and trainable physical coefficients. The focused CUDA XLA tests exercised constrained multi-field predictions, mixed derivatives, and optimizer resume. All six passed. The installed Apple suite passed 538 tests. Coupled heat on Apple CPU and Metal and the index-three DAE on NVIDIA CUDA each met its independent accuracy target. One-worker and two-worker Apple repeats matched losses and predictions exactly. Both legacy checkpoint migrations reproduced the reference fields exactly. A separate clean `pip install nexde` resolved version 0.9.3 from PyPI and passed the coupled heat example. [Installed checks and artifact hashes](verification-dev43.json)

The representative replay qualified all 39 selected pairs alongside PINNx and the compiled controls. Its medians were 17.6% less fresh time and 12.5% less warm time. Three compiled MLX autodiff beam controls timed out. [All CUDA timings and losses](../../representative-dev43-cuda-xla.md) · [Frozen representative comparison](INSTALLED_PLAN.md) · [Installed replay](installed.py) · [Scorer](score_installed.py)
