# CUDA XLA startup and constrained prediction

NeXDE 0.9.4.dev40 evaluates hard initial and boundary constraints inside its existing compiled JAX value predictor. Predictions keep the same enforced values. A separate experiment tests using NVIDIA vendor matrix multiplication kernels in the CUDA optimizer. [Public predictor](../../../src/nexde/solver.py) · [Frozen protocol](PLAN.md)

## Compilation phases

At seed 113089, the first objective inspection on dev39 took 2.70–4.63 seconds at default CUDA XLA settings. Disabling Triton GEMM reduced that phase to 0.32–0.56 seconds. The measured first validation of the clamped beam and Caputo compiled 23 small programs on dev39. The fused dev40 predictor compiled one. The vendor GEMM option also applies to that one explicit prediction program. [Dev39 diagnostic](phases-dev39.json) · [Dev40 diagnostic](phases-dev40.json)

| Workload | Dev39 default first validation | Dev40 default first validation | Dev40 vendor GEMM first validation |
|---|---:|---:|---:|
| Clamped beam | 1.287 s | 1.119 s | 0.094 s |
| Caputo fractional ODE | 1.235 s | 1.025 s | 0.092 s |

These runs enabled JAX compile logging to identify individual programs. Timing comparisons below use independent processes without profiler logging. [JAX compilation diagnostics](https://docs.jax.dev/en/latest/debugging/slow_tracing_compilation.html) · [OpenXLA GPU compilation](https://openxla.org/xla/gpu_architecture)

## One-seed compiler pilot

All 44 trials completed exactly 1,500 Adam updates on the RTX PRO 5000 Blackwell. The seed, initialization, collocation points, learning-rate schedule and float32 precision matched within each workload. The fastest JAX fresh control used shared objective inspection, vendor GEMM, and compiled prediction. The fastest warm controls used the default compiled Adam loop. [Raw time, loss, accuracy, and memory](pilot.jsonl)

The vendor GEMM variant used 63.6% less time through final validation than the installed dev39 wheel. Against the fastest eligible JAX control for each clock, it used 5.3% more time through final validation and 6.5% less warm time at the median. All four selected pairs qualified on both clocks. The vendor policy remains experimental in this wheel.

| Workload | Total, NeXDE / JAX | Warm, NeXDE / JAX | Final common loss, NeXDE / fresh JAX |
|---|---:|---:|---:|
| 1D Poisson | 2.102 / 2.065 s | 0.0877 / 0.1007 s | 5.828485e-4 / 5.898991e-4 |
| Heat, 4,096 points | 2.045 / 2.520 s | 0.1602 / 0.1604 s | 5.056251e-3 / 5.137083e-3 |
| Clamped beam | 2.618 / 2.407 s | 0.0833 / 0.0777 s | 1.437575e-5 / 1.437569e-5 |
| Caputo fractional ODE | 2.242 / 1.914 s | 0.0686 / 0.0832 s | 7.202811e-6 / 7.202809e-6 |

## Two-seed CUDA replay

All 160 processes completed 1,500 observed updates. The dev40 vendor GEMM variant used 0.4% less time through final validation and 13.5% less warm time at the median against the fastest independent JAX control for each clock. All 16 selected pairs met the final-loss and field and coefficient accuracy checks. The largest absolute final loss difference against the fresh controls was 4.48%, on one condition-bundle seed. [Per-seed results, control versions, and memory](development.jsonl)

| Workload | Fresh ratio | Warm ratio | Final common loss, NeXDE / fresh JAX |
|---|---:|---:|---:|
| 1D Poisson | 0.996 | 0.867 | 6.626722e-4 / 6.634839e-4 |
| Heat, 4,096 points | 0.821 | 0.992 | 5.710584e-3 / 5.661283e-3 |
| 2D Poisson, 8,192 points | 0.760 | 0.845 | 1.279489e-2 / 1.271756e-2 |
| Inverse diffusion | 1.019 | 0.816 | 2.360540e-3 / 2.357404e-3 |
| Clamped beam | 1.059 | 0.972 | 2.219656e-5 / 2.219653e-5 |
| Caputo fractional ODE | 1.143 | 0.791 | 3.342703e-6 / 3.342702e-6 |
| Condition bundle | 0.957 | 0.896 | 5.460223e-4 / 5.533759e-4 |
| Index-one DAE | 1.011 | 0.865 | 7.396613e-5 / 7.396604e-5 |

At inverse seed 80329, the vendor variant's coefficient error was 49.0 ppm. It missed the paired coefficient tolerance against dev39 at 6.7 ppm and default-loop vendor JAX at 34.0 ppm, even though the common losses matched. Default dev40 had a paired coefficient miss against the selected controls at seed 113111. The raw records retain each failed pairing.

## Reusing the captured optimizer executable

The 36-process dispatch pilot completed 1,500 updates in every trial, with all 80 pairwise checks passing. Reusing a captured exact-count optimizer for gradient inspection and training, together with host-initialized zero moments, used 14.3% less time through final validation and 10.1% less warm time at the four-case median against the fastest eligible controls. Warm beam fitting took 6.2% more time. The comparison uses one new paired seed per workload and leaves the representative confidence gate open. [All dispatch timings, losses, and held-out errors](dispatch.jsonl)

## Installed verification

The dev40 Apple wheel passed 528 tests. The Linux wheel passed all five tests covering XLA block counts, scheduler changes, checkpoint resume, and constrained value prediction. The new prediction regression checks two constrained fields and one unconstrained field against direct evaluation and mixed-coordinate derivatives, with exact values at the constrained points. The installed CLI met independent targets on CPU-XLA and Metal, and the Python tool passed its inverse example. [Installed tests and distribution hashes](verification.json)

## Installed dev41 replay

The packaged dev41 wheel completed all 64 trials at 1,500 observed Adam updates with JAX, released PINNx, and compiled MLX controls. Its captured CUDA optimizer served six float32 scalar fits. Inverse diffusion used the established static full-block loop and recovered the coefficient to 6.7 ppm relative error. Every selected same-seed loss and independent accuracy check passed. The maximum absolute final loss difference against the fresh controls was 0.864%. [All per-library CUDA runs and control versions](installed-dev41.jsonl)

At the eight-case median, dev41 used **11.9% less time through final validation**, **10.5% less full process time**, and **10.8% less warm fit time** than the fastest eligible independent control on each clock. Time to the held-out target was 9.4% lower. Against installed dev39, time through final validation fell 68.6% and warm time rose 7.9%. Median peak host memory was 980 MiB versus 971 MiB for the fresh controls. Median peak device allocation was 129.9 versus 129.2 MiB. This replay leaves the full 15% representative gate open.

| Workload | Total, NeXDE / control | Warm, NeXDE / control | Final common loss, NeXDE / fresh control | Held-out L2 |
|---|---:|---:|---:|---:|
| 1D Poisson | 1.823 / 2.063 s | 0.0906 / 0.1026 s | 2.0341645e-4 / 2.0258219e-4 | 0.004% / 0.004% |
| Heat, 4,096 points | 2.093 / 2.522 s | 0.1571 / 0.1605 s | 5.2304305e-3 / 5.230316e-3 | 1.129% / 1.129% |
| 2D Poisson, 8,192 points | 2.059 / 2.919 s | 0.2419 / 0.2924 s | 2.1898063e-2 / 2.1797331e-2 | 1.285% / 1.281% |
| Inverse diffusion | 6.421 / 2.050 s | 0.0732 / 0.1001 s | 2.6820465e-3 / 2.6590726e-3 | 0.123% / 0.121% |
| Clamped beam | 2.044 / 2.372 s | 0.0848 / 0.0821 s | 5.5662793e-5 / 5.5662851e-5 | 0.096% / 0.096% |
| Caputo fractional ODE | 1.987 / 2.001 s | 0.0737 / 0.0817 s | 4.2530874e-6 / 4.2530874e-6 | 0.198% / 0.198% |
| Condition bundle | 1.739 / 1.981 s | 0.1023 / 0.0880 s | 7.138541e-4 / 7.1385421e-4 | 1.487% / 1.487% |
| Index-one DAE | 5.103 / 1.943 s | 0.0677 / 0.0930 s | 2.6777707e-5 / 2.6777776e-5 | 0.546% / 0.546% |

The dev41 Apple suite passed 528 tests and the Linux CUDA-XLA suite passed all six focused tests. The CPU source install, Python 3.10 with NumPy 1.26, Metal coupled heat, and CUDA XLA DAE all passed their independent field checks. One-worker and two-worker runs gave identical per-seed losses and predictions on Apple CPU, Metal, Linux CPU, and NVIDIA CUDA XLA. The legacy checkpoint migration reproduced the original predictions exactly. [Installed checks, worker runs, migration, and wheel hashes](verification-dev41.json)

## Reproduce

Run on the NVIDIA GPU with the installed dev40 Linux wheel, the matching installed dev39 reference, and the dependency versions in the raw run metadata. An empty hardware compilation cache and fresh process are used for each timing. [Replay driver](replay.py) · [Paired scorer](score.py)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID CUDA_HOME=/path/to/cuda
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-startup
python "$probe/replay.py" --wheel "$DEV40_WHEEL" \
  --reference-python "$DEV39_PYTHON" --reference-wheel "$DEV39_WHEEL" > pilot.jsonl
python "$probe/score.py" pilot.jsonl
python "$probe/replay.py" --wheel "$DEV40_WHEEL" \
  --reference-python "$DEV39_PYTHON" --reference-wheel "$DEV39_WHEEL" \
  --policy xla-vendor > development.jsonl
python "$probe/replay.py" --wheel "$DEV40_WHEEL" \
  --reference-python "$DEV39_PYTHON" --reference-wheel "$DEV39_WHEEL" \
  --dispatch-pilot > dispatch.jsonl
"$DEV41_PYTHON" "$probe/replay.py" --wheel "$DEV41_WHEEL" \
  --reference-python "$DEV39_PYTHON" --reference-wheel "$DEV39_WHEEL" \
  --installed > installed-dev41.jsonl
python "$probe/score.py" installed-dev41.jsonl
```

The phase profiler runs one instrumented worker. Use `--method xla-default` or `xla-no-triton` in the selected wheel's environment. [Phase profiler](phase_profile.py)

```sh
export JAX_LOG_COMPILES=1 JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
started=$(python -c 'from time import perf_counter; print(perf_counter())')
python "$probe/phase_profile.py" --worker --device cuda --case clamped-beam \
  --seed 113089 --method xla-default --dev-steps 1500 \
  --started "$started" --gradient beam.npy > beam.json 2> beam.compile.log
```
