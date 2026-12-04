# CUDA Adam scheduling and affine gradient reductions

NeXDE 0.9.4.dev39 uses a fixed loop bound for full CUDA XLA Adam blocks on eligible problems with up to 8,192 point–derivative rows. Partial blocks still advance by their requested count. Gradient inspection has its own compiled objective on the static path. Eligible first-order float32 fits reduce the first affine layer's coordinate gradients and bias together. [Solver](../../../src/nexde/solver.py) · [Equal-update plan](PLAN.md)

## Where the time went

Nsight Systems 2025.3.2 traced one 50-update block after 150 updates. The installed dev37 CUDA XLA loop performed 51 host stream synchronizations and 52 device-to-host copies on every profiled workload. The standard JAX control performed no stream synchronizations and one device-to-host copy in the same capture window. Enabling XLA command buffers on dev37 avoided the per-update host synchronizations. The kernel span remained longer than the JAX control on these four traces. This trace includes gaps between kernels and excludes compilation. [Trace metadata, counts, and SQLite hashes](profile-summary.json) · [Nsight Systems analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)

Installed dev38, with full static blocks enabled for all four workloads, also performed zero host stream synchronizations and one device-to-host copy per captured block. Its kernel span was shorter on all four than on stock dev37. The trace shows the effect on dispatch and does not include setup or compilation. [Installed dev38 traces and SQLite hashes](profile-dev38.json)

| Workload | Default dev37 kernel span | Dev37 with command buffers | Compiled JAX | Installed static dev38 |
|---|---:|---:|---:|---:|
| Caputo fractional ODE | 5.079 ms | 4.597 ms | 2.456 ms | 2.375 ms |
| Clamped beam | 3.579 ms | 3.699 ms | 2.252 ms | 2.048 ms |
| Condition bundle | 5.116 ms | 5.022 ms | 2.655 ms | 2.427 ms |
| Heat, 4,096 points | 7.236 ms | 7.200 ms | 5.220 ms | 5.426 ms |

## Development screens

All 90 trials completed exactly 1,500 observed Adam updates on an RTX PRO 5000 Blackwell. Each screen used its own fixed seed. The fastest qualified controls use the same equations, architecture, data, and full float32 arithmetic. Warm time uses the 29 optimizer blocks after the first. Fresh ratios include the entire process. [Affine and reduction runs](screen.jsonl) · [Static and conditional runs](static.jsonl)

| Configuration | Warm ratio vs dev37 stock | Warm ratio vs fastest JAX | Fresh process ratio vs fastest JAX | Qualified vs warm JAX |
|---|---:|---:|---:|---:|
| Shared coordinate reduction with command buffers | 0.892 | 0.838 | 0.866 | 6/6 |
| Bound affine objective with command buffers | 0.904 | 0.927 | 0.902 | 6/6 |
| Both reductions with command buffers | 0.887 | 0.828 | 0.853 | 6/6 |
| Static full blocks | 0.897 | 1.056 | 1.013 | 5/6 |
| Static full blocks with command buffers | 0.931 | 1.076 | 1.002 | 5/6 |
| Static full and dynamic partial paths in one executable | 0.952 | 1.081 | 0.947 | 5/6 |
| Static full blocks, both reductions, and command buffers | 0.843 | 0.803 | 0.937 | 6/6 |

In the static screen, the combined candidate took 19.7% less warm time at the median against compiled JAX. Caputo used 19.2% less and the condition bundle used 22.0% less. The beam used 7.5% less and 4,096-point heat used 8.6% more. The three static-loop variants without the reductions missed the paired coefficient tolerance on inverse diffusion. The combined candidate passed that comparison at the same update count. Single-seed screens guide the implementation and leave the representative gate open.

## Installed dev38 screen

The Linux dev38 wheel completed all 56 scheduled processes at 1,500 observed updates. The four external controls included default compiled JAX, compiled JAX with an untuned shared inspection executable, released PINNx, and compiled MLX jet AD. Default JAX led the warm control pool and untuned shared JAX led the fresh pool on all eight workloads. All eight selected dev38 CUDA XLA pairs passed the loss and independent accuracy checks. [All times, final losses, and memory](installed-dev38.jsonl)

The installed route used 23.4% less warm time than the fastest eligible external controls at the paired median. It used 87.6% more fresh process time, 95.8% more through final validation, and 100.0% more time to the same target. The maximum absolute relative difference in final common loss against the fastest fresh controls was 2.62%. Against installed dev37 CUDA XLA it used 19.9% less warm time. The 4,096-point heat and 8,192-point Poisson fits slowed against dev37. These regressions prompted the size cutoff in dev39.

| Workload | Through final validation ratio | Warm ratio | Time-to-target ratio | Final common loss, NeXDE / fresh control | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| 1D Poisson | 1.772 | 0.835 | 1.813 | 1.061696e-3 / 1.060511e-3 | 0.032% / 0.032% |
| Heat, 4,096 points | 2.496 | 1.057 | 2.603 | 3.406382e-3 / 3.432569e-3 | 0.907% / 0.911% |
| 2D Poisson, 8,192 points | 2.104 | 0.758 | 2.258 | 1.130257e-2 / 1.160644e-2 | 0.735% / 0.749% |
| Inverse diffusion | 2.124 | 0.733 | 2.176 | 2.682046e-3 / 2.676937e-3 | 0.123% / 0.122% |
| Clamped beam | 1.918 | 0.855 | 1.953 | 5.966043e-6 / 5.966059e-6 | 0.023% / 0.023% |
| Caputo fractional ODE | 1.998 | 0.762 | 2.046 | 2.084425e-5 / 2.084423e-5 | 0.437% / 0.437% |
| Condition bundle | 1.617 | 0.768 | 1.665 | 6.009516e-4 / 6.009511e-4 | 1.099% / 1.099% |
| Index-one DAE | 1.648 | 0.764 | 1.693 | 1.088275e-5 / 1.088276e-5 | 0.234% / 0.234% |

The median peak host RSS was 1,493 MiB for dev38 and 1,268 MiB for the fastest fresh controls. Median peak device allocation was 130.0 MiB and 128.3 MiB respectively. At inverse-diffusion seed 80329, the dev38 relative diffusivity error was 6.7 ppm, compared with 63.7 ppm on dev37.

## Fresh compiler diagnostic

All 36 runs finished 1,500 observed updates at seed 113071, and all 80 candidate–control pairs passed the final-loss and independent accuracy checks. The table compares the installed dev38 wheel with Triton GEMM disabled to the fastest fresh or warm JAX control for that clock. The largest absolute final loss difference in these four fresh pairs was 0.135%. [All compiler policies, timings, losses, and memory](compiler-dev38.jsonl) · [OpenXLA GPU compilation](https://openxla.org/xla/gpu_architecture)

| Workload | Fresh process, NeXDE / JAX | Warm fit, NeXDE / JAX | Final common loss, NeXDE / fresh JAX |
|---|---:|---:|---:|
| 1D Poisson | 2.347 / 3.296 s | 0.0894 / 0.1017 s | 7.004789e-4 / 7.014248e-4 |
| Heat, 4,096 points | 2.537 / 3.879 s | 0.1715 / 0.1614 s | 5.294755e-3 / 5.294754e-3 |
| Clamped beam | 4.173 / 3.757 s | 0.0775 / 0.0753 s | 1.141920e-5 / 1.141918e-5 |
| Caputo fractional ODE | 3.700 / 3.222 s | 0.0682 / 0.0852 s | 9.269321e-6 / 9.269319e-6 |

Disabling Triton GEMM cut fresh process time by 8.9% and warm fit time by 4.6% at the four-case median. Classic cuBLAS cut fresh and warm time on 1D Poisson by 27.6% and 15.8% respectively. The beam and Caputo still took longer to finish the fresh run. These are single-seed dev38 diagnostics. The dev39 wheel retains its default compiler policy.

## Installed dev39 with the size cutoff

All 32 fresh processes completed exactly 1,500 Adam updates on an RTX PRO 5000 Blackwell. The same seed, initial model, points, schedule, and float32 arithmetic were held fixed for each pair. The 4,096-point heat and 8,192-point Poisson fits used the dynamic loop. Both stayed within 1.5% of the dev37 wheel's warm and total times. The single-seed replay uses the two JAX controls that led the broader dev38 screen. [Raw dev39 results and wheel hashes](guarded-dev39.jsonl) · [Scorer](score.py)

All eight selected pairs passed the final-loss and independent accuracy checks. Against the fastest eligible JAX control for each clock, the paired median was 23.6% less warm fit time, 85.5% more time through final validation, and 78.9% more full process wall time. Time to the held-out target was 89.7% higher. Against dev37, warm time fell 15.8% and time through final validation rose 0.7%.

| Workload | Through final validation, NeXDE / JAX | Warm fit, NeXDE / JAX | Final common loss, NeXDE / fresh JAX | Held-out L2 |
|---|---:|---:|---:|---:|
| 1D Poisson | 5.661 / 3.102 s | 0.0891 / 0.1006 s | 1.061696e-3 / 1.060511e-3 | 0.032% / 0.032% |
| Heat, 4,096 points | 6.918 / 3.590 s | 0.1590 / 0.1617 s | 3.419374e-3 / 3.432569e-3 | 0.910% / 0.911% |
| 2D Poisson, 8,192 points | 6.633 / 4.044 s | 0.2155 / 0.2866 s | 1.129524e-2 / 1.160644e-2 | 0.735% / 0.749% |
| Inverse diffusion | 6.299 / 3.076 s | 0.0755 / 0.1002 s | 2.682046e-3 / 2.676937e-3 | 0.123% / 0.122% |
| Clamped beam | 6.458 / 3.425 s | 0.0722 / 0.0801 s | 5.966043e-6 / 5.966059e-6 | 0.023% / 0.023% |
| Caputo fractional ODE | 5.748 / 2.925 s | 0.0643 / 0.0832 s | 2.084425e-5 / 2.084423e-5 | 0.437% / 0.437% |
| Condition bundle | 6.278 / 3.457 s | 0.0662 / 0.0878 s | 6.009516e-4 / 6.009511e-4 | 1.099% / 1.099% |
| Index-one DAE | 5.572 / 3.550 s | 0.0660 / 0.0921 s | 1.088271e-5 / 1.088276e-5 | 0.234% / 0.234% |

The largest absolute relative final-loss difference against the fresh controls was 2.68%, on 8,192-point Poisson, where NeXDE reached the lower loss. On the inverse case, NeXDE fitted the coefficient to 6.7 ppm relative error, compared with 75.2 ppm for the strongest fresh control. Median peak host RSS was 1,495 MiB for NeXDE and 1,274 MiB for the fresh controls. The median peak device allocations were 130.0 and 128.2 MiB. The full multi-seed 15% gate remains open.

The installed dev39 suite passed 527 tests on Apple and 570 on Linux with an NVIDIA GPU. CPU, Metal, and CUDA XLA examples completed their configured updates and met their independent targets. A public 1D solver exercise used seeds 97 and 101 for 153 Adam updates. On Linux CPU, Metal, and CUDA XLA, the final losses and sampled predictions were identical with one worker and two workers. [Installed checks and wheel hashes](verification.json) · [Repeat check](verify_repeats.py)

## Reproduce

Use the pinned wheels and dependency versions in the raw metadata. Select the NVIDIA card by UUID. Run the profiler and timing measurements in separate processes. The comparison scripts use the same frozen update and accuracy checks. [CUDA timing protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite) · [Checksums](SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID CUDA_HOME=/path/to/cuda
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-affine
python "$probe/compare.py" --wheel "$DEV37_WHEEL" > screen.jsonl
python "$probe/static_loop.py" --wheel "$DEV37_WHEEL" > static.jsonl
python "$probe/confirm.py" --wheel "$DEV38_WHEEL" \
  --reference-python "$DEV37_PYTHON" --reference-wheel "$DEV37_WHEEL" > installed-dev38.jsonl
python "$probe/score.py" installed-dev38.jsonl --markdown
python "$probe/compiler_policy.py" --wheel "$DEV38_WHEEL" > compiler-dev38.jsonl
python "$probe/confirm.py" --xla-controls-only --wheel "$DEV39_WHEEL" \
  --reference-python "$DEV37_PYTHON" --reference-wheel "$DEV37_WHEEL" > guarded-dev39.jsonl
python "$probe/score.py" guarded-dev39.jsonl --markdown
python "$probe/confirm.py" --representative --wheel "$DEV39_WHEEL" \
  --reference-python "$DEV37_PYTHON" --reference-wheel "$DEV37_WHEEL" > installed.jsonl
```

For the traces, set `NEXDE_PROFILE_CUDART` to the path to the CUDA runtime library. With `python` from the installed dev37 environment, run the following for `caputo`, `clamped-beam`, `condition-bundle`, and `heat1d-4096`. Use method `xla-current`, `xla-current-capture`, or `jax-jet-ad-cuda`. Use the installed dev38 environment and `xla-current` to trace the unguarded static loop. [Profiler driver](../cuda-xla-state/profile_warm.py)

```sh
export CUDA_CACHE_DISABLE=1 JAX_ENABLE_COMPILATION_CACHE=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case=caputo
method=xla-current
started=$(python -c 'from time import perf_counter; print(perf_counter())')
out="$case-$method"
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o "$out" \
  python benchmarks/experimental/cuda-xla-state/profile_warm.py --worker --device cuda \
  --case "$case" --seed 113017 --method "$method" --dev-steps 250 --started "$started" --gradient "$out.npy"
nsys export --type sqlite --output "$out.sqlite" "$out.nsys-rep"
```

From an environment with the dev39 wheel installed, run `python "$probe/verify_repeats.py" cpu`, `metal`, or `cuda-xla` for the corresponding installed route. For CUDA processes, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` so the workers can share the available GPU memory.
