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

## Installed verification

The dev40 Apple wheel passed 528 tests. The Linux wheel passed all five tests covering XLA block counts, scheduler changes, checkpoint resume, and constrained value prediction. The new prediction regression checks two constrained fields and one unconstrained field against direct evaluation and mixed-coordinate derivatives, with exact values at the constrained points. The installed CLI met independent targets on CPU-XLA and Metal, and the Python tool passed its inverse example. [Installed tests and distribution hashes](verification.json)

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
