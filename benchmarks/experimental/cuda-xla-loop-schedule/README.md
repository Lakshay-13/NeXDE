# CUDA Adam loop scheduling

Both scheduling changes completed 1,500 observed float32 Adam updates across all 90 fresh processes. All 135 candidate-control comparisons met the same-seed final-loss and independent accuracy checks. The fixed scan used 2.7% less warm time and 1.9% more fresh time than installed dev46 at the median of the 14 active pairs. The paired loop used 0.8% less warm time and 12.9% more fresh time. Both missed the development criterion. [Frozen plan](PLAN.md) · [All times, losses, errors, and memory](loop-schedule.jsonl)

## CUDA trace

Nsight Systems recorded one 50-update block after 150 updates on an RTX PRO 5000 Blackwell. Installed dev46 had 50 gaps following its GPU while predicate on each profiled workload. Compiled JAX's scheduler launched its own blocked updates without those predicate kernels. The trace includes profiler overhead. The fresh processes without tracing provide the performance measurements. [Trace summaries and SQLite hashes](traces.json)

| Workload | NeXDE kernel span ms | JAX kernel span ms | Median gap after NeXDE while predicate µs |
|---|---:|---:|---:|
| 4,096-point heat | 6.699 | 5.067 | 48.5 |
| Clamped beam | 3.854 | 2.601 | 31.7 |
| Condition bundle | 4.190 | 2.822 | 36.8 |

## Uninstrumented fit

Each cell is the alternative's fresh / warm / target time divided by installed dev46. The two alternatives use the installed derivative graph and Adam math. Inverse diffusion retained the existing loop. The largest absolute relative final loss difference from dev46 was 2.28% for the fixed scan and 0.61% for paired capture.

| Workload | Fixed masked scan | Paired capture |
|---|---:|---:|
| 1D Poisson | 1.006 / 0.980 / 1.005 | 1.184 / 1.046 / 1.191 |
| 8,192-point 2D Poisson | 1.000 / 1.033 / 0.989 | 1.065 / 1.000 / 1.074 |
| 4,096-point heat | 1.058 / 1.077 / 1.049 | 1.175 / 0.987 / 1.188 |
| 8,192-point heat | 1.034 / 1.022 / 1.029 | 1.141 / 0.996 / 1.161 |
| Clamped beam | 1.026 / 0.945 / 1.044 | 1.187 / 0.996 / 1.213 |
| Caputo | 0.998 / 0.898 / 1.001 | 1.090 / 0.988 / 1.095 |
| Condition bundle | 1.062 / 0.869 / 1.064 | 1.128 / 0.954 / 1.134 |
| Inverse guard | 0.943 / 1.055 / 0.942 | 0.967 / 1.045 / 0.966 |

CPU-XLA checked every integer count from zero to 50 exactly against a known recurrence. Under ordinary float32 and float64 solver fits, the alternatives passed zero-rate gradient inspection, partial fits and a 153-update checkpoint resume. The largest relative final-loss change in those checks was 0.00171% in float32 and 2.20 × 10⁻¹⁴ in float64. The log lists the optimizer state differences. [Verification source](verify_math.py) · [Proof output](verify-math.log)

## Reproduce

Install the dev46 Linux wheel and dependency versions in the metadata. Use the uninstrumented settings from the CUDA protocol with one visible GPU UUID. [Matched protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

```sh
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-loop-schedule
python "$probe/run_screen.py" --wheel "$DEV46_WHEEL" > loop-schedule.jsonl
python "$probe/verify_math.py"
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```

To repeat the traces, point `NEXDE_PROFILE_CUDART` at the CUDA runtime library. Run the following with `case` set to `heat1d-4096`, `clamped-beam`, or `condition-bundle`, and `method` set to `xla-default` or `jax-fused-default`.

```sh
export CUDA_CACHE_DISABLE=1 JAX_ENABLE_COMPILATION_CACHE=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
mkdir -p traces
out=traces/$case-$method
started=$(python -c 'from time import perf_counter; print(perf_counter())')
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o "$out" \
  python "$probe/profile_warm.py" --worker --device cuda --case "$case" --method "$method" \
  --seed 74231 --dev-steps 250 --started "$started" --gradient "$out.npy"
nsys export --type sqlite --output "$out.sqlite" "$out.nsys-rep"
python "$probe/summarize_trace.py" "$DEV46_WHEEL" traces > traces.json
```
