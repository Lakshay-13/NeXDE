# CUDA XLA compilation budget

This screen compared default GPU autotuning with `xla_gpu_autotune_level=0` on the same first-layer reduction and dynamic optimizer loop. It gave the independent JAX implementation both tuning budgets with the same command-buffer settings, and retained its default compilation configuration. Each method used the same inputs and seed 108353, completed 1,500 Adam updates, and met the initial gradient, final common-loss, and held-out accuracy checks in all 20 trials. [Raw results](compile-budget-development.jsonl) · [Low-order workloads and verification rules](coordinate-confirmation.md)

Disabling autotuning used 57.1% less setup time and 42.4% less full time at the paired median against the NeXDE candidate with default autotuning. Warm fitting used 22.2% more time. The JAX command-buffer control also used 38.6% less full time when autotuning was disabled.

The candidate with autotuning disabled used 10.2% less total time and 9.6% more warm time against the fastest eligible JAX configuration for each clock. The largest same-seed final loss change from the NeXDE candidate with default autotuning was 0.00035%. This was a single-seed screen. [Checksums](coordinate.SHA256SUMS)

A two-seed replay added an intermediate four-solution search budget. It measured 2.6% less fresh time versus NeXDE's default tuning and essentially the same warm time. [Bounded replay and same-update loss](bounded-autotuning.md)

| Workload | Fresh ratio vs default NeXDE tuning | Warm ratio vs default NeXDE tuning | Fresh ratio vs fastest JAX | Warm ratio vs fastest JAX |
|---|---:|---:|---:|---:|
| Caputo fractional ODE | 0.556 | 1.055 | 0.964 | 0.922 |
| Condition bundle | 0.595 | 1.034 | 0.858 | 0.911 |
| Inverse field | 0.532 | 1.389 | 0.827 | 1.269 |
| Index-one DAE | 0.653 | 1.483 | 0.938 | 1.291 |

## Reproduce

Install the dev31 wheel and the dependency versions recorded in the raw results. Reconstruct `coordinate_confirm.py` in a disposable checkout by following the first-layer reduction instructions. The compilation-budget runner imports that file. [Reproduction instructions](coordinate.md#reproduce)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
probe=benchmarks/experimental/cuda-xla-state
export PYTHONPATH="benchmarks:$probe"
python "$probe/compile_budget_probe.py" --wheel "$WHEEL" > compile-budget-development.jsonl
```
