# CUDA autotuning on the optimizer loop only

The dev33 experiment used four low-order workloads, seed 108371, identical float32 training data and initial weights, and 1,500 counted Adam updates per arm. NeXDE used the same experimental first-layer reduction and dynamic CUDA XLA loop as the earlier replay. The new policy kept default autotuning for the compiled fit loop and disabled it for other explicitly JIT-compiled programs. The independent JAX control received the same policy. Each worker recorded the number of JIT declarations given each option. [Raw trials](fit-autotuning.jsonl) · [Earlier two-seed screen](bounded-autotuning.md)

All 28 trials completed the same update budget. All 48 NeXDE–JAX pairs passed the common-loss and independent field and coefficient checks. The largest absolute same-seed loss difference was 0.00082%. For all four workloads, JAX with autotuning disabled led fresh time and JAX with default tuning led warm time.

| NeXDE tuning | Fresh ratio | Warm ratio | Target ratio |
|---|---:|---:|---:|
| Default | 1.498 | 0.844 | 1.524 |
| Disabled | 0.886 | 1.057 | 0.882 |
| Fit loop only | 1.504 | 0.859 | 1.531 |

Using default tuning on the fit loop alone reduced median setup time by 0.7% against the NeXDE default, with 0.5% more fresh time and 0.7% more warm time. Disabling tuning throughout used 11.4% less fresh time than compiled JAX and 5.7% more warm time. The default NeXDE policy used 15.6% less warm time on this single seed. The earlier two-seed result was 12.6%.

| Workload | Fit-loop tuning fresh / warm ratio | NeXDE / JAX final loss | NeXDE / JAX held-out L2 |
|---|---:|---:|---:|
| Caputo fractional ODE | 1.630 / 0.898 | 1.803220e-6 / 1.803205e-6 | 0.129% / 0.129% |
| Condition bundle | 1.462 / 0.848 | 7.850506e-4 / 7.850513e-4 | 1.409% / 1.409% |
| Inverse field | 1.547 / 0.869 | 0.009591216 / 0.009591225 | 1.173% / 1.173% |
| Index-one DAE | 1.405 / 0.810 | 5.123575e-5 / 5.123566e-5 | 0.571% / 0.571% |

The loss and error columns use the fastest fresh JAX control. The raw records include the times and losses for every policy, time to the common target, and host and device memory.

## Reproduce

Install the dev33 Linux wheel with the SHA-256 and dependencies recorded in the trials. In a disposable checkout, reconstruct `coordinate_confirm.py` using the first-layer benchmark instructions. Apply the fit-autotuning patch to `compile_budget_probe.py` and rename the result to `hybrid_probe.py`. [First-layer runner](coordinate.md#reproduce) · [Runner patch](fit-autotuning-source.patch) · [Checksums](fit-autotuning.SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
probe=benchmarks/experimental/cuda-xla-state
git apply --unidiff-zero "$probe/fit-autotuning-source.patch"
mv "$probe/compile_budget_probe.py" "$probe/hybrid_probe.py"
PYTHONPATH="benchmarks:$probe" python "$probe/hybrid_probe.py" --wheel "$WHEEL" > fit-autotuning.jsonl
```
