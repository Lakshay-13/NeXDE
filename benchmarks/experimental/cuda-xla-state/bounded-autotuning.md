# Bounded GPU autotuning at 1,500 Adam updates

Four low-order PINNs ran at seeds 108359 and 108367 on the RTX PRO 5000 Blackwell. Each trial used the same float32 data, parameters, and schedule within its pair. NeXDE's experimental CUDA XLA loop ran with default autotuning, disabled autotuning, and a limit of four candidate solutions per autotuning search. Compiled JAX had the same options and a separate default command-buffer configuration. All 56 trials reported 1,500 Adam updates. All 96 NeXDE–JAX pairs passed the initial objective and gradient, final common-loss, and held-out field and coefficient checks. The largest absolute same-seed final loss difference was 1.36%, on the condition bundle. [All times, losses, errors, and memory](bounded-autotuning.jsonl) · [Frozen work and qualification rules](coordinate-confirmation.md)

For all eight workload-seed pairs, compiled JAX with autotuning disabled led the fresh and target clocks. JAX with default compiler options led warm fitting. Fresh ratios include the entire process, including compilation and validation. The upper ratio is a one-sided 95% bound. The 15% improvement gate requires it to be at most 0.85.

| NeXDE tuning | Fresh ratio / upper | Warm ratio / upper | Target ratio / upper |
|---|---:|---:|---:|
| Default | 1.479 / 1.503 | 0.874 / 0.878 | 1.506 / 1.532 |
| Disabled | 0.860 / 0.869 | 1.122 / 1.131 | 0.856 / 0.865 |
| At most four solutions | 1.455 / 1.489 | 0.877 / 0.883 | 1.483 / 1.517 |

Against NeXDE's own default, the four-solution configuration reduced median setup by 1.1% and fresh time by 2.6%, with essentially the same warm time. Disabling autotuning reduced setup by 58.9% and fresh time by 43.7%, while increasing warm time by 24.1%. Against JAX, disabling autotuning used 14.0% less fresh time. Default tuning used 12.6% less warm time. All three policies missed the 15% gate. [Earlier one-seed autotuning screen](compile-budget.md)

### Workload results

Ratios are medians across two paired seeds. The loss entries are the final common objectives after update 1,500. The loss and field rows show the NeXDE run with autotuning disabled followed by the fastest fresh JAX control. The raw records give all policies' losses, per-seed times and references, coefficient errors, and peak host and device memory.

| Problem | Default fresh / warm | Disabled fresh / warm | Four solutions fresh / warm | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| Caputo fractional ODE | 1.775 / 0.929 | 1.006 / 0.993 | 1.719 / 0.911 | 4.124493e-6 / 4.124503e-6 | 0.200% / 0.200% |
| Condition bundle | 1.486 / 0.848 | 0.814 / 0.921 | 1.424 / 0.856 | 3.871879e-4 / 3.849407e-4 | 1.201% / 1.198% |
| Inverse field | 1.474 / 0.894 | 0.830 / 1.234 | 1.484 / 0.889 | 0.010704831 / 0.010704846 | 1.235% / 1.235% |
| Index-one DAE | 1.406 / 0.828 | 0.899 / 1.240 | 1.388 / 0.830 | 4.830856e-5 / 4.830856e-5 | 0.453% / 0.453% |

Median peak host RSS was 1,302.2 MiB with NeXDE autotuning disabled and 1,300.1 MiB for the fastest fresh JAX controls. Median peak device allocation was 128.5 MiB and 128.2 MiB respectively. [Raw counters](bounded-autotuning.jsonl)

The next replay kept default autotuning for the fit loop and disabled it on other explicitly compiled programs. That policy changed median setup by less than 1% relative to default tuning. [Fit-loop tuning and paired loss](fit-autotuning.md)

## Reproduce

Install the pinned dev31 wheel and dependency versions from the raw records. Start with the measured benchmark sources at Git commit `2c0c351` in a disposable checkout. Reconstruct `coordinate_confirm.py`, then copy the bounded-autotuning patch to that checkout. The reconstructed runner's SHA-256 should match the `bounded_probe.py` entry in the raw metadata. [First-layer reduction reconstruction](coordinate.md#reproduce) · [Runner patch](bounded-autotuning-source.patch) · [Checksums](bounded-autotuning.SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
probe=benchmarks/experimental/cuda-xla-state
git apply --unidiff-zero "$probe/bounded-autotuning-source.patch"
mv "$probe/compile_budget_probe.py" "$probe/bounded_probe.py"
PYTHONPATH="benchmarks:$probe" python "$probe/bounded_probe.py" --wheel "$WHEEL" > bounded-autotuning.jsonl
```
