# CUDA XLA first-layer gradient reduction

Nsight Systems 2025.3.2 traced one synchronized 50-update block after 150 Adam updates on the RTX PRO 5000 Blackwell. The NeXDE dynamic loop and the independent JAX solver used the same command-buffer settings and seed 108311. The trace recorded more kernels for NeXDE on Caputo and the condition bundle. Beam had fewer kernels in this trace, even though it had lagged the fastest warm comparator in the earlier confirmation. The trace guides the optimization. The speed table uses separate uninstrumented measurements. [Trace counts and durations](warm-profile-summary.json) · [Earlier confirmation](confirmation.md)

| Workload | NeXDE kernels | JAX kernels | NeXDE GPU span ms | JAX GPU span ms |
|---|---:|---:|---:|---:|
| Clamped beam | 1,102 | 1,152 | 3.68 | 3.91 |
| Caputo fractional ODE | 1,252 | 1,052 | 4.40 | 3.99 |
| Condition bundle | 1,402 | 1,302 | 5.01 | 4.47 |
| 2D Poisson, 8,192 points | 1,702 | 2,002 | 9.29 | 12.47 |

The candidate packs the first affine layer's weight products, bias terms, and coordinate-derivative contributions into one reduction over point rows. The value and derivative contributions are summed separately before they are added together. Its applied change is confined to affine layers fed by at most four coordinate columns.

## Development screen

All 30 trials completed 1,500 Adam updates at seed 108319 in float32 on the installed 0.9.4.dev31 wheel. The candidate passed the common-loss and independent accuracy gates against both compiled JAX controls on all six problems. The largest final loss difference from either JAX control was 0.396%, on heat at 8,192 points. A Linux wheel build briefly shared the host during this screen. [Raw times, losses and held-out errors](coordinate-development.jsonl)

The two pairs of timing columns show the candidate divided by the dynamic loop with the original reduction, and by the fastest compiled JAX control for each clock. Losses use the common objective at update 1,500.

| Workload | Fresh vs dynamic | Warm vs dynamic | Fresh vs JAX | Warm vs JAX | Candidate / dynamic final loss |
|---|---:|---:|---:|---:|---:|
| Clamped beam | 1.098 | 1.030 | 0.893 | 1.038 | 0.000007302636 / 0.000007302633 |
| Caputo fractional ODE | 0.963 | 0.709 | 0.921 | 0.873 | 0.000009575925 / 0.000009575908 |
| Condition bundle | 0.848 | 0.665 | 0.802 | 0.850 | 0.0009575688 / 0.0009575688 |
| 2D Poisson, 8,192 points | 0.996 | 0.990 | 0.712 | 0.743 | 0.02141994 / 0.02141994 |
| Heat, 8,192 points | 1.009 | 1.022 | 0.854 | 0.816 | 0.004253245 / 0.004253245 |
| Index-one DAE | 1.015 | 1.005 | 0.999 | 0.838 | 0.00001562859 / 0.00001562858 |

Warm training used 29.1% less time for Caputo and 33.5% less for the condition bundle against the original dynamic loop. Across the six cases, the candidate used 12.7% less fresh time and 15.6% less warm time than the fastest compiled JAX control at the paired median. The single-seed screen motivates a separate confirmation on low-order workloads. The candidate remains a benchmark prototype.

The isolated follow-up completed 48 trials across four workloads. All 12 pairs qualified. The median gain against the fastest compiled JAX control was 6.3% on total time and 12.8% on warm fitting. Both clocks fell below the 15% advance threshold. [Frozen confirmation](coordinate-confirmation.md)

## Reproduce

Install the dev31 wheel and dependency versions recorded in the JSONL metadata. Use a single idle NVIDIA GPU. The profiler command captures updates 151 through 200. Run it once per case and method, with `xla-dynamic-capture` or `jax-jet-ad-cuda-capture` as the method. [Nsight Systems CUDA graph tracing](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NEXDE_PROFILE_CUDART=/path/to/libcudart.so.13
probe=benchmarks/experimental/cuda-xla-state
export PYTHONPATH="benchmarks:$probe"
started=$(python -c 'from time import perf_counter; print(perf_counter())')
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o beam \
  python "$probe/profile_warm.py" --worker --device cuda --case clamped-beam \
  --seed 108311 --method xla-dynamic-capture --dev-steps 250 --started "$started" --gradient beam.npy
python "$probe/coordinate_probe.py" --capture --wheel "$WHEEL" > coordinate-development.jsonl
```

The frozen follow-up uses three new seeds, four low-order cases, the earlier dynamic loop and both JAX controls. The candidate uses the shared reduction on layers fed by at most four coordinate columns with derivative order at most one. Apply [the source patch](coordinate-confirm-source.patch) to a disposable checkout with `git apply --unidiff-zero` and rename the patched runner to `coordinate_confirm.py`. The adjacent plan records the fixed update count, seeds and qualifying rules. [Frozen settings](coordinate-confirm-plan.json) · [Checksums](coordinate.SHA256SUMS)

```sh
python "$probe/coordinate_confirm.py" --capture --frozen \
  --case caputo --case condition-bundle --case inverse-field \
  --case index1-dae --wheel "$WHEEL" > coordinate-confirmation.jsonl
python "$probe/score_coordinate.py" coordinate-confirmation.jsonl --markdown
```
