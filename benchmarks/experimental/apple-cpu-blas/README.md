# Apple CPU dense-product acceleration

NeXDE dev42 uses Apple Accelerate for sufficiently large, contiguous float32 and float64 dense products when NumPy is linked to OpenBLAS. The native extension enables the routine on Apple silicon with macOS 13.3 or newer. Training uses it for the forward and reverse products in the existing analytic derivative plan. [Implementation](../../../src/nexde/_cpu_jets.cpp) · [Apple BLAS](https://developer.apple.com/documentation/accelerate/blas-library)

## Why the legacy environment was slower

With NumPy 1.26.4, the profiled hidden-layer product with 20,480 rows and width 32 took 929 µs through NumPy and 157 µs through Accelerate. The corresponding hidden adjoint and weight-gradient products fell from 928 to 173 µs and from 917 to 153 µs. NumPy 2.4.6 on this Mac already dispatched those products to Accelerate. Diagnostic runs also record the small-coordinate products and scalar output. [NumPy 1.26 measurements](gemm-1.26.4.jsonl) · [NumPy 2 measurements](gemm-2.4.6.jsonl) · [NumPy Accelerate support](https://numpy.org/doc/stable/release/2.0.0-notes.html#macos-accelerate-support-including-the-ilp64)

## Installed wheel comparison

Both wheels completed all 16 trials in each NumPy environment. On NumPy 1.26.4, dev42 used **45.5% less time through final validation** and **44.2% less warm fit time** at the paired median. Every case passed the initial-gradient, final-loss, field and coefficient checks. The largest relative final loss difference was 0.168% on 8,192-point Poisson. On NumPy 2.4.6 the median warm ratio was 1.000 and final losses were identical on all eight cases. [Frozen protocol](PLAN.md) · [NumPy 1.26 trials](replay-1.26.4.jsonl) · [NumPy 2 trials](replay-2.4.6.jsonl)

| Case | Fresh s, dev42 / dev41 | Warm s, dev42 / dev41 | Common loss, dev42 / dev41 | Held-out L2 |
|---|---:|---:|---:|---:|
| 1D Poisson | 1.184 / 2.047 | 1.037 / 1.739 | 4.3355107e-4 / 4.3355128e-4 | 0.010% / 0.010% |
| Heat, 4,096 points | 3.247 / 7.520 | 3.014 / 7.014 | 3.2711527e-3 / 3.2711526e-3 | 0.912% / 0.912% |
| 2D Poisson, 8,192 points | 7.997 / 18.460 | 7.610 / 17.569 | 1.3855003e-2 / 1.3831771e-2 | 0.903% / 0.902% |
| Inverse diffusion | 1.248 / 2.070 | 1.102 / 1.761 | 2.6396663e-3 / 2.6396046e-3 | 0.185% / 0.185% |
| Clamped beam | 1.769 / 3.095 | 1.603 / 2.748 | 8.7005555e-6 / 8.7005555e-6 | 0.036% / 0.036% |
| Condition bundle | 1.214 / 2.371 | 1.069 / 2.049 | 1.384552e-3 / 1.384552e-3 | 2.625% / 2.625% |
| Spherical shell | 2.146 / 4.079 | 1.967 / 3.699 | 3.8714868e-4 / 3.8714868e-4 | 0.341% / 0.341% |
| Index-one DAE | 0.815 / 1.444 | 0.683 / 1.155 | 2.8601139e-5 / 2.8601139e-5 | 0.450% / 0.450% |

## TorchPhysics on the shared NumPy 1.26 environment

At the published seed, both frameworks completed 1,500 observed Adam updates. The dev42 heat fit used **55.0% less warm time** and **71.1% less time through final validation**. The final common loss differed by 0.000045%. [Frozen direct comparison](../../nexde-protocol.md#frozen-direct-comparison) · [Raw TorchPhysics runs](torchphysics.jsonl)

| Case | Fresh s, NeXDE / TorchPhysics | Warm s, NeXDE / TorchPhysics | Common loss, NeXDE / TorchPhysics |
|---|---:|---:|---:|
| 2D Poisson, 1,024 points | 1.610 / 9.062 | 1.447 / 2.981 | 0.0230075735 / 0.0230195358 |
| Heat, 4,096 points | 3.284 / 11.362 | 3.063 / 6.799 | 0.00451860830 / 0.00451861032 |

## Installed verification

The dev42 Apple wheel passed 538 tests. The Python 3.11 and NumPy 1.26 focused run passed 49 tests. The Linux CPU and CUDA-XLA focused run passed 10 tests and skipped 10 Apple-specific checks. Installed examples met their independent accuracy targets on both CPU platforms, Apple Metal and the RTX PRO 5000 Blackwell. Fresh Apple wheel and source installs passed dependency checks. Migration from both legacy packages reproduced the original predictions exactly. [Test counts, errors and artifact hashes](verification.json) · [Benchmark checksums](SHA256SUMS)

## Reproduce

Install the two cp311 wheels in separate environments, with the same NumPy and Python versions in both. Run each NumPy version in turn. The replay records the linked BLAS provider, wheel hashes and normalized losses. [Replay driver](replay.py)

```sh
"$DEV42_PYTHON" benchmarks/experimental/apple-cpu-blas/replay.py --wheel "$DEV42_WHEEL" \
  --reference-python "$DEV41_PYTHON" --reference-wheel "$DEV41_WHEEL"
"$TORCHPHYSICS_PYTHON" benchmarks/compare_nexde.py --device cpu --library torchphysics \
  --wheel "$DEV42_WHEEL" --seed 80317
```

Run the GEMM diagnostic once in each NumPy environment with `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. The cProfile diagnostic uses the installed CPU fit and measures stock dev40 for operator attribution. [GEMM diagnostic](gemm_probe.py) · [Fit profiler](cpu_profile.py)
