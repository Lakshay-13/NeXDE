# CPU activation stencils

On the native CPU route, NeXDE propagates first and second coordinate derivatives through a general scalar activation using its pointwise derivatives. The reverse pass reads up to the third scalar derivative. The C++ extension uses the same tiled stencil as the tanh path and consumes the precomputed derivatives. Installations without the extension use a NumPy implementation of the same formulas. [Derivative implementation](../../../src/nexde/jets.py) · [C++ stencil](../../../src/nexde/_cpu_jets.cpp)

## Paired wheel replay

The replay uses a 4,096-point periodic two-field PDE with mixed second derivatives and sine and GELU hidden layers. Both installed wheels use the same float64 initial parameters, points, common loss, and 1,000 Adam updates. Accuracy comes from analytic field values at 1,024 separate points, with a 2.5% relative L2 target for each field. The conditions already enforce periodicity through the input features. [Frozen workload and gates](../activations/protocol.json)

Each process runs in isolation with one BLAS thread. Fresh time includes imports, setup, fitting and validation. Warm time excludes the first block of 50 updates. The target clock checks the fields every 100 updates. The table gives medians of the three runs and pairs, with a negative timing change indicating less time for the new wheel.

| Host | Version | Fresh s | Warm s | Target s | Final common loss | Field u / v L2 | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Apple M3 Max | 0.9.4.dev7 | 9.539 | 8.954 | 1.993 | `9.7469e-5` | 0.108% / 0.216% | 140.9 |
| Apple M3 Max | 0.9.4.dev8 | 7.343 | 6.878 | 1.557 | `9.7469e-5` | 0.108% / 0.216% | 118.0 |
| Intel Xeon w7-2475X | 0.9.4.dev7 | 39.040 | 36.867 | 8.011 | `9.7469e-5` | 0.108% / 0.216% | 114.2 |
| Intel Xeon w7-2475X | 0.9.4.dev8 | 31.202 | 29.471 | 6.296 | `9.7469e-5` | 0.108% / 0.216% | 104.1 |

| Host | Fresh change | Warm change | Target change |
|---|---:|---:|---:|
| Apple M3 Max | −23.1% | −23.3% | −21.9% |
| Intel Xeon w7-2475X | −19.7% | −19.7% | −21.4% |

All six pairs reached the target at 200 updates. The largest relative change in the initial parameter gradient was `8.62e-17`. The largest absolute change in final per-field relative error was `1.26e-16`. [Apple runs](apple-paired.jsonl) · [Linux runs](linux-paired.jsonl)

The first NumPy-only implementation used 9.5% less paired fresh time than dev7 on Linux over 1,000 updates. Its 200-update development screen showed 13.4% less time. The replay records and patch are retained to distinguish that contribution from the native stencil. [Full NumPy-only trial](numpy-only-linux.jsonl) · [Development screen](numpy-only-pilot.jsonl) · [Prototype patch](numpy-only.patch)

## Published and compiled controls

All 24 pairs passed the fixed-work and time-to-target checks against DeepXDE 1.15.1 and compiled JAX 0.10.2. Both fields finished at median relative errors of 0.108% and 0.216% in every configuration. The table gives absolute medians from this separate run. [Apple records](apple-controls.jsonl) · [Linux records](linux-controls.jsonl)

| Host | Solver | Fresh s | Warm s | Target s | Final common loss | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU | NeXDE native | 7.260 | 6.786 | 1.540 | 9.7469e-5 | 118.5 |
| Apple CPU | NeXDE CPU-XLA | 4.974 | 3.519 | 2.003 | 9.7469e-5 | 330.5 |
| Apple CPU | Compiled JAX Hessian | 8.247 | 6.692 | 2.570 | 9.7469e-5 | 411.6 |
| Apple CPU | DeepXDE PyTorch | 31.240 | 27.845 | 7.853 | 9.7469e-5 | 695.9 |
| Linux CPU | NeXDE native | 31.510 | 29.745 | 6.448 | 9.7469e-5 | 105.3 |
| Linux CPU | NeXDE CPU-XLA | 8.338 | 5.604 | 3.627 | 9.7469e-5 | 985.1 |
| Linux CPU | Compiled JAX Hessian | 14.101 | 11.301 | 4.566 | 9.7469e-5 | 1,111.7 |
| Linux CPU | DeepXDE PyTorch | 59.616 | 54.102 | 13.976 | 9.7469e-5 | 1,044.0 |

CPU-XLA used 41.4% less paired fresh time on Apple CPU and 40.9% less on Linux CPU than compiled JAX. The native route used 12.4% less fresh time on Apple CPU and 122.4% more on Linux CPU. The native route's warm time exceeded compiled JAX on both hosts, by 1.4% and 163.2% respectively. [Frozen pair and clock rules](../activations/README.md#method)

## Installed-wheel checks

The full test suites passed on Apple silicon (351 passed, 73 skipped) and Linux (375 passed, 49 skipped). The activation tests compared independent PyTorch derivatives and parameter gradients at first, second, and fourth order. They also checked the native stencil against the NumPy fallback on sparse mixed partials in float32 and float64. The packaged periodic PDE ran through the public solver on the hardware routes available to each suite. [Test source](../../../tests/test_activations.py)

The public repeat verifier reproduced the serial predictions exactly with two workers on Apple CPU, Metal, Linux CPU, PyTorch CUDA, CUDA MLX, and CUDA XLA. The single-process PDE example also passed its independent field checks on those routes. [Apple routes](apple-routes.jsonl) · [Linux and NVIDIA routes](linux-routes.jsonl) · [Repeat verifier](../activations/verify.py)

## Reproduce

Use the installed wheels from the same host and matching dependencies. The replay validates the contents of each wheel against its installed package and starts the two arms in separate processes. For the NumPy-only prototype, apply `numpy-only.patch` to commit `ee2716d` and build its wheel. [Wheel-pair replay](replay.py)

```sh
python benchmarks/experimental/cpu-activation-stencil/replay.py \
  --driver benchmarks/experimental/activations/replay.py --steps 1000 \
  --release "$RELEASE_PYTHON" "$RELEASE_WHEEL" \
  --candidate "$CANDIDATE_PYTHON" "$CANDIDATE_WHEEL"

"$CANDIDATE_PYTHON" benchmarks/experimental/activations/replay.py \
  --device cpu --wheel "$CANDIDATE_WHEEL"
```

The raw files identify the measured wheels and benchmark inputs. [File checksums](SHA256SUMS)
