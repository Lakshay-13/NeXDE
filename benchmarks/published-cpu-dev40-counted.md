# NeXDE dev40 against seven released PINN libraries

The installed dev40 wheel was compared against seven released libraries on Apple M3 Max CPU. The Poisson and heat workloads used seed 80317 and exactly 1,500 observed Adam updates per solver. Data, initialization, network structure, precision, objective weights, and the learning-rate schedule matched within each pair. The final common loss and an independent reference grid determine pair qualification. [Frozen protocol](nexde-protocol.md#frozen-direct-comparison) · [Raw trials and checksums](data/published-dev40-counted/)

All 14 pairs qualified. NeXDE used less fresh time in every pair and less warm time in 13. TorchPhysics used 6.794 seconds for the warm 4,096-point heat fit, compared with 6.973 seconds for NeXDE. The largest absolute same-seed loss difference was 0.198%. Times, losses, and errors put NeXDE first. [Earlier same-seed replay](published-cpu-dev33-counted.md) · [Three-seed replay](published-cpu-dev8.md)

## 2D Poisson with 1,024 interior points

| Published library | Fresh s | Warm s | Fresh / warm change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 1.547 / 9.794 | 1.404 / 2.948 | −84.2% / −52.4% | 0.0230307236 / 0.0230426459 | 1.552% / 1.553% |
| NeuroDiffEq 0.7.0 | 1.571 / 7.392 | 1.431 / 3.151 | −78.7% / −54.6% | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| PINA 0.3.2.post2611 | 1.576 / 5.787 | 1.413 / 3.397 | −72.8% / −58.4% | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| TorchPhysics 1.1.2 | 2.851 / 8.985 | 2.636 / 2.952 | −68.3% / −10.7% | 0.0230148763 / 0.0230195358 | 1.551% / 1.551% |
| PhysicsNeMo 2.3.0 | 1.569 / 4.967 | 1.406 / 2.878 | −68.4% / −51.1% | 0.0230307236 / 0.0230188438 | 1.552% / 1.551% |
| PINNx 0.0.4 | 1.544 / 7.278 | 1.404 / 1.900 | −78.8% / −26.1% | 0.0230307236 / 0.0230625102 | 1.552% / 1.554% |
| NeuralPDE.jl 7.5.0 | 1.562 / 96.640 | 1.422 / 11.079 | −98.4% / −87.2% | 0.0230307236 / 0.0230345677 | 1.552% / 1.552% |

## 1D heat with 4,096 interior points

| Published library | Fresh s | Warm s | Fresh / warm change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3.129 / 11.546 | 2.933 / 6.773 | −72.9% / −56.7% | 0.00451860935 / 0.00451860918 | 1.200% / 1.200% |
| NeuroDiffEq 0.7.0 | 3.132 / 11.707 | 2.933 / 7.382 | −73.2% / −60.3% | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| PINA 0.3.2.post2611 | 3.168 / 9.144 | 2.949 / 7.561 | −65.4% / −61.0% | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| TorchPhysics 1.1.2 | 7.336 / 11.467 | 6.973 / 6.794 | −36.0% / **+2.6%** | 0.00451860734 / 0.00451861032 | 1.200% / 1.200% |
| PhysicsNeMo 2.3.0 | 3.154 / 9.614 | 2.935 / 8.084 | −67.2% / −63.7% | 0.00451860935 / 0.00451860803 | 1.200% / 1.200% |
| PINNx 0.0.4 | 3.133 / 8.152 | 2.936 / 3.484 | −61.6% / −15.7% | 0.00451860935 / 0.00451860897 | 1.200% / 1.200% |
| NeuralPDE.jl 7.5.0 | 3.128 / 105.382 | 2.929 / 32.403 | −97.0% / −91.0% | 0.00451860935 / 0.00451860877 | 1.200% / 1.200% |

## Reproduce

Use the wheel and dependency versions in the raw records. The six Python controls use the frozen direct comparison driver. The Julia control uses the locked NeuralPDE environment. The original launch procedure also records thread settings. [Reproduction commands](published-cpu-dev33-counted.md#reproduce) · [Python driver](compare_nexde.py) · [Julia driver](compare_neuralpde.py)

## NumPy and BLAS on the warm heat fit

An isolated check replayed the heat workload twice in each environment with the same dev40 wheel, Python 3.11.15, one CPU thread, seed 80317, and exactly 1,500 updates. Median NeXDE warm time was 7.012 seconds with NumPy 1.26.4 using OpenBLAS and 2.947 seconds with NumPy 2.4.6 using Accelerate. Final losses were 0.00451860734 and 0.00451860935 respectively. These timings reflect both the NumPy version and its linked BLAS. The TorchPhysics rows above retain the shared NumPy 1.26.4 environment. [All four diagnostic runs](data/published-dev40-counted/numpy-blas-diagnostic.jsonl)

The installed dev42 wheel addresses that warm-time miss in the shared NumPy 1.26.4 environment. At the same seed and 1,500 observed updates, NeXDE took 3.063 seconds warm and TorchPhysics took 6.799 seconds. Heat final losses were 0.00451860830 and 0.00451861032. [Dev42 replay and all loss checks](experimental/apple-cpu-blas/README.md#torchphysics-on-the-shared-numpy-126-environment)

Run the frozen `heat1d-large` NeXDE worker in the two pinned environments. Use the same thread settings as the published-library replay.

```sh
started=$(python -c 'from time import perf_counter; print(perf_counter())')
python benchmarks/compare_nexde.py --worker --device cpu --case heat1d-large \
  --seed 80317 --method nexde --gradient heat.npy --started "$started"
```
