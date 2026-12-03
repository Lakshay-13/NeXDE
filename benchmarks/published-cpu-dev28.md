# NeXDE dev28 published-library replay

The Apple M3 Max replay uses the middle seed from the frozen three-seed suite, 80317, for both PDEs and all seven libraries. Each pair used identical initial weights, models, points, float64 precision, and 1,500 Adam updates. The raw records confirm that both optimizers completed all 1,500 updates. All 14 of 14 pairs passed the per-seed common-loss and held-out accuracy gates. The original three-seed comparison gives the broader estimates. [Frozen protocol](nexde-protocol.md#frozen-direct-comparison) · [Three-seed published comparison](published-cpu-dev8.md)

Times and losses are NeXDE / the named library. A negative change means NeXDE used less time. Fresh time includes setup, compilation, fitting, and validation.

## 2D Poisson with 1,024 interior points

| Published library | Fresh time, s | Warm fit, s | Fresh / warm change | Final common loss |
|---|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 1.552 / 9.044 | 1.413 / 2.955 | -82.8% / -52.2% | 0.0230307236 / 0.0230426459 |
| NeuroDiffEq 0.7.0 | 1.553 / 7.397 | 1.414 / 3.136 | -79.0% / -54.9% | 0.0230307236 / 0.0230763458 |
| PINA 0.3.2.post2611 | 1.569 / 5.790 | 1.406 / 3.405 | -72.9% / -58.7% | 0.0230307236 / 0.0230763458 |
| TorchPhysics 1.1.2 | 2.829 / 8.982 | 2.619 / 2.964 | -68.5% / -11.6% | 0.0230148763 / 0.0230195358 |
| PhysicsNeMo 2.3.0 | 1.584 / 5.017 | 1.420 / 2.885 | -68.4% / -50.8% | 0.0230307236 / 0.0230188438 |
| PINNx 0.0.4 | 1.557 / 6.760 | 1.417 / 1.909 | -77.0% / -25.8% | 0.0230307236 / 0.0230625102 |
| NeuralPDE.jl 7.5.0 | 1.549 / 96.779 | 1.410 / 11.344 | -98.4% / -87.6% | 0.0230307236 / 0.0230345677 |

## 1D heat with 4,096 interior points

| Published library | Fresh time, s | Warm fit, s | Fresh / warm change | Final common loss |
|---|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3.203 / 11.994 | 2.995 / 7.181 | -73.3% / -58.3% | 0.00451860935 / 0.00451860918 |
| NeuroDiffEq 0.7.0 | 3.133 / 11.709 | 2.937 / 7.373 | -73.2% / -60.2% | 0.00451860935 / 0.00451861052 |
| PINA 0.3.2.post2611 | 3.160 / 9.159 | 2.944 / 7.566 | -65.5% / -61.1% | 0.00451860935 / 0.00451861052 |
| TorchPhysics 1.1.2 | 7.397 / 11.341 | 7.029 / 6.796 | -34.8% / +3.4% | 0.00451860734 / 0.00451861032 |
| PhysicsNeMo 2.3.0 | 3.176 / 9.621 | 2.959 / 8.071 | -67.0% / -63.3% | 0.00451860935 / 0.00451860803 |
| PINNx 0.0.4 | 3.131 / 8.136 | 2.933 / 3.483 | -61.5% / -15.8% | 0.00451860935 / 0.00451860897 |
| NeuralPDE.jl 7.5.0 | 3.128 / 104.396 | 2.929 / 31.508 | -97.0% / -90.7% | 0.00451860935 / 0.00451860877 |

NeXDE used less fresh time on all 14 pairs. The 4,096-point heat run used 3.4% more warm time than TorchPhysics. The largest absolute same-seed relative difference in final loss was 0.198%. The raw rows show each held-out error, time to target, memory peak, and verified wheel.

## Reproduce

Use the listed comparator version and matching dependency versions from its raw metadata. The TorchPhysics pair uses NumPy 1.26.4 on both arms. For each Python control, use its key from [the frozen roster](nexde_compare.json).

```sh
python benchmarks/compare_nexde.py --device cpu --seed 80317 --library deepxde --wheel "$WHEEL"
python benchmarks/compare_neuralpde.py --julia julia --project benchmarks/neuralpde-env \
  --seed 80317 --wheel "$WHEEL"
```

[DeepXDE 1.15.1](data/published-dev28/deepxde.jsonl) · [NeuroDiffEq 0.7.0](data/published-dev28/neurodiffeq.jsonl) · [PINA 0.3.2.post2611](data/published-dev28/pina.jsonl) · [TorchPhysics 1.1.2](data/published-dev28/torchphysics.jsonl) · [PhysicsNeMo 2.3.0](data/published-dev28/physicsnemo.jsonl) · [PINNx 0.0.4](data/published-dev28/pinnx.jsonl) · [NeuralPDE.jl 7.5.0](data/published-dev28/neuralpde.jsonl) · [Raw checksums](data/published-dev28/SHA256SUMS)
