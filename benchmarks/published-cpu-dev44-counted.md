# NeXDE dev44 against seven released PINN libraries

Both equations ran on Apple M3 Max CPU with seed 80317 and 1,500 observed Adam updates. The float64 network, initialization, points, optimizer schedule and normalized objective matched within each pair. NeXDE used less fresh and warm time in all 14 pairs. Every comparison passed the final common-loss and independently held-out accuracy checks. The largest absolute relative final-loss difference was 0.198%. [Frozen direct comparison](nexde-protocol.md#frozen-direct-comparison) · [Raw runs, scores, and checksums](data/published-dev44-counted/)

Each timing, loss and error cell gives NeXDE and the named library in order. Python competitors ran in paired environments with identical package versions in each arm. TorchPhysics used NumPy 1.26.4 linked to OpenBLAS and the NeXDE CPU path called Accelerate for eligible products. The NeuralPDE.jl fresh clock pays for startup, symbolic lowering, and Enzyme compilation. [Earlier dev40 comparison](published-cpu-dev40-counted.md) · [Previous TorchPhysics replay](experimental/apple-cpu-blas/README.md#torchphysics-on-the-shared-numpy-126-environment)

## 2D Poisson with 1,024 interior points

| Published library | Fresh s | Warm s | Fresh / warm change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 1.189 / 7.146 | 1.060 / 2.947 | −83.4% / −64.0% | 0.0230307236 / 0.0230426459 | 1.552% / 1.553% |
| NeuroDiffEq 0.7.0 | 1.187 / 6.281 | 1.060 / 3.146 | −81.1% / −66.3% | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| PINA 0.3.2.post2611 | 1.218 / 5.722 | 1.068 / 3.387 | −78.7% / −68.5% | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| TorchPhysics 1.1.2 | 1.301 / 8.885 | 1.146 / 2.959 | −85.4% / −61.3% | 0.0230075735 / 0.0230195358 | 1.551% / 1.551% |
| PhysicsNeMo 2.3.0 | 1.211 / 4.949 | 1.062 / 2.879 | −75.5% / −63.1% | 0.0230307236 / 0.0230188438 | 1.552% / 1.551% |
| PINNx 0.0.4 | 1.190 / 5.516 | 1.063 / 1.891 | −78.4% / −43.8% | 0.0230307236 / 0.0230625102 | 1.552% / 1.554% |
| NeuralPDE.jl 7.5.0 | 1.186 / 96.622 | 1.060 / 11.147 | −98.8% / −90.5% | 0.0230307236 / 0.0230345677 | 1.552% / 1.552% |

## 1D heat with 4,096 interior points

| Published library | Fresh s | Warm s | Fresh / warm change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3.133 / 10.282 | 2.937 / 6.802 | −69.5% / −56.8% | 0.00451860935 / 0.00451860918 | 1.200% / 1.200% |
| NeuroDiffEq 0.7.0 | 3.134 / 10.591 | 2.938 / 7.383 | −70.4% / −60.2% | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| PINA 0.3.2.post2611 | 3.169 / 9.173 | 2.952 / 7.567 | −65.5% / −61.0% | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| TorchPhysics 1.1.2 | 3.251 / 11.508 | 3.022 / 6.926 | −71.7% / −56.4% | 0.0045186083 / 0.00451861032 | 1.200% / 1.200% |
| PhysicsNeMo 2.3.0 | 3.154 / 9.642 | 2.935 / 8.103 | −67.3% / −63.8% | 0.00451860935 / 0.00451860803 | 1.200% / 1.200% |
| PINNx 0.0.4 | 3.137 / 6.774 | 2.939 / 3.479 | −53.7% / −15.5% | 0.00451860935 / 0.00451860897 | 1.200% / 1.200% |
| NeuralPDE.jl 7.5.0 | 3.145 / 104.261 | 2.944 / 31.606 | −97.0% / −90.7% | 0.00451860935 / 0.00451860877 | 1.200% / 1.200% |

## Reproduce

Install the NeXDE wheel from the measured source commit in the environment containing the pinned competitor. Each raw record includes the environment, wheel digest, benchmark source hashes, measured clocks, errors and peak memory. Pass the recorded Julia environment and version to the Julia adapter. [Measured source](https://github.com/Lakshay-13/NeXDE/commit/6cb2aebd450b957cebe3223b774f1917abbf4cd9) · [Apple verification](data/representative-dev44-cpu/verification.json)

```sh
python benchmarks/compare_nexde.py --device cpu --library deepxde --seed 80317 --wheel "$NEXDE_WHEEL"
python benchmarks/compare_neuralpde.py --julia "$JULIA" --project benchmarks/neuralpde-env \
  --seed 80317 --wheel "$NEXDE_WHEEL"
```
