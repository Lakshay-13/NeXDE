# NeXDE dev47 against seven released PINN libraries

The installed dev47 wheel ran Poisson and transient heat on Apple M3 Max CPU. In each pair, both libraries applied 1,500 observed full-batch float64 Adam updates with the same seed, model, data, initial weights, and learning-rate schedule. All 42 comparisons passed the independent held-out accuracy and common final-loss checks. NeXDE used less fresh and warm time in every pair. The largest absolute difference in final common loss was 0.198%. [Timed and counted protocol](nexde-protocol.md#frozen-direct-comparison) · [Raw results and per-seed scores](data/published-dev47-three-seed/)

The time, loss, and error cells give NeXDE's median followed by the comparator's median. Time changes use the three same-seed ratios. Fresh time includes process startup, preparation, compilation, fitting and final validation. Warm time sums synchronized fitting blocks after the first. The NeuralPDE.jl fresh time includes Julia startup, symbolic lowering, and Enzyme compilation.

## 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| PINA 0.3.2.post2611 | 3/3 | 1.292 / 5.236 | 1.089 / 3.625 | −75.1% / −70.0% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| DeepXDE 1.15.1 | 3/3 | 1.299 / 6.921 | 1.146 / 3.140 | −81.7% / −64.3% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.247 / 6.529 | 1.099 / 3.255 | −81.2% / −66.5% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.362 / 8.208 | 1.193 / 3.148 | −83.4% / −63.1% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.298 / 4.592 | 1.126 / 3.068 | −73.0% / −63.6% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.289 / 6.010 | 1.138 / 2.036 | −78.5% / −43.8% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.274 / 99.068 | 1.102 / 11.552 | −98.8% / −90.5% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

## 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| PINA 0.3.2.post2611 | 3/3 | 3.295 / 9.632 | 3.072 / 7.950 | −66.1% / −61.7% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| DeepXDE 1.15.1 | 3/3 | 3.309 / 11.228 | 3.104 / 7.236 | −69.8% / −56.9% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.419 / 11.715 | 3.169 / 7.994 | −70.8% / −60.3% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.482 / 12.504 | 3.229 / 7.429 | −72.0% / −56.7% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.374 / 10.477 | 3.126 / 8.760 | −67.6% / −63.9% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.566 / 7.794 | 3.340 / 3.879 | −52.9% / −10.7% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 3.361 / 110.418 | 3.128 / 32.525 | −96.9% / −90.5% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |


## Reproduce

Use the package versions and exact wheel hashes listed in the raw files. PINA, TorchPhysics, and PhysicsNeMo use Python 3.11 in the recorded runs. The other comparisons use Python 3.13. [Frozen replay plan](data/published-dev47-three-seed/PLAN.md)

```sh
python benchmarks/compare_nexde.py --device cpu --library deepxde --timeout 240 --wheel "$DEV47_WHEEL" > deepxde.jsonl
python benchmarks/compare_neuralpde.py --julia "$JULIA" --project benchmarks/neuralpde-env --timeout 420 --wheel "$DEV47_WHEEL" > neuralpde.jsonl
python benchmarks/summarize_nexde.py --markdown benchmarks/data/published-dev47-three-seed/*.jsonl
```
