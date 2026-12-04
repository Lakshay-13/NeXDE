# NeXDE dev52 against seven released PINN libraries

The installed NeXDE 0.9.4.dev52 preview ran two PDEs against seven released libraries on an Apple M3 Max CPU. Each pair shares float64 starting weights, model, seed, samples, and learning rates. Every measured arm reports the observed count for 1,500 full-batch Adam updates. The timing, loss, and error cells below show the NeXDE median followed by the comparator median. Time changes are medians of same-seed ratios. 42 of 42 planned pairs passed the final-loss and held-out accuracy checks. NeXDE used less fresh and warm time in 42 of those pairs. The largest absolute same-seed final-loss difference was 0.198%. Paired median warm-time reductions ranged from 40.3% to 90.2%. [Frozen plan and per-seed scores](data/published-dev52-three-seed/)

## 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Fresh s | Warm fit s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 1.255 / 6.910 | 1.109 / 3.180 | −81.8% / −65.1% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.250 / 6.738 | 1.102 / 3.416 | −81.3% / −67.0% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| PINA 0.3.2.post2611 | 3/3 | 1.248 / 4.914 | 1.095 / 3.461 | −75.0% / −68.5% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.399 / 8.820 | 1.217 / 3.427 | −84.1% / −64.2% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.374 / 5.247 | 1.185 / 3.450 | −73.8% / −65.3% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.305 / 6.878 | 1.145 / 2.577 | −80.4% / −56.0% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.420 / 108.833 | 1.248 / 12.739 | −98.7% / −90.2% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

## 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Fresh s | Warm fit s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 3.378 / 10.818 | 3.146 / 7.162 | −69.2% / −56.4% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.741 / 12.988 | 3.460 / 8.633 | −72.6% / −61.4% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| PINA 0.3.2.post2611 | 3/3 | 3.334 / 9.506 | 3.111 / 7.840 | −64.9% / −60.3% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.985 / 13.907 | 3.708 / 8.354 | −71.2% / −55.4% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.933 / 12.132 | 3.660 / 10.148 | −67.3% / −63.7% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.950 / 10.046 | 3.645 / 6.109 | −62.3% / −40.3% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 5.148 / 123.393 | 4.803 / 35.412 | −96.0% / −86.5% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |

## Time to target and host memory

The target clock includes startup and the fitting work through the first validation that meets the common held-out target. The memory column is host peak RSS in MiB. NeuralPDE.jl's fresh and target clocks include Julia startup, symbolic lowering, and Enzyme compilation. [Repeat the timed run](published-cpu-dev47-three-seed.md#reproduce)

### 2D Poisson with 1,024 interior points

| Library | Target s | Host peak MiB |
|---|---:|---:|
| DeepXDE 1.15.1 | 0.490 / 4.732 | 58.0 / 522.1 |
| NeuroDiffEq 0.7.0 | 0.481 / 4.403 | 58.1 / 511.8 |
| PINA 0.3.2.post2611 | 0.495 / 2.527 | 56.9 / 413.5 |
| TorchPhysics 1.1.2 | 0.560 / 6.430 | 59.9 / 490.0 |
| PhysicsNeMo 2.3.0 | 0.554 / 2.850 | 57.2 / 368.3 |
| PINNx 0.0.4 | 0.517 / 5.088 | 58.2 / 671.2 |
| NeuralPDE.jl 7.5.0 | 0.572 / 99.949 | 58.0 / 2680.8 |

### 1D transient heat with 4,096 interior points

| Library | Target s | Host peak MiB |
|---|---:|---:|
| DeepXDE 1.15.1 | 0.717 / 4.829 | 71.9 / 667.6 |
| NeuroDiffEq 0.7.0 | 0.794 / 6.031 | 71.7 / 697.3 |
| PINA 0.3.2.post2611 | 0.740 / 2.988 | 69.3 / 600.6 |
| TorchPhysics 1.1.2 | 0.892 / 6.976 | 72.2 / 528.9 |
| PhysicsNeMo 2.3.0 | 0.904 / 3.715 | 69.5 / 414.7 |
| PINNx 0.0.4 | 0.944 / 5.008 | 70.4 / 684.6 |
| NeuralPDE.jl 7.5.0 | 1.197 / 96.109 | 70.2 / 2698.5 |

## Reproduce

Install the recorded dev52 wheel and the released library versions listed in the raw metadata. The PINA, TorchPhysics, and PhysicsNeMo replays use Python 3.11. The others use Python 3.13. Use Julia 1.13.4 with the locked NeuralPDE environment. [Frozen plan and raw records](data/published-dev52-three-seed/) · [Julia lockfile](neuralpde-env/Manifest.toml)

```sh
python benchmarks/compare_nexde.py --device cpu --library deepxde --timeout 240 --wheel "$DEV52_WHEEL" > deepxde.jsonl
python benchmarks/compare_neuralpde.py --julia "$JULIA" --project benchmarks/neuralpde-env \
    --timeout 420 --wheel "$DEV52_WHEEL" > neuralpde.jsonl
python benchmarks/summarize_nexde.py --markdown benchmarks/data/published-dev52-three-seed/*.jsonl
```
