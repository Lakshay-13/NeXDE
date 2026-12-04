# NeXDE dev62 against seven released PINN libraries

The installed NeXDE 0.9.4.dev62 preview ran two PDEs against seven released libraries on an Apple M3 Max CPU. Each pair shares float64 starting weights, model, seed, samples, and learning rates. Every measured arm reports the observed count for 1,500 full-batch Adam updates. The timing, loss, and error cells show the NeXDE median followed by the comparator median. Time changes are medians of same-seed ratios.

42 of 42 same-seed pairs passed the final-loss and held-out accuracy checks. NeXDE used less total and warm time in all 42 pairs. The largest absolute same-seed final-loss difference was 0.198%. Paired median warm-time reductions ranged from 17.7% to 90.7%. NeuralPDE.jl's fresh clock includes Julia startup, symbolic lowering, and Enzyme compilation. [Frozen replay plan](data/published-dev62-three-seed/PLAN.md) · [Per-seed timings, field errors, losses, and memory](data/published-dev62-three-seed/)

## 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 1.185 / 6.209 | 1.056 / 2.923 | −80.9% / −63.9% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.184 / 6.112 | 1.055 / 3.108 | −80.7% / −66.1% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| PINA 0.3.2.post2611 | 3/3 | 1.207 / 4.759 | 1.058 / 3.346 | −74.7% / −68.4% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.288 / 7.266 | 1.134 / 2.920 | −82.3% / −61.2% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.213 / 4.196 | 1.056 / 2.863 | −71.3% / −63.1% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.184 / 5.202 | 1.056 / 1.929 | −77.3% / −45.2% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.187 / 90.034 | 1.056 / 10.941 | −98.7% / −90.3% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

## 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 3.119 / 10.144 | 2.922 / 6.717 | −69.3% / −56.5% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.106 / 10.468 | 2.909 / 7.308 | −70.4% / −60.2% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| PINA 0.3.2.post2611 | 3/3 | 3.130 / 9.055 | 2.914 / 7.495 | −65.4% / −61.1% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.210 / 11.187 | 2.989 / 6.712 | −71.3% / −55.4% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.132 / 9.512 | 2.916 / 7.993 | −67.0% / −63.5% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.092 / 6.777 | 2.895 / 3.516 | −54.3% / −17.7% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 3.108 / 102.135 | 2.908 / 31.060 | −97.0% / −90.7% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |

## Reproduce

Use the recorded dependency versions and wheel checksums. The Julia project pins NeuralPDE.jl and its dependencies. [Direct comparison commands](nexde-protocol.md#frozen-direct-comparison)
