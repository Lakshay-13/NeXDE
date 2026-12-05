# NeXDE dev64 against seven released PINN libraries

The installed NeXDE 0.9.4.dev64 preview ran two PDEs against seven released libraries on an Apple M3 Max CPU. Each pair shares float64 starting weights, model, seed, samples, and learning rates. Every measured arm reports the observed count for 1,500 full-batch Adam updates. The timing, loss, and error cells show the NeXDE median followed by the comparator median. Time changes are medians of same-seed ratios.

42 of 42 same-seed pairs passed the final-loss and held-out accuracy checks. NeXDE used less total and warm time in all 42 pairs. The largest absolute same-seed final-loss difference was 0.198%. Paired median warm time saved ranged from 17.6% to 90.5%. NeuralPDE.jl's fresh clock includes Julia startup, symbolic lowering, and Enzyme compilation. [Frozen replay plan](data/published-dev64-three-seed/PLAN.md) · [Per-seed timings, field errors, losses, and memory](data/published-dev64-three-seed/)

## 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 1.185 / 6.201 | 1.059 / 2.923 | −80.9% / −63.7% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.182 / 6.103 | 1.056 / 3.096 | −80.6% / −65.9% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| PINA 0.3.2.post2611 | 3/3 | 1.207 / 4.780 | 1.061 / 3.336 | −74.7% / −68.2% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.286 / 7.253 | 1.135 / 2.922 | −82.3% / −61.1% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.203 / 4.192 | 1.058 / 2.861 | −71.3% / −63.0% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.184 / 5.241 | 1.057 / 1.931 | −77.5% / −45.3% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.186 / 90.269 | 1.057 / 10.878 | −98.7% / −90.3% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

## 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 3.100 / 10.157 | 2.906 / 6.723 | −69.5% / −56.7% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.110 / 10.466 | 2.912 / 7.302 | −70.3% / −60.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| PINA 0.3.2.post2611 | 3/3 | 3.137 / 9.055 | 2.919 / 7.497 | −65.3% / −61.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.200 / 11.197 | 2.981 / 6.721 | −71.4% / −55.6% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.133 / 9.505 | 2.913 / 7.995 | −67.1% / −63.6% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.094 / 6.766 | 2.901 / 3.519 | −54.2% / −17.6% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 3.114 / 102.288 | 2.912 / 30.864 | −96.9% / −90.5% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |

## Reproduce

Use the recorded dependency versions and wheel checksums. The Julia project pins NeuralPDE.jl and its dependencies. [Direct comparison commands](nexde-protocol.md#frozen-direct-comparison)
