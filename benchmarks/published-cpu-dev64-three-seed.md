# NeXDE dev64 against seven released PINN libraries

The installed NeXDE 0.9.4.dev64 preview ran two PDEs against seven released libraries on an Apple M3 Max CPU. Each pair shares float64 starting weights, model, seed, samples, and learning rates. Every measured arm reports the observed count for 1,500 full-batch Adam updates. Timing, peak process RAM, loss, and error show the NeXDE median followed by the comparator median. Cold total includes process launch through final validation. Warm fit sums synchronized training blocks after the first block. Time changes are medians of same-seed ratios.

42 of 42 same-seed pairs passed the final-loss and held-out accuracy checks. NeXDE used less cold time, warm time, and peak process RAM in all 42 pairs. The median paired RAM reduction was 89.1%. All 42 cold-time wins also hold on the common process-to-exit clock. The largest absolute same-seed final-loss difference was 0.198%. Paired median warm time saved ranged from 17.6% to 90.5%. NeuralPDE.jl's fresh clock includes Julia startup, symbolic lowering, and Enzyme compilation. [Frozen replay plan](data/published-dev64-three-seed/PLAN.md) · [Per-seed timings, field errors, losses, and memory](data/published-dev64-three-seed/)

## 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Cold total s | Warm fit s | Peak RAM MiB | Cold / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 1.185 / 6.201 | 1.059 / 2.923 | 50.2 / 487.6 | −80.9% / −63.7% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.182 / 6.103 | 1.056 / 3.096 | 50.1 / 471.8 | −80.6% / −65.9% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| PINA 0.3.2.post2611 | 3/3 | 1.207 / 4.780 | 1.061 / 3.336 | 49.3 / 413.0 | −74.7% / −68.2% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.286 / 7.253 | 1.135 / 2.922 | 51.6 / 457.7 | −82.3% / −61.1% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.203 / 4.192 | 1.058 / 2.861 | 49.3 / 355.9 | −71.3% / −63.0% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.184 / 5.241 | 1.057 / 1.931 | 49.9 / 669.6 | −77.5% / −45.3% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.186 / 90.269 | 1.057 / 10.878 | 50.0 / 2643.0 | −98.7% / −90.3% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

## 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Cold total s | Warm fit s | Peak RAM MiB | Cold / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 3.100 / 10.157 | 2.906 / 6.723 | 66.0 / 606.4 | −69.5% / −56.7% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.110 / 10.466 | 2.912 / 7.302 | 66.0 / 606.3 | −70.3% / −60.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| PINA 0.3.2.post2611 | 3/3 | 3.137 / 9.055 | 2.919 / 7.497 | 66.2 / 556.1 | −65.3% / −61.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.200 / 11.197 | 2.981 / 6.721 | 68.5 / 512.4 | −71.4% / −55.6% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.133 / 9.505 | 2.913 / 7.995 | 66.3 / 414.5 | −67.1% / −63.6% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.094 / 6.766 | 2.901 / 3.519 | 66.1 / 686.3 | −54.2% / −17.6% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 3.114 / 102.288 | 2.912 / 30.864 | 66.5 / 2672.2 | −96.9% / −90.5% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |

## Verify the reported values

The independent audit recomputes every table cell from the per-seed records, checks the frozen source and raw-file hashes, and verifies update counts, objective and held-out tolerances, clocks, and memory fields. It also checks the displayed Linux 8,192-point comparison. The archived initial-gradient distances come from the runner's full-vector comparisons.

```sh
python benchmarks/audit_cpu_adam.py
python benchmarks/audit_cpu_adam.py --wheels dist/dev64
```

The second command also verifies the bytes of the exact measured wheels when available locally.

## Fresh middle-seed replay

A separate replay used seed 80317, the exact archived wheels and the same released controls on both PDEs. All 14 pairs passed the observed-update, initial-gradient, final-loss and held-out checks. NeXDE used less cold time, warm time and peak process RAM in every pair. All cold wins also held on the common process-to-exit clock. The largest relative final-loss difference was 0.198%. The rebuilt Python environments can include different transitive dependency patches, and machine load and process caches varied. The replay checks the direction of the archived comparisons. [Raw replay](data/workshop-adam-recheck/) · [Recorded plan](data/workshop-adam-recheck/PLAN.md)

Ratios divide NeXDE's time or peak RAM by the paired control's.

| Library | Poisson cold / warm / RAM | Heat cold / warm / RAM |
|---|---:|---:|
| DeepXDE | 0.026 / 0.372 / 0.128 | 0.261 / 0.435 / 0.122 |
| NeuroDiffEq | 0.153 / 0.340 / 0.120 | 0.258 / 0.398 / 0.117 |
| PINA | 0.088 / 0.316 / 0.134 | 0.282 / 0.391 / 0.129 |
| TorchPhysics | 0.057 / 0.389 / 0.135 | 0.290 / 0.435 / 0.159 |
| PhysicsNeMo | 0.096 / 0.369 / 0.163 | 0.275 / 0.365 / 0.174 |
| PINNx | 0.071 / 0.547 / 0.085 | 0.307 / 0.828 / 0.111 |
| NeuralPDE.jl | 0.015 / 0.097 / 0.022 | 0.032 / 0.092 / 0.028 |

```sh
python benchmarks/audit_cpu_adam.py --replay
python benchmarks/audit_cpu_adam.py --replay --wheels dist/dev64
```

## Reproduce

The original wheel source is commit `2e4180aa71433344eac1b12607df4bf897fdbc0d`. Within `src`, the public 0.9.4 tag differs from that commit only in the package version string. The archived metadata pins the measured wheel bytes and the dependency versions. The Julia project pins NeuralPDE.jl and its dependencies. [Dev64 wheel source](https://github.com/Lakshay-13/NeXDE/tree/2e4180aa71433344eac1b12607df4bf897fdbc0d) · [Julia lock](neuralpde-env/Manifest.toml)

To replay the middle seed, use the matching installed wheel and select a library key from `nexde_compare.json`. Run the NeuralPDE.jl adapter with Julia 1.13.4. Omit the seed flag to reproduce the full three-seed scope.

```sh
python benchmarks/compare_nexde.py --device cpu --library deepxde \
  --wheel "$NEXDE_ADAM_WHEEL" --seed 80317 > deepxde-replay.jsonl
julia --project=benchmarks/neuralpde-env -e 'using Pkg; Pkg.instantiate()'
python benchmarks/compare_neuralpde.py --julia julia --project benchmarks/neuralpde-env \
  --wheel "$NEXDE_ADAM_WHEEL" --seed 80317 > neuralpde-replay.jsonl
```
