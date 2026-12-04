# NeXDE dev44 against seven released PINN libraries at three seeds

Run on Apple M3 Max CPU with an installed dev44 wheel. Seeds 80311, 80317, and 80329 use the frozen float64 models, collocation, initial weights, and learning-rate schedule. Each full-batch epoch takes one Adam update. The primary comparison requires 1,500 observed updates from each arm, the common normalized objective, and an independent held-out solution check. [Frozen replay plan](data/published-dev44-three-seed/PLAN.md) · [Timing and accuracy rules](nexde-protocol.md#frozen-direct-comparison)

42 of 42 pairs qualified. NeXDE used less fresh time in 42 pairs and less warm time in 42. The largest absolute same-seed final-loss difference was 0.198%. Median warm-time reductions across the library and equation combinations ranged from 13.1% to 91.2%. The summary time, loss, and error cells report each arm's median. Time changes use the median of the three paired ratios. In each cell, NeXDE appears first. Fresh time includes process startup, preparation, compilation, fitting and final validation. Warm time sums the synchronized fitting blocks after the first. The Julia clock pays for startup, symbolic lowering and Enzyme compilation. [Raw runs, memory, time to target, and hashes](data/published-dev44-three-seed/) · [Earlier one-seed replay](published-cpu-dev44-counted.md)

## 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| PINA 0.3.2.post2611 | 3/3 | 1.348 / 5.531 | 1.169 / 3.804 | −75.7% / −69.3% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| DeepXDE 1.15.1 | 3/3 | 1.352 / 7.452 | 1.197 / 3.406 | −81.8% / −64.9% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.346 / 7.217 | 1.193 / 3.568 | −81.3% / −66.6% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.455 / 8.673 | 1.272 / 3.309 | −83.3% / −61.6% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.345 / 4.876 | 1.172 / 3.220 | −72.4% / −63.6% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.321 / 6.030 | 1.168 / 2.054 | −78.1% / −43.1% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.328 / 111.592 | 1.170 / 13.276 | −98.8% / −91.2% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

## 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| PINA 0.3.2.post2611 | 3/3 | 3.627 / 10.761 | 3.372 / 8.819 | −66.3% / −61.8% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| DeepXDE 1.15.1 | 3/3 | 3.724 / 12.352 | 3.486 / 8.138 | −69.9% / −57.4% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.590 / 12.819 | 3.358 / 8.975 | −71.3% / −60.9% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.773 / 13.477 | 3.510 / 7.906 | −71.9% / −55.6% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.639 / 11.223 | 3.382 / 9.340 | −67.6% / −63.8% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.589 / 7.785 | 3.356 / 3.861 | −53.9% / −13.1% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 3.202 / 113.325 | 3.000 / 35.287 | −97.0% / −90.7% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |

## Same-seed pairs

| Example | Library | Seed | Qualified | Fresh s | Warm s | Final common loss | Held-out L2 |
|---|---|---:|:---:|---:|---:|---:|---:|
| poisson2d | PINA 0.3.2.post2611 | 80311 | Yes | 1.350 / 6.372 | 1.169 / 3.807 | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| poisson2d | PINA 0.3.2.post2611 | 80317 | Yes | 1.344 / 5.530 | 1.167 / 3.804 | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| poisson2d | PINA 0.3.2.post2611 | 80329 | Yes | 1.348 / 5.531 | 1.177 / 3.797 | 0.0121022135 / 0.0121132868 | 0.922% / 0.923% |
| poisson2d | DeepXDE 1.15.1 | 80311 | Yes | 1.351 / 9.609 | 1.197 / 3.406 | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| poisson2d | DeepXDE 1.15.1 | 80317 | Yes | 1.359 / 7.452 | 1.205 / 3.441 | 0.0230307236 / 0.0230426459 | 1.552% / 1.553% |
| poisson2d | DeepXDE 1.15.1 | 80329 | Yes | 1.352 / 7.426 | 1.197 / 3.403 | 0.0121022135 / 0.0121069267 | 0.922% / 0.923% |
| poisson2d | NeuroDiffEq 0.7.0 | 80311 | Yes | 1.357 / 7.270 | 1.203 / 3.568 | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| poisson2d | NeuroDiffEq 0.7.0 | 80317 | Yes | 1.346 / 7.217 | 1.193 / 3.566 | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| poisson2d | NeuroDiffEq 0.7.0 | 80329 | Yes | 1.344 / 7.210 | 1.192 / 3.569 | 0.0121022135 / 0.0121132868 | 0.922% / 0.923% |
| poisson2d | TorchPhysics 1.1.2 | 80311 | Yes | 1.455 / 10.131 | 1.270 / 3.311 | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| poisson2d | TorchPhysics 1.1.2 | 80317 | Yes | 1.451 / 8.673 | 1.272 / 3.309 | 0.0230075735 / 0.0230195358 | 1.551% / 1.551% |
| poisson2d | TorchPhysics 1.1.2 | 80329 | Yes | 1.457 / 8.673 | 1.275 / 3.303 | 0.0121044306 / 0.0121056338 | 0.922% / 0.923% |
| poisson2d | PhysicsNeMo 2.3.0 | 80311 | Yes | 1.366 / 5.592 | 1.180 / 3.220 | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| poisson2d | PhysicsNeMo 2.3.0 | 80317 | Yes | 1.345 / 4.876 | 1.172 / 3.227 | 0.0230307236 / 0.0230188438 | 1.552% / 1.551% |
| poisson2d | PhysicsNeMo 2.3.0 | 80329 | Yes | 1.344 / 4.854 | 1.168 / 3.208 | 0.0121022135 / 0.0121161701 | 0.922% / 0.923% |
| poisson2d | PINNx 0.0.4 | 80311 | Yes | 1.320 / 6.547 | 1.170 / 2.044 | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| poisson2d | PINNx 0.0.4 | 80317 | Yes | 1.322 / 6.026 | 1.168 / 2.055 | 0.0230307236 / 0.0230625102 | 1.552% / 1.554% |
| poisson2d | PINNx 0.0.4 | 80329 | Yes | 1.321 / 6.030 | 1.168 / 2.054 | 0.0121022135 / 0.0121071543 | 0.922% / 0.923% |
| poisson2d | NeuralPDE.jl 7.5.0 | 80311 | Yes | 1.324 / 116.273 | 1.170 / 13.276 | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |
| poisson2d | NeuralPDE.jl 7.5.0 | 80317 | Yes | 1.328 / 111.592 | 1.169 / 13.423 | 0.0230307236 / 0.0230345677 | 1.552% / 1.552% |
| poisson2d | NeuralPDE.jl 7.5.0 | 80329 | Yes | 1.332 / 110.055 | 1.173 / 12.624 | 0.0121022135 / 0.0121120107 | 0.922% / 0.923% |
| heat1d-large | PINA 0.3.2.post2611 | 80311 | Yes | 3.627 / 10.761 | 3.372 / 8.819 | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| heat1d-large | PINA 0.3.2.post2611 | 80317 | Yes | 3.641 / 10.763 | 3.380 / 8.828 | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| heat1d-large | PINA 0.3.2.post2611 | 80329 | Yes | 3.620 / 10.725 | 3.363 / 8.808 | 0.00357452454 / 0.00357452432 | 0.896% / 0.896% |
| heat1d-large | DeepXDE 1.15.1 | 80311 | Yes | 3.724 / 12.352 | 3.486 / 8.138 | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| heat1d-large | DeepXDE 1.15.1 | 80317 | Yes | 3.923 / 12.982 | 3.668 / 8.630 | 0.00451860935 / 0.00451860918 | 1.200% / 1.200% |
| heat1d-large | DeepXDE 1.15.1 | 80329 | Yes | 3.671 / 12.250 | 3.432 / 8.049 | 0.00357452454 / 0.00357452478 | 0.896% / 0.896% |
| heat1d-large | NeuroDiffEq 0.7.0 | 80311 | Yes | 3.851 / 12.819 | 3.607 / 8.975 | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| heat1d-large | NeuroDiffEq 0.7.0 | 80317 | Yes | 3.588 / 12.910 | 3.358 / 8.996 | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| heat1d-large | NeuroDiffEq 0.7.0 | 80329 | Yes | 3.590 / 12.491 | 3.356 / 8.580 | 0.00357452454 / 0.00357452432 | 0.896% / 0.896% |
| heat1d-large | TorchPhysics 1.1.2 | 80311 | Yes | 3.773 / 13.434 | 3.510 / 7.906 | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| heat1d-large | TorchPhysics 1.1.2 | 80317 | Yes | 3.772 / 13.477 | 3.504 / 7.902 | 0.0045186083 / 0.00451861032 | 1.200% / 1.200% |
| heat1d-large | TorchPhysics 1.1.2 | 80329 | Yes | 3.989 / 13.883 | 3.708 / 8.307 | 0.00357452427 / 0.00357452472 | 0.896% / 0.896% |
| heat1d-large | PhysicsNeMo 2.3.0 | 80311 | Yes | 3.639 / 11.210 | 3.384 / 9.338 | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| heat1d-large | PhysicsNeMo 2.3.0 | 80317 | Yes | 3.642 / 11.223 | 3.382 / 9.340 | 0.00451860935 / 0.00451860803 | 1.200% / 1.200% |
| heat1d-large | PhysicsNeMo 2.3.0 | 80329 | Yes | 3.619 / 11.224 | 3.358 / 9.345 | 0.00357452454 / 0.00357452396 | 0.896% / 0.896% |
| heat1d-large | PINNx 0.0.4 | 80311 | Yes | 3.586 / 7.785 | 3.353 / 3.867 | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| heat1d-large | PINNx 0.0.4 | 80317 | Yes | 3.589 / 7.784 | 3.356 / 3.861 | 0.00451860935 / 0.00451860897 | 1.200% / 1.200% |
| heat1d-large | PINNx 0.0.4 | 80329 | Yes | 3.595 / 7.789 | 3.359 / 3.861 | 0.00357452454 / 0.00357452521 | 0.896% / 0.896% |
| heat1d-large | NeuralPDE.jl 7.5.0 | 80311 | Yes | 3.202 / 106.731 | 3.000 / 32.360 | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |
| heat1d-large | NeuralPDE.jl 7.5.0 | 80317 | Yes | 3.196 / 113.325 | 2.994 / 35.604 | 0.00451860935 / 0.00451860877 | 1.200% / 1.200% |
| heat1d-large | NeuralPDE.jl 7.5.0 | 80329 | Yes | 3.762 / 119.548 | 3.522 / 35.287 | 0.00357452454 / 0.00357452646 | 0.896% / 0.896% |

## Reproduce

Install the dev44 wheel with each pinned library. Match Python, package versions, and wheel checksums to the metadata in each JSONL file. PINA, TorchPhysics, and PhysicsNeMo used Python 3.11. The other controls used the Python 3.13 NeXDE wheel. TorchPhysics shared OpenBLAS-linked NumPy 1.26.4 across arms, with NeXDE using system Accelerate for eligible products. Omit `--seed` to use all three frozen seeds. [Measured source](https://github.com/Lakshay-13/NeXDE/commit/6cb2aebd450b957cebe3223b774f1917abbf4cd9) · [Original wheel verification](data/representative-dev44-cpu/verification.json)

```sh
python benchmarks/compare_nexde.py --device cpu --library deepxde --timeout 240 --wheel "$NEXDE_WHEEL" > deepxde.jsonl
python benchmarks/compare_neuralpde.py --julia "$JULIA" --project benchmarks/neuralpde-env --timeout 420 --wheel "$NEXDE_WHEEL" > neuralpde.jsonl
python benchmarks/summarize_nexde.py --markdown benchmarks/data/published-dev44-three-seed/*.jsonl
(cd benchmarks/data/published-dev44-three-seed && shasum -a 256 -c SHA256SUMS)
```
