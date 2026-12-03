# Installed NeXDE 0.9.3.dev27 benchmark replay

The Apple M3 Max CPU replay used the frozen 2D Poisson and 1D heat cases, three seeds per case, identical float64 networks and data, and 1,500 Adam updates. All 12 pairs passed initial loss and gradient checks, final held-out accuracy, and the common time-to-target check. Fresh time includes startup, setup, training and validation. Warm fit time excludes the first update block. Times and losses show NeXDE / comparator. [Frozen protocol](nexde-protocol.md)

| Case | Published release | Fresh s | Warm fit s | Target s | Final common loss | Held-out relative L2 | Peak host MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Poisson, 1,024 points | DeepXDE 1.15.1 | 1.797 / 9.731 | 1.629 / 3.288 | 0.680 / 7.445 | 0.0217546 / 0.0217605 | 1.5404% / 1.5406% | 67.4 / 514.2 |
| Poisson, 1,024 points | NeuroDiffEq 0.7.0 | 1.783 / 9.735 | 1.617 / 3.475 | 0.671 / 7.285 | 0.0217546 / 0.0217495 | 1.5404% / 1.5402% | 67.4 / 496.1 |
| Heat, 4,096 points | DeepXDE 1.15.1 | 4.082 / 14.352 | 3.838 / 7.720 | 0.895 / 7.911 | 0.00423312 / 0.00423312 | 1.0111% / 1.0111% | 74.5 / 695.4 |
| Heat, 4,096 points | NeuroDiffEq 0.7.0 | 4.133 / 15.085 | 3.853 / 8.467 | 0.937 / 8.066 | 0.00423312 / 0.00423311 | 1.0111% / 1.0111% | 73.3 / 669.5 |

The paired fresh-time reductions were 81.8% and 71.5% against DeepXDE and 81.6% and 72.6% against NeuroDiffEq, for Poisson and heat respectively. Warm fit time fell by 50.7% and 50.3% against DeepXDE and by 54.3% and 54.6% against NeuroDiffEq. [Raw DeepXDE pairs](data/nexde-093dev27-published-deepxde-cpu.jsonl) · [Raw NeuroDiffEq pairs](data/nexde-093dev27-published-neurodiffeq-cpu.jsonl)

## Strict CUDA inverse case

The installed Linux wheel also reran the original inverse-diffusion case at seed 80329 on the NVIDIA RTX PRO 5000 Blackwell. The runs used float32. The 1,500-update coefficient error for NeXDE CUDA MLX was 34.87 ppm, above the 23.70 ppm paired limit against MLX AD. Its time to the shared target qualified. The CUDA PyTorch diagnostic recovered the coefficient to 13.47 ppm and took 7.392 s fresh. [Raw trials and paired checks](data/nexde-093dev27-inverse-cuda-80329.jsonl)

| Route | Fresh s | Warm fit s | Final common loss | Held-out relative field L2 | Coefficient error, ppm |
|---|---:|---:|---:|---:|---:|
| NeXDE CUDA MLX | 1.366 | 0.694 | 0.00266995 | 0.1222% | 34.87 |
| NeXDE CUDA PyTorch compiled | 7.392 | 0.637 | 0.00267323 | 0.1227% | 13.47 |
| Compiled MLX AD | 1.884 | 1.056 | 0.00268524 | 0.1233% | 12.46 |
| Compiled MLX Taylor derivatives | 1.824 | 1.102 | 0.00266401 | 0.1216% | 55.49 |
| PINNx | 12.318 | 0.146 | 0.00275670 | 0.1260% | 112.06 |
