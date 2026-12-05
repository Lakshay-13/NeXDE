# NeXDE dev63 at 1,500 updates on Apple Metal

The installed dev63 wheel replayed 13 ODE, PDE, and DAE workloads on an Apple M3 Max against compiled MLX controls. All methods used the same initial weights, float32 precision, full-batch learning-rate schedule, weighted common objective, and independent validation. All 117 processes completed exactly 1,500 observed Adam updates across three matched seeds. [Frozen workloads](target_suite.json) · [Raw timings, losses, and checksums](data/representative-dev63-metal/)

| Clock | Qualified pairs | Median time saved | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh through final validation | 39/39 | 30.9% | 0.71279 | Passed |
| Warm fitting | 39/39 | 38.1% | 0.62364 | Passed |
| Time to the independent target | 39/39 | 19.5% | 0.85902 | Missed |

The scorer selects the fastest qualifying independent control for each clock. The largest absolute same-seed final-loss difference was 3.16% against the selected total-time controls. The damped oscillator, inverse field, and index-one DAE still used more total time than the fastest qualifying controls at the paired median. The dev62 run of this suite had a fresh-time upper ratio of 0.8523. Dev63 changes Fourier-grid training, and the representative ODE, PDE, and DAE replay records the variation of fresh Metal timings. [Equal-update scoring](equal-updates.md) · [Dev62 replay](representative-dev62-apple.md)

## Per-workload results

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.691 | 0.713 | Passed |
| Warm fit | 39/39 | 0.619 | 0.624 | Passed |
| Time to target | 39/39 | 0.805 | 0.859 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.728 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.624 (3/3 · mlx-ad ×3) | 0.842 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.3 / 74.0 | 47.2 / 64.7 |
| poisson2d-4096 | nexde | 0.569 (3/3 · mlx-ad ×3) | 0.531 (3/3 · mlx-ad ×3) | 0.608 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0244 | 1.126% / 1.123% | 73.2 / 79.8 | 211.7 / 200.4 |
| poisson2d-8192 | nexde | 0.590 (3/3 · mlx-ad ×3) | 0.557 (3/3 · mlx-ad ×3) | 0.562 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.8 / 79.7 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.658 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.627 (3/3 · mlx-ad ×3) | 0.805 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 73.6 / 79.5 | 186.5 / 163.4 |
| heat1d-8192 | nexde | 0.691 (3/3 · mlx-ad ×3) | 0.641 (3/3 · mlx-ad ×3) | 0.758 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 74.2 / 80.1 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.868 (3/3 · mlx-ad ×3) | 0.630 (3/3 · mlx-ad ×3) | 1.010 (3/3 · mlx-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 72.8 / 75.7 | 42.8 / 29.0 |
| damped-oscillator | nexde | 1.050 (3/3 · mlx-jet-ad ×3) | 0.699 (3/3 · mlx-jet-ad ×3) | 1.334 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 73.2 / 74.8 | 29.9 / 40.5 |
| clamped-beam | nexde | 0.240 (3/3 · mlx-jet-ad ×3) | 0.225 (3/3 · mlx-jet-ad ×3) | 0.882 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 71.4 / 83.5 | 126.0 / 118.7 |
| caputo | nexde | 0.724 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.571 (3/3 · mlx-ad ×3) | 0.855 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 71.2 / 72.5 | 104.9 / 61.2 |
| condition-bundle | nexde | 0.395 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.508 (3/3 · mlx-ad ×3) | 0.336 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 71.3 / 72.5 | 107.5 / 98.4 |
| spherical-shell | nexde | 0.727 (3/3 · mlx-jet-ad ×3) | 0.528 (3/3 · mlx-jet-ad ×3) | 0.886 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 77.2 / 81.5 | 49.2 / 134.6 |
| inverse-field | nexde | 1.029 (3/3 · mlx-jet-ad ×3) | 0.723 (3/3 · mlx-jet-ad ×3) | 1.257 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 74.3 / 75.6 | 22.7 / 33.4 |
| index1-dae | nexde | 1.012 (3/3 · mlx-jet-ad ×3) | 0.629 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 1.548 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.7 / 73.2 | 33.6 / 41.2 |

## Reproduce

Run the frozen Metal panel with the wheel recorded in the raw metadata.

```sh
python benchmarks/compare_nexde.py --device metal --wheel "$WHEEL" > metal.jsonl
python benchmarks/summarize_nexde.py --markdown metal.jsonl
```
