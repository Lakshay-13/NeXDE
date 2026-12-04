# NeXDE dev44 at 1,500 updates on Apple Metal

The installed dev44 wheel completed 117 fresh processes on Apple M3 Max with MLX 0.32.5. Every paired run used the same float32 network, starting weights, points, Adam schedule and exactly 1,500 observed updates. The 13 workloads ran at three seeds. Compiled MLX autodiff and compiled MLX autodiff through analytic jets were the independent controls. The beam also used the frozen eager autodiff control. [Frozen workload and device roster](target_suite.json) · [Raw runs, scores and checksums](data/representative-dev44-metal/)

All 39 pairs qualified on both fixed-budget clocks. Dev44 used **27.6% less fresh time** and **36.4% less warm time** than the fastest eligible controls at the paired median. Both passed the 15% confidence gate, with one-sided upper ratios of 0.75979 and 0.64051. Time to the common field and coefficient target was 17.0% lower at the median. Its upper ratio of 0.85164 missed the 15% gate. [Equal-update and target rules](equal-updates.md)

Warm fitting led all 39 comparisons. Fresh fitting led 35, and the damped oscillator used 6.2% more fresh time at the paired workload median. Warm time was 69.1% lower on the clamped beam and 31.7% lower on the Caputo equation. The largest absolute final-loss difference against either fixed-budget clock's selected controls was 2.58%. All 39 final losses were identical to the corresponding dev42 runs. The dev42 replay used the same Metal path and had a higher fresh-time upper ratio of 0.85931. The raw records retain both timing snapshots and their CPU load estimates. [Dev42 results](representative-dev42-counted.md#apple-metal) · [Installed wheel verification](data/representative-dev44-cpu/verification.json)

### Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.724 | 0.760 | Passed |
| Warm fit | 39/39 | 0.636 | 0.641 | Passed |
| Time to target | 39/39 | 0.830 | 0.852 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.752 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.636 (3/3 · mlx-ad ×3) | 0.886 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.0 / 73.2 | 47.2 / 76.9 |
| poisson2d-4096 | nexde | 0.579 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.544 (3/3 · mlx-ad ×3) | 0.615 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0248 | 1.126% / 1.129% | 72.7 / 79.0 | 211.6 / 198.1 |
| poisson2d-8192 | nexde | 0.573 (3/3 · mlx-ad ×3) | 0.577 (3/3 · mlx-ad ×3) | 0.540 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.2 / 79.1 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.665 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.636 (3/3 · mlx-ad ×3) | 0.833 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 73.0 / 78.5 | 186.5 / 161.4 |
| heat1d-8192 | nexde | 0.708 (3/3 · mlx-ad ×3) | 0.665 (3/3 · mlx-ad ×3) | 0.759 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 73.5 / 79.6 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.873 (3/3 · mlx-ad ×3) | 0.641 (3/3 · mlx-ad ×3) | 1.002 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00268 / 0.00266 | 0.123% / 0.122% | 72.5 / 75.6 | 42.9 / 39.9 |
| damped-oscillator | nexde | 1.062 (3/3 · mlx-jet-ad ×3) | 0.705 (3/3 · mlx-jet-ad ×3) | 1.363 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 72.8 / 72.8 | 31.7 / 32.0 |
| clamped-beam | nexde | 0.330 (3/3 · mlx-jet-ad ×3) | 0.309 (3/3 · mlx-jet-ad ×3) | 0.674 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 72.2 / 82.2 | 71.0 / 105.4 |
| caputo | nexde | 0.645 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.683 (3/3 · mlx-ad ×3) | 0.616 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 71.8 / 71.8 | 78.0 / 56.8 |
| condition-bundle | nexde | 0.761 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.645 (3/3 · mlx-ad ×3) | 0.830 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 72.2 / 71.8 | 71.4 / 86.9 |
| spherical-shell | nexde | 0.738 (3/3 · mlx-jet-ad ×3) | 0.540 (3/3 · mlx-jet-ad ×3) | 0.887 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.3 / 80.7 | 49.1 / 134.5 |
| inverse-field | nexde | 0.923 (3/3 · mlx-jet-ad ×3) | 0.733 (3/3 · mlx-jet-ad ×3) | 1.031 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 73.9 / 75.4 | 22.8 / 33.0 |
| index1-dae | nexde | 0.879 (3/3 · mlx-jet-ad ×3) | 0.627 (3/3 · mlx-jet-ad ×3) | 1.131 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.3 / 72.1 | 33.6 / 35.1 |
