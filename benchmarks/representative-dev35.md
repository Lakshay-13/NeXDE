# NeXDE 0.9.3.dev35 representative performance

Three installed wheels ran the original 13 workloads and seeds 80311, 80317, and 80329. Each arm used the same points, initial parameters, precision, loss normalization, Adam schedule, and independent field and coefficient checks. The scorer chooses the fastest eligible control for each clock and requires all 39 primary pairs plus a one-sided 95% upper ratio of at most 0.85. The independent check occurs every 100 updates. Fresh time includes startup, setup, compilation, fitting, synchronization and validation. [Protocol](nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

Apple CPU used 35.3% less fresh time and 67.9% less time to the common target. Its warm improvement was 8.0%. The four larger PDEs use CPU-XLA for the primary score. The native CPU route took 1.67–1.82 times the strongest control's warm time across the 12 pairs for those four PDEs.

Apple Metal cleared all three gates. It used 33.6% less fresh time, 38.8% less warm fit time, and 24.0% less time to the independent target. Time to target fell 8.2% for Caputo and 13.2% for the index-one DAE.

NVIDIA CUDA qualified 38 of 39 fixed-budget pairs. The median fresh ratio was 0.751 among those pairs. The inverse-diffusion seed 80329 took 1.368 s against 1.790 s for the fastest compiled MLX control. Its final coefficient error of 34.87 ppm exceeded the paired limit of 23.70 ppm. PINNx was the fastest qualified warm reference on all 39 pairs. The CUDA MLX route took 2.73 times that warm time at the median, and the compiled PyTorch route took 2.34 times. Time to target on CUDA MLX fell 14.4% at the median, with an upper ratio of 0.861. CUDA missed the three suite gates.

The report covers 483 fresh processes with zero process failures. CPU used float64. Metal and CUDA used full float32. The NVIDIA device was the RTX PRO 5000 Blackwell with driver 580.95.05. The Metal and CPU runs used the Apple M3 Max. CPU-XLA, CUDA MLX and the compiled PyTorch CUDA diagnostic appear separately where exercised. [Apple CPU records](data/representative-dev35/cpu.jsonl) · [Metal records](data/representative-dev35/metal.jsonl) · [CUDA records](data/representative-dev35/cuda.jsonl)

| Device | Fresh processes | Installed wheel SHA-256 |
|---|---:|---|
| Apple CPU | 171 | `c3e11b26b3b10dc4aadf1781fc3d8a6262068b961e546232b535e434135367b2` |
| Apple Metal | 117 | `c3e11b26b3b10dc4aadf1781fc3d8a6262068b961e546232b535e434135367b2` |
| NVIDIA CUDA | 195 | `fa63961f4403df08aaf047d2aea85a9ddcb3fa6f60146094acf88bdc412cfa87` |

Loss, field error and peak-memory columns show NeXDE / the fastest eligible fixed-total control. The fresh, warm and target ratios may each use a different control. Parentheses show the number of qualified pairs and the selected controls for each row.

### Apple CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.647 | 0.648 | Passed |
| Warm fit | 39/39 | 0.920 | 0.925 | Missed or incomplete |
| Time to target | 39/39 | 0.321 | 0.344 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.585 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.185 (3/3 · jax-jvp ×3) | 0.191 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000657 / 0.000657 | 0.015% / 0.015% | 55.8 / 288.7 | — / — |
| poisson2d-4096 | nexde-xla | 0.801 (3/3 · jax-jvp ×3) | 0.779 (3/3 · jax-jvp ×3) | 0.807 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 301.7 / 323.8 | — / — |
| poisson2d-4096 | nexde | 1.248 (3/3 · jax-jvp ×3) | 1.700 (3/3 · jax-jvp ×3) | 0.863 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 79.1 / 323.8 | — / — |
| poisson2d-8192 | nexde-xla | 0.767 (3/3 · jax-jvp ×3) | 0.745 (3/3 · jax-jvp ×3) | 0.788 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 321.7 / 360.0 | — / — |
| poisson2d-8192 | nexde | 1.487 (3/3 · jax-jvp ×3) | 1.784 (3/3 · jax-jvp ×3) | 1.170 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 118.4 / 360.0 | — / — |
| heat1d-4096 | nexde-xla | 0.802 (3/3 · jax-jvp ×3) | 0.788 (3/3 · jax-jvp ×3) | 0.822 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 300.6 / 309.4 | — / — |
| heat1d-4096 | nexde | 1.177 (3/3 · jax-jvp ×3) | 1.673 (3/3 · jax-jvp ×3) | 0.578 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 73.6 / 309.4 | — / — |
| heat1d-8192 | nexde-xla | 0.829 (3/3 · jax-jvp ×3) | 0.829 (3/3 · jax-jvp ×3) | 0.833 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 316.4 / 343.3 | — / — |
| heat1d-8192 | nexde | 1.456 (3/3 · jax-jvp ×3) | 1.811 (3/3 · jax-jvp ×3) | 0.834 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 105.6 / 343.3 | — / — |
| inverse-diffusion | nexde | 0.647 (3/3 · jax-jvp ×3) | 1.389 (3/3 · jax-jvp ×3) | 0.348 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 55.8 / 287.4 | — / — |
| damped-oscillator | nexde | 0.467 (3/3 · jax-jet-ad ×3) | 0.884 (3/3 · jax-jet-ad ×3) | 0.210 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 50.8 / 286.7 | — / — |
| clamped-beam | nexde | 0.439 (3/3 · jax-jvp ×3) | 0.633 (3/3 · jax-jvp ×3) | 0.138 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 63.4 / 337.3 | — / — |
| clamped-beam | nexde-xla | 0.512 (3/3 · jax-jvp ×3) | 0.395 (3/3 · jax-jvp ×3) | 0.744 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 291.8 / 337.3 | — / — |
| caputo | nexde | 0.712 (3/3 · jax-jvp ×3) | 1.395 (3/3 · jax-jvp ×3) | 0.344 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 55.7 / 272.9 | — / — |
| condition-bundle | nexde | 0.638 (3/3 · jax-jet-ad ×3) | 1.273 (3/3 · jax-jet-ad ×3) | 0.318 (3/3 · jax-jvp ×3) | 0.000611 / 0.000611 | 1.205% / 1.205% | 55.7 / 295.9 | — / — |
| spherical-shell | nexde | 0.845 (3/3 · jax-jvp ×3) | 1.519 (3/3 · jax-jvp ×3) | 0.337 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 71.0 / 323.6 | — / — |
| inverse-field | nexde | 0.525 (3/3 · jax-jet-ad ×3) | 1.117 (3/3 · jax-jet-ad ×3) | 0.320 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 50.6 / 301.7 | — / — |
| index1-dae | nexde | 0.452 (3/3 · jax-jet-ad ×3) | 0.920 (3/3 · jax-jet-ad ×3) | 0.205 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 50.3 / 281.4 | — / — |
### Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.664 | 0.668 | Passed |
| Warm fit | 39/39 | 0.612 | 0.615 | Passed |
| Time to target | 39/39 | 0.760 | 0.766 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.664 (3/3 · mlx-ad ×3) | 0.600 (3/3 · mlx-ad ×3) | 0.821 (3/3 · mlx-ad ×3) | 0.000244 / 0.000244 | 0.005% / 0.005% | 69.3 / 74.5 | 43.0 / 44.1 |
| poisson2d-4096 | nexde | 0.547 (3/3 · mlx-ad ×3) | 0.506 (3/3 · mlx-ad ×3) | 0.607 (3/3 · mlx-ad ×3) | 0.0246 / 0.0244 | 1.126% / 1.123% | 71.9 / 78.5 | 211.7 / 200.3 |
| poisson2d-8192 | nexde | 0.569 (3/3 · mlx-ad ×3) | 0.544 (3/3 · mlx-ad ×3) | 0.504 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 72.5 / 78.4 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.619 (3/3 · mlx-ad ×3) | 0.576 (3/3 · mlx-ad ×3) | 0.734 (3/3 · mlx-ad ×3) | 0.00523 / 0.00528 | 1.145% / 1.146% | 72.0 / 78.4 | 186.5 / 163.4 |
| heat1d-8192 | nexde | 0.640 (3/3 · mlx-ad ×3) | 0.620 (3/3 · mlx-ad ×3) | 0.692 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 72.7 / 79.5 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.721 (3/3 · mlx-ad ×3) | 0.675 (3/3 · mlx-ad ×3) | 0.762 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00268 / 0.00266 | 0.123% / 0.122% | 70.6 / 75.3 | 39.8 / 42.8 |
| damped-oscillator | nexde | 0.726 (3/3 · mlx-jet-ad ×3) | 0.671 (3/3 · mlx-jet-ad ×3) | 0.808 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 71.7 / 73.8 | 28.3 / 46.3 |
| clamped-beam | nexde | 0.334 (3/3 · mlx-jet-ad ×3) | 0.270 (3/3 · mlx-jet-ad ×3) | 0.648 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 70.8 / 81.4 | 70.1 / 117.5 |
| caputo | nexde | 0.795 (3/3 · mlx-ad ×3) | 0.709 (3/3 · mlx-ad ×3) | 0.918 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 69.6 / 71.6 | 64.2 / 62.8 |
| condition-bundle | nexde | 0.745 (3/3 · mlx-ad ×3) | 0.658 (3/3 · mlx-ad ×3) | 0.829 (3/3 · mlx-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 70.1 / 71.9 | 58.2 / 54.8 |
| spherical-shell | nexde | 0.510 (3/3 · mlx-jet-ad ×3) | 0.460 (3/3 · mlx-jet-ad ×3) | 0.675 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 75.5 / 79.5 | 46.5 / 135.3 |
| inverse-field | nexde | 0.751 (3/3 · mlx-jet-ad ×3) | 0.713 (3/3 · mlx-jet-ad ×3) | 0.797 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 72.9 / 74.5 | 22.6 / 36.0 |
| index1-dae | nexde | 0.680 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.615 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.868 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 71.0 / 72.5 | 30.3 / 43.0 |
### NVIDIA CUDA

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 38/39 | 0.751 | — | Missed or incomplete |
| Warm fit | 39/39 | 2.733 | 2.808 | Missed or incomplete |
| Time to target | 39/39 | 0.856 | 0.861 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.747 (3/3 · mlx-ad ×3) | 4.157 (3/3 · pinnx ×3) | 0.866 (3/3 · mlx-jet-ad ×3) | 0.000243 / 0.000248 | 0.005% / 0.005% | 920.8 / 988.0 | 18.4 / 19.0 |
| poisson1d | nexde-cuda-torch | 4.100 (3/3 · mlx-ad ×3) | 3.726 (3/3 · pinnx ×3) | 8.362 (3/3 · mlx-jet-ad ×3) | 0.000244 / 0.000248 | 0.005% / 0.005% | 1271.8 / 988.0 | 107.2 / 19.0 |
| poisson2d-4096 | nexde | 0.675 (3/3 · mlx-jet-ad ×3) | 1.497 (3/3 · pinnx ×3) | 0.793 (3/3 · mlx-jet-ad ×3) | 0.0247 / 0.0248 | 1.128% / 1.129% | 937.1 / 966.0 | 75.9 / 217.4 |
| poisson2d-4096 | nexde-cuda-torch | 3.841 (3/3 · mlx-jet-ad ×3) | 1.315 (3/3 · pinnx ×3) | 6.582 (3/3 · mlx-jet-ad ×3) | 0.0246 / 0.0248 | 1.125% / 1.129% | 1278.4 / 966.0 | 130.6 / 217.4 |
| poisson2d-8192 | nexde | 0.605 (3/3 · mlx-jet-ad ×3) | 2.023 (3/3 · pinnx ×3) | 0.708 (3/3 · mlx-jet-ad ×3) | 0.0217 / 0.0217 | 1.279% / 1.277% | 932.3 / 965.1 | 164.9 / 1016.1 |
| poisson2d-8192 | nexde-cuda-torch | 3.474 (3/3 · mlx-jet-ad ×3) | 1.892 (3/3 · pinnx ×3) | 5.684 (3/3 · mlx-jet-ad ×3) | 0.0218 / 0.0217 | 1.279% / 1.277% | 1277.6 / 965.1 | 155.8 / 1016.1 |
| heat1d-4096 | nexde | 0.711 (3/3 · mlx-jet-ad ×3) | 1.995 (3/3 · pinnx ×3) | 0.850 (3/3 · mlx-jet-ad ×3) | 0.00531 / 0.00528 | 1.145% / 1.145% | 957.9 / 963.8 | 72.6 / 189.6 |
| heat1d-4096 | nexde-cuda-torch | 3.824 (3/3 · mlx-jet-ad ×3) | 1.714 (3/3 · pinnx ×3) | 7.238 (3/3 · mlx-jet-ad ×3) | 0.00527 / 0.00528 | 1.143% / 1.145% | 1307.4 / 963.8 | 124.7 / 189.6 |
| heat1d-8192 | nexde | 0.678 (3/3 · mlx-jet-ad ×3) | 2.524 (3/3 · pinnx ×3) | 0.812 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00497 / 0.00498 | 1.158% / 1.158% | 958.0 / 963.9 | 153.2 / 671.6 |
| heat1d-8192 | nexde-cuda-torch | 3.607 (3/3 · mlx-jet-ad ×3) | 2.147 (3/3 · pinnx ×3) | 7.116 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00499 / 0.00498 | 1.159% / 1.158% | 1307.9 / 963.9 | 144.3 / 671.6 |
| inverse-diffusion | nexde | 0.765 (2/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.501 (3/3 · pinnx ×3) | 0.847 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00267 / 0.00269 | 0.122% / 0.123% | 961.1 / 1000.4 | 14.7 / 16.7 |
| inverse-diffusion | nexde-cuda-torch | 3.934 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.674 (3/3 · pinnx ×3) | 6.534 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00267 / 0.00269 | 0.123% / 0.123% | 1307.4 / 1000.4 | 107.2 / 16.7 |
| damped-oscillator | nexde | 0.874 (3/3 · mlx-jet-ad ×3) | 4.721 (3/3 · pinnx ×3) | 0.973 (3/3 · mlx-jet-ad ×3) | 5.43e-05 / 5.42e-05 | 0.102% / 0.102% | 920.5 / 907.0 | 11.3 / 17.1 |
| damped-oscillator | nexde-cuda-torch | 4.149 (3/3 · mlx-jet-ad ×3) | 3.536 (3/3 · pinnx ×3) | 7.545 (3/3 · mlx-jet-ad ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1263.6 / 907.0 | 106.0 / 17.1 |
| clamped-beam | nexde | 0.485 (3/3 · mlx-jet-ad ×3) | 2.808 (3/3 · pinnx ×3) | 0.726 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 958.0 / 1050.7 | 22.1 / 56.8 |
| clamped-beam | nexde-cuda-torch | 3.354 (3/3 · mlx-jet-ad ×3) | 2.293 (3/3 · pinnx ×3) | 8.588 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 1329.1 / 1050.7 | 110.6 / 56.8 |
| caputo | nexde | 0.908 (3/3 · mlx-ad ×3) | 2.733 (3/3 · pinnx ×3) | 0.963 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 939.7 / 941.9 | 27.4 / 30.6 |
| caputo | nexde-cuda-torch | 4.977 (3/3 · mlx-ad ×3) | 2.435 (3/3 · pinnx ×3) | 7.528 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 1326.9 / 941.9 | 108.0 / 30.6 |
| condition-bundle | nexde | 0.805 (3/3 · mlx-jet-ad ×3) | 2.559 (3/3 · pinnx ×3) | 0.874 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 916.1 / 917.7 | 28.1 / 39.7 |
| condition-bundle | nexde-cuda-torch | 4.404 (3/3 · mlx-jet-ad ×3) | 2.288 (3/3 · pinnx ×3) | 6.563 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 1305.7 / 917.7 | 108.9 / 39.7 |
| spherical-shell | nexde | 0.659 (3/3 · mlx-jet-ad ×3) | 2.487 (3/3 · pinnx ×3) | 0.799 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1034.6 / 1072.6 | 21.3 / 66.7 |
| spherical-shell | nexde-cuda-torch | 3.380 (3/3 · mlx-jet-ad ×3) | 1.597 (3/3 · pinnx ×3) | 7.987 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1389.4 / 1072.6 | 113.7 / 66.7 |
| inverse-field | nexde | 0.843 (3/3 · mlx-jet-ad ×3) | 4.554 (3/3 · pinnx ×3) | 0.870 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1108.4 / 1114.4 | 11.7 / 13.8 |
| inverse-field | nexde-cuda-torch | 3.473 (3/3 · mlx-jet-ad ×3) | 3.071 (3/3 · pinnx ×3) | 5.583 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1263.6 / 1114.4 | 106.1 / 13.8 |
| index1-dae | nexde | 0.832 (3/3 · mlx-jet-ad ×3) | 4.760 (3/3 · pinnx ×3) | 0.980 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1090.3 / 1087.3 | 11.6 / 18.9 |
| index1-dae | nexde-cuda-torch | 3.834 (3/3 · mlx-jet-ad ×3) | 3.577 (3/3 · pinnx ×3) | 6.861 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1259.7 / 1087.3 | 106.0 / 18.9 |
