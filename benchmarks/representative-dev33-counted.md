# NeXDE dev33 at 1,500 counted optimizer updates

The installed preview ran 13 frozen ODE, PDE, and DAE workloads at three paired seeds. The Apple CPU, Apple Metal, and NVIDIA CUDA panels completed 171, 117, and 195 trials respectively. Every trial reported 1,500 completed Adam updates. Each pair shared initial weights, collocation data, full batches, precision, and the learning-rate schedule. The first two clocks apply the final common-loss and independent field and coefficient checks to each seed. Time to target measures the first successful held-out check separately. [Protocol](nexde-protocol.md) · [Frozen workloads](target_suite.json) · [Raw trials and checksums](data/representative-dev33-counted/)

Ratios use the fastest eligible external control for each workload, seed, and clock. The gate requires every planned pair to qualify and a one-sided 95% upper ratio no larger than 0.85.

| Device | Fresh ratio / upper | Warm ratio / upper | Target ratio / upper |
|---|---:|---:|---:|
| Apple CPU | **0.617 / 0.632** | 0.849 / 0.932 | **0.309 / 0.315** |
| Apple Metal | **0.758 / 0.769** | **0.631 / 0.641** | 0.857 / 0.864 |
| NVIDIA CUDA | 0.657 / — | 2.127 / 2.181 | 0.839 / 0.852 |

All fresh and warm pairs qualified on Apple CPU and Metal. Against each clock's selected control, the largest absolute same-seed final loss differences were 0.31% on CPU and 2.58% on Metal. CPU-XLA used 17.7–24.6% less warm time than compiled JAX on all four 4,096- and 8,192-point Poisson and heat workloads. The native CPU diagnostic used 34.0–58.7% more warm time on those same workloads. Metal used 68.3% less warm time on the clamped beam and 36.0% less on the Caputo equation.

On NVIDIA CUDA, all 39 pairs met the elapsed-work and final common-loss checks against the selected fresh controls. One pair missed the independent coefficient comparison. At seed 80329 on inverse diffusion, the NeXDE CUDA MLX fit had 34.9 ppm relative diffusivity error and the fastest fresh MLX control had 12.5 ppm. Their final common losses were 0.00266995 and 0.00268524. Among the 38 qualified pairs, NeXDE used 34.3% less fresh time at the median. PINNx led every warm pair and used about 47% of NeXDE's warm time at the paired median. All 39 warm pairs matched the accuracy gates, with a maximum absolute final-loss difference of 3.15%. [CUDA trials](data/representative-dev33-counted/cuda-counted.jsonl)

Each trial started a new process. The fresh clock paid for startup, setup, compilation when needed, fitting, and validation. The warm clock summed synchronized fitting blocks after the first block. JAX persistent compilation caching was disabled and the CUDA driver cache was disabled on the NVIDIA panel. Installed framework caches were available to the other runtimes. The raw rows retain both absolute times, every final validation, and peak host and device memory where the runtime exposes it.

### Apple CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.617 | 0.632 | Passed |
| Warm fit | 39/39 | 0.849 | 0.932 | Missed or incomplete |
| Time to target | 39/39 | 0.309 | 0.315 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.565 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.153 (3/3 · jax-jvp ×3) | 0.188 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000657 / 0.000657 | 0.015% / 0.015% | 54.8 / 317.8 | — / — |
| poisson2d-4096 | nexde-xla | 0.821 (3/3 · jax-jvp ×3) | 0.806 (3/3 · jax-jvp ×3) | 0.827 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 335.8 / 339.5 | — / — |
| poisson2d-4096 | nexde | 1.111 (3/3 · jax-jvp ×3) | 1.546 (3/3 · jax-jvp ×3) | 0.784 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 74.7 / 339.5 | — / — |
| poisson2d-8192 | nexde-xla | 0.769 (3/3 · jax-jvp ×3) | 0.754 (3/3 · jax-jvp ×3) | 0.769 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 360.2 / 355.2 | — / — |
| poisson2d-8192 | nexde | 1.314 (3/3 · jax-jvp ×3) | 1.578 (3/3 · jax-jvp ×3) | 1.005 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 109.1 / 355.2 | — / — |
| heat1d-4096 | nexde-xla | 0.776 (3/3 · jax-jvp ×3) | 0.756 (3/3 · jax-jvp ×3) | 0.796 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 327.3 / 340.7 | — / — |
| heat1d-4096 | nexde | 0.938 (3/3 · jax-jvp ×3) | 1.340 (3/3 · jax-jvp ×3) | 0.442 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 69.5 / 340.7 | — / — |
| heat1d-8192 | nexde-xla | 0.817 (3/3 · jax-jvp ×3) | 0.823 (3/3 · jax-jvp ×3) | 0.804 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 351.2 / 372.6 | — / — |
| heat1d-8192 | nexde | 1.267 (3/3 · jax-jvp ×3) | 1.587 (3/3 · jax-jvp ×3) | 0.707 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 97.2 / 372.6 | — / — |
| inverse-diffusion | nexde | 0.632 (3/3 · jax-jvp ×3) | 1.354 (3/3 · jax-jvp ×3) | 0.341 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 49.1 / 318.3 | — / — |
| damped-oscillator | nexde | 0.444 (3/3 · jax-jet-ad ×3) | 0.834 (3/3 · jax-jet-ad ×3) | 0.201 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 46.5 / 317.6 | — / — |
| clamped-beam | nexde | 0.500 (3/3 · jax-jvp ×3) | 0.776 (3/3 · jax-jvp ×3) | 0.132 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 62.9 / 344.7 | — / — |
| clamped-beam | nexde-xla | 0.616 (3/3 · jax-jvp ×3) | 0.530 (3/3 · jax-jvp ×3) | 0.731 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 322.4 / 344.7 | — / — |
| caputo | nexde | 0.686 (3/3 · jax-jvp ×3) | 1.311 (3/3 · jax-jvp ×3) | 0.338 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 49.9 / 304.7 | — / — |
| condition-bundle | nexde | 0.599 (3/3 · jax-jet-ad ×3) | 1.159 (3/3 · jax-jet-ad ×3) | 0.295 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000611 / 0.000611 | 1.205% / 1.205% | 55.8 / 327.7 | — / — |
| spherical-shell | nexde | 0.617 (3/3 · jax-jvp ×3) | 1.063 (3/3 · jax-jvp ×3) | 0.272 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 70.0 / 363.1 | — / — |
| inverse-field | nexde | 0.512 (3/3 · jax-jet-ad ×3) | 1.112 (3/3 · jax-jet-ad ×3) | 0.312 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 51.2 / 327.6 | — / — |
| index1-dae | nexde | 0.415 (3/3 · jax-jet-ad ×3) | 0.822 (3/3 · jax-jet-ad ×3) | 0.188 (3/3 · jax-jet-ad ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 51.1 / 311.2 | — / — |

### Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.758 | 0.769 | Passed |
| Warm fit | 39/39 | 0.631 | 0.641 | Passed |
| Time to target | 39/39 | 0.857 | 0.864 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.929 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.630 (3/3 · mlx-ad ×3) | 1.157 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.2 / 74.5 | 47.2 / 40.6 |
| poisson2d-4096 | nexde | 0.646 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.541 (3/3 · mlx-ad ×3) | 0.740 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0248 | 1.126% / 1.129% | 72.8 / 78.9 | 211.6 / 195.1 |
| poisson2d-8192 | nexde | 0.606 (3/3 · mlx-ad ×3) | 0.580 (3/3 · mlx-ad ×3) | 0.579 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.3 / 79.0 | 419.2 / 387.7 |
| heat1d-4096 | nexde | 0.747 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.636 (3/3 · mlx-ad ×3) | 1.002 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 72.9 / 78.8 | 186.5 / 161.4 |
| heat1d-8192 | nexde | 0.719 (3/3 · mlx-ad ×3) | 0.666 (3/3 · mlx-ad ×3) | 0.828 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 73.4 / 79.3 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.895 (3/3 · mlx-ad ×3) | 0.627 (3/3 · mlx-ad ×3) | 1.014 (3/3 · mlx-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 72.4 / 75.4 | 42.8 / 27.5 |
| damped-oscillator | nexde | 1.325 (3/3 · mlx-jet-ad ×3) | 0.703 (3/3 · mlx-jet-ad ×3) | 1.725 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 72.8 / 72.8 | 31.7 / 34.2 |
| clamped-beam | nexde | 0.334 (3/3 · mlx-jet-ad ×3) | 0.317 (3/3 · mlx-jet-ad ×3) | 0.689 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 71.8 / 83.1 | 71.2 / 118.9 |
| caputo | nexde | 0.631 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.640 (3/3 · mlx-ad ×3) | 0.619 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 71.5 / 71.2 | 78.0 / 56.8 |
| condition-bundle | nexde | 0.783 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.648 (3/3 · mlx-ad ×3) | 0.864 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 72.1 / 72.1 | 71.4 / 81.2 |
| spherical-shell | nexde | 0.719 (3/3 · mlx-jet-ad ×3) | 0.531 (3/3 · mlx-jet-ad ×3) | 0.832 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.3 / 80.9 | 49.1 / 134.8 |
| inverse-field | nexde | 1.037 (3/3 · mlx-jet-ad ×3) | 0.738 (3/3 · mlx-jet-ad ×3) | 1.222 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 73.7 / 74.4 | 22.7 / 29.7 |
| index1-dae | nexde | 1.030 (3/3 · mlx-jet-ad ×3) | 0.632 (3/3 · mlx-jet-ad ×3) | 1.477 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 71.9 / 71.9 | 33.6 / 36.3 |

### NVIDIA CUDA

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 38/39 | 0.657 | — | Missed or incomplete |
| Warm fit | 39/39 | 2.127 | 2.181 | Missed or incomplete |
| Time to target | 39/39 | 0.839 | 0.852 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.738 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.716 (3/3 · pinnx ×3) | 0.925 (3/3 · mlx-jet-ad ×3) | 0.000243 / 0.000244 | 0.005% / 0.005% | 916.5 / 989.3 | 18.1 / 20.3 |
| poisson1d | nexde-cuda-torch | 2.256 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.795 (3/3 · pinnx ×3) | 4.152 (3/3 · mlx-jet-ad ×3) | 0.000244 / 0.000244 | 0.005% / 0.005% | 1252.0 / 989.3 | 13.8 / 20.3 |
| poisson2d-4096 | nexde | 0.611 (3/3 · mlx-jet-ad ×3) | 1.267 (3/3 · pinnx ×3) | 0.778 (3/3 · mlx-jet-ad ×3) | 0.0247 / 0.0248 | 1.128% / 1.129% | 919.2 / 965.5 | 110.4 / 221.3 |
| poisson2d-4096 | nexde-cuda-torch | 1.926 (3/3 · mlx-jet-ad ×3) | 1.296 (3/3 · pinnx ×3) | 3.206 (3/3 · mlx-jet-ad ×3) | 0.0246 / 0.0248 | 1.125% / 1.129% | 1260.1 / 965.5 | 44.5 / 221.3 |
| poisson2d-8192 | nexde | 0.569 (3/3 · mlx-jet-ad ×3) | 1.857 (3/3 · pinnx ×3) | 0.675 (3/3 · mlx-jet-ad ×3) | 0.0217 / 0.0217 | 1.279% / 1.277% | 920.1 / 966.2 | 215.8 / 899.5 |
| poisson2d-8192 | nexde-cuda-torch | 1.786 (3/3 · mlx-jet-ad ×3) | 1.796 (3/3 · pinnx ×3) | 2.718 (3/3 · mlx-jet-ad ×3) | 0.0218 / 0.0217 | 1.279% / 1.277% | 1262.0 / 966.2 | 79.6 / 899.5 |
| heat1d-4096 | nexde | 0.658 (3/3 · mlx-jet-ad ×3) | 1.767 (3/3 · pinnx ×3) | 0.789 (3/3 · mlx-jet-ad ×3) | 0.00531 / 0.00528 | 1.143% / 1.145% | 919.9 / 964.0 | 89.7 / 171.3 |
| heat1d-4096 | nexde-cuda-torch | 1.964 (3/3 · mlx-jet-ad ×3) | 1.709 (3/3 · pinnx ×3) | 3.600 (3/3 · mlx-jet-ad ×3) | 0.00527 / 0.00528 | 1.143% / 1.145% | 1287.6 / 964.0 | 37.8 / 171.3 |
| heat1d-8192 | nexde | 0.634 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.127 (3/3 · pinnx ×3) | 0.808 (3/3 · mlx-jet-ad ×3) | 0.00495 / 0.00498 | 1.158% / 1.158% | 920.9 / 963.7 | 176.8 / 412.0 |
| heat1d-8192 | nexde-cuda-torch | 1.897 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.107 (3/3 · pinnx ×3) | 3.472 (3/3 · mlx-jet-ad ×3) | 0.00499 / 0.00498 | 1.159% / 1.158% | 1290.4 / 963.7 | 67.0 / 412.0 |
| inverse-diffusion | nexde | 0.784 (2/3 · mlx-ad ×3) | 4.743 (3/3 · pinnx ×3) | 0.853 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00267 / 0.00269 | 0.122% / 0.123% | 962.0 / 1001.2 | 14.6 / 17.7 |
| inverse-diffusion | nexde-cuda-torch | 2.185 (3/3 · mlx-ad ×3) | 3.785 (3/3 · pinnx ×3) | 3.369 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00267 / 0.00269 | 0.123% / 0.123% | 1285.9 / 1001.2 | 13.8 / 17.7 |
| damped-oscillator | nexde | 0.764 (3/3 · mlx-jet-ad ×3) | 3.645 (3/3 · pinnx ×3) | 0.910 (3/3 · mlx-jet-ad ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 885.9 / 914.5 | 14.0 / 17.8 |
| damped-oscillator | nexde-cuda-torch | 2.423 (3/3 · mlx-jet-ad ×3) | 3.502 (3/3 · pinnx ×3) | 4.240 (3/3 · mlx-jet-ad ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1253.5 / 914.5 | 12.1 / 17.8 |
| clamped-beam | nexde | 0.399 (3/3 · mlx-jet-ad ×3) | 1.830 (3/3 · pinnx ×3) | 0.682 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 910.9 / 1050.9 | 43.4 / 56.8 |
| clamped-beam | nexde-cuda-torch | 1.526 (3/3 · mlx-jet-ad ×3) | 2.401 (3/3 · pinnx ×3) | 3.429 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 1308.0 / 1050.9 | 21.0 / 56.8 |
| caputo | nexde | 0.904 (3/3 · mlx-ad ×3) | 2.917 (3/3 · pinnx ×3) | 0.891 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 940.7 / 941.4 | 27.4 / 29.3 |
| caputo | nexde-cuda-torch | 2.931 (3/3 · mlx-ad ×3) | 2.480 (3/3 · pinnx ×3) | 4.203 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 1311.3 / 941.4 | 16.2 / 29.3 |
| condition-bundle | nexde | 0.673 (3/3 · mlx-jet-ad ×3) | 1.938 (3/3 · pinnx ×3) | 0.787 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 895.7 / 918.4 | 39.1 / 38.9 |
| condition-bundle | nexde-cuda-torch | 2.567 (3/3 · mlx-jet-ad ×3) | 2.247 (3/3 · pinnx ×3) | 3.544 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 1252.9 / 918.4 | 17.2 / 38.9 |
| spherical-shell | nexde | 0.449 (3/3 · mlx-jet-ad ×3) | 1.248 (3/3 · pinnx ×3) | 0.658 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 960.5 / 1058.4 | 44.5 / 67.7 |
| spherical-shell | nexde-cuda-torch | 1.488 (3/3 · mlx-jet-ad ×3) | 1.556 (3/3 · pinnx ×3) | 3.110 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1369.6 / 1058.4 | 21.0 / 67.7 |
| inverse-field | nexde | 0.887 (3/3 · mlx-jet-ad ×3) | 4.624 (3/3 · pinnx ×3) | 0.927 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1109.3 / 1115.1 | 9.8 / 14.5 |
| inverse-field | nexde-cuda-torch | 2.016 (3/3 · mlx-jet-ad ×3) | 3.113 (3/3 · pinnx ×3) | 3.037 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1249.3 / 1115.1 | 12.2 / 14.5 |
| index1-dae | nexde | 0.648 (3/3 · mlx-jet-ad ×3) | 2.944 (3/3 · pinnx ×3) | 0.896 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1043.2 / 1087.4 | 24.3 / 18.7 |
| index1-dae | nexde-cuda-torch | 2.191 (3/3 · mlx-jet-ad ×3) | 3.756 (3/3 · pinnx ×3) | 3.849 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1244.1 / 1087.4 | 12.2 / 18.7 |

## Reproduce

Install the wheel whose SHA-256 matches the recorded run and recreate the runtime versions from its metadata. Run on one platform at a time. On CUDA, select the same GPU for all arms using `CUDA_VISIBLE_DEVICES`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTORCH_ENABLE_MPS_FALLBACK=0
export NVIDIA_TF32_OVERRIDE=0 MLX_ENABLE_TF32=0 CUDA_CACHE_DISABLE=1
python benchmarks/compare_nexde.py --device "$DEVICE" --wheel "$WHEEL" > results.jsonl
python benchmarks/summarize_nexde.py --markdown results.jsonl
```
