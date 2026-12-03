# NeXDE 0.9.4.dev12 representative performance

The installed preview ran 501 fresh processes across 13 ODE, PDE, and DAE workloads with seeds 80311, 80317, and 80329. The original score uses 1,500 Adam updates per arm. The staged score uses 200 Adam updates followed by 20 readout updates on the two inverse problems. The remaining NeXDE routes and all external controls retain the original schedule. All arms use the frozen models, seed-specific initial weights and points, common residual loss, and independent field and coefficient checks. [Frozen protocol](nexde-protocol.md#predeclared-inverse-refinement)

The current equal-update gate uses the Adam rows below and checks the final common loss of each matched seed. All 39 pairs on each device passed that loss check. The staged rows preserve the earlier target-time experiment, where two inverse cases use 220 updates. [Current equal-update comparison](../README.md#representative-equal-update-benchmarks)

## Suite results

Each cell shows the median paired NeXDE-to-control time ratio and its one-sided 95% upper bound. A ratio below one favors NeXDE. Bold cells cleared the 15% gate, which requires all 39 pairs and an upper bound at or below 0.85. The scorer selects the fastest eligible external control independently for each case, seed, and clock.

| Device | Schedule | Fresh median / upper | Warm median / upper | Target median / upper |
|---|---|---:|---:|---:|
| Apple M3 Max CPU | Adam | **0.644 / 0.659** | 0.927 / 0.935 | **0.316 / 0.340** |
| Apple M3 Max CPU | Staged inverse | **0.629 / 0.631** | **0.825 / 0.826** | **0.245 / 0.316** |
| Apple M3 Max Metal | Adam | **0.659 / 0.706** | **0.613 / 0.627** | **0.787 / 0.789** |
| Apple M3 Max Metal | Staged inverse | **0.654 / 0.703** | **0.604 / 0.607** | **0.779 / 0.827** |
| NVIDIA RTX PRO 5000 Blackwell | Adam | **0.757 / 0.769** | 2.744 / 2.755 | 0.859 / 0.861 |
| NVIDIA RTX PRO 5000 Blackwell | Staged inverse | **0.696 / 0.703** | 2.501 / 2.516 | 0.869 / 0.873 |

On Apple CPU, the predeclared CPU-XLA route used 17.5–23.6% less fresh time across the 4,096- and 8,192-point Poisson and heat cases. The default CPU route took longer at the fixed budget on all four cases. Its peak host memory was lower than the compiled control on those four rows.

On Metal, the fourth-order beam and Caputo reached the common target 35.8% and 39.8% sooner. The damped oscillator and DAE took 9.6% and 6.6% longer to reach that target.

On CUDA, the staged schedule used 30.4% less fresh time and reached the common target 13.1% sooner. The target gate remains open. PINNx led all 39 staged warm comparisons, and CUDA Caputo reached its common target 1.5% sooner. Inverse diffusion reached its target 1.6% later with the staged schedule.

For CUDA inverse diffusion seed 80329, original Adam reached a coefficient error of 34.87 ppm. Compiled MLX jet AD was the fastest fresh control at 1.8291 s, with 55.49 ppm error. The similar-time MLX AD arm reached 12.46 ppm, and original Adam missed that pair's 23.70 ppm limit. The staged fit took 0.987 s and reached 1.07 ppm. It qualified against both compiled controls. [Prior representative replay](representative-dev10.md)

Fresh time includes startup, setup, compilation, fitting, synchronization, and final validation. Warm fit excludes the first Adam block. The staged warm clock includes readout preparation, which the raw rows also time separately. Time to target pays through the first passing independent check. The driver and JAX disk compilation caches were disabled. CUDA also disabled the TorchInductor caches. The operating system and installed MLX backend can reuse standard compiled kernels. These are fresh-process measurements.

## Raw data and reproduction

| Device and precision | Fresh processes | Wheel SHA-256 | Raw records |
|---|---:|---|---|
| Apple M3 Max CPU, float64 | 177 | `92617a3cc72502ef1300dc726f2e7c23d19a2e27760478d3bb2db1715a36794d` | [CPU JSONL](data/representative-dev12/cpu.jsonl) |
| Apple M3 Max Metal, float32 | 123 | `92617a3cc72502ef1300dc726f2e7c23d19a2e27760478d3bb2db1715a36794d` | [METAL JSONL](data/representative-dev12/metal.jsonl) |
| NVIDIA RTX PRO 5000 Blackwell, float32 | 201 | `e5c0619ce18a7c44aeb3894849672594cd495c6f53479fe5784b228723ce721b` | [CUDA JSONL](data/representative-dev12/cuda.jsonl) |

The wheel source is commit `61533cfe85580d4241d66b67ec83aa615f3c3641`. The records contain every method and seed, including absolute times, final common loss, independent errors, peak memory, runtime versions, and frozen input hashes. The CUDA runner verified the selected physical device and ran with full float32. [Raw data checksums](data/representative-dev12/SHA256SUMS) · [Runner checksums](nexde_compare.sha256) · [Clean installs and artifact hashes](data/affine-readout-dev12/verification.json)

```sh
(cd benchmarks/data/representative-dev12 && shasum -a 256 -c SHA256SUMS)
shasum -a 256 -c benchmarks/nexde_compare.sha256
python benchmarks/compare_representative_schedules.py --summary benchmarks/data/representative-dev12/cuda.jsonl --markdown
```

For the seven released-library benchmarks, see the absolute timings and loss reached by each library on Poisson and heat. [Direct comparisons](../README.md#published-library-benchmarks) · [Per-seed library evidence](published-cpu-dev8.md)

## Per-case timing ratios, losses, and memory

The tables include the 1,500-update Adam arms, the two staged inverse arms, and the alternative NeXDE routes. Each count shows how many of the three pairs qualified and which control supplied that clock. Loss, held-out field error, and allocator peaks show NeXDE / the selected fresh-time control. Host memory is peak RSS. Device memory is the runtime allocator's peak where available.

### Apple M3 Max CPU

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.599 (3/3 · jax-jvp ×3) | 1.246 (3/3 · jax-jvp ×3) | 0.197 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000657 / 0.000657 | 0.015% / 0.015% | 55.3 / 287.6 | — / — |
| poisson2d-4096 | nexde-xla | 0.803 (3/3 · jax-jvp ×3) | 0.786 (3/3 · jax-jvp ×3) | 0.810 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 304.5 / 313.1 | — / — |
| poisson2d-4096 | nexde | 1.212 (3/3 · jax-jvp ×3) | 1.695 (3/3 · jax-jvp ×3) | 0.832 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 74.5 / 313.1 | — / — |
| poisson2d-8192 | nexde-xla | 0.764 (3/3 · jax-jvp ×3) | 0.755 (3/3 · jax-jvp ×3) | 0.776 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 329.1 / 363.4 | — / — |
| poisson2d-8192 | nexde | 1.413 (3/3 · jax-jvp ×3) | 1.698 (3/3 · jax-jvp ×3) | 1.073 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 108.3 / 363.4 | — / — |
| heat1d-4096 | nexde-xla | 0.797 (3/3 · jax-jvp ×3) | 0.790 (3/3 · jax-jvp ×3) | 0.824 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 299.4 / 300.5 | — / — |
| heat1d-4096 | nexde | 1.082 (3/3 · jax-jvp ×3) | 1.571 (3/3 · jax-jvp ×3) | 0.518 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 69.7 / 300.5 | — / — |
| heat1d-8192 | nexde-xla | 0.825 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.826 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 318.8 / 345.0 | — / — |
| heat1d-8192 | nexde | 1.335 (3/3 · jax-jvp ×3) | 1.673 (3/3 · jax-jvp ×3) | 0.768 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 98.2 / 345.0 | — / — |
| inverse-diffusion | nexde-readout | 0.139 (3/3 · jax-jvp ×3) | 0.164 (3/3 · jax-jvp ×3) | 0.194 (3/3 · jax-jvp ×3) | 2.54e-09 / 0.00186 | 0.000% / 0.095% | 56.7 / 287.0 | — / — |
| inverse-diffusion | nexde | 0.644 (3/3 · jax-jvp ×3) | 1.417 (3/3 · jax-jvp ×3) | 0.351 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 55.4 / 287.0 | — / — |
| damped-oscillator | nexde | 0.467 (3/3 · jax-jet-ad ×3) | 0.918 (3/3 · jax-jet-ad ×3) | 0.211 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 50.2 / 286.0 | — / — |
| clamped-beam | nexde | 0.439 (3/3 · jax-jvp ×3) | 0.642 (3/3 · jax-jvp ×3) | 0.136 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 61.1 / 338.7 | — / — |
| clamped-beam | nexde-xla | 0.515 (3/3 · jax-jvp ×3) | 0.398 (3/3 · jax-jvp ×3) | 0.735 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 295.3 / 338.7 | — / — |
| caputo | nexde | 0.699 (3/3 · jax-jvp ×3) | 1.380 (3/3 · jax-jvp ×3) | 0.337 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 55.3 / 274.3 | — / — |
| condition-bundle | nexde | 0.629 (3/3 · jax-jet-ad ×3) | 1.261 (3/3 · jax-jet-ad ×3) | 0.316 (3/3 · jax-jvp ×3) | 0.000611 / 0.000611 | 1.205% / 1.205% | 55.0 / 295.6 | — / — |
| spherical-shell | nexde | 0.811 (3/3 · jax-jvp ×3) | 1.461 (3/3 · jax-jvp ×3) | 0.340 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 71.3 / 327.4 | — / — |
| inverse-field | nexde-readout | 0.133 (3/3 · jax-jet-ad ×3) | 0.182 (3/3 · jax-jet-ad ×3) | 0.180 (3/3 · jax-jet-ad ×3) | 2.77e-13 / 0.0176 | 0.000% / 1.604% | 52.4 / 300.8 | — / — |
| inverse-field | nexde | 0.513 (3/3 · jax-jet-ad ×3) | 1.138 (3/3 · jax-jet-ad ×3) | 0.299 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 50.6 / 300.8 | — / — |
| index1-dae | nexde | 0.449 (3/3 · jax-jet-ad ×3) | 0.923 (3/3 · jax-jet-ad ×3) | 0.219 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 50.2 / 282.6 | — / — |

### Apple M3 Max Metal

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.712 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.613 (3/3 · mlx-ad ×3) | 0.836 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000243 | 0.005% / 0.005% | 69.6 / 72.0 | 47.2 / 78.7 |
| poisson2d-4096 | nexde | 0.561 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.520 (3/3 · mlx-ad ×3) | 0.594 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0248 | 1.126% / 1.129% | 71.4 / 78.1 | 211.7 / 200.3 |
| poisson2d-8192 | nexde | 0.559 (3/3 · mlx-ad ×3) | 0.559 (3/3 · mlx-ad ×3) | 0.518 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 72.0 / 77.8 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.655 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.611 (3/3 · mlx-ad ×3) | 0.827 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 71.7 / 77.7 | 186.5 / 163.5 |
| heat1d-8192 | nexde | 0.703 (3/3 · mlx-ad ×3) | 0.641 (3/3 · mlx-ad ×3) | 0.775 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 72.5 / 79.2 | 370.1 / 319.2 |
| inverse-diffusion | nexde-readout | 0.202 (3/3 · mlx-jet-ad ×3) | 0.254 (3/3 · mlx-ad ×3) | 0.299 (3/3 · mlx-jet-ad ×3) | 4.41e-09 / 0.00266 | 0.001% / 0.122% | 74.2 / 73.8 | 25.9 / 75.7 |
| inverse-diffusion | nexde | 0.822 (3/3 · mlx-jet-ad ×3) | 0.627 (3/3 · mlx-ad ×3) | 0.949 (3/3 · mlx-jet-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 71.3 / 73.8 | 42.9 / 75.7 |
| damped-oscillator | nexde | 0.892 (3/3 · mlx-jet-ad ×3) | 0.675 (3/3 · mlx-jet-ad ×3) | 1.096 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 71.8 / 73.0 | 31.7 / 46.3 |
| clamped-beam | nexde | 0.327 (3/3 · mlx-jet-ad ×3) | 0.300 (3/3 · mlx-jet-ad ×3) | 0.642 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 70.3 / 81.8 | 66.0 / 118.7 |
| caputo | nexde | 0.652 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.719 (3/3 · mlx-ad ×3) | 0.602 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 70.0 / 70.6 | 74.7 / 66.4 |
| condition-bundle | nexde | 0.735 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.679 (3/3 · mlx-ad ×3) | 0.830 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 71.6 / 71.2 | 71.4 / 99.3 |
| spherical-shell | nexde | 0.648 (3/3 · mlx-jet-ad ×3) | 0.484 (3/3 · mlx-jet-ad ×3) | 0.787 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.3 / 80.8 | 47.0 / 134.8 |
| inverse-field | nexde-readout | 0.283 (3/3 · mlx-jet-ad ×3) | 0.366 (3/3 · mlx-jet-ad ×3) | 0.444 (3/3 · mlx-jet-ad ×3) | 1.74e-12 / 0.00674 | 0.000% / 0.862% | 78.2 / 74.7 | 21.5 / 36.0 |
| inverse-field | nexde | 0.706 (3/3 · mlx-jet-ad ×3) | 0.709 (3/3 · mlx-jet-ad ×3) | 0.701 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 73.0 / 74.7 | 21.9 / 36.0 |
| index1-dae | nexde | 0.852 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.612 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 1.066 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 70.6 / 72.2 | 32.9 / 43.0 |

### NVIDIA RTX PRO 5000 Blackwell

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.745 (3/3 · mlx-jet-ad ×3) | 4.089 (3/3 · pinnx ×3) | 0.857 (3/3 · mlx-jet-ad ×3) | 0.000243 / 0.000244 | 0.005% / 0.005% | 921.2 / 944.3 | 19.9 / 31.0 |
| poisson1d | nexde-cuda-torch | 4.098 (3/3 · mlx-jet-ad ×3) | 3.841 (3/3 · pinnx ×3) | 8.065 (3/3 · mlx-jet-ad ×3) | 0.000244 / 0.000244 | 0.005% / 0.005% | 1271.2 / 944.3 | 107.2 / 31.0 |
| poisson2d-4096 | nexde | 0.677 (3/3 · mlx-jet-ad ×3) | 1.499 (3/3 · pinnx ×3) | 0.793 (3/3 · mlx-jet-ad ×3) | 0.0247 / 0.0248 | 1.128% / 1.129% | 937.6 / 964.8 | 84.6 / 210.4 |
| poisson2d-4096 | nexde-cuda-torch | 3.616 (3/3 · mlx-jet-ad ×3) | 1.288 (3/3 · pinnx ×3) | 6.230 (3/3 · mlx-jet-ad ×3) | 0.025 / 0.0248 | 1.132% / 1.129% | 1277.4 / 964.8 | 130.6 / 210.4 |
| poisson2d-8192 | nexde | 0.601 (3/3 · mlx-jet-ad ×3) | 1.996 (3/3 · pinnx ×3) | 0.691 (3/3 · mlx-jet-ad ×3) | 0.0217 / 0.0217 | 1.279% / 1.277% | 931.7 / 964.9 | 164.9 / 943.8 |
| poisson2d-8192 | nexde-cuda-torch | 3.410 (3/3 · mlx-jet-ad ×3) | 1.794 (3/3 · pinnx ×3) | 5.634 (3/3 · mlx-jet-ad ×3) | 0.0218 / 0.0217 | 1.279% / 1.277% | 1277.0 / 964.9 | 155.8 / 943.8 |
| heat1d-4096 | nexde | 0.696 (3/3 · mlx-jet-ad ×3) | 1.967 (3/3 · pinnx ×3) | 0.826 (3/3 · mlx-jet-ad ×3) | 0.00531 / 0.00528 | 1.145% / 1.145% | 958.0 / 962.6 | 70.6 / 168.4 |
| heat1d-4096 | nexde-cuda-torch | 3.573 (3/3 · mlx-jet-ad ×3) | 1.638 (3/3 · pinnx ×3) | 6.757 (3/3 · mlx-jet-ad ×3) | 0.00527 / 0.00528 | 1.143% / 1.145% | 1307.3 / 962.6 | 124.7 / 168.4 |
| heat1d-8192 | nexde | 0.701 (3/3 · mlx-jet-ad ×3) | 2.506 (3/3 · pinnx ×3) | 0.824 (3/3 · mlx-jet-ad ×3) | 0.00497 / 0.00498 | 1.158% / 1.158% | 957.8 / 962.8 | 142.9 / 667.8 |
| heat1d-8192 | nexde-cuda-torch | 3.596 (3/3 · mlx-jet-ad ×3) | 2.077 (3/3 · pinnx ×3) | 6.891 (3/3 · mlx-jet-ad ×3) | 0.00499 / 0.00498 | 1.159% / 1.158% | 1306.9 / 962.8 | 144.3 / 667.8 |
| inverse-diffusion | nexde-readout | 0.563 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 2.199 (3/3 · pinnx ×3) | 1.016 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 4.78e-09 / 0.00266 | 0.001% / 0.122% | 1230.1 / 1000.3 | 13.0 / 16.9 |
| inverse-diffusion | nexde | 0.769 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.539 (3/3 · pinnx ×3) | 0.859 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00267 / 0.00266 | 0.122% / 0.122% | 959.7 / 1000.3 | 14.8 / 16.9 |
| inverse-diffusion | nexde-cuda-torch | 3.992 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.790 (3/3 · pinnx ×3) | 6.379 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00267 / 0.00266 | 0.123% / 0.122% | 1308.2 / 1000.3 | 107.2 / 16.9 |
| damped-oscillator | nexde | 0.846 (3/3 · mlx-jet-ad ×3) | 4.346 (3/3 · pinnx ×3) | 0.935 (3/3 · mlx-jet-ad ×3) | 5.43e-05 / 5.42e-05 | 0.102% / 0.102% | 921.1 / 905.8 | 11.3 / 18.2 |
| damped-oscillator | nexde-cuda-torch | 4.172 (3/3 · mlx-jet-ad ×3) | 3.548 (3/3 · pinnx ×3) | 7.171 (3/3 · mlx-jet-ad ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1261.9 / 905.8 | 106.0 / 18.2 |
| clamped-beam | nexde | 0.469 (3/3 · mlx-jet-ad ×3) | 2.755 (3/3 · pinnx ×3) | 0.684 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 957.2 / 1050.0 | 22.9 / 54.3 |
| clamped-beam | nexde-cuda-torch | 3.204 (3/3 · mlx-jet-ad ×3) | 2.270 (3/3 · pinnx ×3) | 8.079 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 1330.4 / 1050.0 | 110.6 / 54.3 |
| caputo | nexde | 0.928 (3/3 · mlx-ad ×3) | 2.778 (3/3 · pinnx ×3) | 0.985 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 939.5 / 940.5 | 27.4 / 30.6 |
| caputo | nexde-cuda-torch | 4.826 (3/3 · mlx-ad ×3) | 2.531 (3/3 · pinnx ×3) | 7.421 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 1328.2 / 940.5 | 108.0 / 30.6 |
| condition-bundle | nexde | 0.829 (3/3 · mlx-jet-ad ×3) | 2.480 (3/3 · pinnx ×3) | 0.931 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 916.3 / 918.0 | 28.1 / 40.4 |
| condition-bundle | nexde-cuda-torch | 4.495 (3/3 · mlx-jet-ad ×3) | 2.113 (3/3 · pinnx ×3) | 6.630 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 1306.2 / 918.0 | 108.9 / 40.4 |
| spherical-shell | nexde | 0.680 (3/3 · mlx-jet-ad ×3) | 2.501 (3/3 · pinnx ×3) | 0.836 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1034.8 / 1069.2 | 21.3 / 61.1 |
| spherical-shell | nexde-cuda-torch | 3.410 (3/3 · mlx-jet-ad ×3) | 1.581 (3/3 · pinnx ×3) | 8.024 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1390.0 / 1069.2 | 113.7 / 61.1 |
| inverse-field | nexde-readout | 0.575 (3/3 · mlx-jet-ad ×3) | 1.744 (3/3 · pinnx ×3) | 0.975 (3/3 · mlx-jet-ad ×3) | 2.75e-13 / 0.00674 | 0.000% / 0.862% | 1233.4 / 1113.7 | 19.6 / 13.8 |
| inverse-field | nexde | 0.868 (3/3 · mlx-jet-ad ×3) | 4.660 (3/3 · pinnx ×3) | 0.912 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1109.3 / 1113.7 | 9.4 / 13.8 |
| inverse-field | nexde-cuda-torch | 3.432 (3/3 · mlx-jet-ad ×3) | 3.106 (3/3 · pinnx ×3) | 5.506 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1264.4 / 1113.7 | 106.1 / 13.8 |
| index1-dae | nexde | 0.808 (3/3 · mlx-jet-ad ×3) | 5.084 (3/3 · pinnx ×3) | 0.921 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1090.4 / 1085.9 | 11.5 / 18.3 |
| index1-dae | nexde-cuda-torch | 3.802 (3/3 · mlx-jet-ad ×3) | 3.640 (3/3 · pinnx ×3) | 6.913 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1259.8 / 1085.9 | 106.0 / 18.3 |
