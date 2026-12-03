# NeXDE 0.9.4.dev10 representative performance

The installed preview ran 501 fresh processes with zero process errors. The original 13 workloads use seeds 80311, 80317, and 80329. The Adam score uses 1,500 updates per arm. The staged score uses 200 Adam updates and 20 readout updates for the two inverse problems. All other primary routes and all external controls retain their original schedule. Models, initial weights, points, loss normalization, and held-out field and coefficient checks are matched within each seed and case. [Frozen protocol](nexde-protocol.md#predeclared-inverse-refinement)

## Suite outcomes

Each cell shows the median paired NeXDE-to-control time ratio and its one-sided 95% upper bound. A ratio below 1 favors NeXDE. Bold cells cleared the 15% gate, which requires all 39 pairs and an upper bound of at most 0.85. All 39 pairs qualified for each of the clocks below under the clock-specific selection rule.

| Device | Schedule | Fresh median / upper | Warm median / upper | Target median / upper |
|---|---|---:|---:|---:|
| Apple CPU | Adam | **0.643 / 0.647** | 0.908 / 0.918 | **0.319 / 0.345** |
| Apple CPU | Staged inverse | **0.635 / 0.643** | **0.821 / 0.844** | **0.252 / 0.319** |
| Apple Metal | Adam | **0.721 / 0.727** | **0.618 / 0.621** | 0.858 / 0.938 |
| Apple Metal | Staged inverse | **0.715 / 0.739** | **0.603 / 0.608** | 0.858 / 0.938 |
| NVIDIA CUDA | Adam | **0.753 / 0.755** | 2.575 / 2.675 | 0.862 / 0.874 |
| NVIDIA CUDA | Staged inverse | **0.694 / 0.706** | 2.468 / 2.497 | 0.874 / 0.897 |

The Apple CPU policy uses CPU-XLA on the four large Poisson and heat workloads. Those 12 paired fits all qualified. The default CPU route appears as a separate arm and took longer on all four at the fixed update budget. On Metal, the oscillator and DAE missed even the 1.0 median ratio on fresh time. The oscillator, DAE, and bundle took 59.7%, 39.0%, and 17.3% longer to the common target, respectively.

On CUDA, PINNx led the warm clock in all 39 comparisons. Caputo used 5.2% less fresh time and reached the target at essentially the same time as its selected reference. Its warm fit took 2.68 times PINNx's warm time. The beam used 53.1% less fresh time and 26.6% less time to target, with a 2.57-times warm ratio. The staged inverse policy improved the full fit and final accuracy on both inverse problems. It took 2.8% longer to the earlier common target on inverse diffusion.

For CUDA inverse-diffusion seed 80329, the original Adam estimate still has 34.87 ppm coefficient error. Compiled MLX jet AD became the fastest fresh control in this replay at 1.770 s, with 55.49 ppm error. Against MLX AD at 1.777 s, Adam still misses the stricter paired limit of 23.70 ppm. The staged fit took 0.996 s, reached 1.07 ppm, and qualified against both controls. The earlier fixed-budget miss remains recorded. [0.9.3.dev35 comparison](representative-dev35.md)

## Raw records and reproduction

| Device | Fresh processes | Installed wheel SHA-256 | Raw records |
|---|---:|---|---|
| Apple M3 Max CPU, float64 | 177 | `65c94993944b437ea831e130d1997a862c47e7ac5a7726dc95857c7560a368c0` | [CPU JSONL](data/representative-dev10/cpu.jsonl) |
| Apple M3 Max Metal, float32 | 123 | `65c94993944b437ea831e130d1997a862c47e7ac5a7726dc95857c7560a368c0` | [Metal JSONL](data/representative-dev10/metal.jsonl) |
| NVIDIA RTX PRO 5000 Blackwell, float32 | 201 | `ec5f7e5e2137d87c8eb0ce41a1a84d80430ad09f8c5f837ef7eec5696c8df829` | [CUDA JSONL](data/representative-dev10/cuda.jsonl) |

The wheel source is commit `96015dd731608eee95fb0356cc8031a6868f398f`. Raw records provide each process, runtime versions, source hashes, final loss, independent errors, and peak memory counters where the runtime exposes them. GPU runs use full float32 and an explicit physical device. CUDA uses driver 580.95.05. The driver and JAX disk compilation caches are disabled for the replay. The installed MLX runtime can reuse compiled standard kernels on disk. [Raw data checksums](data/representative-dev10/SHA256SUMS) · [Current source checksums](nexde_compare.sha256)

```sh
(cd benchmarks/data/representative-dev10 && shasum -a 256 -c SHA256SUMS)
shasum -a 256 -c benchmarks/nexde_compare.sha256
python benchmarks/compare_representative_schedules.py --summary benchmarks/data/representative-dev10/cuda.jsonl --markdown
```

## Per-case results and diagnostic routes

Fresh time includes process startup, setup, compilation, training, synchronization, and final validation. Warm fit excludes the first Adam block. The staged schedule then includes readout setup, which is also timed separately in the raw records. The common time-to-target clock includes all work through the first passing independent check. The fastest eligible control is selected independently for each clock. The count and name in parentheses show which comparisons qualified and supplied that clock. Loss, field error, and peak memory show NeXDE / the fresh-time control. The tables include each original Adam inverse arm and each staged inverse arm.


### Apple CPU

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.581 (3/3 · jax-jvp ×3) | 1.160 (3/3 · jax-jvp ×3) | 0.192 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 55.4 / 288.1 | — / — |
| poisson2d-4096 | nexde-xla | 0.782 (3/3 · jax-jvp ×3) | 0.761 (3/3 · jax-jvp ×3) | 0.810 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 310.0 / 307.0 | — / — |
| poisson2d-4096 | nexde | 1.117 (3/3 · jax-jvp ×3) | 1.524 (3/3 · jax-jvp ×3) | 0.766 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 74.2 / 307.0 | — / — |
| poisson2d-8192 | nexde-xla | 0.765 (3/3 · jax-jvp ×3) | 0.749 (3/3 · jax-jvp ×3) | 0.786 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 328.1 / 328.4 | — / — |
| poisson2d-8192 | nexde | 1.396 (3/3 · jax-jvp ×3) | 1.679 (3/3 · jax-jvp ×3) | 1.058 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 108.1 / 328.4 | — / — |
| heat1d-4096 | nexde-xla | 0.792 (3/3 · jax-jvp ×3) | 0.779 (3/3 · jax-jvp ×3) | 0.809 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 303.2 / 300.7 | — / — |
| heat1d-4096 | nexde | 1.054 (3/3 · jax-jvp ×3) | 1.523 (3/3 · jax-jvp ×3) | 0.508 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 68.8 / 300.7 | — / — |
| heat1d-8192 | nexde-xla | 0.825 (3/3 · jax-jvp ×3) | 0.821 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 318.7 / 346.1 | — / — |
| heat1d-8192 | nexde | 1.306 (3/3 · jax-jvp ×3) | 1.636 (3/3 · jax-jvp ×3) | 0.759 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 98.3 / 346.1 | — / — |
| inverse-diffusion | nexde-readout | 0.137 (3/3 · jax-jvp ×3) | 0.164 (3/3 · jax-jvp ×3) | 0.203 (3/3 · jax-jvp ×3) | 2.54e-09 / 0.00186 | 0.000% / 0.095% | 56.3 / 290.3 | — / — |
| inverse-diffusion | nexde | 0.638 (3/3 · jax-jvp ×3) | 1.374 (3/3 · jax-jvp ×3) | 0.351 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 55.4 / 290.3 | — / — |
| damped-oscillator | nexde | 0.457 (3/3 · jax-jet-ad ×3) | 0.884 (3/3 · jax-jet-ad ×3) | 0.208 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 50.2 / 290.3 | — / — |
| clamped-beam | nexde | 0.427 (3/3 · jax-jvp ×3) | 0.613 (3/3 · jax-jvp ×3) | 0.137 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 62.2 / 344.1 | — / — |
| clamped-beam | nexde-xla | 0.508 (3/3 · jax-jvp ×3) | 0.395 (3/3 · jax-jvp ×3) | 0.743 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 293.7 / 344.1 | — / — |
| caputo | nexde | 0.700 (3/3 · jax-jvp ×3) | 1.331 (3/3 · jax-jvp ×3) | 0.345 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 55.4 / 274.5 | — / — |
| condition-bundle | nexde | 0.635 (3/3 · jax-jet-ad ×3) | 1.248 (3/3 · jax-jet-ad ×3) | 0.319 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000611 / 0.000611 | 1.205% / 1.205% | 55.0 / 297.7 | — / — |
| spherical-shell | nexde | 0.824 (3/3 · jax-jvp ×3) | 1.487 (3/3 · jax-jvp ×3) | 0.330 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 68.9 / 324.9 | — / — |
| inverse-field | nexde-readout | 0.146 (3/3 · jax-jet-ad ×3) | 0.210 (3/3 · jax-jet-ad ×3) | 0.195 (3/3 · jax-jet-ad ×3) | 2.77e-13 / 0.0176 | 0.000% / 1.604% | 48.6 / 298.5 | — / — |
| inverse-field | nexde | 0.513 (3/3 · jax-jet-ad ×3) | 1.102 (3/3 · jax-jet-ad ×3) | 0.296 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 50.3 / 298.5 | — / — |
| index1-dae | nexde | 0.455 (3/3 · jax-jet-ad ×3) | 0.908 (3/3 · jax-jet-ad ×3) | 0.202 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 50.1 / 283.3 | — / — |


### Apple Metal

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.727 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.619 (3/3 · mlx-ad ×3) | 0.860 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000243 | 0.005% / 0.005% | 70.0 / 72.5 | 47.2 / 79.2 |
| poisson2d-4096 | nexde | 0.601 (3/3 · mlx-ad ×3) | 0.516 (3/3 · mlx-ad ×3) | 0.702 (3/3 · mlx-ad ×3) | 0.0246 / 0.0244 | 1.126% / 1.123% | 71.6 / 77.8 | 211.7 / 200.4 |
| poisson2d-8192 | nexde | 0.715 (3/3 · mlx-ad ×3) | 0.566 (3/3 · mlx-ad ×3) | 0.780 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 72.2 / 77.6 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.599 (3/3 · mlx-ad ×3) | 0.608 (3/3 · mlx-ad ×3) | 0.807 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 72.0 / 78.2 | 186.5 / 163.5 |
| heat1d-8192 | nexde | 0.620 (3/3 · mlx-ad ×3) | 0.633 (3/3 · mlx-ad ×3) | 0.598 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 72.6 / 78.5 | 370.1 / 319.2 |
| inverse-diffusion | nexde-readout | 0.311 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.364 (3/3 · mlx-ad ×3) | 0.515 (3/3 · mlx-jet-ad ×3) | 4.41e-09 / 0.00266 | 0.001% / 0.122% | 74.7 / 73.5 | 37.1 / 75.4 |
| inverse-diffusion | nexde | 0.635 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.626 (3/3 · mlx-ad ×3) | 0.655 (3/3 · mlx-jet-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 71.0 / 73.5 | 42.8 / 75.4 |
| damped-oscillator | nexde | 1.175 (3/3 · mlx-jet-ad ×3) | 0.676 (3/3 · mlx-jet-ad ×3) | 1.597 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 72.5 / 74.0 | 31.7 / 46.2 |
| clamped-beam | nexde | 0.292 (3/3 · mlx-jet-ad ×3) | 0.298 (3/3 · mlx-jet-ad ×3) | 0.832 (3/3 · mlx-ad-eager ×2, mlx-jet-ad ×1) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 71.1 / 81.8 | 71.0 / 120.0 |
| caputo | nexde | 0.758 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.664 (3/3 · mlx-ad ×3) | 0.814 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 70.8 / 71.5 | 77.9 / 66.4 |
| condition-bundle | nexde | 0.951 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.651 (3/3 · mlx-ad ×3) | 1.173 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 71.6 / 72.0 | 71.4 / 102.3 |
| spherical-shell | nexde | 0.721 (3/3 · mlx-jet-ad ×3) | 0.521 (3/3 · mlx-jet-ad ×3) | 0.845 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 75.7 / 79.6 | 47.0 / 135.4 |
| inverse-field | nexde-readout | 0.311 (3/3 · mlx-jet-ad ×3) | 0.380 (3/3 · mlx-jet-ad ×3) | 0.496 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 1.74e-12 / 0.00674 | 0.000% / 0.862% | 78.7 / 74.6 | 22.3 / 36.0 |
| inverse-field | nexde | 0.908 (3/3 · mlx-jet-ad ×3) | 0.712 (3/3 · mlx-jet-ad ×3) | 0.981 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 72.6 / 74.6 | 22.7 / 36.0 |
| index1-dae | nexde | 1.020 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.610 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 1.390 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 71.1 / 72.2 | 30.4 / 43.0 |


### NVIDIA CUDA

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.772 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 4.131 (3/3 · pinnx ×3) | 0.862 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000243 / 0.000244 | 0.005% / 0.005% | 921.1 / 954.3 | 18.4 / 29.4 |
| poisson1d | nexde-cuda-torch | 2.316 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 3.922 (3/3 · pinnx ×3) | 4.332 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000244 | 0.005% / 0.005% | 1250.7 / 954.3 | 13.8 / 29.4 |
| poisson2d-4096 | nexde | 0.660 (3/3 · mlx-jet-ad ×3) | 1.454 (3/3 · pinnx ×3) | 0.781 (3/3 · mlx-jet-ad ×3) | 0.0247 / 0.0248 | 1.128% / 1.129% | 937.6 / 965.4 | 86.8 / 193.5 |
| poisson2d-4096 | nexde-cuda-torch | 1.927 (3/3 · mlx-jet-ad ×3) | 1.299 (3/3 · pinnx ×3) | 3.123 (3/3 · mlx-jet-ad ×3) | 0.0246 / 0.0248 | 1.125% / 1.129% | 1259.8 / 965.4 | 44.5 / 193.5 |
| poisson2d-8192 | nexde | 0.629 (3/3 · mlx-jet-ad ×3) | 2.035 (3/3 · pinnx ×3) | 0.748 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.0217 / 0.0217 | 1.279% / 1.277% | 932.0 / 965.4 | 164.9 / 942.8 |
| poisson2d-8192 | nexde-cuda-torch | 1.822 (3/3 · mlx-jet-ad ×3) | 1.854 (3/3 · pinnx ×3) | 2.810 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.0218 / 0.0217 | 1.279% / 1.277% | 1260.1 / 965.4 | 79.6 / 942.8 |
| heat1d-4096 | nexde | 0.715 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.006 (3/3 · pinnx ×3) | 0.852 (3/3 · mlx-jet-ad ×3) | 0.00531 / 0.00528 | 1.145% / 1.144% | 958.0 / 962.4 | 75.6 / 169.1 |
| heat1d-4096 | nexde-cuda-torch | 2.099 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 1.781 (3/3 · pinnx ×3) | 3.717 (3/3 · mlx-jet-ad ×3) | 0.00527 / 0.00528 | 1.143% / 1.144% | 1288.3 / 962.4 | 37.8 / 169.1 |
| heat1d-8192 | nexde | 0.695 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.499 (3/3 · pinnx ×3) | 0.839 (3/3 · mlx-jet-ad ×3) | 0.00497 / 0.00498 | 1.158% / 1.158% | 958.0 / 968.3 | 145.2 / 541.5 |
| heat1d-8192 | nexde-cuda-torch | 2.005 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.076 (3/3 · pinnx ×3) | 3.847 (3/3 · mlx-jet-ad ×3) | 0.00499 / 0.00498 | 1.159% / 1.158% | 1288.3 / 968.3 | 67.0 / 541.5 |
| inverse-diffusion | nexde-readout | 0.563 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.177 (3/3 · pinnx ×3) | 1.028 (3/3 · mlx-jet-ad ×3) | 4.78e-09 / 0.00266 | 0.001% / 0.122% | 1230.1 / 962.1 | 13.3 / 27.6 |
| inverse-diffusion | nexde | 0.753 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 4.604 (3/3 · pinnx ×3) | 0.845 (3/3 · mlx-jet-ad ×3) | 0.00267 / 0.00266 | 0.122% / 0.122% | 960.7 / 962.1 | 14.7 / 27.6 |
| inverse-diffusion | nexde-cuda-torch | 2.150 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 3.666 (3/3 · pinnx ×3) | 3.511 (3/3 · mlx-jet-ad ×3) | 0.00267 / 0.00266 | 0.123% / 0.122% | 1285.7 / 962.1 | 13.8 / 27.6 |
| damped-oscillator | nexde | 0.825 (3/3 · mlx-jet-ad ×3) | 4.440 (3/3 · pinnx ×3) | 0.918 (3/3 · mlx-jet-ad ×3) | 5.43e-05 / 5.42e-05 | 0.102% / 0.102% | 921.6 / 913.3 | 11.3 / 17.0 |
| damped-oscillator | nexde-cuda-torch | 2.402 (3/3 · mlx-jet-ad ×3) | 3.591 (3/3 · pinnx ×3) | 4.212 (3/3 · mlx-jet-ad ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1252.1 / 913.3 | 12.1 / 17.0 |
| clamped-beam | nexde | 0.469 (3/3 · mlx-jet-ad ×3) | 2.575 (3/3 · pinnx ×3) | 0.734 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 957.7 / 1049.9 | 22.4 / 55.2 |
| clamped-beam | nexde-cuda-torch | 1.532 (3/3 · mlx-jet-ad ×3) | 2.467 (3/3 · pinnx ×3) | 3.603 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 1306.9 / 1049.9 | 21.0 / 55.2 |
| caputo | nexde | 0.948 (3/3 · mlx-ad ×3) | 2.675 (3/3 · pinnx ×3) | 1.000 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 939.2 / 941.8 | 27.4 / 30.6 |
| caputo | nexde-cuda-torch | 3.047 (3/3 · mlx-ad ×3) | 2.491 (3/3 · pinnx ×3) | 4.443 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 1314.1 / 941.8 | 16.2 / 30.6 |
| condition-bundle | nexde | 0.813 (3/3 · mlx-jet-ad ×3) | 2.415 (3/3 · pinnx ×3) | 0.901 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 916.3 / 917.5 | 28.1 / 36.0 |
| condition-bundle | nexde-cuda-torch | 2.523 (3/3 · mlx-jet-ad ×3) | 2.336 (3/3 · pinnx ×3) | 3.753 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 1251.3 / 917.5 | 17.2 / 36.0 |
| spherical-shell | nexde | 0.668 (3/3 · mlx-jet-ad ×3) | 2.457 (3/3 · pinnx ×3) | 0.830 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1034.3 / 1068.9 | 22.8 / 62.8 |
| spherical-shell | nexde-cuda-torch | 1.449 (3/3 · mlx-jet-ad ×3) | 1.597 (3/3 · pinnx ×3) | 3.047 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1368.1 / 1068.9 | 20.9 / 62.8 |
| inverse-field | nexde-readout | 0.576 (3/3 · mlx-jet-ad ×3) | 1.743 (3/3 · pinnx ×3) | 0.989 (3/3 · mlx-jet-ad ×3) | 2.75e-13 / 0.00674 | 0.000% / 0.862% | 1233.3 / 1115.0 | 19.7 / 13.8 |
| inverse-field | nexde | 0.862 (3/3 · mlx-jet-ad ×3) | 4.569 (3/3 · pinnx ×3) | 0.899 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1108.5 / 1115.0 | 9.8 / 13.8 |
| inverse-field | nexde-cuda-torch | 1.968 (3/3 · mlx-jet-ad ×3) | 2.987 (3/3 · pinnx ×3) | 3.019 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1248.1 / 1115.0 | 12.2 / 13.8 |
| index1-dae | nexde | 0.813 (3/3 · mlx-jet-ad ×3) | 4.956 (3/3 · pinnx ×3) | 0.921 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1090.3 / 1086.5 | 11.8 / 21.3 |
| index1-dae | nexde-cuda-torch | 2.169 (3/3 · mlx-jet-ad ×3) | 3.763 (3/3 · pinnx ×3) | 3.698 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1244.6 / 1086.5 | 12.2 / 21.3 |
