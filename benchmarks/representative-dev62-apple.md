# NeXDE dev62 at 1,500 updates on Apple CPU and Metal

The installed dev62 wheel ran the frozen 13 ODE, PDE, and DAE suite on an Apple M3 Max. Each method used three matched seeds, the same initialization, inputs and schedule, and exactly 1,500 observed full-batch Adam updates. The CPU panel used float64 and included compiled JAX and PINNx. The Metal panel used float32 and included compiled MLX. [Frozen workloads](target_suite.json) · [Raw trials and wheel hashes](data/representative-dev62-apple/)

| Device | Qualified pairs | Total time saved | Warm fit time saved | Time to target saved | Largest final-loss difference |
|---|---:|---:|---:|---:|---:|
| Apple CPU | 39/39 | **+39.3%** | **+18.7%** | **+69.5%** | 0.31% |
| Apple Metal | 39/39 | +24.8% | **+38.0%** | +5.8% | 3.16% |

All 288 processes completed. Positive values indicate lower time for NeXDE. Bold values cleared the 15% confidence gate against the fastest eligible independent control for that clock. The first qualifying held-out check determines time to target. [Equal-update scoring](equal-updates.md)

Apple CPU-XLA used 17.3–23.8% less warm time against compiled JAX on the four 4,096- and 8,192-point PDE cases. Compiled JAX led warm fitting on the native CPU Caputo, condition bundle, spherical shell, and inverse-field cases. Apple Metal led warm fitting at the median on all 13 workloads. Compiled MLX led total time on inverse diffusion, the damped oscillator, inverse field, and the index-one DAE. Metal's total-time upper ratio was 0.8523 against the 0.85 gate.

## Per-workload timings and final losses

### Apple CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.607 | 0.609 | Passed |
| Warm fit | 39/39 | 0.813 | 0.820 | Passed |
| Time to target | 39/39 | 0.305 | 0.310 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.442 (3/3 · jax-jvp ×3) | 0.813 (3/3 · jax-jvp ×3) | 0.169 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 47.4 / 287.8 | — / — |
| poisson2d-4096 | nexde-xla | 0.793 (3/3 · jax-jvp ×3) | 0.787 (3/3 · jax-jvp ×3) | 0.797 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 309.6 / 310.3 | — / — |
| poisson2d-4096 | nexde | 1.120 (3/3 · jax-jvp ×3) | 1.541 (3/3 · jax-jvp ×3) | 0.743 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 71.7 / 310.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.772 (3/3 · jax-jvp ×3) | 0.762 (3/3 · jax-jvp ×3) | 0.788 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 327.6 / 329.8 | — / — |
| poisson2d-8192 | nexde | 1.374 (3/3 · jax-jvp ×3) | 1.650 (3/3 · jax-jvp ×3) | 1.042 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 109.7 / 329.8 | — / — |
| heat1d-4096 | nexde-xla | 0.802 (3/3 · jax-jvp ×3) | 0.784 (3/3 · jax-jvp ×3) | 0.823 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 304.5 / 316.0 | — / — |
| heat1d-4096 | nexde | 0.995 (3/3 · jax-jvp ×3) | 1.415 (3/3 · jax-jvp ×3) | 0.492 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 66.5 / 316.0 | — / — |
| heat1d-8192 | nexde-xla | 0.826 (3/3 · jax-jvp ×3) | 0.827 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 318.4 / 318.5 | — / — |
| heat1d-8192 | nexde | 1.263 (3/3 · jax-jvp ×3) | 1.571 (3/3 · jax-jvp ×3) | 0.733 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 89.8 / 318.5 | — / — |
| inverse-diffusion | nexde | 0.494 (3/3 · jax-jvp ×3) | 0.976 (3/3 · jax-jvp ×3) | 0.280 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 47.5 / 292.2 | — / — |
| damped-oscillator | nexde | 0.418 (3/3 · jax-jet-ad ×3) | 0.750 (3/3 · jax-jet-ad ×3) | 0.198 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 46.3 / 289.7 | — / — |
| clamped-beam | nexde | 0.492 (3/3 · jax-jvp ×3) | 0.739 (3/3 · jax-jvp ×3) | 0.141 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 53.1 / 321.7 | — / — |
| clamped-beam | nexde-xla | 0.546 (3/3 · jax-jvp ×3) | 0.496 (3/3 · jax-jvp ×3) | 0.627 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 290.0 / 321.7 | — / — |
| caputo | nexde | 0.701 (3/3 · jax-jvp ×3) | 1.295 (3/3 · jax-jvp ×3) | 0.346 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 50.2 / 276.9 | — / — |
| condition-bundle | nexde | 0.607 (3/3 · jax-jet-ad ×3) | 1.147 (3/3 · jax-jet-ad ×3) | 0.305 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 49.9 / 298.9 | — / — |
| spherical-shell | nexde | 0.631 (3/3 · jax-jvp ×3) | 1.011 (3/3 · jax-jvp ×3) | 0.283 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 70.3 / 334.2 | — / — |
| inverse-field | nexde | 0.503 (3/3 · jax-jet-ad ×3) | 1.043 (3/3 · jax-jet-ad ×3) | 0.310 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 46.4 / 301.6 | — / — |
| index1-dae | nexde | 0.393 (3/3 · jax-jet-ad ×3) | 0.740 (3/3 · jax-jet-ad ×3) | 0.185 (3/3 · jax-jet-ad ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 46.1 / 281.6 | — / — |

### Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.752 | 0.852 | Missed or incomplete |
| Warm fit | 39/39 | 0.620 | 0.623 | Passed |
| Time to target | 39/39 | 0.942 | 1.039 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.827 (3/3 · mlx-jet-ad ×3) | 0.633 (3/3 · mlx-ad ×3) | 0.942 (3/3 · mlx-jet-ad ×3) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.5 / 72.7 | 47.2 / 66.3 |
| poisson2d-4096 | nexde | 0.553 (3/3 · mlx-ad ×3) | 0.530 (3/3 · mlx-ad ×3) | 0.602 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0244 | 1.126% / 1.123% | 73.0 / 79.6 | 211.7 / 200.3 |
| poisson2d-8192 | nexde | 0.631 (3/3 · mlx-ad ×3) | 0.561 (3/3 · mlx-ad ×3) | 0.658 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.7 / 79.6 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.749 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.623 (3/3 · mlx-ad ×3) | 0.955 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 73.5 / 79.8 | 186.5 / 163.5 |
| heat1d-8192 | nexde | 0.685 (3/3 · mlx-ad ×3) | 0.644 (3/3 · mlx-ad ×3) | 0.730 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 74.0 / 80.0 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 1.037 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.635 (3/3 · mlx-ad ×3) | 1.200 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00268 / 0.00266 | 0.123% / 0.122% | 72.9 / 75.7 | 42.8 / 36.6 |
| damped-oscillator | nexde | 1.574 (3/3 · mlx-jet-ad ×3) | 0.694 (3/3 · mlx-jet-ad ×3) | 2.424 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 73.5 / 74.4 | 31.7 / 43.9 |
| clamped-beam | nexde | 0.209 (3/3 · mlx-jet-ad ×3) | 0.222 (3/3 · mlx-jet-ad ×3) | 1.176 (3/3 · mlx-ad-eager ×2, mlx-jet-ad ×1) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 71.0 / 83.2 | 126.2 / 114.3 |
| caputo | nexde | 0.918 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.579 (3/3 · mlx-ad ×3) | 1.270 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 70.9 / 72.1 | 102.7 / 62.7 |
| condition-bundle | nexde | 0.539 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.523 (3/3 · mlx-ad ×3) | 0.553 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 71.0 / 72.8 | 107.5 / 74.7 |
| spherical-shell | nexde | 0.590 (3/3 · mlx-jet-ad ×3) | 0.527 (3/3 · mlx-jet-ad ×3) | 0.617 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.9 / 81.1 | 47.0 / 134.1 |
| inverse-field | nexde | 1.193 (3/3 · mlx-jet-ad ×3) | 0.729 (3/3 · mlx-jet-ad ×3) | 1.437 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 74.3 / 75.5 | 22.7 / 35.1 |
| index1-dae | nexde | 1.276 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.625 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 1.962 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.7 / 72.5 | 33.6 / 36.3 |

## Reproduce

```sh
python benchmarks/compare_nexde.py --device cpu --wheel "$WHEEL" > cpu.jsonl
python benchmarks/compare_nexde.py --device metal --wheel "$WHEEL" > metal.jsonl
python benchmarks/summarize_nexde.py --markdown cpu.jsonl metal.jsonl
```
