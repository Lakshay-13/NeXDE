# NeXDE dev47 at 1,500 updates on Apple CPU and Metal

The installed dev47 wheel completed 171 fresh CPU processes and 117 fresh Metal processes on Apple M3 Max. Both panels used 13 ODE, PDE, and DAE workloads, three matched seeds, and exactly 1,500 observed full-batch Adam updates. CPU used float64 with NumPy and CPU-XLA and included compiled JAX and PINNx controls. Metal used float32 with MLX 0.32.5 and used the system shader cache. [Frozen workloads](target_suite.json) · [Raw results and checksums](data/representative-dev47-apple/)

| Device | Qualified pairs | Less fresh time | Less warm time | Less time to target | Largest final-loss difference |
|---|---:|---:|---:|---:|---:|
| Apple CPU | 39/39 | 39.9% | 17.4% | 70.1% | 0.31% |
| Apple Metal | 39/39 | 33.8% | 42.1% | 25.8% | 3.16% |

Both devices passed the three 15% confidence gates. CPU led 39 fresh comparisons and 27 warm ones. For the four large PDEs, CPU-XLA used 19.3–26.0% less warm time than compiled JAX. Compiled JAX led the warm median on Caputo, the condition bundle, the spherical shell, and inverse field. Metal led 33 fresh comparisons and all 39 warm ones. Its fresh workload medians were slower on the oscillator and the index-one DAE. [Same-update scoring](equal-updates.md)

Reproduce with the recorded dev47 Apple wheel and dependency versions.

```sh
python benchmarks/compare_nexde.py --device cpu --wheel "$DEV47_WHEEL" > cpu.jsonl
python benchmarks/compare_nexde.py --device metal --wheel "$DEV47_WHEEL" > metal.jsonl
python benchmarks/summarize_nexde.py --markdown cpu.jsonl metal.jsonl
```

## Per-workload timings and final losses

### Apple CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.601 | 0.601 | Passed |
| Warm fit | 39/39 | 0.826 | 0.840 | Passed |
| Time to target | 39/39 | 0.299 | 0.301 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.436 (3/3 · jax-jvp ×3) | 0.852 (3/3 · jax-jvp ×3) | 0.166 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000657 / 0.000657 | 0.015% / 0.015% | 52.0 / 286.3 | — / — |
| poisson2d-4096 | nexde-xla | 0.770 (3/3 · jax-jvp ×3) | 0.764 (3/3 · jax-jvp ×3) | 0.789 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 305.9 / 314.2 | — / — |
| poisson2d-4096 | nexde | 1.097 (3/3 · jax-jvp ×3) | 1.538 (3/3 · jax-jvp ×3) | 0.713 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 75.6 / 314.2 | — / — |
| poisson2d-8192 | nexde-xla | 0.747 (3/3 · jax-jvp ×3) | 0.740 (3/3 · jax-jvp ×3) | 0.770 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 328.5 / 365.2 | — / — |
| poisson2d-8192 | nexde | 1.381 (3/3 · jax-jvp ×3) | 1.660 (3/3 · jax-jvp ×3) | 1.035 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 111.3 / 365.2 | — / — |
| heat1d-4096 | nexde-xla | 0.810 (3/3 · jax-jvp ×3) | 0.784 (3/3 · jax-jvp ×3) | 0.837 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 297.5 / 316.4 | — / — |
| heat1d-4096 | nexde | 1.023 (3/3 · jax-jvp ×3) | 1.471 (3/3 · jax-jvp ×3) | 0.508 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 71.2 / 316.4 | — / — |
| heat1d-8192 | nexde-xla | 0.817 (3/3 · jax-jvp ×3) | 0.807 (3/3 · jax-jvp ×3) | 0.828 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 318.3 / 345.0 | — / — |
| heat1d-8192 | nexde | 1.277 (3/3 · jax-jvp ×3) | 1.603 (3/3 · jax-jvp ×3) | 0.725 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 98.1 / 345.0 | — / — |
| inverse-diffusion | nexde | 0.481 (3/3 · jax-jvp ×3) | 0.982 (3/3 · jax-jvp ×3) | 0.268 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 52.4 / 293.2 | — / — |
| damped-oscillator | nexde | 0.415 (3/3 · jax-jet-ad ×3) | 0.773 (3/3 · jax-jet-ad ×3) | 0.191 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 49.8 / 287.5 | — / — |
| clamped-beam | nexde | 0.494 (3/3 · jax-jvp ×3) | 0.763 (3/3 · jax-jvp ×3) | 0.142 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 64.4 / 314.3 | — / — |
| clamped-beam | nexde-xla | 0.551 (3/3 · jax-jvp ×3) | 0.507 (3/3 · jax-jvp ×3) | 0.630 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 288.9 / 314.3 | — / — |
| caputo | nexde | 0.684 (3/3 · jax-jvp ×3) | 1.294 (3/3 · jax-jvp ×3) | 0.343 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 56.4 / 275.3 | — / — |
| condition-bundle | nexde | 0.601 (3/3 · jax-jet-ad ×3) | 1.158 (3/3 · jax-jet-ad ×3) | 0.301 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 56.1 / 299.2 | — / — |
| spherical-shell | nexde | 0.627 (3/3 · jax-jvp ×3) | 1.034 (3/3 · jax-jvp ×3) | 0.270 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 72.8 / 336.9 | — / — |
| inverse-field | nexde | 0.483 (3/3 · jax-jet-ad ×3) | 1.031 (3/3 · jax-jet-ad ×3) | 0.296 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 50.2 / 303.3 | — / — |
| index1-dae | nexde | 0.369 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.712 (3/3 · jax-jet-ad ×3) | 0.175 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 49.5 / 282.1 | — / — |

### Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.662 | 0.669 | Passed |
| Warm fit | 39/39 | 0.579 | 0.583 | Passed |
| Time to target | 39/39 | 0.742 | 0.803 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.684 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.612 (3/3 · mlx-ad ×3) | 0.848 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000243 | 0.005% / 0.005% | 70.9 / 75.2 | 47.0 / 79.2 |
| poisson2d-4096 | nexde | 0.523 (3/3 · mlx-ad ×3) | 0.499 (3/3 · mlx-ad ×3) | 0.712 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0244 | 1.126% / 1.123% | 73.6 / 80.0 | 211.7 / 200.3 |
| poisson2d-8192 | nexde | 0.604 (3/3 · mlx-ad ×3) | 0.540 (3/3 · mlx-ad ×3) | 0.609 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 74.1 / 79.7 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.683 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.586 (3/3 · mlx-ad ×3) | 0.803 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 73.5 / 79.8 | 186.5 / 163.5 |
| heat1d-8192 | nexde | 0.640 (3/3 · mlx-ad ×3) | 0.615 (3/3 · mlx-ad ×3) | 0.668 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 74.5 / 80.4 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.851 (3/3 · mlx-ad ×3) | 0.633 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.951 (3/3 · mlx-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 72.4 / 77.0 | 40.0 / 40.6 |
| damped-oscillator | nexde | 1.036 (3/3 · mlx-jet-ad ×3) | 0.695 (3/3 · mlx-jet-ad ×3) | 1.261 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 73.2 / 74.9 | 27.3 / 46.0 |
| clamped-beam | nexde | 0.278 (3/3 · mlx-jet-ad ×3) | 0.219 (3/3 · mlx-jet-ad ×3) | 0.508 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 70.1 / 83.8 | 88.0 / 118.6 |
| caputo | nexde | 0.662 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.545 (3/3 · mlx-ad ×3) | 0.831 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 69.5 / 72.3 | 81.6 / 64.9 |
| condition-bundle | nexde | 0.462 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.492 (3/3 · mlx-ad ×3) | 0.413 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 69.9 / 73.8 | 79.7 / 102.2 |
| spherical-shell | nexde | 0.669 (3/3 · mlx-jet-ad ×3) | 0.492 (3/3 · mlx-jet-ad ×3) | 0.818 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 77.5 / 81.8 | 46.5 / 135.4 |
| inverse-field | nexde | 0.941 (3/3 · mlx-jet-ad ×3) | 0.696 (3/3 · mlx-jet-ad ×3) | 1.091 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 74.0 / 76.6 | 20.8 / 36.0 |
| index1-dae | nexde | 1.007 (3/3 · mlx-jet-ad ×3) | 0.601 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 1.542 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.0 / 74.1 | 30.4 / 43.0 |
