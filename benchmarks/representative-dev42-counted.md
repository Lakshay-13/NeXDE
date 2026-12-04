# NeXDE dev42 at 1,500 updates on Apple CPU and Metal

The installed dev42 wheel completed all 288 trials on the Apple M3 Max. The 13 ODE, PDE and DAE workloads each ran at three paired seeds. Each pair shared initialized weights, collocation points, precision and the Adam schedule. The CPU runs used float64 and Accelerate-linked NumPy 2.4.6. Metal used float32 and MLX 0.32.5. [Frozen matched workloads](target_suite.json) · [Raw runs, scores and checksums](data/representative-dev42-counted/) · [Installed wheel and source verification](experimental/apple-cpu-blas/verification.json)

| Device | Equal-update pairs | Fresh time change | Warm fit change | Time to held-out target change |
|---|---:|---:|---:|---:|
| Apple CPU | 39/39 | **−36.9%** | −16.8% | **−68.7%** |
| Apple Metal | 39/39 | −19.4% | **−36.5%** | −13.3% |

Changes are paired medians against the fastest eligible independent control for each clock. Each fixed-budget pair passes the common final loss and independent field and coefficient checks. The largest absolute final common-loss difference was 0.31% on Apple CPU and 2.58% on Metal. Bold changes passed the 15% gate. The CPU warm one-sided upper ratio was 0.85002749, just above the 0.85 cutoff. Metal's fresh-time upper ratio was 0.85930580. [Full scoring rules](equal-updates.md) · [Earlier dev33 replay](representative-dev33-counted.md)

The CPU-XLA route was 17.1–25.4% faster warm than compiled JAX at the workload medians for the four large PDEs. Native CPU warm times were higher on six workload medians, including inverse diffusion and Caputo. On Metal, every warm pair led the selected MLX control. The coupled oscillator, inverse field and index-one DAE took longer on the median fresh clock. The clamped beam and Caputo used 69.4% and 33.6% less warm time at their paired medians.

Fresh trials include setup, compilation, fitting and final validation. Warm time sums the synchronized fitting blocks after the first. Time to target includes work through the first held-out check that passes. The row details include selected controls, both final losses and held-out errors, and memory.

### Apple CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.631 | 0.635 | Passed |
| Warm fit | 39/39 | 0.832 | 0.85003 | Missed |
| Time to target | 39/39 | 0.313 | 0.323 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.578 (3/3 · jax-jvp ×3) | 1.147 (3/3 · jax-jvp ×3) | 0.195 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000657 / 0.000657 | 0.015% / 0.015% | 56.1 / 316.2 | — / — |
| poisson2d-4096 | nexde-xla | 0.799 (3/3 · jax-jvp ×3) | 0.788 (3/3 · jax-jvp ×3) | 0.804 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 335.0 / 335.8 | — / — |
| poisson2d-4096 | nexde | 1.124 (3/3 · jax-jvp ×3) | 1.571 (3/3 · jax-jvp ×3) | 0.731 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 74.8 / 335.8 | — / — |
| poisson2d-8192 | nexde-xla | 0.756 (3/3 · jax-jvp ×3) | 0.746 (3/3 · jax-jvp ×3) | 0.769 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 355.6 / 357.5 | — / — |
| poisson2d-8192 | nexde | 1.360 (3/3 · jax-jvp ×3) | 1.645 (3/3 · jax-jvp ×3) | 1.029 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 109.5 / 357.5 | — / — |
| heat1d-4096 | nexde-xla | 0.802 (3/3 · jax-jvp ×3) | 0.781 (3/3 · jax-jvp ×3) | 0.821 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 329.8 / 339.8 | — / — |
| heat1d-4096 | nexde | 0.985 (3/3 · jax-jvp ×3) | 1.421 (3/3 · jax-jvp ×3) | 0.481 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 69.3 / 339.8 | — / — |
| heat1d-8192 | nexde-xla | 0.832 (3/3 · jax-jvp ×3) | 0.829 (3/3 · jax-jvp ×3) | 0.839 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 347.7 / 349.5 | — / — |
| heat1d-8192 | nexde | 1.263 (3/3 · jax-jvp ×3) | 1.591 (3/3 · jax-jvp ×3) | 0.718 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 97.5 / 349.5 | — / — |
| inverse-diffusion | nexde | 0.635 (3/3 · jax-jvp ×3) | 1.352 (3/3 · jax-jvp ×3) | 0.343 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 56.5 / 319.6 | — / — |
| damped-oscillator | nexde | 0.443 (3/3 · jax-jet-ad ×3) | 0.831 (3/3 · jax-jet-ad ×3) | 0.200 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 46.6 / 316.9 | — / — |
| clamped-beam | nexde | 0.499 (3/3 · jax-jvp ×3) | 0.781 (3/3 · jax-jvp ×3) | 0.131 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 52.7 / 347.1 | — / — |
| clamped-beam | nexde-xla | 0.564 (3/3 · jax-jvp ×3) | 0.527 (3/3 · jax-jvp ×3) | 0.623 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 319.5 / 347.1 | — / — |
| caputo | nexde | 0.687 (3/3 · jax-jvp ×3) | 1.307 (3/3 · jax-jvp ×3) | 0.338 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 49.9 / 304.5 | — / — |
| condition-bundle | nexde | 0.596 (3/3 · jax-jet-ad ×3) | 1.155 (3/3 · jax-jet-ad ×3) | 0.303 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 49.6 / 327.8 | — / — |
| spherical-shell | nexde | 0.631 (3/3 · jax-jvp ×3) | 1.051 (3/3 · jax-jvp ×3) | 0.275 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 70.2 / 361.9 | — / — |
| inverse-field | nexde | 0.513 (3/3 · jax-jet-ad ×3) | 1.100 (3/3 · jax-jet-ad ×3) | 0.313 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 46.9 / 330.0 | — / — |
| index1-dae | nexde | 0.412 (3/3 · jax-jet-ad ×3) | 0.804 (3/3 · jax-jet-ad ×3) | 0.188 (3/3 · jax-jet-ad ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 46.8 / 308.8 | — / — |

### Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.806 | 0.859 | Missed or incomplete |
| Warm fit | 39/39 | 0.635 | 0.636 | Passed |
| Time to target | 39/39 | 0.867 | 1.006 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.859 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.635 (3/3 · mlx-ad ×3) | 0.981 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.0 / 72.0 | 47.2 / 50.6 |
| poisson2d-4096 | nexde | 0.523 (3/3 · mlx-ad ×3) | 0.527 (3/3 · mlx-ad ×3) | 0.636 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0244 | 1.126% / 1.123% | 72.3 / 79.2 | 211.7 / 195.1 |
| poisson2d-8192 | nexde | 0.638 (3/3 · mlx-ad ×3) | 0.580 (3/3 · mlx-ad ×3) | 0.695 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.4 / 79.2 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.714 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.637 (3/3 · mlx-ad ×3) | 0.956 (3/3 · mlx-jet-ad ×3) | 0.00523 / 0.00528 | 1.145% / 1.146% | 72.8 / 78.7 | 186.5 / 161.4 |
| heat1d-8192 | nexde | 0.666 (3/3 · mlx-ad ×3) | 0.664 (3/3 · mlx-ad ×3) | 0.665 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 73.5 / 79.7 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.831 (3/3 · mlx-ad ×3) | 0.627 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.911 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00268 / 0.00266 | 0.123% / 0.122% | 72.3 / 76.0 | 42.9 / 40.9 |
| damped-oscillator | nexde | 1.630 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.694 (3/3 · mlx-jet-ad ×3) | 2.501 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 73.1 / 74.5 | 31.7 / 30.3 |
| clamped-beam | nexde | 0.301 (3/3 · mlx-jet-ad ×3) | 0.306 (3/3 · mlx-jet-ad ×3) | 0.812 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 72.0 / 83.1 | 71.0 / 119.0 |
| caputo | nexde | 0.810 (3/3 · mlx-ad ×3) | 0.664 (3/3 · mlx-ad ×3) | 0.897 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 72.1 / 71.3 | 78.0 / 48.3 |
| condition-bundle | nexde | 0.727 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.642 (3/3 · mlx-ad ×3) | 0.752 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 72.3 / 71.8 | 71.4 / 71.9 |
| spherical-shell | nexde | 0.594 (3/3 · mlx-jet-ad ×3) | 0.534 (3/3 · mlx-jet-ad ×3) | 0.619 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.6 / 80.8 | 49.1 / 135.1 |
| inverse-field | nexde | 1.223 (3/3 · mlx-jet-ad ×3) | 0.746 (3/3 · mlx-jet-ad ×3) | 1.472 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 73.9 / 73.6 | 22.7 / 22.5 |
| index1-dae | nexde | 1.308 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.615 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 1.986 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.8 / 73.1 | 33.6 / 35.4 |
