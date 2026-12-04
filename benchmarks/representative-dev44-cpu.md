# NeXDE dev44 at 1,500 updates on Apple CPU

The installed dev44 wheel completed 171 fresh processes on Apple M3 Max with Accelerate-linked NumPy 2.4.6. It ran 13 ODE, PDE, and DAE workloads at three paired seeds with 1,500 observed float64 Adam updates per run. The frozen strategy uses native CPU on smaller workloads and CPU-XLA as the primary route for the four larger PDEs. Compiled JAX JVP, compiled JAX analytic jets and released PINNx ran on the same seeds, model, points, precision, and learning rates. [Frozen workloads](target_suite.json) · [Confirmation plan](experimental/apple-cpu-warm/CONFIRMATION.md) · [Raw runs, scores and checksums](data/representative-dev44-cpu/)

All 39 pairs met the final-loss and the independent field and coefficient checks on both fixed-budget clocks. Median fresh time fell **40.4%** and median warm time fell **17.5%** relative to the fastest eligible comparator for each clock. Time to the independent target fell **70.6%**. The corresponding one-sided 95% upper timing ratios were 0.59760, 0.82545 and 0.29651. All three passed the 0.85 gate. [Equal-update rules](equal-updates.md)

The selected fixed-budget controls differed by at most 0.31% in final common loss. The final common losses were identical to the corresponding dev42 primary runs on all 39 same-seed combinations. Fresh fitting won all 39 comparisons. Warm fitting won 24. Its workload medians were higher on inverse diffusion, Caputo, the condition bundle, the spherical shell and the inverse field. Warm gains on the four larger CPU-XLA PDEs ranged from 17.5% to 25.7%. [Dev42 reference panel](representative-dev42-counted.md)

On Apple silicon the two existing native fused kernels now start at 8,192 eligible elements. The smaller threshold reduces work in the first affine layer and the scalar readout pullback in eligible fits. The regression checks exercise both kernels, mixed partials, initial gradients and exactly counted fitting in float32 and float64. [Regression tests](../tests/test_apple_gemm.py)

The installed Apple wheel passed 540 tests. Fresh wheel and source installs passed dependency and CLI checks. The documented Python example exercised the 1D and space–time solvers, mixed derivatives, multi-fidelity equations and a parameterized solution bundle. Legacy checkpoint migration reproduced the original predictions exactly. [Installed verification and distribution hashes](data/representative-dev44-cpu/verification.json)

### Apple CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.596 | 0.598 | Passed |
| Warm fit | 39/39 | 0.825 | 0.825 | Passed |
| Time to target | 39/39 | 0.294 | 0.297 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.443 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.868 (3/3 · jax-jvp ×3) | 0.162 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000657 / 0.000657 | 0.015% / 0.015% | 47.0 / 314.2 | — / — |
| poisson2d-4096 | nexde-xla | 0.793 (3/3 · jax-jvp ×3) | 0.783 (3/3 · jax-jvp ×3) | 0.795 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 333.8 / 335.3 | — / — |
| poisson2d-4096 | nexde | 1.104 (3/3 · jax-jvp ×3) | 1.561 (3/3 · jax-jvp ×3) | 0.708 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 74.7 / 335.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.758 (3/3 · jax-jvp ×3) | 0.743 (3/3 · jax-jvp ×3) | 0.777 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 355.3 / 354.9 | — / — |
| poisson2d-8192 | nexde | 1.353 (3/3 · jax-jvp ×3) | 1.637 (3/3 · jax-jvp ×3) | 1.031 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 109.5 / 354.9 | — / — |
| heat1d-4096 | nexde-xla | 0.801 (3/3 · jax-jvp ×3) | 0.781 (3/3 · jax-jvp ×3) | 0.823 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 332.5 / 328.6 | — / — |
| heat1d-4096 | nexde | 0.978 (3/3 · jax-jvp ×3) | 1.419 (3/3 · jax-jvp ×3) | 0.469 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 69.7 / 328.6 | — / — |
| heat1d-8192 | nexde-xla | 0.827 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.830 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 348.8 / 344.9 | — / — |
| heat1d-8192 | nexde | 1.257 (3/3 · jax-jvp ×3) | 1.574 (3/3 · jax-jvp ×3) | 0.713 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 97.6 / 344.9 | — / — |
| inverse-diffusion | nexde | 0.490 (3/3 · jax-jvp ×3) | 1.026 (3/3 · jax-jvp ×3) | 0.274 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 52.0 / 319.0 | — / — |
| damped-oscillator | nexde | 0.409 (3/3 · jax-jet-ad ×3) | 0.770 (3/3 · jax-jet-ad ×3) | 0.188 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 46.1 / 314.2 | — / — |
| clamped-beam | nexde | 0.496 (3/3 · jax-jvp ×3) | 0.776 (3/3 · jax-jvp ×3) | 0.130 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 52.7 / 345.2 | — / — |
| clamped-beam | nexde-xla | 0.571 (3/3 · jax-jvp ×3) | 0.528 (3/3 · jax-jvp ×3) | 0.629 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 317.2 / 345.2 | — / — |
| caputo | nexde | 0.682 (3/3 · jax-jvp ×3) | 1.311 (3/3 · jax-jvp ×3) | 0.332 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 49.9 / 304.6 | — / — |
| condition-bundle | nexde | 0.596 (3/3 · jax-jet-ad ×3) | 1.156 (3/3 · jax-jet-ad ×3) | 0.294 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 49.6 / 326.1 | — / — |
| spherical-shell | nexde | 0.628 (3/3 · jax-jvp ×3) | 1.041 (3/3 · jax-jvp ×3) | 0.280 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 56.1 / 359.1 | — / — |
| inverse-field | nexde | 0.487 (3/3 · jax-jet-ad ×3) | 1.034 (3/3 · jax-jet-ad ×3) | 0.297 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 46.0 / 329.0 | — / — |
| index1-dae | nexde | 0.385 (3/3 · jax-jet-ad ×3) | 0.740 (3/3 · jax-jet-ad ×3) | 0.179 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 46.0 / 308.9 | — / — |
