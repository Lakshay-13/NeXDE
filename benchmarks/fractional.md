# nexde 0.9.2 results

The trainer now contracts the fixed part of an affine trainable-order Grünwald stencil during setup. It precomputes float64 moments of the fixed input features and hard constraints. The residual, parameter gradients, fractional-order gradient and optimizer run in the requested dtype on the chosen device. The compact fit uses the same discretized operator and checkpoint terms as the general stencil. [Implementation](../src/nexde/_fractional_affine.py) · [Float64 oracle and resume tests](../tests/test_fractional_affine.py)

The trainer also skips unused rows when every field read in an integral term goes through a row selection. It computes only the output derivatives a residual uses when applying hard constraints and propagates their adjoints through the required raw network derivatives. Tests compare the pruned field and gradient against the full collocation cloud with overlapping row selections, feature maps, weighted losses, and a trainable coefficient. [Quadrature tests](../tests/test_quadrature_fields.py)

## Representative comparison

The frozen 13-workload suite uses three paired seeds, matched starting parameters, fixed precision, a 1,500-update budget, and independent held-out checks every 100 updates. The fastest eligible control is selected separately for each seed, workload and clock. The formal 15% gate requires every planned pair to qualify and a one-sided 95% upper time ratio at or below 0.85. [Frozen protocol](nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

| Device | Fresh total | Warm fit | Time to target |
|---|---|---|---|
| Apple CPU | 51.7% lower · 39/39 · passed | 13.7% lower · 39/39 · gate missed | 76.0% lower · 39/39 · passed |
| Apple Metal | 35.9% lower · 39/39 · passed | 37.3% lower · 39/39 · passed | 32.3% lower · 39/39 · passed |
| NVIDIA CUDA | 18.2% lower · 38/39 · gate missed | 134.9% higher · 39/39 · gate missed | 11.2% lower · 39/39 · gate missed |

The tables give the candidate-to-control ratios, medians of the paired final losses and field errors, and peak memory from the same runs. CPU-XLA is the primary route on the four large Poisson and heat cases. The default NumPy route also appears there as a diagnostic. CUDA uses MLX as the primary route and reports compiled PyTorch separately.

CPU-XLA used 17.1–20.7% less fresh time and 19.9–26.0% less warm fit time than compiled JAX on the four large CPU cases. Default NumPy warm fitting took 22.4–34.1% longer on those same cases. All four primary CPU-XLA comparisons met the paired accuracy checks.

The CUDA inverse-diffusion coefficient comparison at seed 80329 kept the fixed-budget gate open. The broad replay selected MLX autodiff as its fastest fresh control at the prescribed precision. The CPU and CUDA warm rows preserve the fastest compiled controls per workload, including PINNx on CUDA.

An initial partial Metal run overlapped the Linux arm64 build. The scored Metal run started after that build finished.



### cpu

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.483 | 0.493 | Passed |
| Warm fit | 39/39 | 0.863 | 0.879 | Missed or incomplete |
| Time to target | 39/39 | 0.240 | 0.263 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.467 (3/3 · jax-jvp ×3) | 1.060 (3/3 · jax-jvp ×3) | 0.143 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 55.2 / 318.7 | — / — |
| poisson2d-4096 | nexde-xla | 0.799 (3/3 · jax-jvp ×3) | 0.740 (3/3 · jax-jvp ×3) | 0.844 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 335.4 / 353.1 | — / — |
| poisson2d-4096 | nexde | 0.953 (3/3 · jax-jvp ×3) | 1.305 (3/3 · jax-jvp ×3) | 0.643 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 78.8 / 353.1 | — / — |
| poisson2d-8192 | nexde-xla | 0.793 (3/3 · jax-jvp ×3) | 0.761 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 357.5 / 393.4 | — / — |
| poisson2d-8192 | nexde | 1.103 (3/3 · jax-jvp ×3) | 1.310 (3/3 · jax-jvp ×3) | 0.878 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 118.0 / 393.4 | — / — |
| heat1d-4096 | nexde-xla | 0.829 (3/3 · jax-jvp ×3) | 0.754 (3/3 · jax-jvp ×3) | 0.912 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 327.4 / 343.8 | — / — |
| heat1d-4096 | nexde | 0.872 (3/3 · jax-jvp ×3) | 1.224 (3/3 · jax-jvp ×3) | 0.444 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 72.5 / 343.8 | — / — |
| heat1d-8192 | nexde-xla | 0.827 (3/3 · jax-jvp ×3) | 0.801 (3/3 · jax-jvp ×3) | 0.881 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 350.6 / 350.7 | — / — |
| heat1d-8192 | nexde | 1.085 (3/3 · jax-jvp ×3) | 1.341 (3/3 · jax-jvp ×3) | 0.638 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 105.8 / 350.7 | — / — |
| inverse-diffusion | nexde | 0.475 (3/3 · jax-jvp ×3) | 1.160 (3/3 · jax-jvp ×3) | 0.255 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 55.1 / 319.6 | — / — |
| damped-oscillator | nexde | 0.351 (3/3 · jax-jet-ad ×3) | 0.809 (3/3 · jax-jet-ad ×3) | 0.140 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000251 / 0.000251 | 0.273% / 0.273% | 50.0 / 319.4 | — / — |
| clamped-beam | nexde | 0.332 (3/3 · jax-jvp ×3) | 0.503 (3/3 · jax-jvp ×3) | 0.097 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 62.3 / 368.0 | — / — |
| clamped-beam | nexde-xla | 0.513 (3/3 · jax-jvp ×3) | 0.382 (3/3 · jax-jvp ×3) | 0.757 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 324.3 / 368.0 | — / — |
| caputo | nexde | 0.522 (3/3 · jax-jvp ×3) | 1.138 (3/3 · jax-jvp ×3) | 0.239 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 54.8 / 307.8 | — / — |
| condition-bundle | nexde | 0.480 (3/3 · jax-jet-ad ×3) | 1.056 (3/3 · jax-jet-ad ×3) | 0.229 (3/3 · jax-jvp ×3) | 0.000611 / 0.000611 | 1.205% / 1.205% | 54.8 / 327.2 | — / — |
| spherical-shell | nexde | 0.666 (3/3 · jax-jvp ×3) | 1.185 (3/3 · jax-jvp ×3) | 0.310 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 76.4 / 360.7 | — / — |
| inverse-field | nexde | 0.427 (3/3 · jax-jet-ad ×3) | 1.096 (3/3 · jax-jet-ad ×3) | 0.235 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 50.7 / 331.2 | — / — |
| index1-dae | nexde | 0.358 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.863 (3/3 · jax-jet-ad ×3) | 0.170 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 50.3 / 310.5 | — / — |

### metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.641 | 0.657 | Passed |
| Warm fit | 39/39 | 0.627 | 0.640 | Passed |
| Time to target | 39/39 | 0.677 | 0.715 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.709 (3/3 · mlx-ad ×3) | 0.699 (3/3 · mlx-ad ×3) | 0.749 (3/3 · mlx-ad ×3) | 0.000244 / 0.000244 | 0.005% / 0.005% | 67.3 / 73.4 | 44.2 / 46.6 |
| poisson2d-4096 | nexde | 0.609 (3/3 · mlx-ad ×3) | 0.591 (3/3 · mlx-ad ×3) | 0.650 (3/3 · mlx-ad ×3) | 0.0246 / 0.0244 | 1.126% / 1.123% | 68.6 / 76.5 | 197.4 / 200.4 |
| poisson2d-8192 | nexde | 0.649 (3/3 · mlx-ad ×3) | 0.640 (3/3 · mlx-ad ×3) | 0.580 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 69.1 / 76.2 | 390.5 / 392.2 |
| heat1d-4096 | nexde | 0.643 (3/3 · mlx-ad ×3) | 0.628 (3/3 · mlx-ad ×3) | 0.681 (3/3 · mlx-ad ×3) | 0.00523 / 0.00528 | 1.145% / 1.146% | 68.6 / 77.1 | 167.4 / 163.4 |
| heat1d-8192 | nexde | 0.708 (3/3 · mlx-ad ×3) | 0.699 (3/3 · mlx-ad ×3) | 0.666 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 69.6 / 76.8 | 332.4 / 319.2 |
| inverse-diffusion | nexde | 0.628 (3/3 · mlx-ad ×3) | 0.610 (3/3 · mlx-ad ×3) | 0.654 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00268 / 0.00266 | 0.123% / 0.122% | 68.7 / 74.4 | 40.0 / 43.4 |
| damped-oscillator | nexde | 0.523 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.494 (3/3 · mlx-jet-ad ×3) | 0.663 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 69.2 / 72.3 | 28.3 / 46.2 |
| clamped-beam | nexde | 0.319 (3/3 · mlx-jet-ad ×3) | 0.297 (3/3 · mlx-jet-ad ×3) | 0.472 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 68.2 / 80.6 | 70.1 / 120.0 |
| caputo | nexde | 0.865 (3/3 · mlx-ad ×3) | 0.849 (3/3 · mlx-ad ×3) | 0.915 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 67.1 / 69.4 | 55.2 / 66.4 |
| condition-bundle | nexde | 0.813 (3/3 · mlx-ad ×3) | 0.793 (3/3 · mlx-ad ×3) | 0.818 (3/3 · mlx-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 67.7 / 70.6 | 55.5 / 61.6 |
| spherical-shell | nexde | 0.440 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.420 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.636 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.0012 / 0.0012 | 0.638% / 0.638% | 74.1 / 85.0 | 47.1 / 57.6 |
| inverse-field | nexde | 0.609 (3/3 · mlx-jet-ad ×3) | 0.582 (3/3 · mlx-jet-ad ×3) | 0.646 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 71.3 / 73.5 | 22.7 / 36.0 |
| index1-dae | nexde | 0.680 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.650 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.784 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 68.8 / 71.5 | 30.4 / 24.9 |

### cuda

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 38/39 | 0.818 | — | Missed or incomplete |
| Warm fit | 39/39 | 2.349 | 2.423 | Missed or incomplete |
| Time to target | 39/39 | 0.888 | 0.908 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.841 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.245 (3/3 · pinnx ×3) | 0.924 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000243 / 0.000248 | 0.005% / 0.005% | 918.7 / 986.1 | 58.3 / 65.9 |
| poisson1d | nexde-cuda-torch | 2.605 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 5.693 (3/3 · pinnx ×3) | 3.648 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000245 / 0.000248 | 0.005% / 0.005% | 1245.0 / 986.1 | 13.8 / 65.9 |
| poisson2d-4096 | nexde | 0.737 (3/3 · mlx-jet-ad ×3) | 1.276 (3/3 · pinnx ×3) | 0.770 (3/3 · mlx-jet-ad ×3) | 0.0245 / 0.0245 | 1.126% / 1.124% | 934.3 / 962.3 | 294.3 / 789.8 |
| poisson2d-4096 | nexde-cuda-torch | 2.075 (3/3 · mlx-jet-ad ×3) | 2.243 (3/3 · pinnx ×3) | 2.866 (3/3 · mlx-jet-ad ×3) | 0.0246 / 0.0245 | 1.125% / 1.124% | 1252.0 / 962.3 | 44.5 / 789.8 |
| poisson2d-8192 | nexde | 0.680 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 1.949 (3/3 · pinnx ×3) | 0.773 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.0217 / 0.022 | 1.279% / 1.289% | 929.4 / 1018.7 | 595.4 / 560.1 |
| poisson2d-8192 | nexde-cuda-torch | 1.890 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.277 (3/3 · pinnx ×3) | 2.647 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.0218 / 0.022 | 1.273% / 1.289% | 1252.4 / 1018.7 | 79.6 / 560.1 |
| heat1d-4096 | nexde | 0.823 (3/3 · mlx-jet-ad ×3) | 1.590 (3/3 · pinnx ×3) | 0.906 (3/3 · mlx-jet-ad ×3) | 0.00525 / 0.00528 | 1.146% / 1.145% | 954.9 / 960.1 | 256.6 / 600.6 |
| heat1d-4096 | nexde-cuda-torch | 2.305 (3/3 · mlx-jet-ad ×3) | 2.749 (3/3 · pinnx ×3) | 3.420 (3/3 · mlx-jet-ad ×3) | 0.00523 / 0.00528 | 1.144% / 1.145% | 1280.5 / 960.1 | 37.8 / 600.6 |
| heat1d-8192 | nexde | 0.767 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 2.423 (3/3 · pinnx ×3) | 0.864 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00501 / 0.00497 | 1.161% / 1.158% | 955.4 / 1029.9 | 482.5 / 446.9 |
| heat1d-8192 | nexde-cuda-torch | 2.110 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.020 (3/3 · pinnx ×3) | 3.154 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00494 / 0.00497 | 1.156% / 1.158% | 1281.1 / 1029.9 | 67.0 / 446.9 |
| inverse-diffusion | nexde | 0.843 (2/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.192 (3/3 · pinnx ×3) | 0.907 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00267 / 0.00269 | 0.122% / 0.123% | 958.7 / 998.6 | 51.7 / 59.0 |
| inverse-diffusion | nexde-cuda-torch | 2.500 (2/3 · mlx-ad ×2, mlx-jet-ad ×1) | 5.736 (2/3 · pinnx ×3) | 3.362 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.00266 / 0.00269 | 0.121% / 0.123% | 1278.0 / 998.6 | 13.8 / 59.0 |
| damped-oscillator | nexde | 0.943 (3/3 · mlx-jet-ad ×3) | 3.001 (3/3 · pinnx ×3) | 0.946 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.42e-05 | 0.102% / 0.102% | 919.4 / 905.2 | 37.6 / 71.2 |
| damped-oscillator | nexde-cuda-torch | 2.590 (3/3 · mlx-jet-ad ×3) | 5.318 (3/3 · pinnx ×3) | 3.518 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.42e-05 | 0.102% / 0.102% | 1252.3 / 905.2 | 12.3 / 71.2 |
| clamped-beam | nexde | 0.604 (3/3 · mlx-jet-ad ×3) | 2.491 (3/3 · pinnx ×3) | 0.883 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 955.7 / 1048.9 | 71.2 / 196.1 |
| clamped-beam | nexde-cuda-torch | 1.820 (3/3 · mlx-jet-ad ×3) | 5.210 (3/3 · pinnx ×3) | 3.356 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 1301.1 / 1048.9 | 21.0 / 196.1 |
| caputo | nexde | 0.905 (3/3 · mlx-ad ×3) | 2.156 (3/3 · pinnx ×3) | 0.969 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 937.9 / 939.4 | 63.7 / 67.9 |
| caputo | nexde-cuda-torch | 2.943 (3/3 · mlx-ad ×3) | 5.610 (3/3 · pinnx ×3) | 3.710 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 1307.7 / 939.4 | 16.5 / 67.9 |
| condition-bundle | nexde | 0.802 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.272 (3/3 · pinnx ×3) | 0.862 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 913.2 / 915.8 | 66.8 / 150.4 |
| condition-bundle | nexde-cuda-torch | 2.612 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 5.437 (3/3 · pinnx ×3) | 3.286 (3/3 · mlx-jet-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 1245.9 / 915.8 | 17.5 / 150.4 |
| spherical-shell | nexde | 0.727 (3/3 · mlx-jet-ad ×3) | 2.099 (3/3 · pinnx ×3) | 0.832 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1031.9 / 1054.9 | 83.7 / 207.7 |
| spherical-shell | nexde-cuda-torch | 1.661 (3/3 · mlx-jet-ad ×3) | 2.767 (3/3 · pinnx ×3) | 2.894 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1360.8 / 1054.9 | 21.0 / 207.7 |
| inverse-field | nexde | 0.858 (3/3 · mlx-jet-ad ×3) | 2.813 (3/3 · pinnx ×3) | 0.908 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1106.1 / 1111.5 | 37.0 / 58.8 |
| inverse-field | nexde-cuda-torch | 2.146 (3/3 · mlx-jet-ad ×3) | 4.323 (3/3 · pinnx ×3) | 2.877 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1249.6 / 1111.5 | 12.4 / 58.8 |
| index1-dae | nexde | 0.911 (3/3 · mlx-jet-ad ×3) | 3.993 (3/3 · pinnx ×3) | 0.981 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1088.1 / 1085.0 | 38.3 / 72.0 |
| index1-dae | nexde-cuda-torch | 2.431 (3/3 · mlx-jet-ad ×3) | 6.887 (3/3 · pinnx ×3) | 3.396 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1246.4 / 1085.0 | 12.3 / 72.0 |

## Inverse fractional order on a disk

The three-seed suite holds points, precision, network weights, residual normalization, and 800 Adam updates fixed. Each trial fits an affine model with 24 collocation points and eight directions at 192 radial offsets. The controls differentiate the same discrete stencil. An independent binary64 JAX evaluation checks the entire initial parameter gradient and loss. A separate analytic grid checks the field and fitted order. The final loss is evaluated after the last update and charged to fresh time. Fresh seconds begin inside the worker. Process seconds include child launch and teardown. Warm seconds are synchronized fit blocks after the first block. [Frozen protocol](PROTOCOL.md#centered-fractional-comparison)

On Apple CPU, the centered fit used 89.2% less fresh time, 26.7% less warm fit time, and 94.7% less time to the same held-out target in the three qualified pairs. On Apple Metal, the reductions were 60.4%, 66.3%, and 41.8%. On the RTX PRO 5000, the two qualified pairs used 14.4% less fresh time and 22.3% less time to target. The candidate passed the oracle on all three CUDA seeds. At seed 78259, the three controls missed the 20 parts per million initial-loss limit, with deviations of 24.8, 28.5, and 31.3 parts per million. The table retains their times and losses.

Across the three seeds, the candidate's worst relative initial loss and full-gradient deviations from binary64 were 2.22 and 0.63 parts per million on Metal and 1.21 and 0.41 on CUDA. The worst held-out field error was 0.0103% across all three devices.

The medians in the table include all three trials for each method. The paired ratios below them use the fastest eligible control separately for each seed and clock. This supplemental suite reports paired medians and qualification counts from three seeds per device.

### cpu

| Method | Fresh s | Process s | Warm s | Target s | Final loss | Field L2 | Order error | Host MiB | Device MiB | Initial oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nexde centered | 0.219 | 0.281 | 0.128 | 0.099 | 9.424e-07 | 0.0056% | 0.5946% | 54.1 | — | 3/3 |
| nexde direct | 0.220 | 0.281 | 0.128 | 0.100 | 9.424e-07 | 0.0056% | 0.5946% | 52.7 | — | 3/3 |
| jax-jvp-direct | 2.018 | 2.202 | 0.170 | 1.856 | 9.424e-07 | 0.0056% | 0.5946% | 332.9 | — | 3/3 |
| jax-jvp-centered | 2.143 | 2.347 | 0.229 | 1.910 | 9.424e-07 | 0.0056% | 0.5946% | 341.2 | — | 3/3 |
| jax-jet-ad-centered | 2.111 | 2.298 | 0.230 | 1.890 | 9.424e-07 | 0.0056% | 0.5946% | 345.4 | — | 3/3 |

- nexde centered used these paired ratios. fresh 0.108 (3/3, jax-jvp-direct ×3) · warm 0.733 (3/3, jax-jvp-direct ×3) · target 0.053 (3/3, jax-jvp-direct ×3).
- nexde direct used these paired ratios. fresh 0.111 (3/3, jax-jvp-direct ×3) · warm 0.756 (3/3, jax-jvp-direct ×3) · target 0.052 (3/3, jax-jvp-direct ×3).

### metal

| Method | Fresh s | Process s | Warm s | Target s | Final loss | Field L2 | Order error | Host MiB | Device MiB | Initial oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nexde centered | 0.707 | 0.767 | 0.515 | 0.220 | 9.424e-07 | 0.0056% | 0.5946% | 83.0 | 0.3 | 3/3 |
| nexde direct | 0.703 | 0.776 | 0.482 | 0.235 | 9.424e-07 | 0.0056% | 0.5946% | 82.2 | 0.2 | 3/3 |
| mlx-ad-direct | 1.796 | 1.861 | 1.525 | 0.390 | 1.013e-06 | 0.0055% | 0.5943% | 78.1 | 21.9 | 1/3 |
| mlx-ad-centered | 1.616 | 1.702 | 1.320 | 0.393 | 9.638e-07 | 0.0058% | 0.5945% | 81.1 | 24.5 | 2/3 |
| mlx-jet-ad-centered | 1.729 | 1.808 | 1.430 | 0.414 | 9.72e-07 | 0.0059% | 0.5947% | 81.0 | 25.0 | 1/3 |

- nexde centered used these paired ratios. fresh 0.396 (3/3, mlx-ad-centered ×2, mlx-ad-direct ×1) · warm 0.337 (3/3, mlx-ad-centered ×2, mlx-ad-direct ×1) · target 0.582 (3/3, mlx-ad-centered ×2, mlx-ad-direct ×1).
- nexde direct used these paired ratios. fresh 0.392 (3/3, mlx-ad-centered ×2, mlx-ad-direct ×1) · warm 0.307 (3/3, mlx-ad-centered ×2, mlx-ad-direct ×1) · target 0.604 (3/3, mlx-ad-centered ×2, mlx-ad-direct ×1).

### cuda

| Method | Fresh s | Process s | Warm s | Target s | Final loss | Field L2 | Order error | Host MiB | Device MiB | Initial oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nexde centered | 1.490 | 1.874 | 0.500 | 0.974 | 9.424e-07 | 0.0056% | 0.5946% | 1094.4 | 0.4 | 3/3 |
| nexde direct | 1.536 | 1.842 | 0.479 | 1.036 | 9.424e-07 | 0.0056% | 0.5946% | 1097.6 | 0.4 | 3/3 |
| mlx-ad-direct | 1.618 | 1.936 | 0.410 | 1.245 | 9.261e-07 | 0.0052% | 0.5943% | 1215.5 | 25.4 | 1/3 |
| mlx-ad-centered | 1.733 | 2.080 | 0.539 | 1.216 | 9.671e-07 | 0.0053% | 0.5945% | 1246.8 | 33.5 | 1/3 |
| mlx-jet-ad-centered | 1.648 | 1.985 | 0.522 | 1.147 | 9.554e-07 | 0.0056% | 0.5946% | 1247.4 | 36.6 | 1/3 |

- nexde centered used these paired ratios. fresh 0.856 (2/3, mlx-ad-direct ×1, mlx-jet-ad-centered ×1) · warm 0.989 (2/3, mlx-ad-direct ×1, mlx-jet-ad-centered ×1) · target 0.777 (2/3, mlx-ad-direct ×1, mlx-jet-ad-centered ×1).
- nexde direct used these paired ratios. fresh 0.873 (2/3, mlx-ad-direct ×1, mlx-jet-ad-centered ×1) · warm 0.962 (2/3, mlx-ad-direct ×1, mlx-jet-ad-centered ×1) · target 0.816 (2/3, mlx-ad-direct ×1, mlx-jet-ad-centered ×1).

## Focused fixed-budget and time-to-target comparisons

Times and losses are medians over three seeds. The primary CUDA route uses MLX. The second CUDA route uses compiled PyTorch.

### cpu

| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB | Matched fixed / target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| caputo | nexde | 1.662 | 1.499 | 0.520 | 1.54e-05 | 0.386% | 55.1 | — | — |
| caputo | jax-jet-ad | 3.330 | 1.477 | 2.110 | 1.54e-05 | 0.386% | 326.9 | — | 3/3 / 3/3 |
| caputo | jax-jvp | 3.067 | 1.301 | 1.982 | 1.54e-05 | 0.386% | 309.3 | — | 3/3 / 3/3 |
| caputo | pinnx | 10.110 | 1.750 | 8.726 | 1.54e-05 | 0.386% | 671.6 | — | 3/3 / 3/3 |
| clamped-beam | nexde | 2.231 | 2.054 | 0.245 | 1.21e-05 | 0.034% | 61.0 | — | — |
| clamped-beam | nexde-xla | 3.523 | 1.688 | 1.977 | 1.21e-05 | 0.034% | 323.5 | — | — |
| clamped-beam | jax-jet-ad | 8.160 | 5.706 | 2.646 | 1.21e-05 | 0.034% | 361.7 | — | 3/3 / 3/3 |
| clamped-beam | jax-jvp | 6.757 | 4.152 | 2.734 | 1.21e-05 | 0.034% | 369.4 | — | 3/3 / 3/3 |
| clamped-beam | pinnx | 17.530 | 6.116 | 11.342 | 1.21e-05 | 0.034% | 818.4 | — | 3/3 / 3/3 |

### metal

| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB | Matched fixed / target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| caputo | nexde | 1.798 | 1.516 | 0.525 | 4.25e-06 | 0.198% | 66.9 | 55.2 | — |
| caputo | mlx-ad | 2.066 | 1.823 | 0.579 | 4.25e-06 | 0.198% | 69.8 | 66.4 | 3/3 / 3/3 |
| caputo | mlx-jet-ad | 2.820 | 2.515 | 0.771 | 4.25e-06 | 0.198% | 70.7 | 118.3 | 3/3 / 3/3 |
| clamped-beam | nexde | 1.984 | 1.686 | 0.359 | 4.27e-05 | 0.081% | 68.7 | 70.1 | — |
| clamped-beam | mlx-ad-eager | 31.204 | 29.891 | 2.476 | 4.27e-05 | 0.081% | 81.6 | 97.8 | 3/3 / 3/3 |
| clamped-beam | mlx-jet-ad | 5.414 | 4.982 | 0.729 | 4.27e-05 | 0.081% | 80.6 | 120.0 | 3/3 / 3/3 |

### cuda

| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB | Matched fixed / target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| caputo | nexde | 1.339 | 0.598 | 0.773 | 4.25e-06 | 0.198% | 937.9 | 63.7 | — |
| caputo | nexde-cuda-torch | 3.986 | 0.893 | 3.309 | 4.25e-06 | 0.198% | 1308.3 | 16.5 | — |
| caputo | mlx-ad | 1.531 | 0.700 | 0.965 | 4.25e-06 | 0.198% | 939.7 | 67.9 | 3/3 / 3/3 |
| caputo | mlx-jet-ad | 1.759 | 1.015 | 0.922 | 4.25e-06 | 0.198% | 919.5 | 167.7 | 3/3 / 3/3 |
| caputo | pinnx | 13.124 | 0.304 | 12.851 | 4.25e-06 | 0.198% | 2144.9 | 160.2 | 3/3 / 3/3 |
| clamped-beam | nexde | 1.610 | 0.763 | 0.798 | 4.27e-05 | 0.081% | 955.5 | 71.2 | — |
| clamped-beam | nexde-cuda-torch | 4.628 | 0.679 | 3.741 | 4.27e-05 | 0.081% | 1300.7 | 21.0 | — |
| clamped-beam | mlx-ad | 6.399 | 4.639 | 2.019 | 4.27e-05 | 0.081% | 1330.8 | 129.5 | 3/3 / 3/3 |
| clamped-beam | mlx-jet-ad | 2.957 | 1.902 | 1.135 | 4.27e-05 | 0.081% | 1048.4 | 195.7 | 3/3 / 3/3 |
| clamped-beam | pinnx | 18.409 | 0.230 | 18.117 | 4.27e-05 | 0.081% | 2246.9 | 162.8 | 3/3 / 3/3 |
| inverse-diffusion | nexde | 1.588 | 0.807 | 1.079 | 0.00267 | 0.122% | 958.6 | 51.7 | — |
| inverse-diffusion | nexde-cuda-torch | 5.166 | 0.706 | 3.860 | 0.00266 | 0.121% | 1280.8 | 13.8 | — |
| inverse-diffusion | mlx-ad | 1.789 | 0.994 | 1.079 | 0.00269 | 0.123% | 998.8 | 53.7 | 2/3 / 3/3 |
| inverse-diffusion | mlx-jet-ad | 1.982 | 1.231 | 1.140 | 0.00266 | 0.122% | 957.4 | 111.5 | 3/3 / 3/3 |
| inverse-diffusion | pinnx | 12.686 | 0.290 | 12.434 | 0.00268 | 0.123% | 2201.6 | 160.2 | 2/3 / 3/3 |

The focused Metal replay reached the beam target 51.6% sooner and the Caputo target 9.4% sooner. The focused CUDA beam reached the same target 30.2% sooner. Its warm fit took 3.405 times as long as the fastest eligible control. The CUDA Caputo warm fit also lost to the fastest eligible control. The faster fresh clocks and the warm crossovers are visible separately in the timing and pair records.

At CUDA inverse-diffusion seed 80329, the nexde coefficient was 34.9 parts per million from the reference. MLX autodiff was 12.5 parts per million away and MLX analytic-jet autodiff was 55.5 away. The first comparison fails the tighter final paired accuracy check despite both fits meeting the independent physical targets. In this focused replay, the analytic-jet arm was the fastest eligible fresh control. Entry times and eligibility are recorded for each control.

## CUDA XLA development probe

A fixed-length scan with a guarded update shares one compiled training block across initial gradient inspection, full Adam blocks, and shorter tails. The diagnostic uses the installed 0.9.2 wheel and substitutes the training loop in its worker. It completed 24 trials across three paired seeds per workload. The guarded loop passed all six fixed-budget pairs against each of the installed CUDA-XLA and PINNx controls.

| Workload | Method | Fresh s | Warm s | Final loss |
|---|---|---:|---:|---:|
| Poisson 1D | nexde guarded scan | 7.496 | 0.247 | 0.00085595 |
| Poisson 1D | nexde static scan | 7.712 | 0.137 | 0.00085876 |
| Poisson 1D | nexde 0.9.2 CUDA-XLA | 8.707 | 1.245 | 0.00085675 |
| Poisson 1D | PINNx | 14.273 | 0.298 | 0.00085579 |
| Heat 1D, 4,096 points | nexde guarded scan | 9.283 | 0.367 | 0.0056891 |
| Heat 1D, 4,096 points | nexde static scan | 9.423 | 0.280 | 0.0057302 |
| Heat 1D, 4,096 points | nexde 0.9.2 CUDA-XLA | 10.028 | 1.429 | 0.0057626 |
| Heat 1D, 4,096 points | PINNx | 20.963 | 0.658 | 0.0057241 |

Paired warm times for the guarded scan were 79.9% and 74.3% lower than the installed CUDA-XLA loop and 19.2% and 46.0% lower than PINNx on Poisson and heat, respectively. The separately compiled static scan produced the shortest warm times. The 0.9.2 representative results use MLX as the primary CUDA route.

The 0.9.3.dev2 development build includes the guarded CUDA-XLA block and gradient-based weighting for conditions and observations. Its installed Linux tests checked short and full blocks, gradient inspection, and exact checkpoint resume. The separate weighting example reached 0.0059% held-out field error on Apple CPU, Metal, and CUDA-XLA.

## Installed verification

The macOS suite passed 141 tests and skipped 26. Its separate space–time fractional run passed another five tests and skipped three CUDA configurations. The full Linux suite passed 153 tests and skipped 22. Its first invocation collected duplicate test modules from the benchmark staging directory. The successful run explicitly targeted the repository's test directory. The 24 public analytic workflows passed in seven Apple configurations and seven distinct NVIDIA configurations across NumPy, XLA, MLX, and PyTorch.

The independent time-dependent fractional example attained 0.269%, 0.266%, and 0.267% held-out relative L2 on Apple CPU, Metal, and CUDA MLX. Its maximum absolute initial-field error was below \(9\times10^{-8}\) on all three. The test suite also passed the example on CPU-XLA, MPS, PyTorch CUDA, and CUDA-XLA at their tested precisions. [Example](../examples/fractional_time.py)

The single-process, serial-repeat, and two-worker fits passed on Apple CPU and Metal and Linux CPU and CUDA MLX. The fresh Linux arm64 wheel used NumPy and the native C++ extension to reach 0.0168% held-out relative L2 in its Poisson smoke test.

An isolated MLX CUDA 13 run used the workstation's installed CUDA 13, NCCL, and cuDNN libraries. It passed the three new focused regressions and the two-worker repeat check on the same hardware.

The lowercase wheel loaded a `pinnrun` 0.1.6 weight checkpoint and resumed a `pinnfit` 0.6.0 optimizer checkpoint with exact prediction agreement. It also loaded a nexde 0.9.1 fractional checkpoint with identical initial predictions and continued through four more updates.

## Raw data and artifacts

- Fractional timings with final loss for Apple CPU, , and NVIDIA CUDA. The first replay used the same clocks and omitted the final objective read for CPU, , and CUDA.
- Focused beam records for CPU, , and CUDA. Caputo records for CPU, , and CUDA.
- Wheels for macOS arm64 Python 3.13, , , and Linux arm64 Python 3.13.
