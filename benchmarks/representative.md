# nexde 0.9.1 results

The compact Metal input layer reads first derivatives directly from the affine weights for large collocation batches. Its adjoint propagates only the value and first derivative slots of the affine input. The remaining derivative layers, equations, and optimizers use the existing implementation. This route covers first and second-order derivative plans and activates at 65,536 point-by-hidden-unit elements. The sparse mixed-partial test checks the loss, parameter gradients, predictions, and actual launch against a float64 CPU model. [Kernel and derivative code](../src/nexde/_gpu_jets.py) · [Regression test](../tests/test_workflows.py)

## Representative comparison

The fixed budget, points, optimizer, held-out targets, comparator roster, and timing gates use the previous frozen 13-case design. The report chooses the fastest eligible control separately for fresh total, warm fit, and time to target. Medians are over paired runs. The 15% gate needs all planned pairs and a one-sided 95% upper time ratio at or below `0.85`. [Protocol](nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

On Apple CPU, all 39 pairs qualified. Median total time fell 52.1% and time to the held-out target fell 75.8%, clearing both gates. Warm fit fell 17.8% at the median with a `0.861` upper time ratio, which missed that gate. The primary CPU-XLA route saved 13.3% and 18.6% on the two larger Poisson cases, and 13.4% and 17.7% on the two larger heat cases. The default CPU route, reported separately, lost all four warm comparisons and three of the four fresh comparisons.

On Apple Metal, all 39 case/seed pairs qualified. Median total time fell 27.1% and warm fit fell 31.1%, clearing both gates. Time to the held-out target fell 15.4% at the median. Its `0.885` upper time ratio missed the gate. The 8,192-point Poisson and heat cases used 36.8% and 27.4% less fresh time at matched accuracy. Caputo used 3.3% less fresh time, and the beam used 11.5% less time to the target.

The live RTX PRO 5000 inverse-diffusion replay reproduced the earlier paired coefficient miss at seed `80329`. The fitted coefficient was 34.9 parts per million from its reference, versus 12.5 for the fastest fixed-total control on that seed. Both met the independent field and coefficient targets. The stricter final paired comparison failed.

### cpu

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.479 | 0.483 | Passed |
| Warm fit | 39/39 | 0.822 | 0.861 | Missed or incomplete |
| Time to target | 39/39 | 0.242 | 0.259 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.467 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.007 (3/3 · jax-jvp ×3) | 0.145 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000657 / 0.000657 | 0.015% / 0.015% | 55.2 / 322.8 | — / — |
| poisson2d-4096 | nexde-xla | 0.867 (3/3 · jax-jvp ×3) | 0.798 (3/3 · jax-jvp ×3) | 0.899 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 340.0 / 337.1 | — / — |
| poisson2d-4096 | nexde | 1.026 (3/3 · jax-jvp ×3) | 1.502 (3/3 · jax-jvp ×3) | 0.638 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 80.5 / 337.1 | — / — |
| poisson2d-8192 | nexde-xla | 0.814 (3/3 · jax-jvp ×3) | 0.770 (3/3 · jax-jvp ×3) | 0.866 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 365.6 / 360.2 | — / — |
| poisson2d-8192 | nexde | 1.225 (3/3 · jax-jvp ×3) | 1.510 (3/3 · jax-jvp ×3) | 0.907 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 119.0 / 360.2 | — / — |
| heat1d-4096 | nexde-xla | 0.866 (3/3 · jax-jvp ×3) | 0.813 (3/3 · jax-jvp ×3) | 0.915 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 333.4 / 331.4 | — / — |
| heat1d-4096 | nexde | 0.889 (3/3 · jax-jvp ×3) | 1.311 (3/3 · jax-jvp ×3) | 0.410 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 72.4 / 331.4 | — / — |
| heat1d-8192 | nexde-xla | 0.823 (3/3 · jax-jvp ×3) | 0.800 (3/3 · jax-jvp ×3) | 0.875 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 353.4 / 348.7 | — / — |
| heat1d-8192 | nexde | 1.135 (3/3 · jax-jvp ×3) | 1.480 (3/3 · jax-jvp ×3) | 0.635 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 105.6 / 348.7 | — / — |
| inverse-diffusion | nexde | 0.477 (3/3 · jax-jvp ×3) | 1.090 (3/3 · jax-jvp ×3) | 0.252 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 55.3 / 323.0 | — / — |
| damped-oscillator | nexde | 0.365 (3/3 · jax-jet-ad ×3) | 0.767 (3/3 · jax-jet-ad ×3) | 0.156 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 50.3 / 322.5 | — / — |
| clamped-beam | nexde | 0.358 (3/3 · jax-jvp ×3) | 0.553 (3/3 · jax-jvp ×3) | 0.100 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 60.5 / 370.8 | — / — |
| clamped-beam | nexde-xla | 0.585 (3/3 · jax-jvp ×3) | 0.470 (3/3 · jax-jvp ×3) | 0.797 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 329.0 / 370.8 | — / — |
| caputo | nexde | 0.565 (3/3 · jax-jvp ×3) | 1.172 (3/3 · jax-jvp ×3) | 0.259 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 56.1 / 309.6 | — / — |
| condition-bundle | nexde | 0.456 (3/3 · jax-jet-ad ×3) | 0.946 (3/3 · jax-jet-ad ×3) | 0.235 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 60.8 / 330.2 | — / — |
| spherical-shell | nexde | 0.572 (3/3 · jax-jvp ×3) | 1.023 (3/3 · jax-jvp ×3) | 0.259 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 75.2 / 357.1 | — / — |
| inverse-field | nexde | 0.404 (3/3 · jax-jet-ad ×3) | 0.948 (3/3 · jax-jet-ad ×3) | 0.238 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 54.8 / 333.0 | — / — |
| index1-dae | nexde | 0.360 (3/3 · jax-jet-ad ×3) | 0.795 (3/3 · jax-jet-ad ×3) | 0.148 (3/3 · jax-jet-ad ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 50.0 / 316.7 | — / — |

### metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.729 | 0.744 | Passed |
| Warm fit | 39/39 | 0.689 | 0.691 | Passed |
| Time to target | 39/39 | 0.846 | 0.885 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.690 (3/3 · mlx-ad ×3) | 0.639 (3/3 · mlx-ad ×3) | 0.849 (3/3 · mlx-ad ×3) | 0.000244 / 0.000244 | 0.005% / 0.005% | 65.6 / 71.6 | 37.2 / 41.9 |
| poisson2d-4096 | nexde | 0.606 (3/3 · mlx-ad ×3) | 0.566 (3/3 · mlx-ad ×3) | 0.661 (3/3 · mlx-ad ×3) | 0.0246 / 0.0244 | 1.126% / 1.123% | 68.6 / 75.6 | 197.4 / 200.3 |
| poisson2d-8192 | nexde | 0.632 (3/3 · mlx-ad ×3) | 0.612 (3/3 · mlx-ad ×3) | 0.569 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 68.7 / 75.7 | 390.5 / 392.2 |
| heat1d-4096 | nexde | 0.703 (3/3 · mlx-ad ×3) | 0.641 (3/3 · mlx-ad ×3) | 0.741 (3/3 · mlx-ad ×3) | 0.00523 / 0.00528 | 1.145% / 1.146% | 68.1 / 75.2 | 161.7 / 160.4 |
| heat1d-8192 | nexde | 0.726 (3/3 · mlx-ad ×3) | 0.703 (3/3 · mlx-ad ×3) | 0.780 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 69.2 / 76.4 | 332.4 / 319.2 |
| inverse-diffusion | nexde | 0.727 (3/3 · mlx-ad ×3) | 0.689 (3/3 · mlx-ad ×3) | 0.788 (3/3 · mlx-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 68.3 / 73.0 | 40.0 / 43.4 |
| damped-oscillator | nexde | 0.826 (3/3 · mlx-jet-ad ×3) | 0.792 (3/3 · mlx-jet-ad ×3) | 0.875 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 69.2 / 71.5 | 28.2 / 46.2 |
| clamped-beam | nexde | 0.457 (3/3 · mlx-jet-ad ×3) | 0.405 (3/3 · mlx-jet-ad ×3) | 0.885 (3/3 · mlx-jet-ad ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 71.2 / 79.4 | 60.0 / 120.3 |
| caputo | nexde | 0.967 (3/3 · mlx-ad ×3) | 0.927 (3/3 · mlx-ad ×3) | 0.983 (3/3 · mlx-ad ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 67.5 / 68.8 | 62.4 / 63.2 |
| condition-bundle | nexde | 0.796 (3/3 · mlx-ad ×3) | 0.743 (3/3 · mlx-ad ×3) | 0.855 (3/3 · mlx-ad ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 67.1 / 69.6 | 55.5 / 59.5 |
| spherical-shell | nexde | 0.617 (3/3 · mlx-jet-ad ×3) | 0.588 (3/3 · mlx-jet-ad ×3) | 0.698 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 73.3 / 76.9 | 44.2 / 135.3 |
| inverse-field | nexde | 0.870 (3/3 · mlx-jet-ad ×3) | 0.851 (3/3 · mlx-jet-ad ×3) | 0.891 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 70.6 / 71.8 | 20.3 / 35.6 |
| index1-dae | nexde | 0.770 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.727 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.910 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 68.8 / 69.9 | 30.4 / 42.7 |

## Linux CPU library comparison

The Xeon w7-2475X replay uses float64 and the direct comparison's 1,500-update design. All 12 pairs qualified against DeepXDE 1.15.1 and NeuroDiffEq 0.7.0. Each cell gives the median for nexde followed by the comparator. The raw trials retain normal setup, validation, per-seed losses, peak memory and elapsed time to the held-out target.

| Example | Comparator | Fresh s | Warm s | Final loss | Held-out relative L2 | Qualified |
|---|---|---:|---:|---:|---:|---:|
| 2D Poisson (1,024) | DeepXDE | 7.931 / 7.996 | 7.478 / 5.202 | 0.0217 / 0.0218 | 1.540% / 1.540% | 3/3 |
| 2D Poisson (1,024) | NeuroDiffEq | 7.757 / 8.365 | 7.358 / 5.822 | 0.0217 / 0.0218 | 1.540% / 1.541% | 3/3 |
| 1D heat (4,096) | DeepXDE | 18.137 / 19.088 | 17.368 / 15.866 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |
| 1D heat (4,096) | NeuroDiffEq | 18.684 / 23.286 | 17.899 / 20.183 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |

The matched 4,096-point heat replay tested both nexde CPU routes alongside DeepXDE in a single rotated design. Median fresh time was 18.869 s for default `cpu`, 4.802 s for `cpu-xla`, and 19.516 s for DeepXDE. Warm fit times were 17.837 s, 2.623 s, and 16.195 s. All six pairs qualified with a median final loss near `0.004233`. The explicit XLA route took 75.2% less fresh time and 83.7% less warm time than DeepXDE by the paired medians. The default route took 10.1% more warm time. The native CPU profile identified forward and reverse array work as the dominant cost on this OpenBLAS build.

A host-specific C++ build using `-march=native` returned identical checked field predictions in the 250-update development probe. Its measured warm ratio against the portable build was `1.013` for Poisson and `0.991` for heat.

An additional one-seed development run used smaller point blocks at 4,096 and 8,192 points. Blocking reduced native CPU time by 29.3% on the largest Linux Poisson case. That case still took 3.03 times the compiled JAX fresh time. [Losses, accuracy, memory, and all block sizes](experimental/cpu-tiles/RESULTS.md)

## GPU development diagnostics

The first-layer compactness experiment paired all 13 workloads across three development seeds on each GPU. Its initial loss and gradients matched on Metal. The large Poisson and heat cases used roughly 5–8% less fresh time than the original Metal route. The CUDA prototype used runtime compilation for the new kernel. It added startup time and left the warm time higher on several large cases. The installed release enables the compact path on Metal. The generated CUDA shader sources and all 26 portable shader assets match the preceding release.

An earlier Metal experiment combined smaller collocation clouds or packed Adam state. Some small problems gained time, the larger heat cases lost time, and the coalesced inverse case missed paired accuracy. Three diagnostic beam trials exceeded Metal's argument buffer in the compiled MLX autodiff control. The frozen representative beam uses the established eligible controls.

For the inverse fractional case, a separate experiment evaluates coordinate-neighbor differences before rounding the final field. It uses a stable difference of the hard boundary factor. Against a float64 reference, the maximum relative initial-loss error over six seeds fell from 25.1 to 2.2 parts per million on Apple Metal and from 28.6 to 1.4 on the RTX PRO 5000. Training gradients, fit time, and final fractional-order accuracy remain open for this approach.

## Artifacts and workflow checks

The installed macOS wheel passed 127 tests. Its 24 workflow checks passed on each of the seven local CPU and Metal configurations. Live Linux checks passed 36 selected tests and the 24 installed workflows on the compiled CUDA, CUDA-XLA float32, and CUDA-XLA float64 paths. A separate CUDA 13 environment passed six targeted tests, including the portable derivative kernels and the operator example. Linux single-process and two-worker repeat tests passed on CPU and CUDA; the Apple tests passed on CPU and Metal.

The CLI and MCP server use the `nexde` distribution metadata and the same fit-and-predict schema. The legacy import and checkpoint verification found zero prediction difference when loading `pinnrun` 0.1.6 weights and resuming `pinnfit` 0.6.0 optimizer state.  · [Tested tool contract](../llms.txt)

Four local wheels passed installation checks. The Python 3.11 macOS wheel targets macOS 26. The Python 3.13 macOS wheel has a macOS 11 deployment tag. The Linux x86-64 wheel ran on the workstation. The Linux arm64 wheel ran in a clean arm64 container and used the native CPU extension. Native Windows and its Ray executor remain unverified.

- [Forced-rod comparison](operator.md) · [Feature matrix](../docs/feature-matrix.md)
