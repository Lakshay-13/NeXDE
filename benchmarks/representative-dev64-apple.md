# NeXDE dev64 at 1,500 updates on Apple CPU and Metal

The installed dev64 wheel ran the frozen 13 ODE, PDE, and DAE suite on an Apple M3 Max. Each method used three matched seeds, the same initialization, inputs and schedule, and exactly 1,500 observed full-batch Adam updates. The CPU panel used float64 and included compiled JAX and PINNx. The Metal panel used float32 and included compiled MLX. [Frozen workloads](target_suite.json) · [Raw trials and wheel hashes](data/representative-dev64-apple/)

| Device | Qualified pairs | Total time saved | Warm fit time saved | Time to target saved | Largest final-loss difference |
|---|---:|---:|---:|---:|---:|
| Apple CPU | 39/39 | **39.0%** | **18.0%** | **69.7%** | 0.31% |
| Apple Metal | 39/39 | **34.6%** | **37.9%** | **22.5%** | 3.16% |

All 288 processes completed at the requested update count. Positive values indicate lower time for NeXDE. Bold values cleared the 15% confidence gate against the fastest eligible independent control for that clock. The first qualifying held-out check determines time to target. The Metal Caputo workload used 58.2% less fresh time and 45.2% less warm time than its selected controls. [Earlier Apple CPU replay](representative-dev63-cpu.md) · [Equal-update scoring](equal-updates.md)

- On Apple CPU-XLA, the four large Poisson and heat workloads used 17.5–24.4% less warm time than the selected compiled JAX controls. The native CPU route used 41.3–64.3% more warm time on those four cases. The selected controls also led warm fitting on Caputo, the condition bundle, the spherical shell, and the inverse field.
- On Metal, the damped oscillator used 4.1% more fresh time. The selected controls reached the target sooner on the oscillator, inverse field, and index-one DAE.

Dev63 missed the Metal time-to-target confidence gate with an upper ratio of 0.859. The dev64 panel uses the same workload, accuracy, and fixed-update rules. [Dev63 Metal replay](representative-dev63-metal.md)

## Per-workload timings and final losses

### Apple CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.610 | 0.612 | Passed |
| Warm fit | 39/39 | 0.820 | 0.825 | Passed |
| Time to target | 39/39 | 0.303 | 0.312 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.443 (3/3 · jax-jvp ×3) | 0.820 (3/3 · jax-jvp ×3) | 0.168 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 46.9 / 288.4 | — / — |
| poisson2d-4096 | nexde-xla | 0.796 (3/3 · jax-jvp ×3) | 0.787 (3/3 · jax-jvp ×3) | 0.801 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 305.6 / 307.3 | — / — |
| poisson2d-4096 | nexde | 1.121 (3/3 · jax-jvp ×3) | 1.544 (3/3 · jax-jvp ×3) | 0.742 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 71.6 / 307.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.768 (3/3 · jax-jvp ×3) | 0.756 (3/3 · jax-jvp ×3) | 0.779 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 327.7 / 329.8 | — / — |
| poisson2d-8192 | nexde | 1.367 (3/3 · jax-jvp ×3) | 1.643 (3/3 · jax-jvp ×3) | 1.042 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 109.1 / 329.8 | — / — |
| heat1d-4096 | nexde-xla | 0.799 (3/3 · jax-jvp ×3) | 0.782 (3/3 · jax-jvp ×3) | 0.818 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 301.7 / 315.8 | — / — |
| heat1d-4096 | nexde | 0.999 (3/3 · jax-jvp ×3) | 1.413 (3/3 · jax-jvp ×3) | 0.488 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 69.3 / 315.8 | — / — |
| heat1d-8192 | nexde-xla | 0.827 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 319.5 / 346.8 | — / — |
| heat1d-8192 | nexde | 1.264 (3/3 · jax-jvp ×3) | 1.571 (3/3 · jax-jvp ×3) | 0.734 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 97.0 / 346.8 | — / — |
| inverse-diffusion | nexde | 0.493 (3/3 · jax-jvp ×3) | 0.987 (3/3 · jax-jvp ×3) | 0.280 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 46.8 / 291.4 | — / — |
| damped-oscillator | nexde | 0.417 (3/3 · jax-jet-ad ×3) | 0.755 (3/3 · jax-jet-ad ×3) | 0.197 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 45.8 / 290.1 | — / — |
| clamped-beam | nexde | 0.488 (3/3 · jax-jvp ×3) | 0.737 (3/3 · jax-jvp ×3) | 0.134 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 52.6 / 318.2 | — / — |
| clamped-beam | nexde-xla | 0.541 (3/3 · jax-jvp ×3) | 0.496 (3/3 · jax-jvp ×3) | 0.611 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 291.6 / 318.2 | — / — |
| caputo | nexde | 0.698 (3/3 · jax-jvp ×3) | 1.301 (3/3 · jax-jvp ×3) | 0.346 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 49.7 / 275.6 | — / — |
| condition-bundle | nexde | 0.610 (3/3 · jax-jet-ad ×3) | 1.153 (3/3 · jax-jet-ad ×3) | 0.303 (3/3 · jax-jet-ad ×3) | 0.000611 / 0.000611 | 1.205% / 1.205% | 49.5 / 299.4 | — / — |
| spherical-shell | nexde | 0.627 (3/3 · jax-jvp ×3) | 1.010 (3/3 · jax-jvp ×3) | 0.280 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 56.2 / 334.1 | — / — |
| inverse-field | nexde | 0.497 (3/3 · jax-jet-ad ×3) | 1.044 (3/3 · jax-jet-ad ×3) | 0.304 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 46.2 / 301.5 | — / — |
| index1-dae | nexde | 0.393 (3/3 · jax-jet-ad ×3) | 0.741 (3/3 · jax-jet-ad ×3) | 0.183 (3/3 · jax-jet-ad ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 45.9 / 283.3 | — / — |

### Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.654 | 0.702 | Passed |
| Warm fit | 39/39 | 0.621 | 0.623 | Passed |
| Time to target | 39/39 | 0.775 | 0.829 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.759 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.630 (3/3 · mlx-ad ×3) | 0.903 (3/3 · mlx-jet-ad ×3) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.1 / 73.3 | 47.2 / 66.5 |
| poisson2d-4096 | nexde | 0.535 (3/3 · mlx-ad ×3) | 0.535 (3/3 · mlx-ad ×3) | 0.669 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0244 | 1.126% / 1.123% | 72.7 / 79.3 | 211.6 / 195.1 |
| poisson2d-8192 | nexde | 0.623 (3/3 · mlx-ad ×3) | 0.561 (3/3 · mlx-ad ×3) | 0.619 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.7 / 79.4 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.712 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.627 (3/3 · mlx-ad ×3) | 0.969 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 73.0 / 79.0 | 186.5 / 163.5 |
| heat1d-8192 | nexde | 0.654 (3/3 · mlx-ad ×3) | 0.645 (3/3 · mlx-ad ×3) | 0.667 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 73.8 / 79.7 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.787 (3/3 · mlx-ad ×3) | 0.633 (3/3 · mlx-ad ×3) | 0.856 (3/3 · mlx-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 71.3 / 74.9 | 39.6 / 30.7 |
| damped-oscillator | nexde | 1.041 (3/3 · mlx-jet-ad ×3) | 0.694 (3/3 · mlx-jet-ad ×3) | 1.350 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 73.1 / 74.2 | 31.7 / 42.0 |
| clamped-beam | nexde | 0.297 (3/3 · mlx-jet-ad ×3) | 0.218 (3/3 · mlx-jet-ad ×3) | 0.538 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 71.0 / 83.0 | 126.0 / 118.7 |
| caputo | nexde | 0.418 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.548 (3/3 · mlx-ad ×3) | 0.320 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 70.4 / 72.0 | 92.8 / 61.2 |
| condition-bundle | nexde | 0.399 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.520 (3/3 · mlx-ad ×3) | 0.328 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 70.6 / 72.2 | 98.0 / 85.0 |
| spherical-shell | nexde | 0.702 (3/3 · mlx-jet-ad ×3) | 0.529 (3/3 · mlx-jet-ad ×3) | 0.829 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.8 / 80.4 | 46.9 / 133.8 |
| inverse-field | nexde | 0.937 (3/3 · mlx-jet-ad ×3) | 0.717 (3/3 · mlx-jet-ad ×3) | 1.052 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 73.7 / 74.4 | 22.7 / 29.4 |
| index1-dae | nexde | 0.880 (3/3 · mlx-jet-ad ×3) | 0.623 (3/3 · mlx-jet-ad ×3) | 1.226 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.6 / 72.4 | 33.6 / 36.3 |

## Reproduce

```sh
python benchmarks/compare_nexde.py --device cpu --wheel "$WHEEL" > cpu.jsonl
python benchmarks/compare_nexde.py --device metal --wheel "$WHEEL" > metal.jsonl
python benchmarks/summarize_nexde.py --markdown cpu.jsonl metal.jsonl
```
