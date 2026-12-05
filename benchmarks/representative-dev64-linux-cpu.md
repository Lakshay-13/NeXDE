# NeXDE dev64 at 1,500 updates on Linux CPU

The installed dev64 Linux wheel replayed 13 ODE, PDE, and DAE workloads in float64 on an Intel Xeon w7-2475X with 1 CPU thread per process. Each method used the same inputs, initialization, and schedule on three matched seeds. The roster includes compiled JAX and released PINNx. The native CPU route is shown separately on workloads for which CPU-XLA was selected. All 171 fresh processes completed 1,500 observed updates. [Frozen workload suite](target_suite.json) · [Raw processes, pair scores, and hashes](data/representative-dev64-linux-cpu/)

| Clock | Qualified pairs | Median time change | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh through final validation | 39/39 | +2.4% | 1.02904 | Missed |
| Warm fitting | 39/39 | +121.3% | 2.23277 | Missed |
| Time to the independent target | 39/39 | **−41.0%** | 0.67899 | Passed |

The largest absolute same-seed final-loss difference against the selected fresh-time controls was 0.29%.

- The frozen roster used native CPU on nine workloads and CPU-XLA on four. CPU-XLA used 23.3–29.4% less warm time on the four 4,096- to 8,192-point Poisson and heat cases against compiled JAX.
- On the clamped beam, the CPU-XLA diagnostic used 32.7% less fresh time and 28.7% less warm time. The primary native CPU run on that case used 21.6% more fresh time and 2.11 times as much warm time as the fastest eligible control.
- The selected controls had a lower paired median fresh time on `poisson1d`, `inverse-diffusion`, `damped-oscillator`, `clamped-beam`, `caputo`, `condition-bundle`, `spherical-shell`, `inverse-field`.
- The selected controls had a lower paired median warm fit time on `poisson1d`, `inverse-diffusion`, `damped-oscillator`, `clamped-beam`, `caputo`, `condition-bundle`, `spherical-shell`, `inverse-field`, `index1-dae`.

## Reproduce

Use the pinned wheel and dependency versions in the raw metadata. The archived launcher sets `JAX_PLATFORMS=cpu` and runs the frozen suite through the installed package. [Apple CPU and Metal replay](representative-dev64-apple.md) · [Scoring rules](equal-updates.md)

## Per-workload measurements

### Linux CPU

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 1.024 | 1.029 | Missed or incomplete |
| Warm fit | 39/39 | 2.213 | 2.233 | Missed or incomplete |
| Time to target | 39/39 | 0.590 | 0.679 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 1.486 (3/3 · jax-jvp ×3) | 3.304 (3/3 · jax-jvp ×3) | 0.384 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 49.5 / 698.9 | — / — |
| poisson2d-4096 | nexde-xla | 0.717 (3/3 · jax-jvp ×3) | 0.712 (3/3 · jax-jvp ×3) | 0.715 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.262% / 1.260% | 721.4 / 760.3 | — / — |
| poisson2d-4096 | nexde | 3.333 (3/3 · jax-jvp ×3) | 4.941 (3/3 · jax-jvp ×3) | 2.036 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.260% / 1.260% | 71.0 / 760.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.722 (3/3 · jax-jvp ×3) | 0.706 (3/3 · jax-jvp ×3) | 0.735 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.162% | 730.0 / 752.2 | — / — |
| poisson2d-8192 | nexde | 4.847 (3/3 · jax-jvp ×3) | 6.405 (3/3 · jax-jvp ×3) | 3.240 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.162% | 99.8 / 752.2 | — / — |
| heat1d-4096 | nexde-xla | 0.747 (3/3 · jax-jvp ×3) | 0.722 (3/3 · jax-jvp ×3) | 0.771 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 709.8 / 746.5 | — / — |
| heat1d-4096 | nexde | 2.459 (3/3 · jax-jvp ×3) | 3.706 (3/3 · jax-jvp ×3) | 1.064 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 66.2 / 746.5 | — / — |
| heat1d-8192 | nexde-xla | 0.764 (3/3 · jax-jvp ×3) | 0.767 (3/3 · jax-jvp ×3) | 0.749 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 753.2 / 808.1 | — / — |
| heat1d-8192 | nexde | 4.303 (3/3 · jax-jvp ×3) | 5.863 (3/3 · jax-jvp ×3) | 2.142 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 89.7 / 808.1 | — / — |
| inverse-diffusion | nexde | 1.554 (3/3 · jax-jvp ×3) | 3.541 (3/3 · jax-jvp ×3) | 0.754 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 49.4 / 697.7 | — / — |
| damped-oscillator | nexde | 1.012 (3/3 · jax-jet-ad ×3) | 2.213 (3/3 · jax-jet-ad ×3) | 0.357 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000251 / 0.000251 | 0.273% / 0.273% | 47.4 / 683.2 | — / — |
| clamped-beam | nexde | 1.216 (3/3 · jax-jvp ×3) | 2.109 (3/3 · jax-jvp ×3) | 0.238 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 53.0 / 723.7 | — / — |
| clamped-beam | nexde-xla | 0.673 (3/3 · jax-jvp ×3) | 0.713 (3/3 · jax-jvp ×3) | 0.684 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 669.9 / 723.7 | — / — |
| caputo | nexde | 1.571 (3/3 · jax-jvp ×3) | 3.234 (3/3 · jax-jvp ×3) | 0.679 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 49.3 / 680.1 | — / — |
| condition-bundle | nexde | 1.268 (3/3 · jax-jet-ad ×3) | 2.528 (3/3 · jax-jet-ad ×3) | 0.590 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 49.0 / 704.2 | — / — |
| spherical-shell | nexde | 1.747 (3/3 · jax-jvp ×3) | 3.118 (3/3 · jax-jvp ×3) | 0.670 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 57.7 / 760.8 | — / — |
| inverse-field | nexde | 1.024 (3/3 · jax-jet-ad ×3) | 2.506 (3/3 · jax-jet-ad ×3) | 0.556 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.0176 / 0.0176 | 1.604% / 1.604% | 47.1 / 708.4 | — / — |
| index1-dae | nexde | 0.920 (3/3 · jax-jvp ×3) | 2.009 (3/3 · jax-jet-ad ×3) | 0.351 (3/3 · jax-jvp ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 47.4 / 676.8 | — / — |
