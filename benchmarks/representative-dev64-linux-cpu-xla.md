# NeXDE dev64 at 1,500 updates on Linux CPU-XLA

The installed dev64 Linux wheel used the public `device="cpu-xla"` route across the 13 ODE, PDE, and DAE workloads with one timed CPU thread, float64, and three paired seeds on the Intel Xeon w7-2475X. The controls and accuracy rules are unchanged from the earlier mixed Linux replay. All methods started with the same inputs and weights. 117 of 117 fixed-budget pairs passed the loss and held-out checks. All 156 fresh processes completed 1,500 observed updates. [Original mixed Linux roster and misses](representative-dev64-linux-cpu.md) · [Frozen workload suite](target_suite.json) · [Raw processes, pair scores, and hashes](data/representative-dev64-linux-cpu-xla/)

| Clock | Qualified pairs | Median time saved | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh through final validation | 39/39 | **24.2%** | 0.76989 | Passed |
| Warm fitting | 39/39 | **24.0%** | 0.78656 | Passed |
| Time to the independent target | 39/39 | **23.8%** | 0.76775 | Passed |

The largest absolute same-seed final-loss difference against the selected fresh-time controls was 0.29%.

## Reproduce

Install the exact wheel and match the runtime versions in the raw metadata. In that Python environment, run the archived launcher from the repository root with the benchmark inputs and the wheel file.

```bash
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
profile=benchmarks/data/representative-dev64-linux-cpu-xla/run_linux_cpu_xla_profile.py
python "$profile" --benchmarks benchmarks --wheel "$WHEEL" > linux-cpu-xla.jsonl
python "$profile" --benchmarks benchmarks --score linux-cpu-xla.jsonl
```

[Clock and loss definitions](equal-updates.md)

## Per-workload measurements

### Linux CPU-XLA

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.758 | 0.770 | Passed |
| Warm fit | 39/39 | 0.760 | 0.787 | Passed |
| Time to target | 39/39 | 0.762 | 0.768 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde-xla | 0.830 (3/3 · jax-jvp ×3) | 0.835 (3/3 · jax-jvp ×3) | 0.819 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 661.9 / 700.2 | — / — |
| poisson2d-4096 | nexde-xla | 0.737 (3/3 · jax-jvp ×3) | 0.718 (3/3 · jax-jvp ×3) | 0.753 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.262% / 1.260% | 720.8 / 760.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.718 (3/3 · jax-jvp ×3) | 0.709 (3/3 · jax-jvp ×3) | 0.721 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.162% | 726.6 / 753.1 | — / — |
| heat1d-4096 | nexde-xla | 0.735 (3/3 · jax-jvp ×3) | 0.710 (3/3 · jax-jvp ×3) | 0.765 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 702.1 / 741.0 | — / — |
| heat1d-8192 | nexde-xla | 0.748 (3/3 · jax-jvp ×3) | 0.733 (3/3 · jax-jvp ×3) | 0.768 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 751.5 / 841.1 | — / — |
| inverse-diffusion | nexde-xla | 0.843 (3/3 · jax-jvp ×3) | 0.861 (3/3 · jax-jvp ×3) | 0.835 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 671.2 / 701.6 | — / — |
| damped-oscillator | nexde-xla | 0.758 (3/3 · jax-jet-ad ×3) | 0.793 (3/3 · jax-jet-ad ×3) | 0.769 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000251 / 0.000251 | 0.273% / 0.273% | 648.5 / 689.1 | — / — |
| clamped-beam | nexde-xla | 0.676 (3/3 · jax-jvp ×3) | 0.717 (3/3 · jax-jvp ×3) | 0.669 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 669.3 / 724.0 | — / — |
| caputo | nexde-xla | 0.942 (3/3 · jax-jvp ×3) | 0.976 (3/3 · jax-jvp ×3) | 0.935 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 660.1 / 680.9 | — / — |
| condition-bundle | nexde-xla | 0.806 (3/3 · jax-jet-ad ×3) | 0.914 (3/3 · jax-jet-ad ×3) | 0.761 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000611 / 0.000611 | 1.205% / 1.205% | 655.7 / 707.1 | — / — |
| spherical-shell | nexde-xla | 0.702 (3/3 · jax-jvp ×3) | 0.712 (3/3 · jax-jvp ×3) | 0.690 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 721.9 / 748.5 | — / — |
| inverse-field | nexde-xla | 0.798 (3/3 · jax-jet-ad ×3) | 0.887 (3/3 · jax-jet-ad ×3) | 0.756 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 671.1 / 708.2 | — / — |
| index1-dae | nexde-xla | 0.770 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.760 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.769 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 635.2 / 680.6 | — / — |

Case medians below 15% fresh savings include `caputo` (−5.8%).

Case medians below 15% warm savings include `inverse-diffusion` (−13.9%), `caputo` (−2.4%), `condition-bundle` (−8.6%), `inverse-field` (−11.3%).

Case medians below 15% time-to-target savings include `caputo` (−6.5%).
