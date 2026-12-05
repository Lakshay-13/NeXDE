# NeXDE dev63 at 1,500 updates on Apple CPU

The installed dev63 wheel replayed 13 ODE, PDE, and DAE workloads in float64 on an Apple M3 Max. Each pair shared its initial weights, collocation data, common loss, and full-batch learning rates. Every completed process reported all 1,500 Adam updates across three matched seeds. The controls include compiled JAX and released PINNx. [Frozen workloads](target_suite.json) · [Raw runs, final losses, environment metadata, and checksums](data/representative-dev63-cpu/)

| Clock | Qualified pairs | Median time saved | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh through final validation | 39/39 | 39.3% | 0.61169 | Passed |
| Warm fitting | 39/39 | 17.6% | 0.82473 | Passed |
| Time to the independent target | 39/39 | 69.6% | 0.30531 | Passed |

All 171 processes completed. The largest absolute same-seed final-loss difference against the selected total-time controls was 0.31%. The scorer chooses the fastest eligible independent control for each clock. [Equal-update scoring](equal-updates.md) · [Dev62 Apple replay](representative-dev62-apple.md)

## Per-workload results

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.607 | 0.612 | Passed |
| Warm fit | 39/39 | 0.824 | 0.825 | Passed |
| Time to target | 39/39 | 0.304 | 0.305 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.445 (3/3 · jax-jvp ×3) | 0.824 (3/3 · jax-jvp ×3) | 0.168 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 52.4 / 289.3 | — / — |
| poisson2d-4096 | nexde-xla | 0.801 (3/3 · jax-jvp ×3) | 0.788 (3/3 · jax-jvp ×3) | 0.811 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 307.6 / 310.0 | — / — |
| poisson2d-4096 | nexde | 1.124 (3/3 · jax-jvp ×3) | 1.548 (3/3 · jax-jvp ×3) | 0.748 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 71.8 / 310.0 | — / — |
| poisson2d-8192 | nexde-xla | 0.771 (3/3 · jax-jvp ×3) | 0.761 (3/3 · jax-jvp ×3) | 0.784 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 326.2 / 327.8 | — / — |
| poisson2d-8192 | nexde | 1.369 (3/3 · jax-jvp ×3) | 1.642 (3/3 · jax-jvp ×3) | 1.042 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 109.7 / 327.8 | — / — |
| heat1d-4096 | nexde-xla | 0.797 (3/3 · jax-jvp ×3) | 0.780 (3/3 · jax-jvp ×3) | 0.818 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 301.1 / 315.9 | — / — |
| heat1d-4096 | nexde | 0.992 (3/3 · jax-jvp ×3) | 1.408 (3/3 · jax-jvp ×3) | 0.488 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 66.5 / 315.9 | — / — |
| heat1d-8192 | nexde-xla | 0.826 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.829 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 321.8 / 346.2 | — / — |
| heat1d-8192 | nexde | 1.270 (3/3 · jax-jvp ×3) | 1.578 (3/3 · jax-jvp ×3) | 0.737 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 97.8 / 346.2 | — / — |
| inverse-diffusion | nexde | 0.493 (3/3 · jax-jvp ×3) | 0.981 (3/3 · jax-jvp ×3) | 0.281 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 47.6 / 291.2 | — / — |
| damped-oscillator | nexde | 0.415 (3/3 · jax-jet-ad ×3) | 0.751 (3/3 · jax-jet-ad ×3) | 0.197 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 46.2 / 291.3 | — / — |
| clamped-beam | nexde | 0.490 (3/3 · jax-jvp ×3) | 0.741 (3/3 · jax-jvp ×3) | 0.135 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 63.1 / 321.3 | — / — |
| clamped-beam | nexde-xla | 0.545 (3/3 · jax-jvp ×3) | 0.496 (3/3 · jax-jvp ×3) | 0.620 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 290.4 / 321.3 | — / — |
| caputo | nexde | 0.689 (3/3 · jax-jvp ×3) | 1.288 (3/3 · jax-jvp ×3) | 0.345 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 50.3 / 279.2 | — / — |
| condition-bundle | nexde | 0.607 (3/3 · jax-jet-ad ×3) | 1.149 (3/3 · jax-jet-ad ×3) | 0.304 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 50.1 / 302.1 | — / — |
| spherical-shell | nexde | 0.630 (3/3 · jax-jvp ×3) | 1.008 (3/3 · jax-jvp ×3) | 0.284 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 70.4 / 334.4 | — / — |
| inverse-field | nexde | 0.497 (3/3 · jax-jet-ad ×3) | 1.034 (3/3 · jax-jet-ad ×3) | 0.305 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 46.5 / 304.3 | — / — |
| index1-dae | nexde | 0.393 (3/3 · jax-jet-ad ×3) | 0.743 (3/3 · jax-jet-ad ×3) | 0.185 (3/3 · jax-jet-ad ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 46.4 / 285.6 | — / — |

## Reproduce

```sh
python benchmarks/compare_nexde.py --device cpu --wheel "$WHEEL" > cpu.jsonl
python benchmarks/summarize_nexde.py --markdown cpu.jsonl
```
