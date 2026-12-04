# Frozen CUDA XLA optimizer comparison

The four arms ran all 13 representative ODE, PDE, inverse, and system workloads on one NVIDIA RTX PRO 5000 Blackwell. The installed 0.9.4.dev30 wheel used either its stock optimizer loop or a dynamic loop eligible for XLA command buffers. The independent JAX solver ran with default compilation and with the same command-buffer options. [Frozen workload definitions](../../target_suite.json) · [Seeds and update count](../../nexde_compare.json) · [Comparison protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite) · [All 156 trials](confirmation.jsonl)

All arms completed 1,500 Adam updates with the same float32 inputs, initialization, learning-rate schedule, and MSE definition for a given seed. All 39 pairs with each JAX control met the final common-loss and independent accuracy gates. The largest absolute final loss difference from either JAX control was 3.01%, for the condition bundle at seed 80329. The raw rows include the per-field and coefficient errors, absolute time, final common loss and peak memory for each arm. [Checksums](compact.SHA256SUMS)

The dynamic loop used 13.3% less full time, 9.2% less warm fit time and 13.1% less time to the independent target at the paired median against the fastest eligible JAX arm for each clock. The one-sided 95% upper ratios exceeded the 0.85 gate for all three clocks. Relative to stock NeXDE XLA, the dynamic loop used 29.1% less warm time and 1.1% less full time at the paired median. Beam, Caputo and the condition bundle remained 8.0%, 20.4% and 25.7% slower in warm fitting than compiled JAX. The change remains experimental.

## Per-workload score

Time columns are NeXDE divided by the selected JAX control. The fixed-budget and warm scores use the 1,500-update result. Target time ends at the first qualifying independent check. Loss, error and peak memory columns show NeXDE / the control selected for the full-work clock. The raw record retains both JAX variants on every workload.

### NVIDIA CUDA XLA

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.867 | 0.887 | Missed or incomplete |
| Warm fit | 39/39 | 0.908 | 0.916 | Missed or incomplete |
| Time to target | 39/39 | 0.869 | 0.890 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-dynamic-capture | 0.808 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.908 (3/3 · jax-jet-ad-cuda ×3) | 0.807 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.000245 / 0.000247 | 0.005% / 0.005% | 1440.1 / 1501.7 | 160.2 / 129.2 |
| poisson1d | xla-current | 0.826 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 1.308 (3/3 · jax-jet-ad-cuda ×3) | 0.819 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.000246 / 0.000247 | 0.005% / 0.005% | 1436.0 / 1501.7 | 160.2 / 129.2 |
| poisson2d-4096 | xla-dynamic-capture | 0.794 (3/3 · jax-jet-ad-cuda ×3) | 0.868 (3/3 · jax-jet-ad-cuda ×3) | 0.795 (3/3 · jax-jet-ad-cuda ×3) | 0.0247 / 0.0244 | 1.128% / 1.123% | 1533.8 / 1589.5 | 130.0 / 129.9 |
| poisson2d-4096 | xla-current | 0.762 (3/3 · jax-jet-ad-cuda ×3) | 1.145 (3/3 · jax-jet-ad-cuda ×3) | 0.757 (3/3 · jax-jet-ad-cuda ×3) | 0.0248 / 0.0244 | 1.129% / 1.123% | 1511.3 / 1589.5 | 130.0 / 129.9 |
| poisson2d-8192 | xla-dynamic-capture | 0.720 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.733 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.720 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.022 / 0.0218 | 1.288% / 1.281% | 1534.8 / 1586.9 | 130.0 / 129.7 |
| poisson2d-8192 | xla-current | 0.703 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.858 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.702 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.0219 / 0.0218 | 1.286% / 1.281% | 1503.5 / 1586.9 | 130.0 / 129.7 |
| heat1d-4096 | xla-dynamic-capture | 0.810 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.955 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.808 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.00527 / 0.00528 | 1.144% / 1.144% | 1567.9 / 1561.1 | 130.0 / 129.9 |
| heat1d-4096 | xla-current | 0.775 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 1.258 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.767 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.00528 / 0.00528 | 1.144% / 1.144% | 1512.8 / 1561.1 | 130.0 / 129.9 |
| heat1d-8192 | xla-dynamic-capture | 0.867 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.798 (3/3 · jax-jet-ad-cuda ×3) | 0.869 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.00498 / 0.00498 | 1.159% / 1.158% | 1557.6 / 1567.7 | 130.0 / 129.8 |
| heat1d-8192 | xla-current | 0.807 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.957 (3/3 · jax-jet-ad-cuda ×3) | 0.804 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.00497 / 0.00498 | 1.158% / 1.158% | 1515.2 / 1567.7 | 130.0 / 129.8 |
| inverse-diffusion | xla-dynamic-capture | 0.903 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.836 (3/3 · jax-jet-ad-cuda ×3) | 0.903 (3/3 · jax-jet-ad-cuda-capture ×3) | 0.00266 / 0.00266 | 0.121% / 0.122% | 1505.7 / 1488.4 | 160.2 / 129.2 |
| inverse-diffusion | xla-current | 0.957 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.387 (3/3 · jax-jet-ad-cuda ×3) | 0.953 (3/3 · jax-jet-ad-cuda-capture ×3) | 0.00266 / 0.00266 | 0.122% / 0.122% | 1499.9 / 1488.4 | 160.2 / 129.2 |
| damped-oscillator | xla-dynamic-capture | 0.964 (3/3 · jax-jet-ad-cuda ×3) | 0.953 (3/3 · jax-jet-ad-cuda ×3) | 0.965 (3/3 · jax-jet-ad-cuda ×3) | 5.41e-05 / 5.43e-05 | 0.102% / 0.102% | 1482.0 / 1469.3 | 128.8 / 128.8 |
| damped-oscillator | xla-current | 0.984 (3/3 · jax-jet-ad-cuda ×3) | 1.508 (3/3 · jax-jet-ad-cuda ×3) | 0.977 (3/3 · jax-jet-ad-cuda ×3) | 5.41e-05 / 5.43e-05 | 0.102% / 0.102% | 1488.1 / 1469.3 | 128.8 / 128.8 |
| clamped-beam | xla-dynamic-capture | 0.825 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.080 (3/3 · jax-jet-ad-cuda ×3) | 0.818 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 1477.4 / 1490.9 | 129.8 / 129.9 |
| clamped-beam | xla-current | 0.914 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.759 (3/3 · jax-jet-ad-cuda ×3) | 0.900 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 1486.2 / 1490.9 | 129.8 / 129.9 |
| caputo | xla-dynamic-capture | 0.953 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.204 (3/3 · jax-jet-ad-cuda ×3) | 0.943 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 1470.0 / 1472.0 | 130.0 / 130.0 |
| caputo | xla-current | 0.963 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.840 (3/3 · jax-jet-ad-cuda ×3) | 0.950 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 1475.0 / 1472.0 | 130.0 / 130.0 |
| condition-bundle | xla-dynamic-capture | 0.949 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 1.256 (3/3 · jax-jet-ad-cuda ×3) | 0.945 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.000714 / 0.000714 | 1.487% / 1.487% | 1499.2 / 1496.6 | 130.0 / 129.9 |
| condition-bundle | xla-current | 1.007 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 1.752 (3/3 · jax-jet-ad-cuda ×3) | 0.998 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.000714 / 0.000714 | 1.487% / 1.487% | 1507.4 / 1496.6 | 130.0 / 129.9 |
| spherical-shell | xla-dynamic-capture | 0.725 (3/3 · jax-jet-ad-cuda-capture ×3) | 0.797 (3/3 · jax-jet-ad-cuda ×3) | 0.723 (3/3 · jax-jet-ad-cuda-capture ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1620.7 / 1706.6 | 130.0 / 129.9 |
| spherical-shell | xla-current | 0.746 (3/3 · jax-jet-ad-cuda-capture ×3) | 1.094 (3/3 · jax-jet-ad-cuda ×3) | 0.741 (3/3 · jax-jet-ad-cuda-capture ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1618.2 / 1706.6 | 130.0 / 129.9 |
| inverse-field | xla-dynamic-capture | 0.965 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.908 (3/3 · jax-jet-ad-cuda ×3) | 0.964 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1542.6 / 1544.5 | 128.8 / 128.8 |
| inverse-field | xla-current | 0.988 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 1.344 (3/3 · jax-jet-ad-cuda ×3) | 0.981 (3/3 · jax-jet-ad-cuda ×2, jax-jet-ad-cuda-capture ×1) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1547.5 / 1544.5 | 144.0 / 128.8 |
| index1-dae | xla-dynamic-capture | 1.000 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.860 (3/3 · jax-jet-ad-cuda ×3) | 0.992 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1492.0 / 1475.9 | 128.8 / 128.8 |
| index1-dae | xla-current | 1.001 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.297 (3/3 · jax-jet-ad-cuda ×3) | 0.992 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1493.8 / 1475.9 | 128.8 / 128.8 |

## Reproduce

Use the installed dev30 wheel and dependency versions in the raw metadata. Select an idle NVIDIA GPU by UUID.

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export PYTHONPATH=benchmarks
probe=benchmarks/experimental/cuda-xla-state
(cd "$probe" && shasum -a 256 -c compact.SHA256SUMS)
python "$probe/compact_probe.py" --wheel "$WHEEL" --confirm --frozen > confirmation.jsonl
python "$probe/score_confirmation.py" confirmation.jsonl --markdown
```
