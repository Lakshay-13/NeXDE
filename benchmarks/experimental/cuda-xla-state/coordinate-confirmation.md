# Frozen CUDA first-layer reduction comparison

The scope was fixed before measurement. The four arms ran Caputo, the condition bundle, inverse-field identification, and the index-one DAE on the same RTX PRO 5000 Blackwell. The independent JAX implementation ran with both default compilation and matched command-buffer settings. NeXDE used either its earlier dynamic loop or that loop with the shared first-layer reduction. The reduction applies to layers fed by up to four coordinate columns with at most first-order derivatives. Workstation package checks finished before the comparison started. [Development screen and reproduction](coordinate.md) · [Frozen settings](coordinate-confirm-plan.json) · [All 48 trials](coordinate-confirmation.jsonl)

All 12 pairs qualified at 1,500 observed Adam updates against the fastest eligible JAX arm. All 24 candidate-to-JAX pairs met the loss and independent field and coefficient tolerances. The largest absolute final common-loss difference from either JAX configuration was 0.440%. The comparison uses the same three seeds, points, weights, float32 math, and optimizer schedule within each pair.

The reduction used 6.3% less total time, 12.8% less warm fit time and 6.5% less time to target against compiled JAX at the paired median. Each clock missed the 15% advance gate, which requires a one-sided 95% upper ratio of at most 0.85. Against the earlier dynamic loop, Caputo and the condition bundle used 28.3% and 29.9% less warm time. Inverse-field identification used 2.8% less warm time and the DAE used 1.3% more warm time. The largest final loss difference from the earlier loop was 0.455%.

The candidate's median setup was 4.178 s. Its median warm block sum was 0.0743 s. Setup includes initialization and the first objective and gradient evaluation. The raw records also contain the first fit block and memory separately. A follow-up measured default and disabled GPU autotuning on the same workloads. [Compilation budget screen](compile-budget.md)

### NVIDIA CUDA XLA · Compiled JAX controls

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 12/12 | 0.937 | 0.949 | Missed or incomplete |
| Warm fit | 12/12 | 0.872 | 0.885 | Missed or incomplete |
| Time to target | 12/12 | 0.935 | 0.947 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| caputo | xla-coordinate-reduce-capture | 0.901 (3/3 · jax-jet-ad-cuda ×3) | 0.918 (3/3 · jax-jet-ad-cuda ×3) | 0.897 (3/3 · jax-jet-ad-cuda ×3) | 1.64e-06 / 1.64e-06 | 0.119% / 0.119% | 1465.7 / 1472.7 | 130.0 / 130.0 |
| caputo | xla-dynamic-capture | 0.936 (3/3 · jax-jet-ad-cuda ×3) | 1.276 (3/3 · jax-jet-ad-cuda ×3) | 0.929 (3/3 · jax-jet-ad-cuda ×3) | 1.64e-06 / 1.64e-06 | 0.119% / 0.119% | 1459.6 / 1472.7 | 130.0 / 130.0 |
| condition-bundle | xla-coordinate-reduce-capture | 0.861 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.881 (3/3 · jax-jet-ad-cuda ×3) | 0.860 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.000449 / 0.000447 | 1.133% / 1.133% | 1478.5 / 1497.4 | 130.0 / 129.9 |
| condition-bundle | xla-dynamic-capture | 0.937 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.262 (3/3 · jax-jet-ad-cuda ×3) | 0.933 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.000447 / 0.000447 | 1.133% / 1.133% | 1495.0 / 1497.4 | 130.0 / 129.9 |
| inverse-field | xla-coordinate-reduce-capture | 0.981 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.893 (3/3 · jax-jet-ad-cuda ×3) | 0.978 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.00906 / 0.00906 | 1.116% / 1.116% | 1548.7 / 1543.2 | 128.8 / 128.8 |
| inverse-field | xla-dynamic-capture | 0.965 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.923 (3/3 · jax-jet-ad-cuda ×3) | 0.963 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.00906 / 0.00906 | 1.116% / 1.116% | 1539.9 / 1543.2 | 128.8 / 128.8 |
| index1-dae | xla-coordinate-reduce-capture | 0.991 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.831 (3/3 · jax-jet-ad-cuda ×3) | 0.989 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.48e-05 / 1.48e-05 | 0.280% / 0.280% | 1481.7 / 1478.8 | 128.8 / 128.8 |
| index1-dae | xla-dynamic-capture | 0.986 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 0.828 (3/3 · jax-jet-ad-cuda ×3) | 0.985 (3/3 · jax-jet-ad-cuda ×1, jax-jet-ad-cuda-capture ×2) | 1.48e-05 / 1.48e-05 | 0.280% / 0.280% | 1488.4 / 1478.8 | 128.8 / 128.8 |

### NVIDIA CUDA XLA · Earlier dynamic loop

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 12/12 | 0.978 | 0.984 | Missed or incomplete |
| Warm fit | 12/12 | 0.838 | 0.862 | Missed or incomplete |
| Time to target | 12/12 | 0.979 | 0.985 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| caputo | xla-coordinate-reduce-capture | 0.958 (3/3 · xla-dynamic-capture ×3) | 0.717 (3/3 · xla-dynamic-capture ×3) | 0.961 (3/3 · xla-dynamic-capture ×3) | 1.64e-06 / 1.64e-06 | 0.119% / 0.119% | 1465.7 / 1459.6 | 130.0 / 130.0 |
| condition-bundle | xla-coordinate-reduce-capture | 0.892 (3/3 · xla-dynamic-capture ×3) | 0.701 (3/3 · xla-dynamic-capture ×3) | 0.894 (3/3 · xla-dynamic-capture ×3) | 0.000449 / 0.000447 | 1.133% / 1.133% | 1478.5 / 1495.0 | 130.0 / 130.0 |
| inverse-field | xla-coordinate-reduce-capture | 1.017 (3/3 · xla-dynamic-capture ×3) | 0.972 (3/3 · xla-dynamic-capture ×3) | 1.020 (3/3 · xla-dynamic-capture ×3) | 0.00906 / 0.00906 | 1.116% / 1.116% | 1548.7 / 1539.9 | 128.8 / 128.8 |
| index1-dae | xla-coordinate-reduce-capture | 1.006 (3/3 · xla-dynamic-capture ×3) | 1.013 (3/3 · xla-dynamic-capture ×3) | 1.005 (3/3 · xla-dynamic-capture ×3) | 1.48e-05 / 1.48e-05 | 0.280% / 0.280% | 1481.7 / 1488.4 | 128.8 / 128.8 |
