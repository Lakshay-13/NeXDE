# NeXDE dev63 at 1,500 updates on NVIDIA CUDA XLA

The installed dev63 Linux wheel replayed 13 ODE, PDE, and DAE workloads on an NVIDIA RTX PRO 5000 Blackwell. The roster included the installed dev62 wheel, four compiled JAX controls, PINNx, and two compiled MLX controls. Each arm shares the three seeds, models, input rows, float32 precision, learning rates, and final held-out checks. The persistent JAX compilation cache and CUDA driver cache were disabled. Every MLX process used a private PTX cache. The harness ran 351 fresh processes. 312 of 312 pairs met the fixed-budget loss and accuracy rules. [Frozen workload suite](target_suite.json) · [Raw runs and checksums](data/representative-dev63-cuda-xla/)

| Clock | Qualified pairs | Median time saved | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh through final validation | 39/39 | 18.1% | 0.83235 | Passed |
| Warm fitting | 39/39 | 20.3% | 0.80299 | Passed |
| Time to the independent target | 39/39 | 16.5% | 0.83722 | Passed |

- NeXDE used less fresh time in 27 of 39 qualified comparisons. The largest same-seed final-loss difference was 2.73%. Compiled JAX led at the workload median for inverse diffusion, the damped oscillator, the inverse field, and the index-one DAE.
- NeXDE used less warm time in 33 of 39 comparisons against `jax-fused-default`. At 4,096 or 8,192 points, warm time fell 23.6–35.8% across four Poisson and heat cases. Warm time rose 5.4% on the beam and 5.2% on the condition bundle. The largest same-seed final-loss difference was 2.10%.
- NeXDE reached the target sooner in 27 of 39 comparisons. The largest same-seed final-loss difference was 2.73%. Compiled JAX reached the target sooner at the workload median on inverse diffusion, the damped oscillator, the inverse field, and the index-one DAE.

The table uses the fastest qualifying independent control per seed and clock. The detailed tables also include the paired dev62 wheel, both methods’ final losses, held-out errors, peak process RSS, and peak device allocations. [Scoring rules](equal-updates.md) · [Prior full replay](representative-dev47-cuda-xla.md) · [Installed device and migration checks](data/representative-dev63-cuda-xla/verification.json)

## Reproduce

Use the exact source tree, dependency versions and wheel hashes in the raw records. From a clean wheel environment, select one NVIDIA GPU by UUID, point `CUDA_HOME` to the CUDA toolkit, and run the archived launcher with the previous wheel environment. It reads the `source/benchmarks` directory alongside the replay script. [Launcher and checksums](data/representative-dev63-cuda-xla/)

## Per-workload and per-method measurements

### NVIDIA CUDA XLA against external controls

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.819 | 0.832 | Passed |
| Warm fit | 39/39 | 0.797 | 0.803 | Passed |
| Time to target | 39/39 | 0.835 | 0.837 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 0.876 (3/3 · jax-shared-fused-vendor ×3) | 0.912 (3/3 · jax-fused-default ×3) | 0.925 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.000246 / 0.000244 | 0.005% / 0.005% | 979.0 / 980.2 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.725 (3/3 · jax-shared-fused-vendor ×3) | 0.764 (3/3 · jax-fused-default ×3) | 0.749 (3/3 · jax-shared-fused-vendor ×3) | 0.0245 / 0.0247 | 1.124% / 1.127% | 978.7 / 1002.0 | 128.1 / 129.1 |
| poisson2d-8192 | xla-default | 0.710 (3/3 · jax-shared-fused-vendor ×3) | 0.642 (3/3 · jax-fused-default ×3) | 0.752 (3/3 · jax-shared-fused-vendor ×3) | 0.0219 / 0.0218 | 1.287% / 1.281% | 970.9 / 1014.2 | 128.2 / 129.7 |
| heat1d-4096 | xla-default | 0.791 (3/3 · jax-shared-fused-vendor ×3) | 0.759 (3/3 · jax-fused-default ×3) | 0.826 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.0053 / 0.00528 | 1.144% / 1.145% | 982.0 / 996.8 | 128.1 / 129.1 |
| heat1d-8192 | xla-default | 0.705 (3/3 · jax-shared-fused-vendor ×3) | 0.714 (3/3 · jax-fused-default ×3) | 0.748 (3/3 · jax-shared-fused-vendor ×3) | 0.00497 / 0.00494 | 1.158% / 1.157% | 975.3 / 1004.9 | 128.1 / 129.3 |
| inverse-diffusion | xla-default | 2.564 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.731 (3/3 · jax-fused-default ×3) | 2.762 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.00268 / 0.00266 | 0.123% / 0.121% | 1456.7 / 972.2 | 129.2 / 129.2 |
| damped-oscillator | xla-default | 2.104 (3/3 · jax-shared-fused-vendor ×3) | 0.818 (3/3 · jax-fused-default ×3) | 2.239 (3/3 · jax-shared-fused-vendor-untuned ×3) | 5.42e-05 / 5.43e-05 | 0.102% / 0.102% | 1421.2 / 966.3 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.805 (3/3 · jax-shared-fused-vendor ×3) | 1.054 (3/3 · jax-fused-default ×3) | 0.808 (3/3 · jax-shared-fused-vendor-untuned ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 957.4 / 969.6 | 129.8 / 129.9 |
| caputo | xla-default | 0.907 (3/3 · jax-shared-fused-vendor ×3) | 0.846 (3/3 · jax-fused-default ×3) | 0.925 (3/3 · jax-shared-fused-vendor-untuned ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 964.4 / 973.2 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.819 (3/3 · jax-shared-fused-vendor ×3) | 1.052 (3/3 · jax-fused-default ×3) | 0.829 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.000714 / 0.000714 | 1.487% / 1.487% | 941.5 / 960.8 | 130.0 / 129.9 |
| spherical-shell | xla-default | 0.759 (3/3 · jax-shared-fused-vendor ×3) | 0.840 (3/3 · jax-fused-default ×3) | 0.772 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.0012 / 0.0012 | 0.638% / 0.638% | 991.4 / 998.1 | 130.0 / 129.9 |
| inverse-field | xla-default | 2.607 (3/3 · jax-shared-fused-vendor ×3) | 0.797 (3/3 · jax-fused-default ×3) | 2.717 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1482.4 / 980.3 | 128.8 / 128.8 |
| index1-dae | xla-default | 2.094 (3/3 · jax-shared-fused-vendor ×3) | 0.719 (3/3 · jax-fused-default ×3) | 2.190 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1414.5 / 946.8 | 128.8 / 128.8 |

### NVIDIA CUDA XLA against the previous wheel

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.996 | 0.998 | Missed or incomplete |
| Warm fit | 39/39 | 0.990 | 0.995 | Missed or incomplete |
| Time to target | 39/39 | 0.996 | 0.998 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 1.045 (3/3 · nexde-dev62 ×3) | 0.988 (3/3 · nexde-dev62 ×3) | 1.046 (3/3 · nexde-dev62 ×3) | 0.000246 / 0.000246 | 0.005% / 0.005% | 979.0 / 982.7 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.976 (3/3 · nexde-dev62 ×3) | 1.005 (3/3 · nexde-dev62 ×3) | 0.973 (3/3 · nexde-dev62 ×3) | 0.0245 / 0.0245 | 1.124% / 1.124% | 978.7 / 976.2 | 128.1 / 128.1 |
| poisson2d-8192 | xla-default | 0.994 (3/3 · nexde-dev62 ×3) | 0.984 (3/3 · nexde-dev62 ×3) | 0.996 (3/3 · nexde-dev62 ×3) | 0.0219 / 0.0218 | 1.287% / 1.281% | 970.9 / 969.8 | 128.2 / 128.2 |
| heat1d-4096 | xla-default | 1.017 (3/3 · nexde-dev62 ×3) | 0.980 (3/3 · nexde-dev62 ×3) | 1.018 (3/3 · nexde-dev62 ×3) | 0.0053 / 0.0053 | 1.144% / 1.144% | 982.0 / 981.7 | 128.1 / 128.1 |
| heat1d-8192 | xla-default | 0.995 (3/3 · nexde-dev62 ×3) | 0.998 (3/3 · nexde-dev62 ×3) | 0.994 (3/3 · nexde-dev62 ×3) | 0.00497 / 0.00496 | 1.158% / 1.158% | 975.3 / 974.0 | 128.1 / 128.1 |
| inverse-diffusion | xla-default | 0.994 (3/3 · nexde-dev62 ×3) | 0.987 (3/3 · nexde-dev62 ×3) | 0.994 (3/3 · nexde-dev62 ×3) | 0.00268 / 0.00268 | 0.123% / 0.123% | 1456.7 / 1452.0 | 129.2 / 129.2 |
| damped-oscillator | xla-default | 0.991 (3/3 · nexde-dev62 ×3) | 1.005 (3/3 · nexde-dev62 ×3) | 0.991 (3/3 · nexde-dev62 ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1421.2 / 1419.5 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.979 (3/3 · nexde-dev62 ×3) | 1.011 (3/3 · nexde-dev62 ×3) | 0.976 (3/3 · nexde-dev62 ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 957.4 / 955.9 | 129.8 / 129.8 |
| caputo | xla-default | 0.983 (3/3 · nexde-dev62 ×3) | 1.003 (3/3 · nexde-dev62 ×3) | 0.984 (3/3 · nexde-dev62 ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 964.4 / 962.2 | 130.0 / 130.0 |
| condition-bundle | xla-default | 1.020 (3/3 · nexde-dev62 ×3) | 0.983 (3/3 · nexde-dev62 ×3) | 1.021 (3/3 · nexde-dev62 ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 941.5 / 942.3 | 130.0 / 130.0 |
| spherical-shell | xla-default | 0.996 (3/3 · nexde-dev62 ×3) | 0.974 (3/3 · nexde-dev62 ×3) | 0.995 (3/3 · nexde-dev62 ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 991.4 / 995.0 | 130.0 / 130.0 |
| inverse-field | xla-default | 1.003 (3/3 · nexde-dev62 ×3) | 1.011 (3/3 · nexde-dev62 ×3) | 1.003 (3/3 · nexde-dev62 ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1482.4 / 1488.8 | 128.8 / 128.8 |
| index1-dae | xla-default | 0.998 (3/3 · nexde-dev62 ×3) | 0.976 (3/3 · nexde-dev62 ×3) | 0.999 (3/3 · nexde-dev62 ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1414.5 / 1410.1 | 128.8 / 128.8 |

| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB | Matched fixed / target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poisson1d | xla-default | 1.791 | 0.091 | 1.701 | 0.000246 | 0.005% | 979.0 | 129.2 | — |
| poisson1d | nexde-dev62 | 1.739 | 0.092 | 1.650 | 0.000246 | 0.005% | 982.7 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-default | 6.791 | 0.101 | 6.689 | 0.000247 | 0.005% | 1524.5 | 160.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-vendor | 2.388 | 0.110 | 2.289 | 0.000244 | 0.005% | 1004.1 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor | 2.031 | 0.126 | 1.913 | 0.000244 | 0.005% | 980.2 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor-untuned | 2.077 | 0.248 | 1.843 | 0.000245 | 0.005% | 933.3 | 64.1 | 3/3 / 3/3 |
| poisson1d | pinnx | 12.978 | 0.155 | 12.830 | 0.000243 | 0.005% | 2206.0 | 160.2 | 3/3 / 3/3 |
| poisson1d | mlx-jet-ad | 31.816 | 1.005 | 30.892 | 0.000244 | 0.005% | 1224.1 | 27.7 | 3/3 / 3/3 |
| poisson1d | mlx-ad | 47.815 | 0.943 | 46.965 | 0.000248 | 0.005% | 1322.4 | 18.1 | 3/3 / 3/3 |
| poisson2d-4096 | xla-default | 1.949 | 0.139 | 1.849 | 0.0245 | 1.124% | 978.7 | 128.1 | — |
| poisson2d-4096 | nexde-dev62 | 1.907 | 0.143 | 1.812 | 0.0245 | 1.124% | 976.2 | 128.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-default | 8.590 | 0.183 | 8.457 | 0.0244 | 1.123% | 1585.3 | 129.9 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-vendor | 3.200 | 0.295 | 2.983 | 0.0247 | 1.127% | 1036.0 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor | 2.689 | 0.309 | 2.469 | 0.0247 | 1.127% | 1002.0 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor-untuned | 4.141 | 1.942 | 2.790 | 0.0247 | 1.127% | 944.6 | 64.3 | 3/3 / 3/3 |
| poisson2d-4096 | pinnx | 20.803 | 0.504 | 20.440 | 0.0248 | 1.128% | 2405.2 | 169.1 | 3/3 / 3/3 |
| poisson2d-4096 | mlx-jet-ad | 37.358 | 1.411 | 36.393 | 0.0248 | 1.129% | 1242.1 | 191.2 | 3/3 / 3/3 |
| poisson2d-4096 | mlx-ad | 53.495 | 1.635 | 52.370 | 0.0246 | 1.126% | 1344.0 | 91.6 | 3/3 / 3/3 |
| poisson2d-8192 | xla-default | 1.932 | 0.190 | 1.824 | 0.0219 | 1.287% | 970.9 | 128.2 | — |
| poisson2d-8192 | nexde-dev62 | 1.991 | 0.195 | 1.850 | 0.0218 | 1.281% | 969.8 | 128.2 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-default | 9.377 | 0.297 | 9.192 | 0.0218 | 1.281% | 1574.6 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-vendor | 3.282 | 0.466 | 2.978 | 0.0218 | 1.281% | 1049.7 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor | 2.767 | 0.460 | 2.427 | 0.0218 | 1.281% | 1014.2 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor-untuned | 5.994 | 3.757 | 3.598 | 0.0219 | 1.288% | 947.5 | 128.6 | 3/3 / 3/3 |
| poisson2d-8192 | pinnx | 20.303 | 0.361 | 20.072 | 0.0219 | 1.287% | 2428.1 | 178.2 | 3/3 / 3/3 |
| poisson2d-8192 | mlx-jet-ad | 37.493 | 1.598 | 36.414 | 0.0217 | 1.277% | 1242.1 | 1016.1 | 3/3 / 3/3 |
| poisson2d-8192 | mlx-ad | 53.721 | 1.667 | 52.693 | 0.0217 | 1.279% | 1371.4 | 195.3 | 3/3 / 3/3 |
| heat1d-4096 | xla-default | 1.917 | 0.122 | 1.817 | 0.0053 | 1.144% | 982.0 | 128.1 | — |
| heat1d-4096 | nexde-dev62 | 1.888 | 0.125 | 1.787 | 0.0053 | 1.144% | 981.7 | 128.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-default | 8.800 | 0.161 | 8.659 | 0.00528 | 1.144% | 1561.7 | 129.9 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-vendor | 2.832 | 0.244 | 2.622 | 0.00528 | 1.145% | 1027.6 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor | 2.418 | 0.258 | 2.196 | 0.00528 | 1.145% | 996.8 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor-untuned | 3.611 | 1.570 | 2.303 | 0.0053 | 1.147% | 942.2 | 64.3 | 3/3 / 3/3 |
| heat1d-4096 | pinnx | 19.049 | 0.366 | 18.739 | 0.00524 | 1.146% | 2360.1 | 135.6 | 3/3 / 3/3 |
| heat1d-4096 | mlx-jet-ad | 38.511 | 1.251 | 37.471 | 0.00528 | 1.145% | 1245.3 | 183.2 | 3/3 / 3/3 |
| heat1d-4096 | mlx-ad | 59.889 | 1.263 | 58.783 | 0.00527 | 1.144% | 1357.1 | 67.4 | 3/3 / 3/3 |
| heat1d-8192 | xla-default | 1.818 | 0.167 | 1.682 | 0.00497 | 1.158% | 975.3 | 128.1 | — |
| heat1d-8192 | nexde-dev62 | 1.827 | 0.167 | 1.691 | 0.00496 | 1.158% | 974.0 | 128.1 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-default | 8.614 | 0.233 | 8.414 | 0.00499 | 1.159% | 1559.0 | 129.7 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-vendor | 3.064 | 0.397 | 2.715 | 0.00494 | 1.157% | 1037.4 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor | 2.627 | 0.388 | 2.295 | 0.00494 | 1.157% | 1004.9 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor-untuned | 5.181 | 3.003 | 2.685 | 0.00498 | 1.158% | 945.1 | 64.4 | 3/3 / 3/3 |
| heat1d-8192 | pinnx | 18.440 | 0.298 | 18.184 | 0.00497 | 1.158% | 2377.0 | 143.1 | 3/3 / 3/3 |
| heat1d-8192 | mlx-jet-ad | 38.538 | 1.266 | 37.486 | 0.00498 | 1.158% | 1245.1 | 633.2 | 3/3 / 3/3 |
| heat1d-8192 | mlx-ad | 60.025 | 1.321 | 58.899 | 0.00498 | 1.159% | 1359.9 | 145.6 | 3/3 / 3/3 |
| inverse-diffusion | xla-default | 5.297 | 0.073 | 5.241 | 0.00268 | 0.123% | 1456.7 | 129.2 | — |
| inverse-diffusion | nexde-dev62 | 5.350 | 0.073 | 5.286 | 0.00268 | 0.123% | 1452.0 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-default | 6.438 | 0.099 | 6.355 | 0.00266 | 0.122% | 1513.5 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-vendor | 2.341 | 0.108 | 2.259 | 0.00267 | 0.122% | 1005.5 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor | 2.033 | 0.124 | 1.932 | 0.00266 | 0.121% | 973.9 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor-untuned | 2.099 | 0.241 | 1.910 | 0.0027 | 0.123% | 931.1 | 64.1 | 3/3 / 3/3 |
| inverse-diffusion | pinnx | 12.100 | 0.149 | 11.993 | 0.00276 | 0.126% | 2195.8 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | mlx-jet-ad | 40.927 | 1.059 | 40.112 | 0.00266 | 0.122% | 1243.7 | 28.2 | 3/3 / 3/3 |
| inverse-diffusion | mlx-ad | 54.287 | 1.030 | 53.471 | 0.00269 | 0.123% | 1363.7 | 17.0 | 3/3 / 3/3 |
| damped-oscillator | xla-default | 4.147 | 0.076 | 4.076 | 5.42e-05 | 0.102% | 1421.2 | 128.8 | — |
| damped-oscillator | nexde-dev62 | 4.184 | 0.075 | 4.114 | 5.42e-05 | 0.102% | 1419.5 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-default | 5.435 | 0.092 | 5.353 | 5.43e-05 | 0.102% | 1484.6 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-vendor | 2.179 | 0.106 | 2.080 | 5.43e-05 | 0.102% | 989.2 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor | 1.966 | 0.125 | 1.858 | 5.43e-05 | 0.102% | 966.3 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor-untuned | 2.058 | 0.267 | 1.821 | 5.42e-05 | 0.102% | 930.0 | 64.1 | 3/3 / 3/3 |
| damped-oscillator | pinnx | 13.138 | 0.149 | 12.998 | 5.43e-05 | 0.102% | 2211.4 | 129.9 | 3/3 / 3/3 |
| damped-oscillator | mlx-jet-ad | 38.409 | 0.875 | 37.681 | 5.42e-05 | 0.102% | 1173.4 | 19.5 | 3/3 / 3/3 |
| damped-oscillator | mlx-ad | 51.814 | 1.318 | 50.685 | 5.42e-05 | 0.102% | 1103.3 | 12.5 | 3/3 / 3/3 |
| clamped-beam | xla-default | 1.897 | 0.084 | 1.798 | 4.27e-05 | 0.081% | 957.4 | 129.8 | — |
| clamped-beam | nexde-dev62 | 1.938 | 0.083 | 1.836 | 4.27e-05 | 0.081% | 955.9 | 129.8 | 3/3 / 3/3 |
| clamped-beam | jax-fused-default | 7.105 | 0.080 | 7.019 | 4.27e-05 | 0.081% | 1480.7 | 160.3 | 3/3 / 3/3 |
| clamped-beam | jax-fused-vendor | 3.047 | 0.087 | 2.955 | 4.27e-05 | 0.081% | 1018.4 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor | 2.377 | 0.103 | 2.269 | 4.27e-05 | 0.081% | 969.6 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor-untuned | 2.523 | 0.305 | 2.234 | 4.27e-05 | 0.081% | 927.8 | 64.1 | 3/3 / 3/3 |
| clamped-beam | pinnx | 17.200 | 0.200 | 16.990 | 4.27e-05 | 0.081% | 2270.5 | 162.8 | 3/3 / 3/3 |
| clamped-beam | mlx-jet-ad | 83.668 | 1.679 | 82.039 | 4.27e-05 | 0.081% | 1314.4 | 95.8 | 3/3 / 3/3 |
| clamped-beam | mlx-ad | 307.716 | 4.302 | 303.636 | 4.27e-05 | 0.081% | 1675.9 | 54.5 | 3/3 / 3/3 |
| caputo | xla-default | 1.759 | 0.073 | 1.687 | 4.25e-06 | 0.198% | 964.4 | 130.0 | — |
| caputo | nexde-dev62 | 1.785 | 0.073 | 1.711 | 4.25e-06 | 0.198% | 962.2 | 130.0 | 3/3 / 3/3 |
| caputo | jax-fused-default | 6.422 | 0.087 | 6.344 | 4.25e-06 | 0.198% | 1471.1 | 160.3 | 3/3 / 3/3 |
| caputo | jax-fused-vendor | 2.175 | 0.088 | 2.097 | 4.25e-06 | 0.198% | 994.4 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor | 1.963 | 0.105 | 1.870 | 4.25e-06 | 0.198% | 973.2 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor-untuned | 2.091 | 0.290 | 1.844 | 4.25e-06 | 0.198% | 922.6 | 64.1 | 3/3 / 3/3 |
| caputo | pinnx | 12.360 | 0.175 | 12.207 | 4.25e-06 | 0.198% | 2143.6 | 160.2 | 3/3 / 3/3 |
| caputo | mlx-jet-ad | 31.513 | 0.725 | 30.910 | 4.25e-06 | 0.198% | 1180.9 | 46.1 | 3/3 / 3/3 |
| caputo | mlx-ad | 33.486 | 0.614 | 32.983 | 4.25e-06 | 0.198% | 1301.3 | 30.6 | 3/3 / 3/3 |
| condition-bundle | xla-default | 1.645 | 0.095 | 1.570 | 0.000714 | 1.487% | 941.5 | 130.0 | — |
| condition-bundle | nexde-dev62 | 1.603 | 0.094 | 1.543 | 0.000714 | 1.487% | 942.3 | 130.0 | 3/3 / 3/3 |
| condition-bundle | jax-fused-default | 6.930 | 0.091 | 6.854 | 0.000714 | 1.487% | 1496.1 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-fused-vendor | 2.321 | 0.100 | 2.253 | 0.000714 | 1.487% | 982.9 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor | 2.017 | 0.120 | 1.937 | 0.000714 | 1.487% | 960.8 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor-untuned | 2.249 | 0.441 | 1.965 | 0.000714 | 1.487% | 917.8 | 64.2 | 3/3 / 3/3 |
| condition-bundle | pinnx | 12.775 | 0.198 | 12.646 | 0.000714 | 1.487% | 2213.6 | 130.0 | 3/3 / 3/3 |
| condition-bundle | mlx-jet-ad | 29.523 | 0.742 | 29.060 | 0.000714 | 1.487% | 1196.2 | 36.0 | 3/3 / 3/3 |
| condition-bundle | mlx-ad | 33.191 | 0.747 | 32.688 | 0.000714 | 1.487% | 1424.8 | 26.0 | 3/3 / 3/3 |
| spherical-shell | xla-default | 2.085 | 0.138 | 1.964 | 0.0012 | 0.638% | 991.4 | 130.0 | — |
| spherical-shell | nexde-dev62 | 2.095 | 0.141 | 1.973 | 0.0012 | 0.638% | 995.0 | 130.0 | 3/3 / 3/3 |
| spherical-shell | jax-fused-default | 12.198 | 0.164 | 12.053 | 0.0012 | 0.638% | 1712.1 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-fused-vendor | 3.429 | 0.204 | 3.236 | 0.0012 | 0.638% | 1057.8 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor | 2.705 | 0.216 | 2.519 | 0.0012 | 0.638% | 998.1 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor-untuned | 3.221 | 0.799 | 2.545 | 0.0012 | 0.638% | 955.8 | 64.2 | 3/3 / 3/3 |
| spherical-shell | pinnx | 20.218 | 0.506 | 19.721 | 0.0012 | 0.638% | 2402.6 | 212.6 | 3/3 / 3/3 |
| spherical-shell | mlx-jet-ad | 65.319 | 2.218 | 63.477 | 0.0012 | 0.638% | 1389.3 | 63.4 | 3/3 / 3/3 |
| spherical-shell | mlx-ad | 95.764 | 3.500 | 92.816 | 0.0012 | 0.638% | 1660.1 | 29.1 | 3/3 / 3/3 |
| inverse-field | xla-default | 5.321 | 0.094 | 5.245 | 0.00674 | 0.862% | 1482.4 | 128.8 | — |
| inverse-field | nexde-dev62 | 5.297 | 0.093 | 5.224 | 0.00674 | 0.862% | 1488.8 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-default | 7.127 | 0.117 | 7.038 | 0.00674 | 0.862% | 1535.5 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-vendor | 2.404 | 0.133 | 2.306 | 0.00674 | 0.862% | 1011.9 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor | 2.079 | 0.157 | 1.965 | 0.00674 | 0.862% | 980.3 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor-untuned | 2.188 | 0.303 | 1.970 | 0.00674 | 0.862% | 937.1 | 64.1 | 3/3 / 3/3 |
| inverse-field | pinnx | 12.232 | 0.214 | 12.075 | 0.00674 | 0.862% | 2221.2 | 144.5 | 3/3 / 3/3 |
| inverse-field | mlx-jet-ad | 40.415 | 1.196 | 39.587 | 0.00674 | 0.862% | 1273.3 | 14.5 | 3/3 / 3/3 |
| inverse-field | mlx-ad | 49.158 | 1.778 | 47.948 | 0.00674 | 0.862% | 1481.6 | 13.5 | 3/3 / 3/3 |
| index1-dae | xla-default | 4.076 | 0.068 | 4.008 | 2.68e-05 | 0.546% | 1414.5 | 128.8 | — |
| index1-dae | nexde-dev62 | 4.083 | 0.069 | 4.012 | 2.68e-05 | 0.546% | 1410.1 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-default | 5.480 | 0.094 | 5.390 | 2.68e-05 | 0.546% | 1469.8 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-vendor | 2.184 | 0.110 | 2.081 | 2.68e-05 | 0.546% | 967.5 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor | 1.967 | 0.124 | 1.844 | 2.68e-05 | 0.546% | 946.8 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor-untuned | 2.066 | 0.270 | 1.832 | 2.68e-05 | 0.546% | 917.1 | 64.1 | 3/3 / 3/3 |
| index1-dae | pinnx | 12.690 | 0.127 | 12.580 | 2.68e-05 | 0.546% | 2203.2 | 128.8 | 3/3 / 3/3 |
| index1-dae | mlx-jet-ad | 29.509 | 0.909 | 28.687 | 2.68e-05 | 0.546% | 1242.6 | 20.9 | 3/3 / 3/3 |
| index1-dae | mlx-ad | 32.998 | 0.985 | 32.191 | 2.68e-05 | 0.546% | 1413.1 | 10.7 | 3/3 / 3/3 |
