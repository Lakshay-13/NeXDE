# NeXDE dev64 at 1,500 updates on NVIDIA CUDA XLA

The installed dev64 Linux wheel replayed the same 13 workloads and three paired seeds on an NVIDIA RTX PRO 5000 Blackwell in float32. The controls were frozen from the full dev63 replay. They include four compiled JAX configurations, released PINNx, and the installed dev63 wheel. All 273 fresh processes completed 1,500 observed updates. All 234 fixed-update pair checks met the loss and held-out criteria. [Frozen workload suite](target_suite.json) · [Full dev63 comparison with both MLX controls](representative-dev63-cuda-xla.md) · [Raw processes, pair scores, and hashes](data/representative-dev64-cuda-xla/)

| Clock | Qualified pairs | Median time saved | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh through final validation | 39/39 | **17.9%** | 0.82248 | Passed |
| Warm fitting | 39/39 | **19.3%** | 0.81201 | Passed |
| Time to the independent target | 39/39 | **17.4%** | 0.84006 | Passed |

The largest absolute same-seed final-loss difference against the selected fresh-time controls was 2.73%.

- Across four 4,096- and 8,192-point Poisson and heat workloads, dev64 used 21.3–36.1% less warm time than compiled JAX.
- The selected controls had a lower paired median fresh time on `inverse-diffusion`, `damped-oscillator`, `inverse-field`, `index1-dae`.
- NeXDE used 5.1% more warm time on the clamped beam and 4.3% more on the condition bundle.
- The selected controls had a lower paired median time to target on `inverse-diffusion`, `damped-oscillator`, `caputo`, `inverse-field`, `index1-dae`.

## Reproduce

Use the wheel hashes and dependency versions in the raw metadata. Use the frozen plan and replay scripts in the fixture with `source/benchmarks`, `dist`, and `runtime`. Select the NVIDIA GPU and pass the previous wheel fixture to the launcher. [Scoring rules](equal-updates.md)

## Per-workload measurements

### NVIDIA CUDA XLA against external controls

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.821 | 0.822 | Passed |
| Warm fit | 39/39 | 0.807 | 0.812 | Passed |
| Time to target | 39/39 | 0.826 | 0.840 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 0.873 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.897 (3/3 · jax-fused-default ×3) | 0.933 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.000246 / 0.000244 | 0.005% / 0.005% | 982.4 / 979.1 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.681 (3/3 · jax-shared-fused-vendor ×3) | 0.777 (3/3 · jax-fused-default ×3) | 0.702 (3/3 · jax-shared-fused-vendor ×3) | 0.0245 / 0.025 | 1.124% / 1.131% | 976.0 / 1001.1 | 128.1 / 129.1 |
| poisson2d-8192 | xla-default | 0.682 (3/3 · jax-shared-fused-vendor ×3) | 0.639 (3/3 · jax-fused-default ×3) | 0.721 (3/3 · jax-shared-fused-vendor ×3) | 0.0219 / 0.0218 | 1.287% / 1.281% | 967.2 / 1010.1 | 128.2 / 129.7 |
| heat1d-4096 | xla-default | 0.755 (3/3 · jax-shared-fused-vendor ×3) | 0.787 (3/3 · jax-fused-default ×3) | 0.784 (3/3 · jax-shared-fused-vendor ×3) | 0.0053 / 0.00528 | 1.144% / 1.147% | 978.9 / 997.7 | 128.1 / 129.1 |
| heat1d-8192 | xla-default | 0.696 (3/3 · jax-shared-fused-vendor ×3) | 0.710 (3/3 · jax-fused-default ×3) | 0.737 (3/3 · jax-shared-fused-vendor ×3) | 0.00503 / 0.00494 | 1.158% / 1.157% | 974.2 / 1007.8 | 128.1 / 129.3 |
| inverse-diffusion | xla-default | 2.647 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.715 (3/3 · jax-fused-default ×3) | 2.785 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.00268 / 0.00266 | 0.123% / 0.121% | 1457.4 / 933.4 | 129.2 / 64.1 |
| damped-oscillator | xla-default | 2.155 (3/3 · jax-shared-fused-vendor ×3) | 0.862 (3/3 · jax-fused-default ×3) | 2.247 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 5.42e-05 / 5.43e-05 | 0.102% / 0.102% | 1428.6 / 967.1 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.810 (3/3 · jax-shared-fused-vendor ×3) | 1.051 (3/3 · jax-fused-default ×3) | 0.809 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 956.0 / 970.1 | 129.8 / 129.9 |
| caputo | xla-default | 0.955 (3/3 · jax-shared-fused-vendor ×3) | 0.881 (3/3 · jax-fused-default ×2, jax-fused-vendor ×1) | 1.005 (3/3 · jax-shared-fused-vendor-untuned ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 964.5 / 971.3 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.791 (3/3 · jax-shared-fused-vendor ×3) | 1.043 (3/3 · jax-fused-default ×3) | 0.793 (3/3 · jax-shared-fused-vendor ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 941.9 / 961.2 | 130.0 / 129.9 |
| spherical-shell | xla-default | 0.761 (3/3 · jax-shared-fused-vendor ×3) | 0.850 (3/3 · jax-fused-default ×3) | 0.778 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.0012 / 0.0012 | 0.638% / 0.638% | 991.9 / 1001.4 | 130.0 / 129.9 |
| inverse-field | xla-default | 2.480 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.807 (3/3 · jax-fused-default ×3) | 2.657 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1488.2 / 977.8 | 128.8 / 128.8 |
| index1-dae | xla-default | 2.114 (3/3 · jax-shared-fused-vendor ×3) | 0.748 (3/3 · jax-fused-default ×3) | 2.242 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1408.0 / 951.1 | 128.8 / 128.8 |
### NVIDIA CUDA XLA against the previous wheel

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.988 | 0.994 | Missed or incomplete |
| Warm fit | 39/39 | 1.001 | 1.001 | Missed or incomplete |
| Time to target | 39/39 | 0.988 | 0.992 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 1.006 (3/3 · nexde-dev63 ×3) | 1.027 (3/3 · nexde-dev63 ×3) | 1.005 (3/3 · nexde-dev63 ×3) | 0.000246 / 0.000246 | 0.005% / 0.005% | 982.4 / 983.6 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.978 (3/3 · nexde-dev63 ×3) | 1.016 (3/3 · nexde-dev63 ×3) | 0.975 (3/3 · nexde-dev63 ×3) | 0.0245 / 0.0245 | 1.124% / 1.124% | 976.0 / 976.9 | 128.1 / 128.1 |
| poisson2d-8192 | xla-default | 0.992 (3/3 · nexde-dev63 ×3) | 1.000 (3/3 · nexde-dev63 ×3) | 0.992 (3/3 · nexde-dev63 ×3) | 0.0219 / 0.0219 | 1.287% / 1.287% | 967.2 / 968.4 | 128.2 / 128.2 |
| heat1d-4096 | xla-default | 1.007 (3/3 · nexde-dev63 ×3) | 1.046 (3/3 · nexde-dev63 ×3) | 1.008 (3/3 · nexde-dev63 ×3) | 0.0053 / 0.0053 | 1.144% / 1.144% | 978.9 / 984.4 | 128.1 / 128.1 |
| heat1d-8192 | xla-default | 0.994 (3/3 · nexde-dev63 ×3) | 1.001 (3/3 · nexde-dev63 ×3) | 0.988 (3/3 · nexde-dev63 ×3) | 0.00503 / 0.00496 | 1.158% / 1.158% | 974.2 / 975.9 | 128.1 / 128.1 |
| inverse-diffusion | xla-default | 1.019 (3/3 · nexde-dev63 ×3) | 0.996 (3/3 · nexde-dev63 ×3) | 1.019 (3/3 · nexde-dev63 ×3) | 0.00268 / 0.00268 | 0.123% / 0.123% | 1457.4 / 1469.0 | 129.2 / 129.2 |
| damped-oscillator | xla-default | 0.977 (3/3 · nexde-dev63 ×3) | 1.008 (3/3 · nexde-dev63 ×3) | 0.976 (3/3 · nexde-dev63 ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1428.6 / 1428.7 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.995 (3/3 · nexde-dev63 ×3) | 0.979 (3/3 · nexde-dev63 ×3) | 0.997 (3/3 · nexde-dev63 ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 956.0 / 957.8 | 129.8 / 129.8 |
| caputo | xla-default | 1.010 (3/3 · nexde-dev63 ×3) | 1.017 (3/3 · nexde-dev63 ×3) | 1.012 (3/3 · nexde-dev63 ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 964.5 / 966.0 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.983 (3/3 · nexde-dev63 ×3) | 0.971 (3/3 · nexde-dev63 ×3) | 0.987 (3/3 · nexde-dev63 ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 941.9 / 941.0 | 130.0 / 130.0 |
| spherical-shell | xla-default | 1.012 (3/3 · nexde-dev63 ×3) | 1.013 (3/3 · nexde-dev63 ×3) | 1.011 (3/3 · nexde-dev63 ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 991.9 / 991.3 | 130.0 / 130.0 |
| inverse-field | xla-default | 0.988 (3/3 · nexde-dev63 ×3) | 0.988 (3/3 · nexde-dev63 ×3) | 0.989 (3/3 · nexde-dev63 ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1488.2 / 1490.9 | 128.8 / 128.8 |
| index1-dae | xla-default | 0.982 (3/3 · nexde-dev63 ×3) | 0.996 (3/3 · nexde-dev63 ×3) | 0.980 (3/3 · nexde-dev63 ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1408.0 / 1409.7 | 128.8 / 128.8 |
| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB | Matched fixed / target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poisson1d | xla-default | 1.713 | 0.091 | 1.624 | 0.000246 | 0.005% | 982.4 | 129.2 | — |
| poisson1d | nexde-dev63 | 1.701 | 0.090 | 1.613 | 0.000246 | 0.005% | 983.6 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-default | 6.811 | 0.101 | 6.712 | 0.000247 | 0.005% | 1522.4 | 160.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-vendor | 2.318 | 0.112 | 2.214 | 0.000244 | 0.005% | 1009.1 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor | 2.019 | 0.126 | 1.899 | 0.000244 | 0.005% | 979.1 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor-untuned | 2.043 | 0.246 | 1.828 | 0.000245 | 0.005% | 933.9 | 64.1 | 3/3 / 3/3 |
| poisson1d | pinnx | 12.686 | 0.153 | 12.540 | 0.000243 | 0.005% | 2209.5 | 160.2 | 3/3 / 3/3 |
| poisson2d-4096 | xla-default | 1.853 | 0.143 | 1.759 | 0.0245 | 1.124% | 976.0 | 128.1 | — |
| poisson2d-4096 | nexde-dev63 | 1.891 | 0.140 | 1.793 | 0.0245 | 1.124% | 976.9 | 128.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-default | 8.457 | 0.184 | 8.319 | 0.0244 | 1.123% | 1598.7 | 129.9 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-vendor | 3.100 | 0.298 | 2.879 | 0.0247 | 1.127% | 1037.3 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor | 2.728 | 0.310 | 2.507 | 0.025 | 1.131% | 1001.1 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor-untuned | 4.135 | 1.943 | 2.779 | 0.0247 | 1.127% | 944.6 | 64.3 | 3/3 / 3/3 |
| poisson2d-4096 | pinnx | 20.737 | 0.502 | 20.379 | 0.0248 | 1.128% | 2408.5 | 169.1 | 3/3 / 3/3 |
| poisson2d-8192 | xla-default | 1.901 | 0.190 | 1.783 | 0.0219 | 1.287% | 967.2 | 128.2 | — |
| poisson2d-8192 | nexde-dev63 | 1.910 | 0.188 | 1.797 | 0.0219 | 1.287% | 968.4 | 128.2 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-default | 9.362 | 0.296 | 9.166 | 0.0218 | 1.281% | 1574.9 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-vendor | 3.228 | 0.467 | 2.885 | 0.022 | 1.285% | 1050.5 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor | 2.771 | 0.462 | 2.456 | 0.0218 | 1.281% | 1010.1 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor-untuned | 6.009 | 3.757 | 3.659 | 0.0219 | 1.288% | 947.8 | 128.6 | 3/3 / 3/3 |
| poisson2d-8192 | pinnx | 20.255 | 0.369 | 20.040 | 0.022 | 1.277% | 2408.2 | 178.2 | 3/3 / 3/3 |
| heat1d-4096 | xla-default | 1.857 | 0.127 | 1.755 | 0.0053 | 1.144% | 978.9 | 128.1 | — |
| heat1d-4096 | nexde-dev63 | 1.850 | 0.121 | 1.748 | 0.0053 | 1.144% | 984.4 | 128.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-default | 8.800 | 0.159 | 8.663 | 0.00528 | 1.146% | 1568.3 | 129.9 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-vendor | 2.813 | 0.249 | 2.591 | 0.00528 | 1.145% | 1025.6 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor | 2.459 | 0.264 | 2.241 | 0.00528 | 1.147% | 997.7 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor-untuned | 3.636 | 1.565 | 2.330 | 0.0053 | 1.147% | 941.8 | 64.3 | 3/3 / 3/3 |
| heat1d-4096 | pinnx | 18.905 | 0.382 | 18.574 | 0.00524 | 1.146% | 2361.8 | 135.6 | 3/3 / 3/3 |
| heat1d-8192 | xla-default | 1.817 | 0.165 | 1.683 | 0.00503 | 1.158% | 974.2 | 128.1 | — |
| heat1d-8192 | nexde-dev63 | 1.820 | 0.165 | 1.681 | 0.00496 | 1.158% | 975.9 | 128.1 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-default | 8.477 | 0.235 | 8.275 | 0.00498 | 1.158% | 1555.4 | 129.7 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-vendor | 3.083 | 0.395 | 2.737 | 0.00494 | 1.157% | 1042.7 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor | 2.614 | 0.393 | 2.284 | 0.00494 | 1.157% | 1007.8 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor-untuned | 5.170 | 3.003 | 2.670 | 0.00498 | 1.158% | 943.1 | 64.4 | 3/3 / 3/3 |
| heat1d-8192 | pinnx | 18.385 | 0.292 | 18.136 | 0.00498 | 1.159% | 2354.1 | 143.1 | 3/3 / 3/3 |
| inverse-diffusion | xla-default | 5.362 | 0.072 | 5.300 | 0.00268 | 0.123% | 1457.4 | 129.2 | — |
| inverse-diffusion | nexde-dev63 | 5.304 | 0.072 | 5.239 | 0.00268 | 0.123% | 1469.0 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-default | 6.625 | 0.102 | 6.539 | 0.00266 | 0.122% | 1493.4 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-vendor | 2.357 | 0.109 | 2.265 | 0.00267 | 0.122% | 1008.3 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor | 2.093 | 0.126 | 1.989 | 0.00266 | 0.121% | 969.9 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor-untuned | 2.109 | 0.240 | 1.937 | 0.0027 | 0.123% | 929.4 | 64.1 | 3/3 / 3/3 |
| inverse-diffusion | pinnx | 11.927 | 0.149 | 11.805 | 0.00276 | 0.126% | 2194.1 | 160.2 | 3/3 / 3/3 |
| damped-oscillator | xla-default | 4.170 | 0.077 | 4.098 | 5.42e-05 | 0.102% | 1428.6 | 128.8 | — |
| damped-oscillator | nexde-dev63 | 4.270 | 0.076 | 4.199 | 5.42e-05 | 0.102% | 1428.7 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-default | 5.387 | 0.091 | 5.306 | 5.43e-05 | 0.102% | 1491.5 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-vendor | 2.202 | 0.106 | 2.099 | 5.43e-05 | 0.102% | 993.3 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor | 1.936 | 0.123 | 1.824 | 5.43e-05 | 0.102% | 967.1 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor-untuned | 2.068 | 0.268 | 1.837 | 5.42e-05 | 0.102% | 926.0 | 64.1 | 3/3 / 3/3 |
| damped-oscillator | pinnx | 12.804 | 0.154 | 12.668 | 5.43e-05 | 0.102% | 2205.2 | 129.9 | 3/3 / 3/3 |
| clamped-beam | xla-default | 1.897 | 0.083 | 1.799 | 4.27e-05 | 0.081% | 956.0 | 129.8 | — |
| clamped-beam | nexde-dev63 | 1.923 | 0.085 | 1.822 | 4.27e-05 | 0.081% | 957.8 | 129.8 | 3/3 / 3/3 |
| clamped-beam | jax-fused-default | 6.975 | 0.079 | 6.890 | 4.27e-05 | 0.081% | 1484.8 | 160.3 | 3/3 / 3/3 |
| clamped-beam | jax-fused-vendor | 3.044 | 0.083 | 2.961 | 4.27e-05 | 0.081% | 1017.6 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor | 2.364 | 0.103 | 2.253 | 4.27e-05 | 0.081% | 970.1 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor-untuned | 2.493 | 0.299 | 2.216 | 4.27e-05 | 0.081% | 929.9 | 64.1 | 3/3 / 3/3 |
| clamped-beam | pinnx | 16.806 | 0.206 | 16.624 | 4.27e-05 | 0.081% | 2273.2 | 162.8 | 3/3 / 3/3 |
| caputo | xla-default | 1.856 | 0.074 | 1.783 | 4.25e-06 | 0.198% | 964.5 | 130.0 | — |
| caputo | nexde-dev63 | 1.840 | 0.073 | 1.766 | 4.25e-06 | 0.198% | 966.0 | 130.0 | 3/3 / 3/3 |
| caputo | jax-fused-default | 6.499 | 0.086 | 6.420 | 4.25e-06 | 0.198% | 1464.7 | 160.3 | 3/3 / 3/3 |
| caputo | jax-fused-vendor | 2.173 | 0.087 | 2.093 | 4.25e-06 | 0.198% | 991.4 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor | 1.944 | 0.105 | 1.849 | 4.25e-06 | 0.198% | 971.3 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor-untuned | 2.024 | 0.287 | 1.779 | 4.25e-06 | 0.198% | 923.8 | 64.1 | 3/3 / 3/3 |
| caputo | pinnx | 12.411 | 0.172 | 12.263 | 4.25e-06 | 0.198% | 2148.9 | 160.2 | 3/3 / 3/3 |
| condition-bundle | xla-default | 1.613 | 0.093 | 1.552 | 0.000714 | 1.487% | 941.9 | 130.0 | — |
| condition-bundle | nexde-dev63 | 1.625 | 0.097 | 1.559 | 0.000714 | 1.487% | 941.0 | 130.0 | 3/3 / 3/3 |
| condition-bundle | jax-fused-default | 7.034 | 0.090 | 6.973 | 0.000714 | 1.487% | 1497.8 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-fused-vendor | 2.418 | 0.101 | 2.331 | 0.000714 | 1.487% | 982.4 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor | 2.034 | 0.120 | 1.937 | 0.000714 | 1.487% | 961.2 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor-untuned | 2.337 | 0.442 | 2.006 | 0.000714 | 1.487% | 918.4 | 64.2 | 3/3 / 3/3 |
| condition-bundle | pinnx | 12.650 | 0.203 | 12.517 | 0.000714 | 1.487% | 2202.7 | 130.0 | 3/3 / 3/3 |
| spherical-shell | xla-default | 2.158 | 0.138 | 2.023 | 0.0012 | 0.638% | 991.9 | 130.0 | — |
| spherical-shell | nexde-dev63 | 2.150 | 0.137 | 2.032 | 0.0012 | 0.638% | 991.3 | 130.0 | 3/3 / 3/3 |
| spherical-shell | jax-fused-default | 12.658 | 0.163 | 12.505 | 0.0012 | 0.638% | 1709.3 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-fused-vendor | 3.361 | 0.200 | 3.168 | 0.0012 | 0.638% | 1055.8 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor | 2.804 | 0.218 | 2.615 | 0.0012 | 0.638% | 1001.4 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor-untuned | 3.267 | 0.804 | 2.591 | 0.0012 | 0.638% | 955.7 | 64.2 | 3/3 / 3/3 |
| spherical-shell | pinnx | 21.381 | 0.517 | 20.936 | 0.0012 | 0.638% | 2412.0 | 212.6 | 3/3 / 3/3 |
| inverse-field | xla-default | 5.482 | 0.093 | 5.408 | 0.00674 | 0.862% | 1488.2 | 128.8 | — |
| inverse-field | nexde-dev63 | 5.318 | 0.093 | 5.237 | 0.00674 | 0.862% | 1490.9 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-default | 7.139 | 0.117 | 7.051 | 0.00674 | 0.862% | 1541.9 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-vendor | 2.402 | 0.135 | 2.302 | 0.00674 | 0.862% | 1011.1 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor | 2.211 | 0.153 | 2.094 | 0.00674 | 0.862% | 977.8 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor-untuned | 2.253 | 0.305 | 2.035 | 0.00674 | 0.862% | 937.9 | 64.1 | 3/3 / 3/3 |
| inverse-field | pinnx | 12.115 | 0.214 | 11.960 | 0.00674 | 0.862% | 2227.7 | 144.5 | 3/3 / 3/3 |
| index1-dae | xla-default | 4.136 | 0.069 | 4.058 | 2.68e-05 | 0.546% | 1408.0 | 128.8 | — |
| index1-dae | nexde-dev63 | 4.226 | 0.070 | 4.149 | 2.68e-05 | 0.546% | 1409.7 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-default | 5.549 | 0.093 | 5.458 | 2.68e-05 | 0.546% | 1480.2 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-vendor | 2.231 | 0.109 | 2.133 | 2.68e-05 | 0.546% | 967.8 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor | 1.952 | 0.123 | 1.831 | 2.68e-05 | 0.546% | 951.1 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor-untuned | 2.058 | 0.267 | 1.810 | 2.68e-05 | 0.546% | 916.5 | 64.1 | 3/3 / 3/3 |
| index1-dae | pinnx | 12.702 | 0.127 | 12.581 | 2.68e-05 | 0.546% | 2219.3 | 128.8 | 3/3 / 3/3 |
