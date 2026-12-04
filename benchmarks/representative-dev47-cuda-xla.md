# NeXDE dev47 at 1,500 updates on NVIDIA CUDA XLA

The installed dev47 Linux wheel completed 351 fresh processes on an NVIDIA RTX PRO 5000 Blackwell across 13 ODE, PDE, and DAE workloads. Every solver reported 1,500 observed full-batch float32 Adam updates at seeds 80311, 80317, and 80329. The paired data, model, starting weights, precision and schedule are shared. All 312 cross-method comparisons passed the final common-loss and independent field and coefficient checks. The persistent JAX compilation cache and CUDA driver cache were disabled. Each compiled MLX process used a private PTX cache. [Frozen plan](experimental/cuda-xla-small-products/INSTALLED_PLAN.md) · [Raw results and checksums](data/representative-dev47-cuda-xla/)

| Clock | Qualified pairs | Median time reduction | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh through final validation | 39/39 | 18.7% | 0.81933 | Passed |
| Warm fitting | 39/39 | 17.8% | 0.83739 | Passed |
| Time to the independent target | 39/39 | 17.7% | 0.82631 | Passed |

The scorer selected the fastest qualifying independent control for each clock. Default compiled JAX led the warm controls on all 39 pairs. The shared compiled JAX controls led fresh time and time to target. NeXDE led 27 fresh comparisons, 33 warm comparisons, and 25 time-to-target comparisons. The largest absolute same-seed final-loss difference was 2.73% against the fresh controls and 2.10% against the warm controls. Median fresh peak RSS was 979.8 MiB for NeXDE and 976.9 MiB for the selected controls. Median device allocation peaks were 128.8 MiB and 129.2 MiB. [Equal-update rules](equal-updates.md)

Dev47 activated the narrow affine reductions on all 12 Poisson and heat seed pairs with 4,096 or 8,192 collocation points. Those four cases used 23.2–33.6% less median warm time than compiled JAX and 16.2–23.3% less than installed dev46. At the full-suite median, dev47 used 1.1% less fresh time and 1.7% less warm time than dev46. [Focused installed replay](experimental/cuda-xla-small-products/README.md#installed-dev47-on-the-large-pdes)

Compiled JAX used less warm time on the beam and condition bundle. The oscillator, inverse diffusion, inverse field, and index-one DAE have slower fresh workload medians. The three compiled MLX autodiff beam controls completed in 307.8–308.2 seconds each with the extended timeout. Earlier timeout records and their recovery remain available. [Earlier CUDA comparison](representative-dev43-cuda-xla.md) · [Previous beam recovery](experimental/cuda-beam-control/README.md)

The wheel passed 586 installed tests on Linux and 555 on Apple silicon. For the public coupled heat solver, one and two workers returned identical losses and predictions at seeds 97 and 101 on Linux CPU, CUDA XLA, Apple CPU and Metal. All of those 200-update fits passed independent field checks. The receipt includes the wheel hashes, local MCP run, and exact legacy checkpoint migration. [Installed-wheel verification](data/representative-dev47-cuda-xla/verification.json)

## Reproduce

Use the exact wheel hashes and dependency versions in the metadata. Select one NVIDIA GPU by UUID and set `CUDA_HOME` to the CUDA installation.

```sh
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-small-products
python "$probe/replay_wheel.py" --wheel "$DEV47_WHEEL" \
  --reference-python "$DEV46_PYTHON" --reference-wheel "$DEV46_WHEEL" --timeout 420 > cuda.jsonl
python "$probe/replay_wheel.py" --score cuda.jsonl --markdown
```

## Per-workload and per-method measurements

### NVIDIA CUDA XLA against external controls

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.813 | 0.819 | Passed |
| Warm fit | 39/39 | 0.822 | 0.837 | Passed |
| Time to target | 39/39 | 0.823 | 0.826 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 0.917 (3/3 · jax-shared-fused-vendor ×3) | 0.895 (3/3 · jax-fused-default ×3) | 0.974 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.000246 / 0.000244 | 0.005% / 0.005% | 979.8 / 978.0 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.706 (3/3 · jax-shared-fused-vendor ×3) | 0.760 (3/3 · jax-fused-default ×3) | 0.730 (3/3 · jax-shared-fused-vendor ×3) | 0.0245 / 0.025 | 1.124% / 1.131% | 973.4 / 1000.3 | 128.1 / 129.1 |
| poisson2d-8192 | xla-default | 0.719 (3/3 · jax-shared-fused-vendor ×3) | 0.664 (3/3 · jax-fused-default ×3) | 0.758 (3/3 · jax-shared-fused-vendor ×3) | 0.0219 / 0.0218 | 1.287% / 1.281% | 970.1 / 1011.6 | 128.2 / 129.7 |
| heat1d-4096 | xla-default | 0.725 (3/3 · jax-shared-fused-vendor ×3) | 0.768 (3/3 · jax-fused-default ×3) | 0.768 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.0053 / 0.00528 | 1.144% / 1.145% | 981.7 / 995.2 | 128.1 / 129.1 |
| heat1d-8192 | xla-default | 0.677 (3/3 · jax-shared-fused-vendor ×3) | 0.716 (3/3 · jax-fused-default ×3) | 0.716 (3/3 · jax-shared-fused-vendor ×3) | 0.00496 / 0.00494 | 1.158% / 1.157% | 974.0 / 1008.0 | 128.1 / 129.3 |
| inverse-diffusion | xla-default | 2.553 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.733 (3/3 · jax-fused-default ×3) | 2.719 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.00268 / 0.0027 | 0.123% / 0.123% | 1457.6 / 967.6 | 129.2 / 129.2 |
| damped-oscillator | xla-default | 2.151 (3/3 · jax-shared-fused-vendor ×3) | 0.853 (3/3 · jax-fused-default ×3) | 2.241 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1419.1 / 967.2 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.793 (3/3 · jax-shared-fused-vendor ×3) | 1.065 (3/3 · jax-fused-default ×3) | 0.823 (3/3 · jax-shared-fused-vendor-untuned ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 957.2 / 972.0 | 129.8 / 129.9 |
| caputo | xla-default | 0.937 (3/3 · jax-shared-fused-vendor ×3) | 0.872 (3/3 · jax-fused-default ×3) | 1.007 (3/3 · jax-shared-fused-vendor-untuned ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 964.2 / 970.8 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.805 (3/3 · jax-shared-fused-vendor ×3) | 1.057 (3/3 · jax-fused-default ×3) | 0.808 (3/3 · jax-shared-fused-vendor ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 941.4 / 958.9 | 130.0 / 129.9 |
| spherical-shell | xla-default | 0.764 (3/3 · jax-shared-fused-vendor ×3) | 0.850 (3/3 · jax-fused-default ×3) | 0.782 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.0012 / 0.0012 | 0.638% / 0.638% | 990.2 / 1002.4 | 130.0 / 129.9 |
| inverse-field | xla-default | 2.515 (3/3 · jax-shared-fused-vendor ×3) | 0.835 (3/3 · jax-fused-default ×3) | 2.629 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1488.3 / 977.6 | 128.8 / 128.8 |
| index1-dae | xla-default | 2.119 (3/3 · jax-shared-fused-vendor ×3) | 0.742 (3/3 · jax-fused-default ×3) | 2.243 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1412.5 / 948.1 | 128.8 / 128.8 |

### NVIDIA CUDA XLA against the previous wheel

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.989 | 0.991 | Missed or incomplete |
| Warm fit | 39/39 | 0.983 | 1.007 | Missed or incomplete |
| Time to target | 39/39 | 0.997 | 1.001 | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 1.031 (3/3 · nexde-dev46 ×3) | 1.025 (3/3 · nexde-dev46 ×3) | 1.031 (3/3 · nexde-dev46 ×3) | 0.000246 / 0.000246 | 0.005% / 0.005% | 979.8 / 980.1 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.991 (3/3 · nexde-dev46 ×3) | 0.838 (3/3 · nexde-dev46 ×3) | 1.001 (3/3 · nexde-dev46 ×3) | 0.0245 / 0.0247 | 1.124% / 1.128% | 973.4 / 976.0 | 128.1 / 130.0 |
| poisson2d-8192 | xla-default | 0.989 (3/3 · nexde-dev46 ×3) | 0.810 (3/3 · nexde-dev46 ×3) | 1.015 (3/3 · nexde-dev46 ×3) | 0.0219 / 0.0219 | 1.287% / 1.285% | 970.1 / 971.7 | 128.2 / 128.2 |
| heat1d-4096 | xla-default | 0.972 (3/3 · nexde-dev46 ×3) | 0.825 (3/3 · nexde-dev46 ×3) | 0.984 (3/3 · nexde-dev46 ×3) | 0.0053 / 0.00523 | 1.144% / 1.144% | 981.7 / 980.7 | 128.1 / 130.0 |
| heat1d-8192 | xla-default | 0.974 (3/3 · nexde-dev46 ×3) | 0.767 (3/3 · nexde-dev46 ×3) | 0.997 (3/3 · nexde-dev46 ×3) | 0.00496 / 0.00498 | 1.158% / 1.159% | 974.0 / 972.2 | 128.1 / 130.0 |
| inverse-diffusion | xla-default | 1.015 (3/3 · nexde-dev46 ×3) | 1.010 (3/3 · nexde-dev46 ×3) | 1.015 (3/3 · nexde-dev46 ×3) | 0.00268 / 0.00268 | 0.123% / 0.123% | 1457.6 / 1458.8 | 129.2 / 129.2 |
| damped-oscillator | xla-default | 0.988 (3/3 · nexde-dev46 ×3) | 1.013 (3/3 · nexde-dev46 ×3) | 0.987 (3/3 · nexde-dev46 ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1419.1 / 1424.6 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.979 (3/3 · nexde-dev46 ×3) | 1.006 (3/3 · nexde-dev46 ×3) | 0.981 (3/3 · nexde-dev46 ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 957.2 / 957.7 | 129.8 / 129.8 |
| caputo | xla-default | 0.973 (3/3 · nexde-dev46 ×3) | 0.982 (3/3 · nexde-dev46 ×3) | 0.970 (3/3 · nexde-dev46 ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 964.2 / 965.5 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.989 (3/3 · nexde-dev46 ×3) | 1.018 (3/3 · nexde-dev46 ×3) | 0.988 (3/3 · nexde-dev46 ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 941.4 / 941.1 | 130.0 / 130.0 |
| spherical-shell | xla-default | 1.019 (3/3 · nexde-dev46 ×3) | 1.014 (3/3 · nexde-dev46 ×3) | 1.021 (3/3 · nexde-dev46 ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 990.2 / 992.3 | 130.0 / 130.0 |
| inverse-field | xla-default | 0.950 (3/3 · nexde-dev46 ×3) | 0.983 (3/3 · nexde-dev46 ×3) | 0.950 (3/3 · nexde-dev46 ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1488.3 / 1480.9 | 128.8 / 128.8 |
| index1-dae | xla-default | 0.955 (3/3 · nexde-dev46 ×3) | 0.992 (3/3 · nexde-dev46 ×3) | 0.955 (3/3 · nexde-dev46 ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1412.5 / 1409.8 | 128.8 / 128.8 |

| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB | Matched fixed / target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poisson1d | xla-default | 1.884 | 0.093 | 1.800 | 0.000246 | 0.005% | 979.8 | 129.2 | — |
| poisson1d | nexde-dev46 | 1.743 | 0.093 | 1.656 | 0.000246 | 0.005% | 980.1 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-default | 7.061 | 0.103 | 6.961 | 0.000247 | 0.005% | 1529.8 | 160.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-vendor | 2.350 | 0.109 | 2.244 | 0.000244 | 0.005% | 1006.6 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor | 2.044 | 0.129 | 1.920 | 0.000244 | 0.005% | 978.0 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor-untuned | 2.057 | 0.246 | 1.847 | 0.000245 | 0.005% | 933.3 | 64.1 | 3/3 / 3/3 |
| poisson1d | pinnx | 12.985 | 0.150 | 12.845 | 0.000246 | 0.005% | 2210.6 | 160.2 | 3/3 / 3/3 |
| poisson1d | mlx-jet-ad | 31.769 | 1.014 | 30.860 | 0.000244 | 0.005% | 1224.1 | 33.6 | 3/3 / 3/3 |
| poisson1d | mlx-ad | 47.618 | 0.980 | 46.730 | 0.000248 | 0.005% | 1351.4 | 19.3 | 3/3 / 3/3 |
| poisson2d-4096 | xla-default | 1.837 | 0.139 | 1.743 | 0.0245 | 1.124% | 973.4 | 128.1 | — |
| poisson2d-4096 | nexde-dev46 | 1.942 | 0.166 | 1.827 | 0.0247 | 1.128% | 976.0 | 130.0 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-default | 8.653 | 0.182 | 8.521 | 0.0244 | 1.123% | 1593.1 | 129.9 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-vendor | 3.132 | 0.300 | 2.928 | 0.025 | 1.131% | 1037.1 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor | 2.608 | 0.303 | 2.387 | 0.025 | 1.131% | 1000.3 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor-untuned | 4.065 | 1.942 | 2.719 | 0.0247 | 1.127% | 946.0 | 64.3 | 3/3 / 3/3 |
| poisson2d-4096 | pinnx | 20.748 | 0.500 | 20.393 | 0.0248 | 1.129% | 2403.1 | 169.1 | 3/3 / 3/3 |
| poisson2d-4096 | mlx-jet-ad | 37.256 | 1.426 | 36.248 | 0.0248 | 1.129% | 1241.7 | 202.7 | 3/3 / 3/3 |
| poisson2d-4096 | mlx-ad | 53.378 | 1.595 | 52.257 | 0.0246 | 1.126% | 1341.1 | 89.3 | 3/3 / 3/3 |
| poisson2d-8192 | xla-default | 1.973 | 0.200 | 1.855 | 0.0219 | 1.287% | 970.1 | 128.2 | — |
| poisson2d-8192 | nexde-dev46 | 1.995 | 0.243 | 1.828 | 0.0219 | 1.285% | 971.7 | 128.2 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-default | 9.429 | 0.300 | 9.189 | 0.0218 | 1.281% | 1574.2 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-vendor | 3.304 | 0.461 | 2.942 | 0.0218 | 1.281% | 1045.6 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor | 2.744 | 0.464 | 2.448 | 0.0218 | 1.281% | 1011.6 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor-untuned | 6.006 | 3.758 | 3.657 | 0.0219 | 1.288% | 947.2 | 128.6 | 3/3 / 3/3 |
| poisson2d-8192 | pinnx | 20.405 | 0.372 | 20.156 | 0.0219 | 1.287% | 2410.7 | 178.2 | 3/3 / 3/3 |
| poisson2d-8192 | mlx-jet-ad | 37.525 | 1.489 | 36.391 | 0.0217 | 1.277% | 1242.1 | 905.5 | 3/3 / 3/3 |
| poisson2d-8192 | mlx-ad | 53.677 | 1.619 | 52.599 | 0.0217 | 1.279% | 1343.6 | 201.8 | 3/3 / 3/3 |
| heat1d-4096 | xla-default | 1.831 | 0.123 | 1.732 | 0.0053 | 1.144% | 981.7 | 128.1 | — |
| heat1d-4096 | nexde-dev46 | 1.882 | 0.149 | 1.757 | 0.00523 | 1.144% | 980.7 | 130.0 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-default | 8.814 | 0.160 | 8.675 | 0.00528 | 1.146% | 1561.2 | 129.9 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-vendor | 2.791 | 0.242 | 2.582 | 0.00528 | 1.145% | 1030.7 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor | 2.553 | 0.258 | 2.334 | 0.00528 | 1.145% | 995.2 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor-untuned | 3.625 | 1.568 | 2.314 | 0.0053 | 1.147% | 942.0 | 64.3 | 3/3 / 3/3 |
| heat1d-4096 | pinnx | 18.917 | 0.368 | 18.598 | 0.00524 | 1.146% | 2360.4 | 135.6 | 3/3 / 3/3 |
| heat1d-4096 | mlx-jet-ad | 38.628 | 1.259 | 37.568 | 0.00528 | 1.145% | 1244.8 | 168.4 | 3/3 / 3/3 |
| heat1d-4096 | mlx-ad | 60.087 | 1.313 | 59.015 | 0.00527 | 1.144% | 1358.3 | 69.4 | 3/3 / 3/3 |
| heat1d-8192 | xla-default | 1.784 | 0.166 | 1.647 | 0.00496 | 1.158% | 974.0 | 128.1 | — |
| heat1d-8192 | nexde-dev46 | 1.840 | 0.216 | 1.661 | 0.00498 | 1.159% | 972.2 | 130.0 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-default | 8.451 | 0.232 | 8.249 | 0.00498 | 1.158% | 1551.5 | 129.7 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-vendor | 3.034 | 0.398 | 2.687 | 0.00494 | 1.157% | 1041.8 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor | 2.636 | 0.390 | 2.301 | 0.00494 | 1.157% | 1008.0 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor-untuned | 5.137 | 3.005 | 2.635 | 0.00498 | 1.158% | 943.4 | 64.4 | 3/3 / 3/3 |
| heat1d-8192 | pinnx | 18.670 | 0.299 | 18.411 | 0.00498 | 1.159% | 2359.9 | 143.1 | 3/3 / 3/3 |
| heat1d-8192 | mlx-jet-ad | 38.748 | 1.340 | 37.621 | 0.00498 | 1.158% | 1244.6 | 615.2 | 3/3 / 3/3 |
| heat1d-8192 | mlx-ad | 60.120 | 1.368 | 58.964 | 0.00498 | 1.159% | 1384.6 | 145.7 | 3/3 / 3/3 |
| inverse-diffusion | xla-default | 5.239 | 0.073 | 5.177 | 0.00268 | 0.123% | 1457.6 | 129.2 | — |
| inverse-diffusion | nexde-dev46 | 5.247 | 0.072 | 5.186 | 0.00268 | 0.123% | 1458.8 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-default | 6.626 | 0.100 | 6.544 | 0.00266 | 0.122% | 1506.4 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-vendor | 2.373 | 0.109 | 2.281 | 0.00267 | 0.122% | 1008.6 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor | 2.057 | 0.128 | 1.955 | 0.00266 | 0.121% | 968.8 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor-untuned | 2.119 | 0.245 | 1.944 | 0.0027 | 0.123% | 929.2 | 64.1 | 3/3 / 3/3 |
| inverse-diffusion | pinnx | 11.989 | 0.150 | 11.867 | 0.00276 | 0.126% | 2186.9 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | mlx-jet-ad | 40.875 | 1.099 | 40.040 | 0.00266 | 0.122% | 1243.6 | 29.3 | 3/3 / 3/3 |
| inverse-diffusion | mlx-ad | 54.271 | 1.005 | 53.601 | 0.00269 | 0.123% | 1336.3 | 16.9 | 3/3 / 3/3 |
| damped-oscillator | xla-default | 4.196 | 0.078 | 4.123 | 5.42e-05 | 0.102% | 1419.1 | 128.8 | — |
| damped-oscillator | nexde-dev46 | 4.200 | 0.077 | 4.131 | 5.42e-05 | 0.102% | 1424.6 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-default | 5.398 | 0.090 | 5.314 | 5.43e-05 | 0.102% | 1482.7 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-vendor | 2.171 | 0.104 | 2.077 | 5.43e-05 | 0.102% | 989.6 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor | 1.951 | 0.125 | 1.840 | 5.42e-05 | 0.102% | 967.2 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor-untuned | 2.075 | 0.270 | 1.837 | 5.42e-05 | 0.102% | 925.4 | 64.1 | 3/3 / 3/3 |
| damped-oscillator | pinnx | 13.081 | 0.150 | 12.954 | 5.43e-05 | 0.102% | 2216.8 | 129.9 | 3/3 / 3/3 |
| damped-oscillator | mlx-jet-ad | 38.374 | 0.908 | 37.622 | 5.42e-05 | 0.102% | 1173.5 | 19.0 | 3/3 / 3/3 |
| damped-oscillator | mlx-ad | 51.662 | 1.315 | 50.578 | 5.42e-05 | 0.102% | 1105.2 | 13.1 | 3/3 / 3/3 |
| clamped-beam | xla-default | 1.896 | 0.084 | 1.795 | 4.27e-05 | 0.081% | 957.2 | 129.8 | — |
| clamped-beam | nexde-dev46 | 1.915 | 0.084 | 1.816 | 4.27e-05 | 0.081% | 957.7 | 129.8 | 3/3 / 3/3 |
| clamped-beam | jax-fused-default | 7.018 | 0.079 | 6.930 | 4.27e-05 | 0.081% | 1472.8 | 160.3 | 3/3 / 3/3 |
| clamped-beam | jax-fused-vendor | 3.037 | 0.084 | 2.946 | 4.27e-05 | 0.081% | 1018.8 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor | 2.391 | 0.103 | 2.282 | 4.27e-05 | 0.081% | 972.0 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor-untuned | 2.463 | 0.300 | 2.175 | 4.27e-05 | 0.081% | 931.2 | 64.1 | 3/3 / 3/3 |
| clamped-beam | pinnx | 16.936 | 0.203 | 16.729 | 4.27e-05 | 0.081% | 2273.1 | 162.8 | 3/3 / 3/3 |
| clamped-beam | mlx-jet-ad | 83.253 | 1.680 | 81.636 | 4.27e-05 | 0.081% | 1313.2 | 57.4 | 3/3 / 3/3 |
| clamped-beam | mlx-ad | 307.580 | 4.273 | 303.442 | 4.27e-05 | 0.081% | 1676.1 | 55.2 | 3/3 / 3/3 |
| caputo | xla-default | 1.817 | 0.074 | 1.741 | 4.25e-06 | 0.198% | 964.2 | 130.0 | — |
| caputo | nexde-dev46 | 1.867 | 0.074 | 1.795 | 4.25e-06 | 0.198% | 965.5 | 130.0 | 3/3 / 3/3 |
| caputo | jax-fused-default | 6.359 | 0.084 | 6.283 | 4.25e-06 | 0.198% | 1458.9 | 160.3 | 3/3 / 3/3 |
| caputo | jax-fused-vendor | 2.197 | 0.089 | 2.112 | 4.25e-06 | 0.198% | 994.7 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor | 1.940 | 0.107 | 1.846 | 4.25e-06 | 0.198% | 970.8 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor-untuned | 1.990 | 0.287 | 1.745 | 4.25e-06 | 0.198% | 922.2 | 64.1 | 3/3 / 3/3 |
| caputo | pinnx | 12.377 | 0.166 | 12.234 | 4.25e-06 | 0.198% | 2152.2 | 160.2 | 3/3 / 3/3 |
| caputo | mlx-jet-ad | 31.318 | 0.748 | 30.690 | 4.25e-06 | 0.198% | 1179.9 | 45.4 | 3/3 / 3/3 |
| caputo | mlx-ad | 33.397 | 0.530 | 32.952 | 4.25e-06 | 0.198% | 1303.7 | 30.6 | 3/3 / 3/3 |
| condition-bundle | xla-default | 1.603 | 0.094 | 1.528 | 0.000714 | 1.487% | 941.4 | 130.0 | — |
| condition-bundle | nexde-dev46 | 1.602 | 0.093 | 1.542 | 0.000714 | 1.487% | 941.1 | 130.0 | 3/3 / 3/3 |
| condition-bundle | jax-fused-default | 6.847 | 0.089 | 6.787 | 0.000714 | 1.487% | 1491.2 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-fused-vendor | 2.260 | 0.102 | 2.190 | 0.000714 | 1.487% | 983.0 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor | 2.015 | 0.125 | 1.916 | 0.000714 | 1.487% | 958.9 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor-untuned | 2.269 | 0.443 | 1.952 | 0.000714 | 1.487% | 918.7 | 64.2 | 3/3 / 3/3 |
| condition-bundle | pinnx | 12.593 | 0.199 | 12.465 | 0.000714 | 1.487% | 2203.6 | 130.0 | 3/3 / 3/3 |
| condition-bundle | mlx-jet-ad | 29.544 | 0.754 | 28.990 | 0.000714 | 1.487% | 1194.9 | 37.2 | 3/3 / 3/3 |
| condition-bundle | mlx-ad | 33.292 | 0.754 | 32.830 | 0.000714 | 1.487% | 1423.4 | 24.9 | 3/3 / 3/3 |
| spherical-shell | xla-default | 2.083 | 0.139 | 1.959 | 0.0012 | 0.638% | 990.2 | 130.0 | — |
| spherical-shell | nexde-dev46 | 2.053 | 0.139 | 1.923 | 0.0012 | 0.638% | 992.3 | 130.0 | 3/3 / 3/3 |
| spherical-shell | jax-fused-default | 12.349 | 0.164 | 12.204 | 0.0012 | 0.638% | 1717.9 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-fused-vendor | 3.401 | 0.202 | 3.229 | 0.0012 | 0.638% | 1057.5 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor | 2.692 | 0.216 | 2.505 | 0.0012 | 0.638% | 1002.4 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor-untuned | 3.172 | 0.794 | 2.505 | 0.0012 | 0.638% | 953.1 | 64.2 | 3/3 / 3/3 |
| spherical-shell | pinnx | 21.064 | 0.520 | 20.607 | 0.0012 | 0.638% | 2428.1 | 212.6 | 3/3 / 3/3 |
| spherical-shell | mlx-jet-ad | 65.294 | 2.250 | 63.258 | 0.0012 | 0.638% | 1385.5 | 65.1 | 3/3 / 3/3 |
| spherical-shell | mlx-ad | 95.557 | 3.476 | 92.459 | 0.0012 | 0.638% | 1659.5 | 28.0 | 3/3 / 3/3 |
| inverse-field | xla-default | 5.267 | 0.093 | 5.192 | 0.00674 | 0.862% | 1488.3 | 128.8 | — |
| inverse-field | nexde-dev46 | 5.521 | 0.095 | 5.446 | 0.00674 | 0.862% | 1480.9 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-default | 7.154 | 0.113 | 7.068 | 0.00674 | 0.862% | 1538.4 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-vendor | 2.434 | 0.131 | 2.335 | 0.00674 | 0.862% | 1010.4 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor | 2.107 | 0.153 | 1.995 | 0.00674 | 0.862% | 977.6 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor-untuned | 2.196 | 0.304 | 1.978 | 0.00674 | 0.862% | 935.9 | 64.1 | 3/3 / 3/3 |
| inverse-field | pinnx | 12.364 | 0.213 | 12.209 | 0.00674 | 0.862% | 2219.1 | 144.5 | 3/3 / 3/3 |
| inverse-field | mlx-jet-ad | 41.071 | 1.227 | 40.230 | 0.00674 | 0.862% | 1271.0 | 14.4 | 3/3 / 3/3 |
| inverse-field | mlx-ad | 49.920 | 1.780 | 48.692 | 0.00674 | 0.862% | 1482.9 | 13.2 | 3/3 / 3/3 |
| index1-dae | xla-default | 4.064 | 0.069 | 3.989 | 2.68e-05 | 0.546% | 1412.5 | 128.8 | — |
| index1-dae | nexde-dev46 | 4.270 | 0.069 | 4.192 | 2.68e-05 | 0.546% | 1409.8 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-default | 5.493 | 0.093 | 5.401 | 2.68e-05 | 0.546% | 1474.8 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-vendor | 2.260 | 0.109 | 2.153 | 2.68e-05 | 0.546% | 967.7 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor | 1.913 | 0.125 | 1.793 | 2.68e-05 | 0.546% | 948.1 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor-untuned | 2.027 | 0.266 | 1.780 | 2.68e-05 | 0.546% | 917.5 | 64.1 | 3/3 / 3/3 |
| index1-dae | pinnx | 12.820 | 0.126 | 12.706 | 2.68e-05 | 0.546% | 2209.0 | 128.8 | 3/3 / 3/3 |
| index1-dae | mlx-jet-ad | 29.895 | 0.934 | 29.056 | 2.68e-05 | 0.546% | 1242.1 | 18.3 | 3/3 / 3/3 |
| index1-dae | mlx-ad | 33.339 | 0.972 | 32.493 | 2.68e-05 | 0.546% | 1378.3 | 10.7 | 3/3 / 3/3 |
