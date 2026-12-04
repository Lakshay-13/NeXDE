# NeXDE dev43 at 1,500 updates on NVIDIA CUDA XLA

The installed Linux wheel ran the 13 representative ODE, PDE, and DAE workloads at seeds 80311, 80317 and 80329 on an NVIDIA RTX PRO 5000 Blackwell. The experiment attempted 351 fresh processes. The 348 completed runs reported 1,500 observed float32 Adam updates, with the same model, initial arrays, points and schedule in each pair. JAX and CUDA driver caches were disabled and the MLX controls used an empty PTX cache in each process. [Frozen plan](experimental/cuda-xla-coupled/INSTALLED_PLAN.md) · [All raw records and checksums](data/representative-dev43-cuda-xla/)

| Clock | Qualified pairs against selected controls | Median time change |
|---|---:|---:|
| Fresh through final validation | 39/39 | −17.6% |
| Warm fit | 39/39 | −12.5% |
| Time to the independent field and coefficient target | 39/39 | −16.8% |

The scorer selected the fastest eligible control separately for each clock. Shared compiled JAX variants led the external fresh and target comparisons. Default compiled JAX led the external warm comparisons, ahead of released PINNx and the compiled MLX controls that completed. NeXDE led 27 fresh and 33 warm pairs. The largest absolute final common-loss difference was 1.20% against the selected fresh controls and 2.13% against the warm controls. The median peak fresh host RSS was 979.9 MiB for NeXDE and 972.6 MiB for the selected controls, with 129.8 and 129.2 MiB of peak device allocation. [Equal-update scoring](equal-updates.md)

Compiled MLX autodiff timed out on the clamped beam at all three seeds, after about 140 seconds per trial. The reported medians use completed controls, including compiled MLX analytic jets and compiled JAX for those cases. The complete-roster scorer leaves the confidence result open because of the three timeouts. Its 15% gate is unconfirmed on CUDA, and the warm median itself falls short of 15%. The raw records include each timeout.

The supplemental 420-second replay recovered all three controls while keeping these original records. The selected comparators and medians stayed the same. With the complete roster, the fresh and time-to-target confidence gates pass and the warm gate misses. [Supplemental CUDA score, final losses, and all three timings](experimental/cuda-beam-control/README.md)

Compared with the installed dev42 CUDA XLA wheel, dev43 used 5.3% less fresh time and 0.2% more warm time at the 39-pair median. The largest absolute common final-loss difference was 0.94% between wheels. Large Poisson and heat fits led the selected controls on both fixed-budget clocks. The inverse fits, oscillator and index-one DAE remain slower on the fresh clock. The beam and condition bundle remain slower on the warm clock. [Installed verification and wheel hashes](experimental/cuda-xla-coupled/verification-dev43.json)

Reproduce the comparison with the two verified Linux wheels, the GPU UUID for the selected device, and the recorded dependencies. The driver exits with status 1 when a control times out and leaves a terminal record for the scorer. [Runner](experimental/cuda-xla-coupled/installed.py) · [Scorer](experimental/cuda-xla-coupled/score_installed.py)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID CUDA_HOME=/path/to/cuda
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
python benchmarks/experimental/cuda-xla-coupled/installed.py --wheel "$DEV43_WHEEL" \
  --reference-python "$DEV42_PYTHON" --reference-wheel "$DEV42_WHEEL" > cuda.jsonl
python benchmarks/experimental/cuda-xla-coupled/score_installed.py cuda.jsonl --markdown
```

### NVIDIA CUDA XLA against external controls

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.824 | — | Missed or incomplete |
| Warm fit | 39/39 | 0.875 | — | Missed or incomplete |
| Time to target | 39/39 | 0.832 | — | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 0.889 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.926 (3/3 · jax-fused-default ×3) | 0.953 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.000246 / 0.000245 | 0.005% / 0.005% | 980.4 / 934.2 | 129.2 / 64.1 |
| poisson2d-4096 | xla-default | 0.725 (3/3 · jax-shared-fused-vendor ×3) | 0.900 (3/3 · jax-fused-default ×3) | 0.745 (3/3 · jax-shared-fused-vendor ×3) | 0.0247 / 0.025 | 1.128% / 1.131% | 977.3 / 1000.4 | 130.0 / 129.1 |
| poisson2d-8192 | xla-default | 0.703 (3/3 · jax-shared-fused-vendor ×3) | 0.808 (3/3 · jax-fused-default ×3) | 0.732 (3/3 · jax-shared-fused-vendor ×3) | 0.0219 / 0.0218 | 1.285% / 1.281% | 972.4 / 1010.6 | 128.2 / 129.7 |
| heat1d-4096 | xla-default | 0.763 (3/3 · jax-shared-fused-vendor ×3) | 0.943 (3/3 · jax-fused-default ×3) | 0.781 (3/3 · jax-shared-fused-vendor ×3) | 0.00523 / 0.00528 | 1.144% / 1.145% | 979.8 / 996.7 | 130.0 / 129.1 |
| heat1d-8192 | xla-default | 0.700 (3/3 · jax-shared-fused-vendor ×3) | 0.938 (3/3 · jax-fused-default ×3) | 0.722 (3/3 · jax-shared-fused-vendor ×3) | 0.00498 / 0.00494 | 1.159% / 1.157% | 971.7 / 1009.9 | 130.0 / 129.3 |
| inverse-diffusion | xla-default | 2.580 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.750 (3/3 · jax-fused-default ×3) | 2.788 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.00268 / 0.00266 | 0.123% / 0.121% | 1466.2 / 931.4 | 129.2 / 64.1 |
| damped-oscillator | xla-default | 2.104 (3/3 · jax-shared-fused-vendor ×3) | 0.814 (3/3 · jax-fused-default ×3) | 2.259 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 5.42e-05 / 5.43e-05 | 0.102% / 0.102% | 1420.8 / 967.8 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.797 (3/3 · jax-shared-fused-vendor ×3) | 1.059 (3/3 · jax-fused-default ×3) | 0.823 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 956.4 / 967.3 | 129.8 / 129.9 |
| caputo | xla-default | 0.942 (3/3 · jax-shared-fused-vendor ×3) | 0.875 (3/3 · jax-fused-default ×3) | 0.970 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 963.4 / 971.2 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.809 (3/3 · jax-shared-fused-vendor ×3) | 1.051 (3/3 · jax-fused-default ×3) | 0.811 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.000714 / 0.000714 | 1.487% / 1.487% | 942.1 / 959.2 | 130.0 / 129.9 |
| spherical-shell | xla-default | 0.758 (3/3 · jax-shared-fused-vendor ×3) | 0.832 (3/3 · jax-fused-default ×3) | 0.767 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.0012 / 0.0012 | 0.638% / 0.638% | 989.9 / 1003.4 | 130.0 / 129.9 |
| inverse-field | xla-default | 2.609 (3/3 · jax-shared-fused-vendor ×3) | 0.831 (3/3 · jax-fused-default ×3) | 2.715 (3/3 · jax-shared-fused-vendor ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1489.2 / 977.1 | 128.8 / 128.8 |
| index1-dae | xla-default | 2.117 (3/3 · jax-shared-fused-vendor ×3) | 0.740 (3/3 · jax-fused-default ×3) | 2.288 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1411.7 / 948.5 | 128.8 / 128.8 |

### NVIDIA CUDA XLA against the previous wheel

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.947 | — | Missed or incomplete |
| Warm fit | 39/39 | 1.002 | — | Missed or incomplete |
| Time to target | 39/39 | 0.946 | — | Missed or incomplete |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 0.974 (3/3 · nexde-dev42 ×3) | 1.004 (3/3 · nexde-dev42 ×3) | 0.972 (3/3 · nexde-dev42 ×3) | 0.000246 / 0.000246 | 0.005% / 0.005% | 980.4 / 983.2 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.999 (3/3 · nexde-dev42 ×3) | 1.008 (3/3 · nexde-dev42 ×3) | 0.999 (3/3 · nexde-dev42 ×3) | 0.0247 / 0.0247 | 1.128% / 1.128% | 977.3 / 976.8 | 130.0 / 130.0 |
| poisson2d-8192 | xla-default | 0.979 (3/3 · nexde-dev42 ×3) | 0.992 (3/3 · nexde-dev42 ×3) | 0.979 (3/3 · nexde-dev42 ×3) | 0.0219 / 0.0219 | 1.285% / 1.285% | 972.4 / 974.9 | 128.2 / 129.1 |
| heat1d-4096 | xla-default | 0.954 (3/3 · nexde-dev42 ×3) | 1.019 (3/3 · nexde-dev42 ×3) | 0.947 (3/3 · nexde-dev42 ×3) | 0.00523 / 0.00523 | 1.144% / 1.144% | 979.8 / 983.5 | 130.0 / 130.0 |
| heat1d-8192 | xla-default | 0.952 (3/3 · nexde-dev42 ×3) | 1.003 (3/3 · nexde-dev42 ×3) | 0.948 (3/3 · nexde-dev42 ×3) | 0.00498 / 0.00498 | 1.159% / 1.159% | 971.7 / 977.4 | 130.0 / 130.0 |
| inverse-diffusion | xla-default | 0.842 (3/3 · nexde-dev42 ×3) | 1.020 (3/3 · nexde-dev42 ×3) | 0.841 (3/3 · nexde-dev42 ×3) | 0.00268 / 0.00268 | 0.123% / 0.123% | 1466.2 / 1495.6 | 129.2 / 160.2 |
| damped-oscillator | xla-default | 0.813 (3/3 · nexde-dev42 ×3) | 0.976 (3/3 · nexde-dev42 ×3) | 0.811 (3/3 · nexde-dev42 ×3) | 5.42e-05 / 5.42e-05 | 0.102% / 0.102% | 1420.8 / 1475.3 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.947 (3/3 · nexde-dev42 ×3) | 1.002 (3/3 · nexde-dev42 ×3) | 0.946 (3/3 · nexde-dev42 ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 956.4 / 956.2 | 129.8 / 129.8 |
| caputo | xla-default | 0.951 (3/3 · nexde-dev42 ×3) | 0.998 (3/3 · nexde-dev42 ×3) | 0.948 (3/3 · nexde-dev42 ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 963.4 / 966.2 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.945 (3/3 · nexde-dev42 ×3) | 1.049 (3/3 · nexde-dev42 ×3) | 0.940 (3/3 · nexde-dev42 ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 942.1 / 944.9 | 130.0 / 130.0 |
| spherical-shell | xla-default | 0.962 (3/3 · nexde-dev42 ×3) | 0.983 (3/3 · nexde-dev42 ×3) | 0.960 (3/3 · nexde-dev42 ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 989.9 / 991.5 | 130.0 / 130.0 |
| inverse-field | xla-default | 0.831 (3/3 · nexde-dev42 ×3) | 1.044 (3/3 · nexde-dev42 ×3) | 0.829 (3/3 · nexde-dev42 ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1489.2 / 1526.2 | 128.8 / 128.8 |
| index1-dae | xla-default | 0.805 (3/3 · nexde-dev42 ×3) | 1.005 (3/3 · nexde-dev42 ×3) | 0.802 (3/3 · nexde-dev42 ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1411.7 / 1463.3 | 128.8 / 128.8 |
### Times and losses for every measured method

| Workload | Method | Total s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB | Matched fixed / target |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| poisson1d | xla-default | 1.817 | 0.094 | 1.726 | 0.000246 | 0.005% | 980.4 | 129.2 | — |
| poisson1d | nexde-dev42 | 1.849 | 0.093 | 1.761 | 0.000246 | 0.005% | 983.2 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-default | 6.748 | 0.102 | 6.649 | 0.000247 | 0.005% | 1535.3 | 160.2 | 3/3 / 3/3 |
| poisson1d | jax-fused-vendor | 2.348 | 0.110 | 2.241 | 0.000244 | 0.005% | 1008.8 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor | 2.059 | 0.126 | 1.944 | 0.000244 | 0.005% | 978.3 | 129.2 | 3/3 / 3/3 |
| poisson1d | jax-shared-fused-vendor-untuned | 2.007 | 0.247 | 1.779 | 0.000245 | 0.005% | 932.4 | 64.1 | 3/3 / 3/3 |
| poisson1d | pinnx | 12.675 | 0.154 | 12.543 | 0.000246 | 0.005% | 2196.1 | 160.2 | 3/3 / 3/3 |
| poisson1d | mlx-jet-ad | 31.919 | 1.035 | 30.977 | 0.000244 | 0.005% | 1223.5 | 31.3 | 3/3 / 3/3 |
| poisson1d | mlx-ad | 48.274 | 1.028 | 47.245 | 0.000248 | 0.005% | 1326.0 | 18.7 | 3/3 / 3/3 |
| poisson2d-4096 | xla-default | 1.938 | 0.165 | 1.824 | 0.0247 | 1.128% | 977.3 | 130.0 | — |
| poisson2d-4096 | nexde-dev42 | 1.939 | 0.164 | 1.827 | 0.0247 | 1.128% | 976.8 | 130.0 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-default | 8.707 | 0.184 | 8.575 | 0.0244 | 1.123% | 1580.3 | 129.9 | 3/3 / 3/3 |
| poisson2d-4096 | jax-fused-vendor | 3.130 | 0.299 | 2.914 | 0.025 | 1.131% | 1035.5 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor | 2.692 | 0.308 | 2.471 | 0.025 | 1.131% | 1000.4 | 129.1 | 3/3 / 3/3 |
| poisson2d-4096 | jax-shared-fused-vendor-untuned | 4.150 | 1.942 | 2.799 | 0.0247 | 1.127% | 943.1 | 64.3 | 3/3 / 3/3 |
| poisson2d-4096 | pinnx | 20.808 | 0.507 | 20.435 | 0.0248 | 1.129% | 2400.8 | 169.1 | 3/3 / 3/3 |
| poisson2d-4096 | mlx-jet-ad | 37.327 | 1.370 | 36.388 | 0.0248 | 1.129% | 1241.5 | 188.7 | 3/3 / 3/3 |
| poisson2d-4096 | mlx-ad | 53.622 | 1.630 | 52.492 | 0.0246 | 1.126% | 1342.9 | 90.1 | 3/3 / 3/3 |
| poisson2d-8192 | xla-default | 1.956 | 0.245 | 1.771 | 0.0219 | 1.285% | 972.4 | 128.2 | — |
| poisson2d-8192 | nexde-dev42 | 1.998 | 0.247 | 1.805 | 0.0219 | 1.285% | 974.9 | 129.1 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-default | 9.418 | 0.293 | 9.227 | 0.0218 | 1.281% | 1582.2 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-fused-vendor | 3.260 | 0.462 | 2.958 | 0.0218 | 1.281% | 1045.1 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor | 2.780 | 0.463 | 2.418 | 0.0218 | 1.281% | 1010.6 | 129.7 | 3/3 / 3/3 |
| poisson2d-8192 | jax-shared-fused-vendor-untuned | 6.034 | 3.757 | 3.652 | 0.0219 | 1.288% | 947.0 | 128.6 | 3/3 / 3/3 |
| poisson2d-8192 | pinnx | 20.253 | 0.366 | 20.014 | 0.0219 | 1.287% | 2413.9 | 178.2 | 3/3 / 3/3 |
| poisson2d-8192 | mlx-jet-ad | 37.337 | 1.524 | 36.384 | 0.0217 | 1.277% | 1242.2 | 958.7 | 3/3 / 3/3 |
| poisson2d-8192 | mlx-ad | 53.692 | 1.647 | 52.415 | 0.0217 | 1.279% | 1343.9 | 191.3 | 3/3 / 3/3 |
| heat1d-4096 | xla-default | 1.855 | 0.152 | 1.733 | 0.00523 | 1.144% | 979.8 | 130.0 | — |
| heat1d-4096 | nexde-dev42 | 1.923 | 0.149 | 1.798 | 0.00523 | 1.144% | 983.5 | 130.0 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-default | 8.823 | 0.159 | 8.685 | 0.00532 | 1.146% | 1556.3 | 129.9 | 3/3 / 3/3 |
| heat1d-4096 | jax-fused-vendor | 2.857 | 0.246 | 2.644 | 0.00528 | 1.145% | 1022.3 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor | 2.413 | 0.254 | 2.196 | 0.00528 | 1.145% | 996.7 | 129.1 | 3/3 / 3/3 |
| heat1d-4096 | jax-shared-fused-vendor-untuned | 3.630 | 1.571 | 2.315 | 0.0053 | 1.147% | 941.9 | 64.3 | 3/3 / 3/3 |
| heat1d-4096 | pinnx | 19.077 | 0.365 | 18.762 | 0.00524 | 1.146% | 2358.2 | 135.6 | 3/3 / 3/3 |
| heat1d-4096 | mlx-jet-ad | 38.652 | 1.281 | 37.517 | 0.00528 | 1.145% | 1245.0 | 169.9 | 3/3 / 3/3 |
| heat1d-4096 | mlx-ad | 59.941 | 1.318 | 58.835 | 0.00527 | 1.144% | 1358.7 | 69.4 | 3/3 / 3/3 |
| heat1d-8192 | xla-default | 1.807 | 0.219 | 1.624 | 0.00498 | 1.159% | 971.7 | 130.0 | — |
| heat1d-8192 | nexde-dev42 | 1.897 | 0.218 | 1.714 | 0.00498 | 1.159% | 977.4 | 130.0 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-default | 8.342 | 0.233 | 8.142 | 0.00498 | 1.158% | 1564.5 | 129.7 | 3/3 / 3/3 |
| heat1d-8192 | jax-fused-vendor | 3.070 | 0.392 | 2.713 | 0.00494 | 1.157% | 1040.9 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor | 2.590 | 0.388 | 2.254 | 0.00494 | 1.157% | 1009.9 | 129.3 | 3/3 / 3/3 |
| heat1d-8192 | jax-shared-fused-vendor-untuned | 5.135 | 3.005 | 2.632 | 0.00498 | 1.158% | 946.9 | 64.4 | 3/3 / 3/3 |
| heat1d-8192 | pinnx | 18.527 | 0.296 | 18.277 | 0.00494 | 1.157% | 2361.2 | 143.1 | 3/3 / 3/3 |
| heat1d-8192 | mlx-jet-ad | 38.652 | 1.285 | 37.572 | 0.00498 | 1.158% | 1245.1 | 415.0 | 3/3 / 3/3 |
| heat1d-8192 | mlx-ad | 59.789 | 1.325 | 58.675 | 0.00498 | 1.159% | 1358.7 | 147.8 | 3/3 / 3/3 |
| inverse-diffusion | xla-default | 5.328 | 0.075 | 5.262 | 0.00268 | 0.123% | 1466.2 | 129.2 | — |
| inverse-diffusion | nexde-dev42 | 6.277 | 0.073 | 6.219 | 0.00268 | 0.123% | 1495.6 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-default | 6.486 | 0.100 | 6.404 | 0.00266 | 0.122% | 1499.4 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-fused-vendor | 2.386 | 0.109 | 2.293 | 0.00267 | 0.122% | 1007.7 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor | 2.076 | 0.125 | 1.975 | 0.00266 | 0.121% | 972.6 | 129.2 | 3/3 / 3/3 |
| inverse-diffusion | jax-shared-fused-vendor-untuned | 2.039 | 0.243 | 1.860 | 0.0027 | 0.123% | 931.4 | 64.1 | 3/3 / 3/3 |
| inverse-diffusion | pinnx | 11.961 | 0.151 | 11.856 | 0.00276 | 0.126% | 2194.4 | 160.2 | 3/3 / 3/3 |
| inverse-diffusion | mlx-jet-ad | 41.055 | 1.080 | 40.241 | 0.00266 | 0.122% | 1243.6 | 27.0 | 3/3 / 3/3 |
| inverse-diffusion | mlx-ad | 54.169 | 0.983 | 53.498 | 0.00269 | 0.123% | 1363.1 | 16.9 | 3/3 / 3/3 |
| damped-oscillator | xla-default | 4.206 | 0.075 | 4.138 | 5.42e-05 | 0.102% | 1420.8 | 128.8 | — |
| damped-oscillator | nexde-dev42 | 5.162 | 0.077 | 5.091 | 5.42e-05 | 0.102% | 1475.3 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-default | 5.467 | 0.094 | 5.380 | 5.43e-05 | 0.102% | 1489.5 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-fused-vendor | 2.183 | 0.108 | 2.085 | 5.43e-05 | 0.102% | 989.1 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor | 1.999 | 0.124 | 1.887 | 5.43e-05 | 0.102% | 967.8 | 128.8 | 3/3 / 3/3 |
| damped-oscillator | jax-shared-fused-vendor-untuned | 2.065 | 0.268 | 1.833 | 5.42e-05 | 0.102% | 928.0 | 64.1 | 3/3 / 3/3 |
| damped-oscillator | pinnx | 12.842 | 0.146 | 12.713 | 5.44e-05 | 0.103% | 2201.3 | 129.9 | 3/3 / 3/3 |
| damped-oscillator | mlx-jet-ad | 38.375 | 0.889 | 37.575 | 5.42e-05 | 0.102% | 1173.4 | 18.0 | 3/3 / 3/3 |
| damped-oscillator | mlx-ad | 51.687 | 1.337 | 50.572 | 5.42e-05 | 0.102% | 1105.6 | 13.6 | 3/3 / 3/3 |
| clamped-beam | xla-default | 1.905 | 0.083 | 1.798 | 4.27e-05 | 0.081% | 956.4 | 129.8 | — |
| clamped-beam | nexde-dev42 | 1.965 | 0.084 | 1.873 | 4.27e-05 | 0.081% | 956.2 | 129.8 | 3/3 / 3/3 |
| clamped-beam | jax-fused-default | 6.987 | 0.080 | 6.909 | 4.27e-05 | 0.081% | 1477.9 | 160.3 | 3/3 / 3/3 |
| clamped-beam | jax-fused-vendor | 2.970 | 0.084 | 2.880 | 4.27e-05 | 0.081% | 1014.6 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor | 2.355 | 0.104 | 2.255 | 4.27e-05 | 0.081% | 967.3 | 129.9 | 3/3 / 3/3 |
| clamped-beam | jax-shared-fused-vendor-untuned | 2.512 | 0.298 | 2.214 | 4.27e-05 | 0.081% | 930.1 | 64.1 | 3/3 / 3/3 |
| clamped-beam | pinnx | 16.864 | 0.205 | 16.671 | 4.27e-05 | 0.081% | 2279.4 | 162.8 | 3/3 / 3/3 |
| clamped-beam | mlx-jet-ad | 83.597 | 1.691 | 81.941 | 4.27e-05 | 0.081% | 1314.1 | 56.8 | 3/3 / 3/3 |
| clamped-beam | mlx-ad | — | — | — | — | — | — | — | 0/3 / 0/3 |
| caputo | xla-default | 1.822 | 0.074 | 1.744 | 4.25e-06 | 0.198% | 963.4 | 130.0 | — |
| caputo | nexde-dev42 | 1.884 | 0.074 | 1.812 | 4.25e-06 | 0.198% | 966.2 | 130.0 | 3/3 / 3/3 |
| caputo | jax-fused-default | 6.404 | 0.086 | 6.323 | 4.25e-06 | 0.198% | 1455.4 | 160.3 | 3/3 / 3/3 |
| caputo | jax-fused-vendor | 2.180 | 0.088 | 2.097 | 4.25e-06 | 0.198% | 988.9 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor | 1.902 | 0.106 | 1.808 | 4.25e-06 | 0.198% | 971.2 | 130.0 | 3/3 / 3/3 |
| caputo | jax-shared-fused-vendor-untuned | 2.075 | 0.287 | 1.827 | 4.25e-06 | 0.198% | 923.1 | 64.1 | 3/3 / 3/3 |
| caputo | pinnx | 12.498 | 0.166 | 12.355 | 4.25e-06 | 0.198% | 2161.0 | 160.2 | 3/3 / 3/3 |
| caputo | mlx-jet-ad | 31.319 | 0.792 | 30.647 | 4.25e-06 | 0.198% | 1181.1 | 42.1 | 3/3 / 3/3 |
| caputo | mlx-ad | 33.359 | 0.571 | 32.888 | 4.25e-06 | 0.198% | 1274.4 | 30.6 | 3/3 / 3/3 |
| condition-bundle | xla-default | 1.604 | 0.098 | 1.539 | 0.000714 | 1.487% | 942.1 | 130.0 | — |
| condition-bundle | nexde-dev42 | 1.682 | 0.093 | 1.622 | 0.000714 | 1.487% | 944.9 | 130.0 | 3/3 / 3/3 |
| condition-bundle | jax-fused-default | 7.016 | 0.090 | 6.954 | 0.000714 | 1.487% | 1497.3 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-fused-vendor | 2.288 | 0.100 | 2.208 | 0.000714 | 1.487% | 983.9 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor | 1.989 | 0.120 | 1.891 | 0.000714 | 1.487% | 959.2 | 129.9 | 3/3 / 3/3 |
| condition-bundle | jax-shared-fused-vendor-untuned | 2.228 | 0.440 | 1.947 | 0.000714 | 1.487% | 918.0 | 64.2 | 3/3 / 3/3 |
| condition-bundle | pinnx | 12.847 | 0.200 | 12.690 | 0.000714 | 1.487% | 2218.3 | 130.0 | 3/3 / 3/3 |
| condition-bundle | mlx-jet-ad | 29.443 | 0.752 | 28.978 | 0.000714 | 1.487% | 1195.4 | 35.7 | 3/3 / 3/3 |
| condition-bundle | mlx-ad | 33.240 | 0.748 | 32.744 | 0.000714 | 1.487% | 1424.0 | 26.0 | 3/3 / 3/3 |
| spherical-shell | xla-default | 2.076 | 0.136 | 1.952 | 0.0012 | 0.638% | 989.9 | 130.0 | — |
| spherical-shell | nexde-dev42 | 2.118 | 0.139 | 1.994 | 0.0012 | 0.638% | 991.5 | 130.0 | 3/3 / 3/3 |
| spherical-shell | jax-fused-default | 12.652 | 0.164 | 12.509 | 0.0012 | 0.638% | 1713.8 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-fused-vendor | 3.431 | 0.203 | 3.249 | 0.0012 | 0.638% | 1054.6 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor | 2.697 | 0.218 | 2.512 | 0.0012 | 0.638% | 1003.4 | 129.9 | 3/3 / 3/3 |
| spherical-shell | jax-shared-fused-vendor-untuned | 3.216 | 0.795 | 2.544 | 0.0012 | 0.638% | 955.2 | 64.2 | 3/3 / 3/3 |
| spherical-shell | pinnx | 21.212 | 0.512 | 20.735 | 0.0012 | 0.638% | 2421.5 | 212.6 | 3/3 / 3/3 |
| spherical-shell | mlx-jet-ad | 65.180 | 2.211 | 63.308 | 0.0012 | 0.638% | 1387.9 | 62.8 | 3/3 / 3/3 |
| spherical-shell | mlx-ad | 95.509 | 3.403 | 92.534 | 0.0012 | 0.638% | 1660.0 | 28.9 | 3/3 / 3/3 |
| inverse-field | xla-default | 5.328 | 0.094 | 5.254 | 0.00674 | 0.862% | 1489.2 | 128.8 | — |
| inverse-field | nexde-dev42 | 6.412 | 0.090 | 6.340 | 0.00674 | 0.862% | 1526.2 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-default | 6.801 | 0.113 | 6.717 | 0.00674 | 0.862% | 1535.1 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-fused-vendor | 2.385 | 0.130 | 2.289 | 0.00674 | 0.862% | 1010.9 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor | 2.052 | 0.148 | 1.944 | 0.00674 | 0.862% | 977.1 | 128.8 | 3/3 / 3/3 |
| inverse-field | jax-shared-fused-vendor-untuned | 2.209 | 0.303 | 1.990 | 0.00674 | 0.862% | 936.2 | 64.1 | 3/3 / 3/3 |
| inverse-field | pinnx | 12.364 | 0.212 | 12.213 | 0.00674 | 0.862% | 2223.5 | 144.5 | 3/3 / 3/3 |
| inverse-field | mlx-jet-ad | 40.739 | 1.280 | 39.842 | 0.00674 | 0.862% | 1273.9 | 14.6 | 3/3 / 3/3 |
| inverse-field | mlx-ad | 49.483 | 1.792 | 48.235 | 0.00674 | 0.862% | 1481.8 | 13.2 | 3/3 / 3/3 |
| index1-dae | xla-default | 4.029 | 0.068 | 3.947 | 2.68e-05 | 0.546% | 1411.7 | 128.8 | — |
| index1-dae | nexde-dev42 | 5.026 | 0.068 | 4.949 | 2.68e-05 | 0.546% | 1463.3 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-default | 5.440 | 0.092 | 5.349 | 2.68e-05 | 0.546% | 1478.2 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-fused-vendor | 2.182 | 0.106 | 2.077 | 2.68e-05 | 0.546% | 969.8 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor | 1.920 | 0.124 | 1.800 | 2.68e-05 | 0.546% | 948.5 | 128.8 | 3/3 / 3/3 |
| index1-dae | jax-shared-fused-vendor-untuned | 2.035 | 0.268 | 1.804 | 2.68e-05 | 0.546% | 916.9 | 64.1 | 3/3 / 3/3 |
| index1-dae | pinnx | 12.523 | 0.130 | 12.398 | 2.68e-05 | 0.546% | 2219.8 | 128.8 | 3/3 / 3/3 |
| index1-dae | mlx-jet-ad | 29.452 | 0.912 | 28.634 | 2.68e-05 | 0.546% | 1242.5 | 20.9 | 3/3 / 3/3 |
| index1-dae | mlx-ad | 33.073 | 0.979 | 32.193 | 2.68e-05 | 0.546% | 1414.0 | 10.8 | 3/3 / 3/3 |
