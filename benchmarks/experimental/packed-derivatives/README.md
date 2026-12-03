# Shared dense matrix products for grouped CUDA derivatives

The prototype joins the different collocation groups only for dense matrix products. Each group keeps its own required derivative slots, tanh derivative evaluation, row-wise residuals, and weights. A joined weight-gradient product adds contributions across all the groups. The runner patches the installed library for the experiment.

## CUDA XLA development replay

An RTX PRO 5000 Blackwell ran Poisson, heat, and inverse diffusion in float32 on two seeds per case. The comparison used 1,500 Adam updates, the existing independent accuracy checks, disabled persistent compiler caches, and recorded synchronized fit blocks and setup. All 18 pairs passed the fixed-budget accuracy checks and reached the shared target. This is a three-workload development replay of the XLA route.

Compared with the installed CUDA XLA route, the prototype used 17.5% less fresh time, 12.7% less warm fitting time, and 17.6% less time to target. The inverse case had almost identical warm timing. Relative to the default CUDA MLX route, the prototype’s median warm time was 75.1% lower and a fresh fit took 4.57× as long. The median fresh ratio against PINNx in these runs was 0.345.

Time ratios are prototype divided by control. The other pairs give prototype / control. Memory is peak device allocation.

| Workload | Control | Fresh ratio | Warm ratio | Target ratio | Final common loss | Held-out L₂ (%) | Device memory (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| poisson2d-4096 | NeXDE CUDA XLA | 0.804 | 0.863 | 0.801 | 0.02009 / 0.02009 | 1.032 / 1.032 | 130.0 / 130.0 |
| poisson2d-4096 | NeXDE CUDA MLX | 4.710 | 0.267 | 7.320 | 0.02009 / 0.02016 | 1.032 / 1.036 | 130.0 / 92.2 |
| poisson2d-4096 | PINNx | 0.315 | 0.389 | 0.313 | 0.02009 / 0.02016 | 1.032 / 1.036 | 130.0 / 169.1 |
| heat1d-4096 | NeXDE CUDA XLA | 0.825 | 0.858 | 0.824 | 0.004986 / 0.004907 | 1.035 / 1.025 | 130.0 / 130.0 |
| heat1d-4096 | NeXDE CUDA MLX | 4.566 | 0.249 | 7.677 | 0.004986 / 0.004974 | 1.035 / 1.033 | 130.0 / 84.7 |
| heat1d-4096 | PINNx | 0.345 | 0.490 | 0.342 | 0.004986 / 0.004973 | 1.035 / 1.033 | 130.0 / 135.6 |
| inverse-diffusion | NeXDE CUDA XLA | 0.851 | 0.984 | 0.848 | 0.001067 / 0.001074 | 0.062 / 0.062 | 160.2 / 160.2 |
| inverse-diffusion | NeXDE CUDA MLX | 3.839 | 0.193 | 6.116 | 0.001067 / 0.001076 | 0.062 / 0.062 | 160.2 / 14.4 |
| inverse-diffusion | PINNx | 0.423 | 0.892 | 0.418 | 0.001067 / 0.001069 | 0.062 / 0.062 | 160.2 / 160.2 |

The raw results also record host memory and the compiler and wheel versions. The full production-route CUDA suite has its own fixed-budget, warm, and accuracy gates. [Raw XLA development runs](packed-jets-cuda.jsonl) · [Production-route CUDA suite](../../representative-dev35.md#nvidia-cuda)

## CUDA MLX development replay

Two prototypes tested the same matrix packing with the CUDA MLX array runtime. One used array operations for tanh derivatives. The other used the existing native CUDA derivative kernels. The first used 29.7% more median fresh time and 45.2% more warm time than the installed CUDA MLX route. The native-kernel prototype used 0.8% more fresh time and 3.1% more warm time. Both passed the held-out checks for all six pairs against the installed route.

The tests use seeds 80329 and 91591. Time ratios and results are against the installed CUDA MLX solver. The raw runs also contain paired compiled MLX and PINNx controls for the array experiment and compiled MLX for the native-kernel experiment.

| Workload | Prototype | Fresh ratio | Warm ratio | Target ratio | Final common loss | Held-out L₂ (%) | Device memory (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| poisson2d-4096 | Array derivatives | 2.011 | 1.538 | 2.203 | 0.01405 / 0.01407 | 0.898 / 0.899 | 131.3 / 84.6 |
| heat1d-4096 | Array derivatives | 2.305 | 1.452 | 2.974 | 0.005532 / 0.00556 | 1.200 / 1.202 | 115.0 / 67.5 |
| inverse-diffusion | Array derivatives | 1.235 | 1.375 | 1.153 | 0.001677 / 0.001673 | 0.084 / 0.084 | 22.4 / 14.7 |
| poisson2d-4096 | Native derivative kernels | 1.008 | 1.025 | 0.976 | 0.01405 / 0.01407 | 0.898 / 0.899 | 113.4 / 85.6 |
| heat1d-4096 | Native derivative kernels | 0.997 | 1.035 | 0.950 | 0.005532 / 0.00556 | 1.200 / 1.202 | 96.4 / 70.5 |
| inverse-diffusion | Native derivative kernels | 1.031 | 1.031 | 1.033 | 0.001677 / 0.001673 | 0.084 / 0.084 | 18.5 / 15.1 |

[Array derivatives raw runs](packed-mlx-cuda.jsonl) · [Native derivative raw runs](packed-mlx-native-cuda.jsonl)

## Reproduce

Use the supplied 0.9.3.dev35 wheel with the recorded JAX, MLX, and PINNx versions. Select an available NVIDIA CUDA GPU with `CUDA_VISIBLE_DEVICES`. Set the environment and run the wanted driver from the repository root. Each driver launches fresh processes and uses the same matched training protocol. The original XLA run tested each group's own analytic derivative plan with shared dense products.

```sh
export PYTHONPATH=benchmarks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_CACHE_DISABLE=1 JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export NVIDIA_TF32_OVERRIDE=0 MLX_ENABLE_TF32=0

python benchmarks/experimental/packed-derivatives/trial_packed_jets.py --wheel "$NEXDE_BASELINE_WHEEL"
python benchmarks/experimental/packed-derivatives/try_packed_mlx.py --wheel "$NEXDE_BASELINE_WHEEL"
python benchmarks/experimental/packed-derivatives/try_packed_mlx_native.py --wheel "$NEXDE_BASELINE_WHEEL"
```
