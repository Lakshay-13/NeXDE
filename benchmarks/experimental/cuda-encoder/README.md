# CUDA graph encoding on the inverse diffusion fit

On the RTX PRO 5000 Blackwell, NeXDE 0.9.4.dev8 with CUDA MLX took 64.2 ms for 100 warmed Adam updates on the inverse-diffusion case. PINNx 0.0.4 took 13.5 ms. Nsight recorded 88 CUDA graph launches totaling 5.27 ms and 88 graph updates totaling 3.17 ms in the NeXDE process. PINNx recorded 102 graph launches totaling 0.79 ms. Graph launch and update work accounts for part of the warm-time gap. [Captured timings and API totals](profile.json)

The first trace changed the block size from 50 updates to 100 and triggered an additional compilation in PINNx. The reported warm profile uses a 50-update warm-up followed by two blocks of 50 updates each. The profile isolates runtime activity and complements the end-to-end timing in the frozen suite. [CUDA suite](../../representative-dev35.md#nvidia-cuda)

## Encoder settings

Three candidate configurations used the same installed wheel as the default. The screen paired three development seeds over five scalar PDE workloads, with 1,500 Adam updates and full float32 on the same GPU. All 45 pairs passed the fixed-work accuracy checks. Each cell gives the median paired percentage change in fresh and warm time, with negative values indicating a reduction. [Full timings, loss, validation, and memory](probe.jsonl)

| Workload | 256 operations per graph | 512 operations per graph | Graph capture disabled |
|---|---:|---:|---:|
| Inverse diffusion | −0.6% / +0.4% | +3.3% / +4.0% | −1.0% / −0.9% |
| Poisson, 8,192 points | +1.5% / +3.0% | +4.0% / +1.8% | −3.5% / −3.4% |
| Heat, 8,192 points | +3.1% / +1.1% | +3.9% / −4.8% | −4.3% / −9.5% |
| Clamped beam | +5.2% / +8.1% | −0.4% / +2.9% | −5.2% / −4.3% |
| Caputo | +4.6% / +3.1% | −4.4% / −7.7% | −5.5% / −9.3% |

The largest fresh-time reduction was 5.5%. Raising the operation limit to 512 increased median Poisson peak device allocation from 164.9 to 585.9 MiB. [MLX CUDA encoder source](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/cuda/device.cpp#L174-L195) · [MLX tuning variables](https://ml-explore.github.io/mlx/build/html/usage/environment_variables.html#cuda)

## Reproduce

Use the installed Linux CUDA wheel, MLX 0.32.5, and a single NVIDIA GPU selected with `CUDA_VISIBLE_DEVICES`. The profile also needs PINNx 0.0.4 and Nsight Systems. Use full float32 and keep persistent XLA compilation disabled across compared processes. [Settings replay](probe.py) · [Profile driver](profile_inverse.py)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 JAX_ENABLE_COMPILATION_CACHE=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_CACHE_DISABLE=1

PYTHONPATH=benchmarks python benchmarks/experimental/cuda-encoder/probe.py --wheel "$WHEEL"

nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output nexde \
  python -I benchmarks/experimental/cuda-encoder/profile_inverse.py \
  benchmarks/compare_nexde.py nexde
nsys stats --report cuda_api_sum nexde.nsys-rep
```

Repeat the profile with `pinnx` as both the method and report name. [File checksums](SHA256SUMS)
