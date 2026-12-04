# CPU-first XLA device initialization

On the NVIDIA RTX PRO 5000 Blackwell, opening CPU-XLA first could initialize the CUDA client before NeXDE applied its on-demand allocation policy. The dev49 wheel applies the policy before either Linux XLA route looks up its devices. Both wheels returned identical predictions in the installed probe. [Installed verification](data/nexde-094dev49-cuda-allocation.json) · [JAX allocation behavior](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)

| Installed wheel | Process allocator at startup | GPU memory after CPU device check | GPU memory after CUDA prediction |
|---|---|---:|---:|
| dev48 | Default | 364 MiB | 24,186 MiB |
| dev48 | Explicit on-demand allocation | 364 MiB | 370 MiB |
| dev49 | Default | 364 MiB | 370 MiB |

The dev49 wheel also returns a normal availability result when `CUDA_VISIBLE_DEVICES` hides all devices. The installed dev48 all-route probe could abort during CUDA MLX import with this mask. [Device mask behavior](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)

Install the wheel and set `NEXDE_GPU_UUID` to the UUID of the selected NVIDIA GPU. Run the probe in a fresh process for each wheel. It reads only GPU memory attributed to the running Python process.

```sh
CUDA_VISIBLE_DEVICES="$NEXDE_GPU_UUID" \
  env -u XLA_PYTHON_CLIENT_PREALLOCATE python benchmarks/verify_cuda_allocator.py
CUDA_VISIBLE_DEVICES="" nexde device-info --device cuda-mlx
```
