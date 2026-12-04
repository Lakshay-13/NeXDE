# NeXDE dev28 CUDA heat and inverse replay

The installed dev28 wheel completed 30 trials on an RTX PRO 5000 Blackwell. Each method used the same initialized float32 model, training samples, weighted objective, and 1,500 Adam iterations on seeds 80311, 80317, and 80329. NeXDE and PINNx reported 1,500 completed optimizer updates. The two MLX controls record the synchronized training blocks. This two-case run uses the representative suite’s settings and target tolerances. [Timing and loss rules](../nexde-protocol.md) · [Broader compiled-JAX inverse results](../experimental/cuda-affine-mse/eager-dev22-inverse-adam.md)

The NeXDE MLX route used 31.1% less fresh time on heat and 26.9% less on inverse diffusion than compiled MLX jet AD. PINNx had the shortest warm fit on both cases. NeXDE MLX used 1.81 times its warm time on heat and 4.66 times on inverse diffusion. All six NeXDE MLX pairs against PINNx passed same-seed final loss and held-out accuracy. One inverse pair against generic MLX AD missed the accuracy gate.

## Transient heat, 4,096 interior points

| Method | Fresh s | Warm s | Target s | Common loss | Held-out relative L2 | Host / device MiB | NeXDE MLX pairs passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeXDE CUDA MLX | 1.353 | 0.656 | 0.789 | 0.00531246793 | 0.011432 | 919 / 90 | — |
| NeXDE compiled PyTorch CUDA | 4.034 | 0.643 | 3.481 | 0.00527484342 | 0.011434 | 1289 / 38 | — |
| Compiled MLX generic AD | 2.119 | 1.288 | 1.032 | 0.00527499383 | 0.011444 | 1043 / 67 | 3/3 |
| Compiled MLX jet AD | 1.962 | 1.225 | 0.934 | 0.0052821585 | 0.011448 | 963 / 159 | 3/3 |
| PINNx 0.0.4 | 19.134 | 0.369 | 18.820 | 0.00523511646 | 0.011463 | 2358 / 136 | 3/3 |

## Inverse diffusion with a trainable coefficient

| Method | Fresh s | Warm s | Target s | Common loss | Held-out relative L2 | Host / device MiB | NeXDE MLX pairs passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeXDE CUDA MLX | 1.332 | 0.684 | 0.813 | 0.00266994885 | 0.0012218 | 962 / 16 | — |
| NeXDE compiled PyTorch CUDA | 3.911 | 0.559 | 3.482 | 0.0026732313 | 0.0012268 | 1287 / 14 | — |
| Compiled MLX generic AD | 1.851 | 0.997 | 1.097 | 0.00268523768 | 0.0012326 | 1001 / 17 | 2/3 |
| Compiled MLX jet AD | 1.830 | 1.113 | 0.974 | 0.00266401353 | 0.0012159 | 962 / 31 | 3/3 |
| PINNx 0.0.4 | 12.075 | 0.149 | 11.959 | 0.00275669829 | 0.0012603 | 2197 / 160 | 3/3 |

All numeric entries are medians across three trials. Fresh time includes process startup through final loss and field validation. Warm excludes the first training block. Target time is the first shared accuracy checkpoint and is scored separately.

[Heat trials](cuda-heat1d-4096.jsonl) · [Inverse diffusion trials](cuda-inverse-diffusion.jsonl) · [Published data checksums](SHA256SUMS)

The published records omit the unused GPU from the hardware inventory. Original checksums remain available for provenance.

- `cuda-heat1d-4096.jsonl` · `19eb1e017f7d4cba51cdc19d1d308c123167ef05b4d3e8ae14497e25daed310d`
- `cuda-inverse-diffusion.jsonl` · `e49f30786844d493f292eab3f3d04ca9c49aaf576b1fc750d956feb1a47da02f`

## Reproduce

Select a single physical GPU and run the installed dev28 environment.

```sh
for case in heat1d-4096 inverse-diffusion; do
  "$NEXDE_DEV28_PYTHON" benchmarks/compare_nexde.py --device cuda --case "$case" \
    --wheel "$NEXDE_DEV28_WHEEL" > "cuda-$case.jsonl"
done
```
