# Fourier fits across local XLA devices

NeXDE 0.9.4.dev62 completed 141 of 141 frozen runs and qualified 147 of 147 same-seed comparisons. The largest absolute paired final-loss difference was 0.0684% among qualified pairs.

Two logical CPU devices reduced NeXDE's warm fitting time on 4,096-row float64 grids by 24.2% on Apple and 42.9% on Linux compared with one device. At 9,216 rows, the reductions were 19.5% and 45.5%. Shared JAX led both large CPU cases overall. Compiled MLX led all three Metal warm comparisons. NeXDE CUDA-XLA used 9.2% less warm time at 1,024 rows, 0.4% less at 4,096 rows, and 0.8% more at 9,216 rows against the strongest eligible controls. [Frozen protocol](DEVICE_SHARING_PLAN.md)

The Apple host used an M3 Max. The Linux host used a Xeon w7-2475X and an NVIDIA RTX PRO 5000 Blackwell. CPU trials used one or two logical devices on the same host. The benchmark uses one NVIDIA device, with an empty PTX cache for each compiled MLX control process.

## Same-update savings by device and grid size

Positive percentages mean lower time for NeXDE. Each cell lists the median saving in total time, warm fitting, and time to the common 4% held-out field target. The fastest control can vary by seed and clock. Logical CPU devices share one host.

| Device | Grid | NeXDE devices | Qualified vs. compiled | vs. fastest compiled total / warm / target | vs. one native device total / warm / target |
|---|---|---:|---:|---:|---:|
| Apple CPU-XLA | 16² float64 | 1 | 3/3 | -11.8% / -14.2% / -13.1% | — / — / — |
| Apple CPU-XLA | 16² float64 | 2 | 3/3 | -12.2% / +3.1% / -19.9% | +0.0% / +15.2% / -5.9% |
| Apple CPU-XLA | 32² float64 | 1 | 3/3 | -29.9% / -62.0% / -12.8% | — / — / — |
| Apple CPU-XLA | 32² float64 | 2 | 3/3 | -16.7% / -22.8% / -18.1% | +10.2% / +24.2% / -4.2% |
| Apple CPU-XLA | 48² float64 | 1 | 3/3 | -24.9% / -39.2% / -13.3% | — / — / — |
| Apple CPU-XLA | 48² float64 | 2 | 3/3 | -10.8% / -13.2% / -16.3% | +11.1% / +19.5% / -2.6% |
| Apple CPU-XLA | 32² float32 | 1 | 3/3 | -24.8% / -57.9% / -14.8% | — / — / — |
| Apple CPU-XLA | 32² float32 | 2 | 3/3 | -15.6% / -22.7% / -20.7% | +6.9% / +22.3% / -5.3% |
| Linux CPU-XLA | 16² float64 | 1 | 3/3 | -19.0% / -28.0% / -16.3% | — / — / — |
| Linux CPU-XLA | 16² float64 | 2 | 3/3 | -23.2% / -19.6% / -24.4% | -3.6% / +7.0% / -1.5% |
| Linux CPU-XLA | 32² float64 | 1 | 3/3 | -79.6% / -178.7% / -24.4% | — / — / — |
| Linux CPU-XLA | 32² float64 | 2 | 3/3 | -33.3% / -57.5% / -20.7% | +26.4% / +42.9% / +3.0% |
| Linux CPU-XLA | 48² float64 | 1 | 3/3 | -75.5% / -117.0% / -21.2% | — / — / — |
| Linux CPU-XLA | 48² float64 | 2 | 3/3 | -19.6% / -15.8% / -25.9% | +30.4% / +45.5% / -3.9% |
| Linux CPU-XLA | 32² float32 | 1 | 3/3 | -54.4% / -134.0% / -18.7% | — / — / — |
| Linux CPU-XLA | 32² float32 | 2 | 3/3 | -17.3% / -18.3% / -29.3% | +18.8% / +49.6% / -10.8% |
| Apple Metal | 16² float32 | 1 | 3/3 | -1.5% / -27.2% / +5.0% | — / — / — |
| Apple Metal | 32² float32 | 1 | 3/3 | -4.9% / -29.3% / +0.7% | — / — / — |
| Apple Metal | 48² float32 | 1 | 3/3 | +7.0% / -47.0% / +19.9% | — / — / — |
| NVIDIA CUDA | 16² float32 | 1 | 3/3 | +2.7% / +9.2% / +2.6% | — / — / — |
| NVIDIA CUDA | 32² float32 | 1 | 3/3 | +1.6% / +0.4% / +2.0% | — / — / — |
| NVIDIA CUDA | 48² float32 | 1 | 3/3 | -1.1% / -0.8% / -1.1% | — / — / — |

## Timings, final loss, held-out error, and memory

Each row gives medians over completed seeds. Total time includes process startup, preparation, compilation, fitting, and validation. Warm fit starts after the first 50 updates. Device memory reports the maximum active device peak within a run when the runtime exposes it.

| Device | Grid | Arm | Completed | Rows per device | Total s | Warm s | Target s | Final loss | Held-out L2 | Host MiB | Device MiB |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU-XLA | 16² float64 | native-single | 3/3 | 1024 | 2.076 | 0.609 | 1.467 | 7.94620722e-07 | 0.074% | 392.2 | — |
| Apple CPU-XLA | 16² float64 | native-shared | 3/3 | 512 / 512 | 2.079 | 0.520 | 1.553 | 7.94622082e-07 | 0.074% | 410.6 | — |
| Apple CPU-XLA | 16² float64 | jax-single | 3/3 | 1024 | 1.849 | 0.562 | 1.287 | 7.94621453e-07 | 0.074% | 349.1 | — |
| Apple CPU-XLA | 16² float64 | jax-shared | 3/3 | 512 / 512 | 1.956 | 0.533 | 1.424 | 7.9462163e-07 | 0.074% | 361.9 | — |
| Apple CPU-XLA | 32² float64 | native-single | 3/3 | 4096 | 3.634 | 1.936 | 1.725 | 7.88904586e-07 | 0.072% | 406.3 | — |
| Apple CPU-XLA | 32² float64 | native-shared | 3/3 | 2048 / 2048 | 3.262 | 1.467 | 1.814 | 7.88906351e-07 | 0.072% | 427.0 | — |
| Apple CPU-XLA | 32² float64 | jax-single | 3/3 | 4096 | 3.249 | 1.750 | 1.533 | 7.88905262e-07 | 0.072% | 358.5 | — |
| Apple CPU-XLA | 32² float64 | jax-shared | 3/3 | 2048 / 2048 | 2.775 | 1.195 | 1.596 | 7.88904464e-07 | 0.072% | 370.9 | — |
| Apple CPU-XLA | 48² float64 | native-single | 3/3 | 9216 | 5.072 | 3.286 | 1.857 | 7.88849325e-07 | 0.072% | 423.9 | — |
| Apple CPU-XLA | 48² float64 | native-shared | 3/3 | 4608 / 4608 | 4.533 | 2.670 | 1.902 | 7.88852719e-07 | 0.072% | 443.6 | — |
| Apple CPU-XLA | 48² float64 | jax-single | 3/3 | 9216 | 4.550 | 2.974 | 1.640 | 7.88849818e-07 | 0.072% | 377.7 | — |
| Apple CPU-XLA | 48² float64 | jax-shared | 3/3 | 4608 / 4608 | 4.059 | 2.359 | 1.732 | 7.88851261e-07 | 0.072% | 379.9 | — |
| Apple CPU-XLA | 32² float32 | native-single | 3/3 | 4096 | 3.082 | 1.405 | 1.700 | 7.89334422e-07 | 0.072% | 417.0 | — |
| Apple CPU-XLA | 32² float32 | native-shared | 3/3 | 2048 / 2048 | 2.868 | 1.091 | 1.789 | 7.89265755e-07 | 0.072% | 428.9 | — |
| Apple CPU-XLA | 32² float32 | jax-single | 3/3 | 4096 | 2.695 | 1.235 | 1.483 | 7.89253818e-07 | 0.072% | 369.0 | — |
| Apple CPU-XLA | 32² float32 | jax-shared | 3/3 | 2048 / 2048 | 2.468 | 0.890 | 1.584 | 7.89621822e-07 | 0.072% | 380.1 | — |
| Linux CPU-XLA | 16² float64 | native-single | 3/3 | 1024 | 5.038 | 1.138 | 3.862 | 7.94621864e-07 | 0.074% | 788.6 | — |
| Linux CPU-XLA | 16² float64 | native-shared | 3/3 | 512 / 512 | 5.110 | 1.059 | 3.996 | 7.94620443e-07 | 0.074% | 802.1 | — |
| Linux CPU-XLA | 16² float64 | jax-single | 3/3 | 1024 | 4.234 | 0.889 | 3.320 | 7.94619974e-07 | 0.074% | 759.0 | — |
| Linux CPU-XLA | 16² float64 | jax-shared | 3/3 | 512 / 512 | 4.304 | 0.948 | 3.309 | 7.94617552e-07 | 0.074% | 765.5 | — |
| Linux CPU-XLA | 32² float64 | native-single | 3/3 | 4096 | 10.271 | 5.979 | 4.328 | 7.88909024e-07 | 0.072% | 834.6 | — |
| Linux CPU-XLA | 32² float64 | native-shared | 3/3 | 2048 / 2048 | 7.620 | 3.413 | 4.198 | 7.88905918e-07 | 0.072% | 831.9 | — |
| Linux CPU-XLA | 32² float64 | jax-single | 3/3 | 4096 | 6.967 | 3.529 | 3.479 | 7.88904928e-07 | 0.072% | 779.2 | — |
| Linux CPU-XLA | 32² float64 | jax-shared | 3/3 | 2048 / 2048 | 5.716 | 2.163 | 3.530 | 7.88905883e-07 | 0.072% | 785.5 | — |
| Linux CPU-XLA | 48² float64 | native-single | 3/3 | 9216 | 15.213 | 11.133 | 4.603 | 7.88844263e-07 | 0.072% | 896.8 | — |
| Linux CPU-XLA | 48² float64 | native-shared | 3/3 | 4608 / 4608 | 10.510 | 6.124 | 4.530 | 7.88846942e-07 | 0.072% | 885.9 | — |
| Linux CPU-XLA | 48² float64 | jax-single | 3/3 | 9216 | 12.652 | 8.933 | 4.222 | 7.88848228e-07 | 0.072% | 843.3 | — |
| Linux CPU-XLA | 48² float64 | jax-shared | 3/3 | 4608 / 4608 | 8.799 | 5.130 | 3.784 | 7.88856105e-07 | 0.072% | 824.8 | — |
| Linux CPU-XLA | 32² float32 | native-single | 3/3 | 4096 | 9.205 | 4.671 | 4.607 | 7.89454702e-07 | 0.072% | 821.2 | — |
| Linux CPU-XLA | 32² float32 | native-shared | 3/3 | 2048 / 2048 | 7.444 | 2.354 | 5.073 | 7.89540536e-07 | 0.072% | 827.6 | — |
| Linux CPU-XLA | 32² float32 | jax-single | 3/3 | 4096 | 6.458 | 2.552 | 3.924 | 7.89136948e-07 | 0.072% | 780.2 | — |
| Linux CPU-XLA | 32² float32 | jax-shared | 3/3 | 2048 / 2048 | 6.348 | 1.988 | 4.349 | 7.8913115e-07 | 0.072% | 787.8 | — |
| Apple Metal | 16² float32 | native-single | 3/3 | 1024 | 4.283 | 1.118 | 3.203 | 7.94431742e-07 | 0.074% | 82.4 | 10.9 |
| Apple Metal | 16² float32 | mlx-single | 3/3 | 1024 | 3.973 | 0.879 | 3.118 | 7.94072605e-07 | 0.074% | 82.1 | 7.3 |
| Apple Metal | 32² float32 | native-single | 3/3 | 4096 | 4.490 | 1.137 | 3.389 | 7.89210731e-07 | 0.072% | 84.1 | 36.9 |
| Apple Metal | 32² float32 | mlx-single | 3/3 | 4096 | 4.143 | 0.879 | 3.274 | 7.89316459e-07 | 0.072% | 84.8 | 29.3 |
| Apple Metal | 48² float32 | native-single | 3/3 | 9216 | 4.496 | 1.525 | 3.009 | 7.89383137e-07 | 0.072% | 84.3 | 82.7 |
| Apple Metal | 48² float32 | mlx-single | 3/3 | 9216 | 4.207 | 1.037 | 3.186 | 7.89029684e-07 | 0.072% | 85.6 | 71.2 |
| NVIDIA CUDA | 16² float32 | native-single | 3/3 | 1024 | 6.217 | 0.325 | 5.807 | 7.94515302e-07 | 0.074% | 1423.9 | 128.3 |
| NVIDIA CUDA | 16² float32 | jax-single | 3/3 | 1024 | 6.283 | 0.357 | 5.861 | 7.93972504e-07 | 0.074% | 1451.5 | 160.3 |
| NVIDIA CUDA | 16² float32 | mlx-single | 3/3 | 1024 | 80.952 | 1.554 | 79.401 | 7.94499442e-07 | 0.074% | 1704.5 | 3.6 |
| NVIDIA CUDA | 32² float32 | native-single | 3/3 | 4096 | 6.614 | 0.396 | 6.138 | 7.89526894e-07 | 0.072% | 1428.4 | 129.1 |
| NVIDIA CUDA | 32² float32 | jax-single | 3/3 | 4096 | 6.725 | 0.395 | 6.250 | 7.89193621e-07 | 0.072% | 1454.3 | 161.2 |
| NVIDIA CUDA | 32² float32 | mlx-single | 3/3 | 4096 | 80.659 | 1.632 | 79.136 | 7.89176795e-07 | 0.072% | 1674.0 | 10.9 |
| NVIDIA CUDA | 48² float32 | native-single | 3/3 | 9216 | 7.155 | 0.464 | 6.591 | 7.89154228e-07 | 0.072% | 1430.5 | 129.8 |
| NVIDIA CUDA | 48² float32 | jax-single | 3/3 | 9216 | 7.090 | 0.460 | 6.555 | 7.89112789e-07 | 0.072% | 1455.2 | 162.8 |
| NVIDIA CUDA | 48² float32 | mlx-single | 3/3 | 9216 | 81.016 | 1.621 | 79.421 | 7.8918481e-07 | 0.072% | 1705.0 | 23.5 |

## Installed verification

The macOS wheel passed 655 tests with 137 skips. The Linux wheel passed 694 tests with 98 skips. Fresh wheel installs validated lowercase imports, console scripts, the grid JSON Schema, and checkpoint prediction. The macOS source distribution passed the install check with NumPy 1.26.4. The Fourier tests also passed with JAX 0.4.38.

The Darcy example passed on CPU, CPU-XLA, Apple Metal, PyTorch MPS, CUDA-XLA, CUDA MLX, and PyTorch CUDA. CPU-XLA used three logical devices in float64 and float32 on both hosts. The largest independent pressure error was 2.50% and the largest checked derivative error was 12.87%. The installed tests compared Python, CLI, and live MCP predictions, checked gradients against float64 autodiff, and checked Adam and L-BFGS state when switching device layouts.

Two-worker and serial Fourier fits produced identical final losses and predictions on Linux CPU-XLA, Apple Metal, and NVIDIA CUDA-XLA at the same seed and 1,500 updates. The legacy `pinnrun` and `pinnfit` checkpoints reproduced their reference predictions exactly. Physical two-GPU scaling requires a second authorized NVIDIA device. [Installed route and compatibility records](device-sharing-installed-dev62.json)

## Reproduce

Use the exact wheel shown in each raw file. The Apple and Linux CPU and Metal records use the [frozen worker](https://github.com/Lakshay-13/NeXDE/blob/bcadc18be557731b2cc6ae22effec7df3551c750/benchmarks/fourier-decoder/compare_device_sharing.py). The CUDA replay uses the [CUDA MLX comparison revision](https://github.com/Lakshay-13/NeXDE/commit/1ac5b40ddd4b497ff5496ac45b2851ac318cb7e1), with the same measured NeXDE package. Select the authorized GPU UUID with `CUDA_VISIBLE_DEVICES`. The two-GPU protocol uses `--device cuda-shared`.

```sh
python benchmarks/fourier-decoder/compare_device_sharing.py --device cpu-xla --wheel "$WHEEL"
python benchmarks/fourier-decoder/compare_device_sharing.py --device metal --wheel "$WHEEL"
python benchmarks/fourier-decoder/compare_device_sharing.py --device cuda-xla --wheel "$WHEEL"
```

[Apple CPU raw results](apple-cpu-shared-dev62.jsonl) · [Linux CPU raw results](linux-cpu-shared-dev62.jsonl) · [Apple Metal raw results](metal-dev62.jsonl) · [CUDA raw results](cuda-dev62.jsonl) · [Summary generator](summarize_device_sharing.py) · [Checksums](DEVICE_SHARING_SHA256SUMS)
