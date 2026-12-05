# Periodic Fourier trunk benchmarks in NeXDE dev63

These fits use the same screened Poisson equation, starting weights, four training functions, weighted loss, learning-rate schedule, and separate analytic validation fields. The Apple host used an M3 Max. The Linux host used a Xeon w7-2475X and an NVIDIA RTX PRO 5000 Blackwell. Each CPU hosted up to two logical XLA devices. The CUDA panel used one physical GPU. [Frozen plan](LINEAR_TRUNK_PLAN.md) · [Per-seed records and hashes](../data/fourier-dev63/)

NeXDE caches the Fourier modes of fixed input grids and applies the trainable affine lift in frequency space. For an eligible periodic linear trunk, the spatial derivatives commute with the affine maps and spectral convolution. The solver reuses the fixed input derivatives and groups spectral derivatives into one transform in each direction. The development trace for the 9,216-row shared CPU fit contained one real FFT and one inverse FFT for the fused FFT path, down from seven of each in dev62. CPU XLA uses a direct real projection for small retained-mode banks. [Optimized XLA trace counts](../data/fourier-dev63/development-fft-trace.json)

At 9,216 rows, the two-device Apple and Linux CPU fits used 28.6% and 34.0% less warm time than compiled JAX. Their total-time savings were 7.2% and 7.6%. On CUDA, warm time fell 56.4–57.7% across the three sizes and total time fell 4.3–9.5%. Against compiled MLX on Metal, NeXDE used 23.9% less total time at 4,096 rows. At 9,216 rows it used 11.1% less total time and 25.6% more warm time.

NeXDE dev63 completed 198 of 198 fresh processes. 180 of 180 same-seed comparisons passed the final-loss and independent accuracy checks at 1,500 observed Adam updates. The largest absolute qualified final-loss difference was 0.0578%.

## Same-update time savings

Positive values indicate less time for dev63. Each cell gives the median paired saving for total time, warm fitting, and time to the independent 4% held-out target. The strongest compiled control can vary by clock and seed. Bold values reached 15% in every observed seed.

| Device | Grid | NeXDE devices | Qualified vs. compiled | vs. fastest compiled | vs. matching dev62 |
|---|---|---:|---:|---:|---:|
| Apple CPU-XLA | 16² float64 | 1 | 3/3 | -5.2% / **+27.0%** / -20.6% | +5.3% / **+37.2%** / -7.4% |
| Apple CPU-XLA | 16² float64 | 2 | 3/3 | -11.4% / **+29.4%** / -30.6% | +1.3% / **+29.7%** / -7.7% |
| Apple CPU-XLA | 32² float64 | 1 | 3/3 | -3.9% / +10.1% / -16.1% | **+21.4%** / **+45.5%** / -5.0% |
| Apple CPU-XLA | 32² float64 | 2 | 3/3 | -5.8% / **+16.9%** / -25.8% | +9.8% / **+32.6%** / -7.6% |
| Apple CPU-XLA | 48² float64 | 1 | 3/3 | +10.7% / **+27.6%** / -15.6% | **+28.6%** / **+48.2%** / -4.2% |
| Apple CPU-XLA | 48² float64 | 2 | 3/3 | +7.2% / **+28.6%** / -24.6% | **+18.0%** / **+37.7%** / -8.4% |
| Apple CPU-XLA | 32² float32 | 1 | 3/3 | -4.0% / +14.1% / -23.4% | **+16.6%** / **+45.7%** / -5.7% |
| Apple CPU-XLA | 32² float32 | 2 | 3/3 | -6.7% / **+19.0%** / -30.6% | +7.3% / **+33.6%** / -8.3% |
| Linux CPU-XLA | 16² float64 | 1 | 3/3 | -19.0% / +26.3% / -33.2% | +5.2% / **+42.1%** / -8.0% |
| Linux CPU-XLA | 16² float64 | 2 | 3/3 | -29.2% / +12.6% / -44.0% | +2.1% / **+30.6%** / -4.7% |
| Linux CPU-XLA | 32² float64 | 1 | 3/3 | -6.5% / +0.1% / -15.8% | **+34.7%** / **+63.0%** / -1.4% |
| Linux CPU-XLA | 32² float64 | 2 | 3/3 | -14.8% / +4.6% / -33.1% | +10.0% / **+40.3%** / -13.1% |
| Linux CPU-XLA | 48² float64 | 1 | 3/3 | +2.0% / **+21.2%** / -26.7% | **+42.6%** / **+62.8%** / -1.9% |
| Linux CPU-XLA | 48² float64 | 2 | 3/3 | +7.6% / **+34.0%** / -28.4% | **+21.0%** / **+43.2%** / -5.3% |
| Linux CPU-XLA | 32² float32 | 1 | 3/3 | -21.6% / -11.8% / -39.0% | **+20.8%** / **+54.0%** / -11.8% |
| Linux CPU-XLA | 32² float32 | 2 | 3/3 | -11.6% / **+20.0%** / -39.4% | +4.9% / **+32.5%** / -9.3% |
| Apple Metal | 16² float32 | 1 | 3/3 | +14.7% / +0.4% / **+18.4%** | +21.2% / **+21.2%** / +21.3% |
| Apple Metal | 32² float32 | 1 | 3/3 | +23.9% / -0.2% / +30.3% | **+31.8%** / **+22.0%** / **+34.9%** |
| Apple Metal | 48² float32 | 1 | 3/3 | +11.1% / -25.6% / **+21.0%** | +17.5% / +15.3% / +18.6% |
| NVIDIA CUDA | 16² float32 | 1 | 3/3 | +5.0% / **+57.1%** / +2.1% | +4.1% / **+52.2%** / +1.5% |
| NVIDIA CUDA | 32² float32 | 1 | 3/3 | +4.3% / **+57.7%** / +1.1% | +3.4% / **+57.8%** / +0.1% |
| NVIDIA CUDA | 48² float32 | 1 | 3/3 | +9.5% / **+56.4%** / +6.7% | +6.4% / **+56.8%** / +2.9% |

## Timings, final losses, held-out errors, and memory

Each row gives medians over completed seeds. Device memory is the largest active allocator peak within each run when available. The raw files retain each observed count, clock, and loss.

| Device | Grid | Arm | Completed | Total s | Warm s | Target s | Final loss | Held-out L2 | Host MiB | Device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU-XLA | 16² float64 | dev62-single | 3/3 | 2.088 | 0.618 | 1.464 | 7.94620722e-07 | 0.074% | 391.1 | — |
| Apple CPU-XLA | 16² float64 | dev63-single | 3/3 | 1.953 | 0.384 | 1.562 | 7.94622485e-07 | 0.074% | 407.4 | — |
| Apple CPU-XLA | 16² float64 | dev62-shared | 3/3 | 2.114 | 0.526 | 1.579 | 7.94622082e-07 | 0.074% | 411.8 | — |
| Apple CPU-XLA | 16² float64 | dev63-shared | 3/3 | 2.086 | 0.372 | 1.701 | 7.94620445e-07 | 0.074% | 424.3 | — |
| Apple CPU-XLA | 16² float64 | jax-single | 3/3 | 1.876 | 0.569 | 1.309 | 7.94621453e-07 | 0.074% | 347.2 | — |
| Apple CPU-XLA | 16² float64 | jax-shared | 3/3 | 1.961 | 0.527 | 1.436 | 7.9462163e-07 | 0.074% | 363.7 | — |
| Apple CPU-XLA | 32² float64 | dev62-single | 3/3 | 3.668 | 1.973 | 1.735 | 7.88904586e-07 | 0.072% | 408.1 | — |
| Apple CPU-XLA | 32² float64 | dev63-single | 3/3 | 2.908 | 1.077 | 1.827 | 7.88907192e-07 | 0.072% | 421.2 | — |
| Apple CPU-XLA | 32² float64 | dev62-shared | 3/3 | 3.276 | 1.473 | 1.825 | 7.88906351e-07 | 0.072% | 424.0 | — |
| Apple CPU-XLA | 32² float64 | dev63-shared | 3/3 | 2.956 | 0.993 | 1.964 | 7.88905305e-07 | 0.072% | 440.4 | — |
| Apple CPU-XLA | 32² float64 | jax-single | 3/3 | 3.291 | 1.764 | 1.561 | 7.88905262e-07 | 0.072% | 360.5 | — |
| Apple CPU-XLA | 32² float64 | jax-shared | 3/3 | 2.792 | 1.193 | 1.616 | 7.88904464e-07 | 0.072% | 370.9 | — |
| Apple CPU-XLA | 48² float64 | dev62-single | 3/3 | 5.044 | 3.274 | 1.840 | 7.88849325e-07 | 0.072% | 424.3 | — |
| Apple CPU-XLA | 48² float64 | dev63-single | 3/3 | 3.599 | 1.697 | 1.918 | 7.8885402e-07 | 0.072% | 434.3 | — |
| Apple CPU-XLA | 48² float64 | dev62-shared | 3/3 | 4.571 | 2.701 | 1.916 | 7.88852719e-07 | 0.072% | 442.6 | — |
| Apple CPU-XLA | 48² float64 | dev63-shared | 3/3 | 3.740 | 1.681 | 2.077 | 7.88848481e-07 | 0.072% | 452.7 | — |
| Apple CPU-XLA | 48² float64 | jax-single | 3/3 | 4.563 | 2.968 | 1.660 | 7.88849818e-07 | 0.072% | 374.3 | — |
| Apple CPU-XLA | 48² float64 | jax-shared | 3/3 | 4.031 | 2.347 | 1.720 | 7.88851261e-07 | 0.072% | 384.9 | — |
| Apple CPU-XLA | 32² float32 | dev62-single | 3/3 | 3.105 | 1.420 | 1.718 | 7.89334422e-07 | 0.072% | 416.3 | — |
| Apple CPU-XLA | 32² float32 | dev63-single | 3/3 | 2.588 | 0.771 | 1.815 | 7.89232956e-07 | 0.072% | 428.2 | — |
| Apple CPU-XLA | 32² float32 | dev62-shared | 3/3 | 2.867 | 1.099 | 1.777 | 7.89265755e-07 | 0.072% | 429.6 | — |
| Apple CPU-XLA | 32² float32 | dev63-shared | 3/3 | 2.656 | 0.729 | 1.924 | 7.89165767e-07 | 0.072% | 445.0 | — |
| Apple CPU-XLA | 32² float32 | jax-single | 3/3 | 2.675 | 1.231 | 1.471 | 7.89253818e-07 | 0.072% | 364.4 | — |
| Apple CPU-XLA | 32² float32 | jax-shared | 3/3 | 2.486 | 0.897 | 1.593 | 7.89621822e-07 | 0.072% | 383.7 | — |
| Linux CPU-XLA | 16² float64 | dev62-single | 3/3 | 4.988 | 1.224 | 3.727 | 7.94621864e-07 | 0.074% | 791.6 | — |
| Linux CPU-XLA | 16² float64 | dev63-single | 3/3 | 4.831 | 0.701 | 4.092 | 7.94620978e-07 | 0.074% | 811.0 | — |
| Linux CPU-XLA | 16² float64 | dev62-shared | 3/3 | 5.357 | 1.090 | 4.224 | 7.94620443e-07 | 0.074% | 801.7 | — |
| Linux CPU-XLA | 16² float64 | dev63-shared | 3/3 | 5.244 | 0.762 | 4.424 | 7.94619932e-07 | 0.074% | 821.1 | — |
| Linux CPU-XLA | 16² float64 | jax-single | 3/3 | 4.047 | 0.871 | 3.073 | 7.94619974e-07 | 0.074% | 752.5 | — |
| Linux CPU-XLA | 16² float64 | jax-shared | 3/3 | 4.558 | 0.953 | 3.580 | 7.94617552e-07 | 0.074% | 765.5 | — |
| Linux CPU-XLA | 32² float64 | dev62-single | 3/3 | 10.057 | 5.800 | 4.353 | 7.88909024e-07 | 0.072% | 824.2 | — |
| Linux CPU-XLA | 32² float64 | dev63-single | 3/3 | 6.421 | 2.151 | 4.268 | 7.88905953e-07 | 0.072% | 840.8 | — |
| Linux CPU-XLA | 32² float64 | dev62-shared | 3/3 | 7.747 | 3.449 | 4.326 | 7.88905918e-07 | 0.072% | 827.0 | — |
| Linux CPU-XLA | 32² float64 | dev63-shared | 3/3 | 6.970 | 2.058 | 4.894 | 7.8890611e-07 | 0.072% | 848.2 | — |
| Linux CPU-XLA | 32² float64 | jax-single | 3/3 | 7.302 | 3.661 | 3.678 | 7.88904928e-07 | 0.072% | 785.2 | — |
| Linux CPU-XLA | 32² float64 | jax-shared | 3/3 | 6.029 | 2.157 | 3.771 | 7.88905883e-07 | 0.072% | 780.8 | — |
| Linux CPU-XLA | 48² float64 | dev62-single | 3/3 | 15.352 | 10.901 | 4.691 | 7.88844263e-07 | 0.072% | 902.5 | — |
| Linux CPU-XLA | 48² float64 | dev63-single | 3/3 | 8.737 | 4.051 | 4.724 | 7.88843064e-07 | 0.072% | 890.8 | — |
| Linux CPU-XLA | 48² float64 | dev62-shared | 3/3 | 10.545 | 5.972 | 4.654 | 7.88846942e-07 | 0.072% | 883.7 | — |
| Linux CPU-XLA | 48² float64 | dev63-shared | 3/3 | 8.382 | 3.394 | 4.994 | 7.8885183e-07 | 0.072% | 877.8 | — |
| Linux CPU-XLA | 48² float64 | jax-single | 3/3 | 12.453 | 8.689 | 3.959 | 7.88848228e-07 | 0.072% | 834.0 | — |
| Linux CPU-XLA | 48² float64 | jax-shared | 3/3 | 8.918 | 5.139 | 3.751 | 7.88856105e-07 | 0.072% | 805.9 | — |
| Linux CPU-XLA | 32² float32 | dev62-single | 3/3 | 8.893 | 4.643 | 4.357 | 7.89454702e-07 | 0.072% | 824.2 | — |
| Linux CPU-XLA | 32² float32 | dev63-single | 3/3 | 7.043 | 2.162 | 4.873 | 7.89193905e-07 | 0.072% | 842.0 | — |
| Linux CPU-XLA | 32² float32 | dev62-shared | 3/3 | 6.857 | 2.355 | 4.484 | 7.89540536e-07 | 0.072% | 827.8 | — |
| Linux CPU-XLA | 32² float32 | dev63-shared | 3/3 | 6.449 | 1.591 | 4.886 | 7.89210389e-07 | 0.072% | 852.2 | — |
| Linux CPU-XLA | 32² float32 | jax-single | 3/3 | 6.167 | 2.510 | 3.648 | 7.89136948e-07 | 0.072% | 781.0 | — |
| Linux CPU-XLA | 32² float32 | jax-shared | 3/3 | 5.733 | 1.943 | 3.828 | 7.8913115e-07 | 0.072% | 783.6 | — |
| Apple Metal | 16² float32 | dev62-single | 3/3 | 4.442 | 1.115 | 3.363 | 7.94431742e-07 | 0.074% | 82.4 | 10.9 |
| Apple Metal | 16² float32 | dev63-single | 3/3 | 3.502 | 0.876 | 2.647 | 7.94472783e-07 | 0.074% | 82.4 | 13.3 |
| Apple Metal | 16² float32 | mlx-single | 3/3 | 4.104 | 0.880 | 3.239 | 7.94072605e-07 | 0.074% | 83.0 | 9.0 |
| Apple Metal | 32² float32 | dev62-single | 3/3 | 4.517 | 1.137 | 3.415 | 7.89210731e-07 | 0.072% | 83.8 | 36.8 |
| Apple Metal | 32² float32 | dev63-single | 3/3 | 3.147 | 0.887 | 2.272 | 7.89163835e-07 | 0.072% | 84.2 | 45.6 |
| Apple Metal | 32² float32 | mlx-single | 3/3 | 4.134 | 0.886 | 3.259 | 7.89316459e-07 | 0.072% | 84.4 | 29.6 |
| Apple Metal | 48² float32 | dev62-single | 3/3 | 4.743 | 1.524 | 3.260 | 7.89383137e-07 | 0.072% | 84.4 | 83.0 |
| Apple Metal | 48² float32 | dev63-single | 3/3 | 4.029 | 1.301 | 2.760 | 7.89094202e-07 | 0.072% | 84.8 | 103.4 |
| Apple Metal | 48² float32 | mlx-single | 3/3 | 4.315 | 1.039 | 3.298 | 7.89029684e-07 | 0.072% | 85.4 | 71.1 |
| NVIDIA CUDA | 16² float32 | dev62-single | 3/3 | 6.418 | 0.327 | 6.010 | 7.94515302e-07 | 0.074% | 1425.2 | 128.3 |
| NVIDIA CUDA | 16² float32 | dev63-single | 3/3 | 6.217 | 0.155 | 5.969 | 7.94302537e-07 | 0.074% | 1366.4 | 128.3 |
| NVIDIA CUDA | 16² float32 | jax-single | 3/3 | 6.476 | 0.361 | 6.055 | 7.93972504e-07 | 0.074% | 1449.5 | 160.3 |
| NVIDIA CUDA | 32² float32 | dev62-single | 3/3 | 6.926 | 0.400 | 6.441 | 7.89179637e-07 | 0.072% | 1429.7 | 129.1 |
| NVIDIA CUDA | 32² float32 | dev63-single | 3/3 | 6.556 | 0.169 | 6.300 | 7.89485227e-07 | 0.072% | 1347.9 | 129.1 |
| NVIDIA CUDA | 32² float32 | jax-single | 3/3 | 6.852 | 0.399 | 6.369 | 7.89193621e-07 | 0.072% | 1456.2 | 161.2 |
| NVIDIA CUDA | 48² float32 | dev62-single | 3/3 | 7.050 | 0.469 | 6.496 | 7.89154228e-07 | 0.072% | 1429.6 | 129.8 |
| NVIDIA CUDA | 48² float32 | dev63-single | 3/3 | 6.591 | 0.202 | 6.291 | 7.8906146e-07 | 0.072% | 1364.7 | 129.7 |
| NVIDIA CUDA | 48² float32 | jax-single | 3/3 | 7.297 | 0.457 | 6.756 | 7.89112789e-07 | 0.072% | 1460.8 | 162.8 |

## Installed verification

The installed macOS wheel passed 655 tests with 137 skips. The installed Linux wheel passed 694 tests with 98 skips. The focused suites passed 29 tests on each host, including Python, CLI, MCP and checkpoint checks. The macOS source distribution installed with NumPy 1.26.4, and 18 Fourier tests passed with JAX 0.4.38. Legacy `pinnrun` weights and the `pinnfit` optimizer checkpoint reproduced their reference predictions exactly.

The installed Darcy example passed on CPU, shared CPU XLA in float64 and float32, Metal, MPS, CUDA XLA in float64 and float32, CUDA MLX, and PyTorch CUDA. The largest independent field error was 2.504% and the largest checked derivative error was 12.874%. The periodic Fourier case on CUDA MLX reached 0.074% held-out error at 1,500 updates. Serial and two-worker results matched exactly on Linux CPU XLA and Apple Metal. On NVIDIA CUDA XLA, the largest differences were `2.38e-7` in predictions and `9.02e-10` in final loss. Physical two-GPU verification requires a second authorized device. [Installed checks and exact numerical results](../data/fourier-dev63/installed-verification.json)

## Reproduce

Use the recorded dev62 and dev63 wheels in separate environments with the same dependency versions. Run the CPU panel on both hosts and the Metal and CUDA-XLA panels on their respective hosts. Select the authorized NVIDIA device by UUID in `CUDA_VISIBLE_DEVICES`. [Wheel and source provenance](../data/fourier-dev63/provenance.json)

```sh
"$DEV63_PYTHON" benchmarks/fourier-decoder/compare_linear_trunk.py \
  --device cpu-xla --wheel "$DEV63_WHEEL" \
  --baseline-python "$DEV62_PYTHON" --baseline-wheel "$DEV62_WHEEL"
python benchmarks/fourier-decoder/summarize_linear_trunk.py apple-cpu.jsonl linux-cpu.jsonl metal.jsonl cuda-xla.jsonl
```
