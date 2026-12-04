# Moving-domain quadrature on CPU and GPU

NeXDE 0.9.4.dev29 integrates residuals over affine moving domains with the physical volume Jacobian. Fixed-time sections use the requested physical time, including inside reordered extrusions. The worked example solves forced heat on a moving interval with a hard Dirichlet boundary and a weighted initial condition. [Python example](../../examples/moving_quadrature.py) · [API](../../docs/python.md#refine-quadrature-during-training)

The installed replay finished 240 fresh processes across five routes, two workloads, three seeds, four methods, and two clocks. All 120 fixed-work runs made 40 observed L-BFGS iterations. The Apple runs used an M3 Max. The Linux runs used a Xeon w7-2475X or an RTX PRO 5000 Blackwell. Each pair uses the same seed, model, initialization, and precision. Time to target comes from a separate run. Both clocks use independent field and loss checks. [Frozen workloads and gates](PROTOCOL.md) · [Scores](scores.json)

## Paired timing ratios

Each ratio divides NeXDE time by the fastest qualified control time for the same seed, then takes the median across the three seeds. The optimizer clock sums all 40 synchronized iterations. The steady clock uses time per iteration after the first iteration of each objective bind. Fresh and target time include the full process through independent validation.

| Device | Workload | Adaptive fresh | Adaptive optimizer | Adaptive steady | Adaptive target | Fine fixed fresh vs manual fine |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU | Expanding heat | 1.031 | 2.012 | 2.026 | 1.002 | 1.003 |
| Apple CPU | Narrow forcing | 1.038 | 1.888 | 2.104 | 1.011 | 1.003 |
| Apple CPU-XLA | Expanding heat | 1.180 | 1.364 | 1.306 | 1.152 | 1.011 |
| Apple CPU-XLA | Narrow forcing | 1.190 | 1.618 | 2.486 | 1.142 | 0.964 |
| Metal | Expanding heat | 1.914 | 7.255 | 0.236 | 2.094 | 0.505 |
| Metal | Narrow forcing | 1.478 | 15.563 | 47.308 | 1.064 | 1.001 |
| Linux CPU | Expanding heat | 1.004 | 1.944 | 1.947 | 1.066 | 0.994 |
| Linux CPU | Narrow forcing | 0.999 | 2.075 | 2.335 | 1.082 | 1.073 |
| NVIDIA CUDA MLX | Expanding heat | 1.035 | 1.019 | 0.845 | 1.028 | 1.053 |
| NVIDIA CUDA MLX | Narrow forcing | 1.232 | 1.551 | 9.339 | 1.065 | 0.938 |

Adaptive quadrature passed the narrow-forcing field and loss targets on all five routes. The compact fixed rule missed all 15 seed and route combinations at both clocks, with about 7.34% field error against a 0.8% limit. All three finer or adaptive methods had a median final common loss of about 0.02103318. Adaptive relative field error was about 0.00173% on the Apple and Linux CPU routes, 0.00808% on Metal, and 0.0548% on CUDA MLX. The fine fixed rules were about 0.0154% across routes and reached the target at 5 iterations versus 15 for adaptive.

On Apple, adaptive used more fresh time than the fastest eligible fixed rule in both workloads. Linux CPU was within 0.4% on both. On CUDA MLX, adaptive used 3.5% more fresh time on heat and 23.2% more on narrow forcing. The moving heat fit on Metal was 76.4% faster per steady iteration and took 91.4% more fresh time. The first iteration after an objective bind contributes to the much larger full optimizer clock. The built-in fine rule used 49.5% less fresh time than the dev28 hand-mapped rule on that heat fit, with steady iteration time within 0.4%. This replay measures NeXDE and its independently constructed numerical controls. [Direct timings and losses for seven released libraries](../published-cpu-dev28.md)

## All methods

Times, field errors, losses, node counts, and memory are medians across three trials. Fresh, optimizer, steady, loss, and memory come from the 40-iteration runs. Accepted line-search steps are shown separately and can differ when a run reaches a stationary point. Target time comes from its own run. The compact narrow-forcing runs reached the budget cap and missed both independent criteria. Each route records host RSS. Metal and CUDA MLX also record peak device allocation.

| Device | Workload | Method | Fresh s | Optimizer s | Steady ms/iter | Target s / iterations | Common loss | Relative L2 | Nodes | Accepted | Host / device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | Expanding heat | Adaptive | 0.3944 | 0.013205 | 0.3246 | 0.3789 / 10 | 1.31650319e-33 | 3.039e-16 | 100 | 23 | 52.1 |
| CPU | Expanding heat | Compact fixed | 0.3835 | 0.0065633 | 0.1602 | 0.3778 / 10 | 1.24765519e-33 | 3.039e-16 | 90 | 14 | 51.5 |
| CPU | Expanding heat | Fine fixed | 0.3946 | 0.015644 | 0.3898 | 0.3809 / 10 | 9.6110106e-34 | 3.039e-16 | 3456 | 16 | 52.7 |
| CPU | Expanding heat | Manual fine (dev28) | 0.3927 | 0.01557 | 0.3878 | 0.3804 / 10 | 9.60832856e-34 | 3.039e-16 | 3456 | 16 | 53.1 |
| CPU | Narrow forcing | Adaptive | 0.3958 | 0.00075084 | 0.01397 | 0.3838 / 15 | 0.0210331849 | 1.727e-05 | 450 | 10 | 52.1 |
| CPU | Narrow forcing | Compact fixed | 0.3804 | 0.00038787 | 0.00658 | Miss (40) | 0.0210380089 | 0.07343 | 120 | 5 | 51.8 |
| CPU | Narrow forcing | Fine fixed | 0.3824 | 0.00039829 | 0.006663 | 0.3814 / 5 | 0.0210331849 | 0.0001539 | 388 | 5 | 52.0 |
| CPU | Narrow forcing | Manual fine (dev28) | 0.3812 | 0.00040354 | 0.006747 | 0.3796 / 5 | 0.0210331849 | 0.0001539 | 388 | 5 | 51.9 |
| CPU-XLA | Expanding heat | Adaptive | 2.9433 | 0.33878 | 2.346 | 2.8545 / 10 | 9.45761114e-34 | 3.039e-16 | 100 | 22 | 426.7 |
| CPU-XLA | Expanding heat | Compact fixed | 2.6028 | 0.25086 | 1.798 | 2.5992 / 10 | 9.18221273e-34 | 3.039e-16 | 90 | 14 | 396.1 |
| CPU-XLA | Expanding heat | Fine fixed | 2.5216 | 0.26359 | 2.023 | 2.4939 / 10 | 1.06446344e-33 | 3.039e-16 | 3456 | 16 | 390.6 |
| CPU-XLA | Expanding heat | Manual fine (dev28) | 2.4950 | 0.25724 | 2.026 | 2.4772 / 10 | 1.05921998e-33 | 3.039e-16 | 3456 | 16 | 388.5 |
| CPU-XLA | Narrow forcing | Adaptive | 2.4743 | 0.31929 | 3.452 | 2.1874 / 15 | 0.0210331849 | 1.727e-05 | 450 | 40 | 338.1 |
| CPU-XLA | Narrow forcing | Compact fixed | 2.0099 | 0.27774 | 3.811 | Miss (40) | 0.0210380089 | 0.07343 | 120 | 40 | 301.2 |
| CPU-XLA | Narrow forcing | Fine fixed | 1.9543 | 0.18356 | 1.389 | 1.9152 / 5 | 0.0210331849 | 0.0001539 | 388 | 5 | 301.0 |
| CPU-XLA | Narrow forcing | Manual fine (dev28) | 2.0715 | 0.24016 | 2.857 | 1.9135 / 5 | 0.0210331849 | 0.0001539 | 388 | 40 | 301.3 |
| Metal | Expanding heat | Adaptive | 0.9410 | 0.51316 | 0.3814 | 0.9287 / 10 | 5.56012733e-15 | 1.355e-07 | 100 | 12 | 76.9 / 0.302 |
| Metal | Expanding heat | Compact fixed | 0.4912 | 0.071533 | 1.507 | 0.4442 / 10 | 4.08176509e-15 | 1.291e-07 | 90 | 12 | 76.3 / 0.354 |
| Metal | Expanding heat | Fine fixed | 0.4922 | 0.070531 | 1.478 | 0.4469 / 10 | 2.28348303e-15 | 1.279e-07 | 3456 | 13 | 76.7 / 0.949 |
| Metal | Expanding heat | Manual fine (dev28) | 0.9809 | 0.55384 | 1.719 | 0.9207 / 10 | 2.2806933e-15 | 1.279e-07 | 3456 | 13 | 76.8 / 0.949 |
| Metal | Narrow forcing | Adaptive | 0.6373 | 0.16896 | 4.208 | 0.4575 / 15 | 0.0210331849 | 8.079e-05 | 450 | 34 | 73.8 / 0.168 |
| Metal | Narrow forcing | Compact fixed | 0.4349 | 0.011036 | 0.09021 | Miss (40) | 0.0210380095 | 0.07344 | 120 | 4 | 72.9 / 0.132 |
| Metal | Narrow forcing | Fine fixed | 0.4320 | 0.011014 | 0.09039 | 0.4299 / 5 | 0.0210331849 | 0.0001534 | 388 | 4 | 72.9 / 0.142 |
| Metal | Narrow forcing | Manual fine (dev28) | 0.4314 | 0.011032 | 0.09133 | 0.4305 / 5 | 0.0210331849 | 0.0001534 | 388 | 4 | 73.0 / 0.142 |
| Linux CPU | Expanding heat | Adaptive | 0.5684 | 0.019687 | 0.4818 | 0.5643 / 10 | 1.62540227e-34 | 3.046e-16 | 100 | 22 | 48.4 |
| Linux CPU | Expanding heat | Compact fixed | 0.6252 | 0.01033 | 0.2526 | 0.5416 / 10 | 9.59925246e-34 | 3.046e-16 | 90 | 14 | 47.8 |
| Linux CPU | Expanding heat | Fine fixed | 0.6038 | 0.026105 | 0.6531 | 0.5430 / 10 | 1.01609628e-33 | 3.046e-16 | 3456 | 16 | 47.8 |
| Linux CPU | Expanding heat | Manual fine (dev28) | 0.5754 | 0.02531 | 0.6317 | 0.5707 / 10 | 9.53572045e-34 | 3.046e-16 | 3456 | 16 | 48.2 |
| Linux CPU | Narrow forcing | Adaptive | 0.5663 | 0.0012238 | 0.02275 | 0.5758 / 15 | 0.0210331849 | 1.727e-05 | 450 | 10 | 49.3 |
| Linux CPU | Narrow forcing | Compact fixed | 0.5802 | 0.0006123 | 0.01018 | Miss (40) | 0.0210380089 | 0.07343 | 120 | 5 | 48.7 |
| Linux CPU | Narrow forcing | Fine fixed | 0.6086 | 0.00058879 | 0.009793 | 0.5532 / 5 | 0.0210331849 | 0.0001539 | 388 | 5 | 49.0 |
| Linux CPU | Narrow forcing | Manual fine (dev28) | 0.5670 | 0.00062553 | 0.01017 | 0.5479 / 5 | 0.0210331849 | 0.0001539 | 388 | 5 | 47.9 |
| NVIDIA CUDA MLX | Expanding heat | Adaptive | 1.1200 | 0.32467 | 1.567 | 1.0413 / 10 | 5.45721609e-15 | 1.347e-07 | 100 | 11 | 881.2 / 0.517 |
| NVIDIA CUDA MLX | Expanding heat | Compact fixed | 1.1152 | 0.34376 | 1.911 | 1.1224 / 10 | 3.69599844e-15 | 1.288e-07 | 90 | 13 | 881.4 / 0.569 |
| NVIDIA CUDA MLX | Expanding heat | Fine fixed | 1.1132 | 0.32445 | 1.891 | 1.0624 / 10 | 2.36096768e-15 | 1.28e-07 | 3456 | 12 | 881.9 / 1.049 |
| NVIDIA CUDA MLX | Expanding heat | Manual fine (dev28) | 1.0822 | 0.33056 | 1.884 | 1.0353 / 10 | 2.24671761e-15 | 1.279e-07 | 3456 | 12 | 882.2 / 0.971 |
| NVIDIA CUDA MLX | Narrow forcing | Adaptive | 1.1082 | 0.2427 | 2.859 | 0.9860 / 15 | 0.0210331851 | 0.0005484 | 450 | 34 | 756.1 / 0.235 |
| NVIDIA CUDA MLX | Narrow forcing | Compact fixed | 0.9346 | 0.14611 | 0.3434 | Miss (40) | 0.0210380095 | 0.07344 | 120 | 4 | 756.0 / 0.114 |
| NVIDIA CUDA MLX | Narrow forcing | Fine fixed | 0.9716 | 0.18399 | 0.3819 | 0.9548 / 5 | 0.0210331849 | 0.0001535 | 388 | 4 | 756.2 / 0.129 |
| NVIDIA CUDA MLX | Narrow forcing | Manual fine (dev28) | 0.9948 | 0.18079 | 0.309 | 0.9677 / 5 | 0.0210331849 | 0.0001535 | 388 | 4 | 755.8 / 0.199 |

[Apple CPU trials](cpu.jsonl) · [CPU-XLA trials](cpu-xla.jsonl) · [Metal trials](metal.jsonl) · [Linux CPU trials](linux-cpu.jsonl) · [CUDA MLX trials](cuda-mlx.jsonl) · [Checksums](SHA256SUMS)

## Installed verification

The wheel and source archive installed cleanly. The full installed test suite passed 474 tests with 109 skips. The moving heat example passed on CPU and CPU-XLA in float64 and on Metal and MPS in float32. Two-worker CPU and Metal runs produced predictions identical to their respective serial runs. The wheel also passed the movement workflow through the CLI and MCP, and preserved checkpoint loading from pinnrun 0.1.6, pinnfit 0.6.0, and a dev28 curved fit. The installed Linux wheel also passed the moving heat example on CPU and CPU-XLA in float64 and on CUDA PyTorch, CUDA MLX, and CUDA XLA in float32. The Linux test run passed 14 tests with two Apple-specific skips. CPU and CUDA MLX two-worker predictions matched serial exactly. [Package and device verification](verification.json)

## Reproduce

Install the two wheels in separate environments with the dependency versions in the raw metadata. CUDA MLX accepts the same driver with `--device cuda-mlx` and a single visible NVIDIA device.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MLX_ENABLE_TF32=0 JAX_ENABLE_COMPILATION_CACHE=false
for route in cpu cpu-xla metal; do
  "$NEXDE_DEV29_PYTHON" benchmarks/moving-quadrature/replay.py --device "$route" \
    --wheel "$NEXDE_DEV29_WHEEL" --baseline-python "$NEXDE_DEV28_PYTHON" \
    --baseline-wheel "$NEXDE_DEV28_WHEEL" > "$route.jsonl"
done
python benchmarks/moving-quadrature/summarize.py cpu.jsonl cpu-xla.jsonl metal.jsonl
```

On Linux, point the same variables to the Linux wheels and environments. The GPU selector is the index or UUID of the authorized physical device.

```sh
export CUDA_VISIBLE_DEVICES="$NEXDE_CUDA_DEVICE" NVIDIA_TF32_OVERRIDE=0 CUDA_CACHE_DISABLE=1
"$NEXDE_DEV29_PYTHON" benchmarks/moving-quadrature/replay.py --device cuda-mlx \
  --wheel "$NEXDE_DEV29_WHEEL" --baseline-python "$NEXDE_DEV28_PYTHON" \
  --baseline-wheel "$NEXDE_DEV28_WHEEL" > cuda-mlx.jsonl
"$NEXDE_DEV29_PYTHON" benchmarks/moving-quadrature/verify.py --wheel "$NEXDE_DEV29_WHEEL" \
  --device cpu --device cpu-xla --device cuda --device cuda-mlx --device cuda-xla \
  --repeat-device cpu --repeat-device cuda-mlx
```
