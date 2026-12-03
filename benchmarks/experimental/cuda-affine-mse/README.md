# CUDA affine residuals and cold compilation

The CUDA experiment binds the fixed coefficients of a pointwise affine mean-square residual once. One kernel evaluates the residual and its adjoint for every collocation point, including the linear action of a hard boundary transform. A block reduction produces the loss. The forward network, derivative plan, Adam updates, points, precision, and held-out checks use the existing benchmark. The regular CUDA solver handles nonlinear residuals, coupled quadrature rows, and trainable physical coefficients. [Representative workload protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

## Cache policy

MLX 0.32.5 stores generated CUDA PTX in a separate disk cache. `CUDA_CACHE_DISABLE=1` disables the NVIDIA driver cache. For the cold-cache replay, each child also received an empty directory through `MLX_PTX_CACHE_DIR`. The worker verified the directory was empty and counted generated PTX files after the timed fit. Fresh time includes the actual compilation in that process. Warm fit keeps the existing process and synchronization rules. The earlier fresh-process replays used the existing MLX disk cache. [Pinned MLX cache implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/cuda/jit_module.cpp#L109-L135)

## Development replay

The predeclared screen used the 13 representative workloads, three separate development seeds, the identical Adam or staged inverse schedule, and the installed 0.9.4.dev20 wheel. Each pair shared the RTX PRO 5000 Blackwell, float32, direct CUDA launches, and the same points and objective. The experiment switches the loss and adjoint used by the wheel’s ordinary trainer. The pilot also tested equivalent MLX array operations and a Blackwell-specific cubin. The portable PTX was selected before the 39-pair development run. [Screen driver](screen.py)

The development gate required every final and target comparison to match accuracy, a median fresh-time ratio at most 1.00, a warm ratio at most 1.05, and a time-to-target ratio at most 0.94. Seed order rotates which arm starts first. The full logs retain initial loss and gradient differences, peak host and device memory, final common loss, and independent field and coefficient errors.

All **39 pairs** passed the final accuracy and common-target checks. The prototype used **46.2% less fresh time**, **17.3% less warm fit time**, and **47.2% less time to target** at the median of paired ratios against the installed dev20 solver. The largest initial loss and gradient differences were below 1.0 × 10⁻⁷ and 6.3 × 10⁻⁸. The median number of generated MLX PTX files fell from ten to five. Median peak device allocation across runs rose from 24.4 to 32.7 MiB, and both arms used about 1.1 GiB of peak host memory. [All 78 runs](../../data/cuda-affine-mse-dev21/affine-dev-cold.jsonl)

Each timing cell gives the reference and prototype medians in seconds. The target ratio is the median of per-seed prototype/reference ratios. The cold launch used an RTX PRO 5000 Blackwell with driver 580.95.05. NVIDIA TF32 was disabled.

| Workload | Kernel groups | Fresh s | Warm fit s | Time to target s | Target ratio |
|---|---:|---:|---:|---:|---:|
| poisson1d | 2 | 14.065 / 10.419 | 0.603 / 0.550 | 13.533 / 9.954 | 0.744 |
| poisson2d-4096 | 2 | 17.967 / 10.418 | 0.727 / 0.598 | 17.528 / 9.986 | 0.575 |
| poisson2d-8192 | 2 | 17.862 / 10.533 | 0.725 / 0.639 | 17.349 / 10.060 | 0.581 |
| heat1d-4096 | 2 | 19.760 / 10.467 | 0.677 / 0.592 | 19.240 / 10.001 | 0.520 |
| heat1d-8192 | 2 | 19.759 / 10.556 | 0.718 / 0.602 | 19.198 / 10.045 | 0.523 |
| inverse-diffusion | 0 | 31.868 / 31.781 | 9.919 / 9.935 | 31.867 / 31.780 | 0.999 |
| damped-oscillator | 2 | 28.482 / 10.383 | 0.707 / 0.493 | 27.920 / 10.003 | 0.358 |
| clamped-beam | 1 | 21.577 / 7.055 | 0.510 / 0.341 | 21.073 / 6.700 | 0.318 |
| caputo | 0 | 15.604 / 15.592 | 0.438 / 0.421 | 15.203 / 15.240 | 1.000 |
| condition-bundle | 1 | 19.612 / 6.972 | 0.488 / 0.362 | 19.165 / 6.643 | 0.347 |
| spherical-shell | 2 | 45.736 / 10.616 | 1.237 / 0.653 | 44.496 / 10.058 | 0.227 |
| inverse-field | 0 | 40.799 / 40.700 | 9.976 / 9.977 | 40.798 / 40.699 | 0.999 |
| index1-dae | 1 | 23.070 / 7.014 | 0.592 / 0.341 | 22.584 / 6.724 | 0.299 |

The inverse diffusion, inverse coefficient field, and Caputo terms used the ordinary residual evaluator. Some of those paired runs were slower. The largest memory increase occurs on 8,192-point Poisson, where storing the residual coefficients and intermediate gradients grows the GPU allocation.

| Workload | Final common loss | Held-out field relative L2 | Peak host RSS MiB | Peak device allocation MiB |
|---|---:|---:|---:|---:|
| poisson1d | 0.0002591 / 0.0002591 | 9.161e-05 / 9.161e-05 | 1150.5 / 1131.6 | 17.0 / 21.4 |
| poisson2d-4096 | 0.01683 / 0.01683 | 0.008442 / 0.008442 | 1156.4 / 1150.0 | 90.5 / 112.0 |
| poisson2d-8192 | 0.02001 / 0.02001 | 0.00894 / 0.00894 | 1157.0 / 1151.3 | 227.4 / 340.5 |
| heat1d-4096 | 0.005102 / 0.0051 | 0.01214 / 0.01214 | 1179.2 / 1149.5 | 73.7 / 87.6 |
| heat1d-8192 | 0.005215 / 0.005394 | 0.0113 / 0.0113 | 1179.9 / 1150.5 | 176.2 / 213.9 |
| inverse-diffusion | 4.895e-09 / 4.895e-09 | 1.351e-05 / 1.351e-05 | 1482.1 / 1512.5 | 17.1 / 16.0 |
| damped-oscillator | 0.0001707 / 0.0001707 | 0.002074 / 0.002074 | 1154.1 / 1121.0 | 10.7 / 14.0 |
| clamped-beam | 2.809e-05 / 2.809e-05 | 0.0007339 / 0.0007339 | 1159.3 / 1109.8 | 25.5 / 32.9 |
| caputo | 5.627e-06 / 5.627e-06 | 0.00226 / 0.00226 | 1144.9 / 1145.6 | 26.2 / 25.4 |
| condition-bundle | 0.0004273 / 0.0004255 | 0.0107 / 0.0107 | 1129.4 / 1090.6 | 27.3 / 32.7 |
| spherical-shell | 0.00145 / 0.00145 | 0.007186 / 0.007186 | 1273.8 / 1190.7 | 21.3 / 36.5 |
| inverse-field | 1.118e-12 / 1.118e-12 | 1.252e-07 / 1.252e-07 | 1503.3 / 1503.8 | 22.5 / 22.5 |
| index1-dae | 2.482e-05 / 2.482e-05 | 0.004592 / 0.004592 | 1213.7 / 1093.9 | 11.4 / 18.2 |

## Pilot and reproducibility

The first prototype evaluated heat but failed to copy the hard-constraint operands for the beam and differential-algebraic cases. The corrected pilot passed all nine paired accuracy checks. With the pre-existing MLX disk cache, time-to-target ratios were 1.012 for the affine array path, 0.912 for PTX, and 0.879 for the Blackwell cubin. The portable PTX advanced to the cold-cache screen. [Corrected pilot logs](../../data/cuda-affine-mse-dev21/corrected-pilot.jsonl)

The prototype used the recorded CUDA 13.0 compiler and the original dev20 wheel. Regenerate its kernels beside the screen driver. The optional cubin is specific to compute capability 12.0. The packaged solver uses the separate CUDA 12.4 builder and tracks structurally active jet slots.

```sh
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export CUDA_HOME=/usr/local/cuda-13.0
suite="$PWD/benchmarks"
experiment="$suite/experimental/cuda-affine-mse"
"$CUDA_HOME/bin/nvcc" -ptx --fmad=false -arch=compute_75 -std=c++14 \
  "$experiment/affine_mse.cu" -o "$experiment/affine_mse.ptx"
PYTHONPATH="$suite" python "$experiment/screen.py" --wheel "$DEV20_WHEEL" \
  --candidate affine-ptx --cache isolated > affine-dev-cold.jsonl
python "$suite/build_cuda_affine_mse.py" "$NVRTC_LIBRARY" "$experiment/affine_masked.cu" \
  src/nexde/data/cuda_jets/nexde_affine_mse.ptx
```

## Installed wheel verification

The Linux dev21 wheel used the packaged CUDA 12.4 PTX on NVIDIA. The test compares the compiled objective with the ordinary residual graph on two coupled fields, nonuniform sample weights, hard boundary transforms, and first, second, and mixed derivatives. It also checks the trained fields and exercises the nonlinear fallback. The targeted Linux run recorded 17 passes and 4 skips. Serial and two-worker CLI fits both reached the Poisson target with identical per-seed validation. The installed macOS wheel recorded 419 passes and 94 skips. [Test](../../../tests/test_cuda_affine_mse.py) · [Wheel and source verification](../../data/cuda-affine-mse-dev21/verification.json)

The 39-pair score compares against the previous NeXDE solver. The four-case external replay measures the installed dev21 wheel and an eager-training experiment against released libraries and compiled controls. The dev17 representative report covers the full workload roster and its CUDA warm-fit and time-to-target misses. [Cold-cache external development results](strict-cold-dev21.md) · [Public eager route in dev22](eager-dev22.md) · [Frozen dev17 per-case results](../../representative-dev17-cuda.md)
