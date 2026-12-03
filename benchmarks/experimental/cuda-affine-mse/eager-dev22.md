# The public eager CUDA route

With `device="cuda-mlx"` and `compile=False`, dense Adam fits use eager MLX array operations for model derivatives. Eligible fixed affine residuals reuse the packaged CUDA kernel for the weighted mean-square loss and its adjoint. The fit queues short groups of Adam updates and synchronizes when reporting loss. Both modes keep the existing model, equations, sampling, and optimizer state format. [Python example](../../../docs/python.md#choose-cuda-compilation) · [CUDA tests](../../../tests/test_cuda_affine_mse.py)

## Poisson accuracy check

A development draft also loaded the packaged tanh derivative kernels in eager mode. Seed 27 of the public Poisson example finished at a held-out relative error of 2.2211%, above its 2% target. Switching off the affine-residual kernel or running updates sequentially reproduced the same miss. Using MLX array operations for activation derivatives recovered the previous eager trajectory while retaining affine-residual fusion. The corrected installed wheel matched both seeds from dev21 eager to the reported precision in serial and two-worker CUDA fits.

| Implementation | Seed 19 held-out L2 | Seed 27 held-out L2 | Seed 27 final loss |
|---|---:|---:|---:|
| Installed dev21 eager | 0.00053145 | 0.00023801 | 0.00082635 |
| Initial native-activation draft | 0.00135430 | 0.02221125 | 0.00697218 |
| Corrected installed dev22 eager | 0.00053145 | 0.00023801 | 0.00082635 |

The compiled dev21 and dev22 paths gave identical losses and validation in the same public CLI check. [CUDA ablations](../../data/cuda-eager-dev22/poisson-route-diagnosis.jsonl) · [Installation checks and wheel hashes](../../data/cuda-eager-dev22/verification.json)

## Cold-cache Adam replay

The development screen uses seven representative workloads and two separate seeds. Each arm starts in a fresh process with an empty MLX PTX cache and CUDA driver caching off. Every fit uses the same points, initialization, float32 precision, and independent validation. The cases keep their original Adam schedule. Inverse diffusion uses the staged schedule, with 200 Adam updates followed by 20 compiled readout updates in all three arms. The development criteria require every final and target comparison to match accuracy, at least 15% lower median target time and at least 5% lower fresh time than the dev21 graph route, and at least 5% lower warm fit time than dev21 eager.

The 42-run screen passed its development criteria. Relative to the dev21 graph route, the corrected eager path used 59.5% less fresh time and 70.3% less time to target at the median. Relative to dev21 eager, it used 17.2% less warm fit time. [All runs](../../data/cuda-eager-dev22/eager-development.jsonl)

Each row gives a median over matched seeds. Ratios below one favor dev22 eager. The inverse warm clock removes the first block from both optimizer phases.

| Case | Reference | Matched final and target | Fresh ratio | Warm ratio | Target ratio |
|---|---|---:|---:|---:|---:|
| poisson1d | dev21-graph | 2/2 | 0.393 | 3.717 | 0.237 |
| poisson1d | dev21-eager | 2/2 | 0.968 | 0.931 | 0.994 |
| heat1d-4096 | dev21-graph | 2/2 | 0.405 | 3.628 | 0.262 |
| heat1d-4096 | dev21-eager | 2/2 | 0.846 | 0.741 | 0.928 |
| poisson2d-8192 | dev21-graph | 2/2 | 0.455 | 4.185 | 0.294 |
| poisson2d-8192 | dev21-eager | 2/2 | 0.830 | 0.721 | 0.929 |
| clamped-beam | dev21-graph | 2/2 | 0.775 | 8.873 | 0.347 |
| clamped-beam | dev21-eager | 2/2 | 0.885 | 0.828 | 0.981 |
| index1-dae | dev21-graph | 2/2 | 0.485 | 3.505 | 0.362 |
| index1-dae | dev21-eager | 2/2 | 0.857 | 0.666 | 0.957 |
| inverse-diffusion | dev21-graph | 2/2 | 0.386 | 2.184 | 0.386 |
| inverse-diffusion | dev21-eager | 2/2 | 1.003 | 1.042 | 1.003 |
| caputo | dev21-graph | 2/2 | 0.228 | 3.143 | 0.146 |
| caputo | dev21-eager | 2/2 | 0.987 | 0.954 | 1.009 |

Each value below gives dev21 graph, dev21 eager, and dev22 eager in that order.

| Case | Final common loss | Independent field relative L2 | Peak allocated GPU MiB |
|---|---:|---:|---:|
| poisson1d | 0.00084023 / 0.00084004 / 0.00084004 | 0.0001175 / 0.0001176 / 0.0001176 | 22.2 / 13.7 / 14.5 |
| heat1d-4096 | 0.0046741 / 0.0046775 / 0.0046747 | 0.01013 / 0.01012 / 0.01012 | 89.1 / 77.8 / 79.8 |
| poisson2d-8192 | 0.016464 / 0.016557 / 0.016557 | 0.01053 / 0.01056 / 0.01056 | 311.9 / 160.5 / 395.1 |
| clamped-beam | 1.991e-05 / 1.991e-05 / 1.991e-05 | 0.0005732 / 0.0005732 / 0.0005732 | 36.9 / 30.6 / 35.6 |
| index1-dae | 3.8357e-05 / 3.8356e-05 / 3.8356e-05 | 0.004911 / 0.004911 / 0.004911 | 23.9 / 8.6 / 10.2 |
| inverse-diffusion | 1.2905e-08 / 1.4003e-08 / 1.4003e-08 | 1.844e-05 / 1.723e-05 / 1.723e-05 | 15.4 / 13.7 / 12.4 |
| caputo | 8.8116e-06 / 8.8116e-06 / 8.8116e-06 | 0.002886 / 0.002886 / 0.002886 | 25.0 / 15.6 / 16.8 |

The 8,192-point Poisson case is the clearest memory trade-off. Dev22 eager used 395.1 MiB of peak MLX allocation versus 160.5 MiB for dev21 eager. The recorded per-seed rows also include peak host RSS.

## Eager readout pilot

Both inverse cases used the corrected dev22 eager Adam stage for 200 updates. The pilot ran 20 readout updates with and without graph compilation and kept the objective, initialization, and held-out criteria. Eager readout used 66.2% less median time to target than the staged compiled-readout arm. Once both phases were warm, eager readout used 22.4% more time at the median. Each case used one development seed, 106879.

| Case | Readout mode | Fresh s | Target s | Warm s | Final loss | Held-out field L2 | Relative coefficient error |
|---|---|---:|---:|---:|---:|---:|---:|
| Inverse diffusion | Compiled | 12.236 | 12.228 | 0.363 | 1.089e-9 | 1.033e-5 | 1.156e-5 |
| Inverse diffusion | Eager | 4.063 | 4.062 | 0.401 | 1.017e-9 | 8.948e-6 | 7.391e-6 |
| Inverse field | Compiled | 12.237 | 12.230 | 0.402 | 3.998e-13 | 1.535e-7 | 4.172e-7 |
| Inverse field | Eager | 4.205 | 4.203 | 0.540 | 4.681e-13 | 1.633e-7 | 3.576e-7 |

The warm column removes the first synchronized block of each stage. Fresh and target time include both phase starts. The cold result compares the two NeXDE schedules. [Readout raw runs](../../data/cuda-eager-dev22/readout-pilot.jsonl) · [External dev21 replay](strict-cold-dev21.md)

## Reproduce

Use the recorded CUDA runtime and Python versions, one selected NVIDIA GPU, and absolute paths to the installed dev21 and dev22 interpreters and wheels. Keep the scoped development seeds separate from the frozen representative suite. [Driver](eager_screen.py) · [Input and output hashes](../../data/cuda-eager-dev22/SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export CUDA_HOME="/usr/local/cuda-13.0"
driver=benchmarks/experimental/cuda-affine-mse/eager_screen.py
"$DEV22_PYTHON" "$driver" --reference "$DEV21_PYTHON" "$DEV21_WHEEL" \
  --candidate "$DEV22_PYTHON" "$DEV22_WHEEL" > eager-development.jsonl
"$DEV22_PYTHON" "$driver" --reference "$DEV21_PYTHON" "$DEV21_WHEEL" \
  --candidate "$DEV22_PYTHON" "$DEV22_WHEEL" --readout-pilot > readout-pilot.jsonl
```
