# Exact-count Adam updates on CUDA XLA

The installed dev35 preview uses the requested update count as the loop bound. Its correction table keeps a fixed shape, so a full block, a partial block, and a diagnostic gradient use one executable. The dev34 stock route checks whether to advance at every entry in the fixed-size scan. Both routes use the same residual, native gradients, and Adam equations. The benchmark also measures an experimental arm that enables XLA command buffers for the counted loop. [Solver](../../../src/nexde/solver.py) · [Matched driver](compare.py)

## Measured results

The RTX PRO 5000 Blackwell replay scheduled 64 trials across eight frozen workloads. Sixty-three completed exactly 1,500 observed Adam updates in full float32, using identical initialization, data, and learning-rate schedule within each pair. The compiled MLX AD arm reached its 160-second cold-process deadline on the clamped beam. The selected fresh and warm references passed the final loss and held-out accuracy gates in all eight pairs. At inverse-diffusion seed 80329, the public counted loop's diffusivity error was 63.7 ppm, the warm JAX arm's was 56.1 ppm, and compiled MLX AD's was 12.5 ppm. The paired diffusivity comparison against that MLX arm missed, while its common loss and field error passed. [All trials, loss, timing, and memory](screen.jsonl)

Compared with the installed dev34 route, the public counted loop used **19.5% less warm time** and 3.6% less fresh time at the paired median. The largest absolute final common-loss difference was 1.91%. Compared with the quickest external reference per clock, the public loop took 55.9% more fresh time and 4.4% more warm time. The experimental command-buffer arm used 8.7% less warm time than the quickest reference and took 51.6% more fresh time. Default compiled JAX led the warm control pool on every workload. JAX with autotuning disabled led fresh time on every workload.

| Workload | Warm s, dev34 / dev35 / JAX / capture | Fresh s, dev35 / JAX | Final common loss, dev35 / warm JAX |
|---|---:|---:|---:|
| 1D Poisson | 0.1298 / 0.1079 / 0.1009 / 0.0879 | 5.538 / 3.569 | 0.001063409 / 0.001062849 |
| Heat, 4,096 points | 0.1979 / 0.1646 / 0.1616 / 0.1542 | 7.083 / 4.470 | 0.003419374 / 0.003520411 |
| 2D Poisson, 8,192 points | 0.2411 / 0.2141 / 0.2866 / 0.2071 | 6.655 / 4.997 | 0.01129524 / 0.01165510 |
| Inverse diffusion | 0.1300 / 0.0918 / 0.1010 / 0.0813 | 5.655 / 3.610 | 0.002658895 / 0.002663060 |
| Clamped beam | 0.1321 / 0.0869 / 0.0794 / 0.0776 | 5.483 / 4.138 | 5.966043e-6 / 5.966044e-6 |
| Caputo equation | 0.1494 / 0.1188 / 0.0870 / 0.0991 | 5.971 / 3.619 | 2.084427e-5 / 2.084423e-5 |
| Condition bundle | 0.1465 / 0.1193 / 0.0874 / 0.1057 | 6.473 / 3.883 | 0.0006009508 / 0.0006009510 |
| Index-one DAE | 0.1184 / 0.0881 / 0.0919 / 0.0745 | 5.617 / 4.040 | 1.088273e-5 / 1.088274e-5 |

## Reproduce

Install the two pinned Linux wheels in separate Python environments and keep the dependency versions in the metadata. Use one idle NVIDIA GPU. The driver disables the JAX persistent compilation and CUDA driver caches and gives every MLX worker an empty PTX cache. The recorded timeout message uses shortened paths. The raw capture's SHA-256 before shortening paths was `6b5085eae30b2778a5be78eba3ff71a52dbc965677a492f9ea1023e3cf8a5b54`. [Checksums](SHA256SUMS) · [Accuracy protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export CUDA_HOME=/usr/local/cuda-13.0
export PYTHONPATH="benchmarks:benchmarks/experimental/cuda-xla-state"
python benchmarks/experimental/cuda-counted-loop/compare.py --wheel "$DEV35_WHEEL" \
  --reference-python "$DEV34_PYTHON" --reference-wheel "$DEV34_WHEEL" > screen.jsonl
```
