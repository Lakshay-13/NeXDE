# Warm fit experiments on Apple CPU and Metal

Fixed affine residual binding, wider readouts, and a smaller optimizer loop were tested around the installed 0.9.4.dev23 solver. One custom Metal kernel reduced warm fit time for the fourth-order beam by 32.1%. It took 28.7% more total time to the same held-out target. The existing route reached the target sooner on each of the four workloads in the Metal kernel screen. These variants remain experiments.

## Workloads and checks

The two development screens used seeds 107091 and 107123 on an Apple M3 Max. Each trial started a fresh process with the same network, training rows, objective, and 1,500 Adam updates as its pair. Apple CPU used float64. Metal used float32. The independent field check ran every 100 updates. Fresh time includes startup, setup, compilation, fitting, and validation. Warm time excludes the first synchronized block. Time to target includes work through the first passing independent check. Each NeXDE prototype matched the installed solver’s initial loss, gradient, and final field accuracy on every tested case. The 49 runs include one error from compiled MLX autodiff on the beam. [Workloads and thresholds](../../target_suite.json) · [Screen records](cpu.jsonl) · [Metal records](metal-focus.jsonl)

## Apple CPU

The table divides each prototype’s time by the installed CPU-XLA time. Hoisting the affine residual barely changed warm time. A wider readout computed inactive derivative slots and made large Poisson and heat fits slower. Packing the active products across groups also took longer on those cases. Moving the last loss evaluation outside the loop compiled a second graph and increased fresh time. [First screen](cpu.jsonl) · [Packed readout and JAX JVP](cpu-focus.jsonl)

| Case | Change | Fresh ratio | Warm ratio | Target ratio |
|---|---|---:|---:|---:|
| Poisson, 4,096 points | Bind fixed affine residual | 0.995 | 1.003 | 0.990 |
| Poisson, 4,096 points | Compute all readout slots | 1.277 | 1.415 | 1.237 |
| Poisson, 4,096 points | Shorten the optimizer state | 1.140 | 1.064 | 1.163 |
| Poisson, 4,096 points | Pack active readout products | 1.040 | 1.072 | 1.016 |
| Poisson, 8,192 points | Pack active readout products | 1.076 | 1.099 | 1.055 |
| Heat, 8,192 points | Bind fixed affine residual | 1.001 | 1.001 | 1.006 |
| Heat, 8,192 points | Compute all readout slots | 1.204 | 1.252 | 1.154 |
| Heat, 8,192 points | Shorten the optimizer state | 1.060 | 1.004 | 1.158 |
| Heat, 8,192 points | Pack active readout products | 1.061 | 1.071 | 1.051 |
| Clamped beam | Bind fixed affine residual | 1.012 | 1.004 | 1.022 |
| Clamped beam | Compute all readout slots | 0.999 | 0.988 | 1.011 |
| Clamped beam | Shorten the optimizer state | 1.090 | 0.991 | 1.186 |
| Clamped beam | Pack active readout products | 1.019 | 0.994 | 1.042 |

Compiled JAX JVP was the faster external CPU control on the nearby Apple CPU replay, so the second screen ran it on all four cases. The installed CPU-XLA path used 18.3–49.1% less fresh time than JAX JVP in these four trials. In the table, each pair lists NeXDE and JAX JVP. This development screen uses one seed per case. [Earlier three-seed CPU comparison with JAX and PINNx](../../development.md#installed-dev9-large-cpu-and-metal-replays)

| Case | Fresh s | Warm s | Target s | Final loss | Held-out relative L2 | Peak host MiB |
|---|---:|---:|---:|---:|---:|---:|
| Poisson, 4,096 points | 2.877 / 3.637 | 1.923 / 2.470 | 1.680 / 2.091 | 0.010366 / 0.010366 | 0.006194 / 0.006194 | 305.6 / 323.5 |
| Poisson, 8,192 points | 4.564 / 6.032 | 3.543 / 4.764 | 2.357 / 3.059 | 0.011685 / 0.011685 | 0.007724 / 0.007724 | 326.5 / 360.4 |
| Heat, 8,192 points | 4.120 / 5.045 | 3.123 / 3.856 | 1.737 / 2.086 | 0.004882 / 0.004875 | 0.010992 / 0.010982 | 317.8 / 343.2 |
| Clamped beam | 2.257 / 4.433 | 1.110 / 2.828 | 1.168 / 1.692 | 0.00004749 / 0.00004749 | 0.0007442 / 0.0007442 | 292.6 / 340.1 |

## Apple Metal

The Metal prototype evaluates the fixed affine mean-square term and its adjoint in one custom kernel, then reduces the per-point losses. It reuses the CUDA solver’s host binding. A first experiment used MLX array operations on the same tables. It increased fresh time by 35.3% on Poisson and 54.3% on the beam. The custom kernel reduced warm time on the beam and oscillator. Setup and first-use costs raised time to target, and peak device memory grew on all four cases. [MLX array records](metal.jsonl) · [Metal kernel and external controls](metal-focus.jsonl) · [MLX custom kernel API](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)

Each pair lists installed NeXDE and the Metal kernel trial. All external times, training losses, and errors are in the raw records. The compiled MLX autodiff beam trial failed when the fused primitive exhausted the Metal argument buffers. Compiled MLX differentiation of analytic jets completed that case in 1.622 s fresh, 1.401 s warm, and 0.256 s to target with a final loss of `1.2384e-5`.

| Case | Fresh s | Warm s | Target s | Final loss | Held-out relative L2 | Peak device MiB |
|---|---:|---:|---:|---:|---:|---:|
| Poisson, 4,096 points | 1.004 / 1.257 | 0.820 / 0.817 | 0.431 / 0.686 | 0.008703 / 0.008703 | 0.006593 / 0.006593 | 211.7 / 259.9 |
| Heat, 8,192 points | 1.470 / 1.559 | 1.275 / 1.287 | 0.318 / 0.395 | 0.004041 / 0.004017 | 0.009270 / 0.009233 | 370.1 / 425.0 |
| Clamped beam | 0.547 / 0.477 | 0.381 / 0.258 | 0.167 / 0.215 | 0.00001238 / 0.00001238 | 0.00038964 / 0.00038965 | 69.9 / 85.3 |
| Damped oscillator | 0.615 / 0.803 | 0.444 / 0.378 | 0.268 / 0.513 | 0.0001994 / 0.0001994 | 0.002265 / 0.002266 | 26.9 / 37.2 |

## Reproduce

Install the recorded 0.9.4.dev23 Apple wheel in a clean environment with JAX 0.10.2, MLX 0.32.5, and NumPy 2.4.6. The rotated trial order, measured versions, wheel hash, and exact output are in the JSONL records. The focus screen exits with status 1 when an arm fails and records the failure. [Source and record hashes](SHA256SUMS)

```sh
trial=benchmarks/experimental/apple-warm-fit
shasum -a 256 -c "$trial/SHA256SUMS"
export PYTHONPATH="$PWD/benchmarks"
export JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$trial/warm_probe.py" --device cpu --wheel "$NEXDE_WHEEL" > cpu-replay.jsonl
python "$trial/warm_probe.py" --device metal --wheel "$NEXDE_WHEEL" > metal-replay.jsonl
python "$trial/focus_probe.py" --device cpu --wheel "$NEXDE_WHEEL" > cpu-focus-replay.jsonl
python "$trial/focus_probe.py" --device metal --wheel "$NEXDE_WHEEL" > metal-focus-replay.jsonl
```
