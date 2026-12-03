# Complex matrix residuals in NeXDE 0.9.4.dev16

The Python example fits a time-dependent complex isometry with a two-column Gram normalization and a fixed cross-sector linear map. Each network emits four real chart fields. NeXDE evaluates the matrix and its time derivative, then applies the batched residual and its pullback. An independent NumPy eigendecomposition of the Gram matrix provides the held-out reference. [Runnable ODE](../examples/structured_matrix_ode.py) · [Tensor API](../docs/python.md#fit-tensor-valued-outputs-and-residuals)

## Matched timing

The benchmark holds the four-output affine network, its initial weights, collocation points, objective, floating-point precision, and Adam updates fixed. It compares the tensor graph, a scalar expansion of the same equations, and independent compiled MLX and JAX implementations. The compiled controls use their native JVP and gradient transforms. The JAX control compiles and executes fixed 50-update blocks. [Replay driver](structured_matrix_benchmark.py) · [MLX JVP](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.jvp.html) · [JAX JVP](https://docs.jax.dev/en/latest/_autosummary/jax.jvp.html)

Each timing uses a fresh process and starts before launch. Warm fit excludes the first synchronized update block. Each arm checks the field on 129 independent points every 50 updates, and the target clock ends at the first relative L2 error of 0.0002 or less. Final qualification also checks the initial loss and gradients, the final loss, and the final field error. An independent development seed calibrated the fixed 1,300-update budget before the scored seeds ran. CPU uses float64. Metal and CUDA use full float32. [Frozen settings and raw records](data/structured-matrix-dev16/)

Absolute times, loss, and held-out field error show NeXDE / control. Ratios are paired medians, so they can differ from a quotient of the absolute medians. A ratio below one indicates a reduction for NeXDE.

| Device | Points | Control | Qualified | Fresh s | Warm s | Fresh / warm / target ratio | Final loss | Held-out relative L2 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Apple CPU | 128 | Scalar expansion | 3/3 | 0.703 / 2.176 | 0.590 / 2.003 | 0.323 / 0.295 / 0.379 | 1.80e−32 / 1.81e−32 | 2.31e−16 / 2.31e−16 |
| Apple CPU | 128 | Compiled JAX | 3/3 | 0.703 / 1.062 | 0.590 / 0.038 | 0.660 / 15.630 / 0.242 | 1.80e−32 / 1.81e−32 | 2.31e−16 / 2.31e−16 |
| Apple CPU | 1,024 | Scalar expansion | 3/3 | 1.127 / 3.291 | 0.998 / 3.072 | 0.343 / 0.324 / 0.384 | 2.55e−32 / 2.55e−32 | 2.37e−16 / 2.37e−16 |
| Apple CPU | 1,024 | Compiled JAX | 3/3 | 1.127 / 1.170 | 0.998 / 0.152 | 0.963 / 6.547 / 0.346 | 2.55e−32 / 2.54e−32 | 2.37e−16 / 2.35e−16 |
| Apple Metal | 128 | Compiled MLX | 3/3 | 6.058 / 6.673 | 0.864 / 0.620 | 1.096 / 1.402 / 1.062 | 9.61e−15 / 1.00e−14 | 4.30e−8 / 4.31e−8 |
| Apple Metal | 1,024 | Compiled MLX | 3/3 | 5.243 / 6.500 | 0.864 / 0.614 | 0.840 / 1.404 / 0.795 | 1.05e−14 / 1.29e−14 | 4.43e−8 / 4.63e−8 |
| NVIDIA CUDA | 128 | Compiled MLX | 3/3 | 2.435 / 2.057 | 1.383 / 0.951 | 1.188 / 1.464 / 1.090 | 1.04e−14 / 1.06e−14 | 4.37e−8 / 4.22e−8 |
| NVIDIA CUDA | 128 | Compiled JAX | 3/3 | 2.435 / 3.315 | 1.383 / 0.057 | 0.737 / 24.159 / 0.391 | 1.04e−14 / 1.07e−14 | 4.37e−8 / 4.21e−8 |
| NVIDIA CUDA | 1,024 | Compiled MLX | 3/3 | 2.526 / 1.885 | 1.383 / 0.926 | 1.266 / 1.494 / 1.219 | 1.29e−14 / 1.29e−14 | 4.69e−8 / 4.42e−8 |
| NVIDIA CUDA | 1,024 | Compiled JAX | 3/3 | 2.526 / 2.962 | 1.383 / 0.052 | 0.858 / 26.143 / 0.529 | 1.29e−14 / 1.05e−14 | 4.69e−8 / 4.17e−8 |

On Apple CPU the tensor graph used 65.7–67.7% less fresh time than the scalar expansion. Shared value and derivative expressions contribute once to the batched pullback. At 1,024 points on Metal, the tensor solver used 16.0% less fresh time and reached the target 20.5% sooner than the compiled MLX control. Its warm fit was 40.4% longer. When each CUDA pair chooses its fastest external control for each clock, the median fresh ratios are 1.188 and 1.268, and the target ratios are 1.090 and 1.219. Compiled JAX leads every CUDA warm pair. [Apple CPU raw runs](data/structured-matrix-dev16/apple-cpu.jsonl) · [Metal raw runs](data/structured-matrix-dev16/apple-metal.jsonl) · [CUDA raw runs](data/structured-matrix-dev16/cuda.jsonl)

The compiled scalar expansion reached Metal's kernel argument limit in all six trials. On CUDA its first 128-point diagnostic compiled and completed. The scalar fit took 152.35 s, with 149.49 s in the first update block. The tensor fit on the same seed took 3.98 s. That diagnostic ended after this pair. The separate scored CUDA replay retained the compiled MLX and JAX controls throughout. [Metal errors](data/structured-matrix-dev16/apple-metal.jsonl) · [CUDA scalar diagnostic](data/structured-matrix-dev16/cuda-scalar-diagnostic.jsonl)

## Eager Metal screening

Three additional 128-point pairs compared the installed compiled and eager tensor solvers. Both used Metal with the same model, data, precision, and targets. All three passed the initial and final numerical checks. Eager to compiled median time ratios were 2.964 for fresh fit, 3.394 for warm fit, and 2.275 to the target. The three fresh compiled fits ranged from 1.064 to 7.599 s. One eager fit was faster than its compiled pair on the full process clock. The eager route missed its predeclared 15% targets for both the fresh and target clocks. [Screen driver](structured_matrix_metal_screen.py) · [Per-seed timing and accuracy](data/structured-matrix-dev16/metal-eager-screen.jsonl)

## Installed compatibility

The dev17 wheel passed 415 tests on macOS and 444 on Linux. The matrix example passed on nine installed routes, with a largest independent field error below `1e-7`. The shaped readout check passed on those same routes. Two process workers matched serial predictions exactly on Apple and Linux CPU, Metal, and CUDA MLX. Two Apple CPU Ray workers also matched serial predictions exactly. The imported callback regression fails on the dev16 wheel and passes on dev17. [Device, repeat, and artifact verification](data/structured-matrix-dev16/verification.json)

On Windows with CPython 3.12, both multiprocessing and Ray imported the matrix callback from the caller's Python path and reproduced the serial predictions. Automatic two-worker Ray repeats also met the inverse-ODE target. The two-worker ragged mesh fit matched serial predictions exactly. [Windows workflow](https://github.com/Lakshay-13/NeXDE/actions/runs/47172414366) · [Artifact verification](data/structured-matrix-dev16/windows-dev17.json)

Eight paired scalar fits on the dev15 and dev17 wheels produced identical initial gradients, final losses, and held-out errors. The Apple CPU warm ratio was within 2.0% of unity for Poisson and large heat. Metal warm ratios were 0.998 for the beam and 1.006 for Caputo. Two dev17 Metal processes had slower first blocks, which raised the paired median fresh ratios to 1.912 and 1.466. A six-pair follow-up with new seeds put the fresh ratios at 1.030 and 1.003, and target ratios at 1.052 and 1.004. The replays retain all observations. MLX documents that the system can retain compiled Metal kernels across processes. [First scalar replay](data/structured-matrix-dev16/scalar-regression.jsonl) · [Metal follow-up](data/structured-matrix-dev16/scalar-metal-confirmation.jsonl) · [MLX build notes](https://github.com/ml-explore/mlx/blob/v0.32.5/docs/src/install.rst#binary-size-minimization)

## Reproduce

Run the drivers from a checkout in an environment with the installed dev16 wheel and the relevant array runtimes. For CUDA, expose a single NVIDIA GPU through `CUDA_VISIBLE_DEVICES`.

```sh
python benchmarks/structured_matrix_benchmark.py --device cpu --wheel "$WHEEL"
python benchmarks/structured_matrix_benchmark.py --device metal --wheel "$WHEEL"
python benchmarks/cuda_structured_controls.py --wheel "$WHEEL"
```

The records include runtime versions, source and installed-wheel hashes, peak host and device memory where available, every held-out check, final losses, and the slower pairs. [Raw checksums](data/structured-matrix-dev16/SHA256SUMS)
