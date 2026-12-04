# Periodic two-field PDE with sine and GELU activations

This replay uses the equations in the packaged periodic system example, with 4,096 training points and a wider two-layer network. The targets are `sin(x+y)` and `0.5*cos(x-y)`. Trigonometric input features enforce periodicity exactly. Both PDE residuals include mixed second partials and couple the two fields. [Runnable Python](../../../examples/activation_system.py) · [Packaged JSON](../../../src/nexde/data/activation-system.json) · [Frozen protocol](protocol.json)

## Method

- Three paired seeds use identical initial weights, collocation points, `4–32–32–2` networks, and 1,000 Adam updates with the same learning-rate schedule. Each term is a mean squared residual and the objective is their sum. CPU uses float64. Metal and CUDA use float32. Each arm verifies the requested backend and prediction dtype.
- Analytic field values are evaluated on 1,024 points generated independently of training. The common target is at most 2.5% relative L2 error in each field and in the pooled norm. Checkpoints for the time-to-target metric occur every 100 updates. Fixed-work qualification also checks the initial objective and parameter gradient, then requires the candidate's final error to remain within the frozen pair tolerance.
- Each arm runs in a separate process. Fresh time begins before process launch and includes preparation, runtime imports, compilation, fitting, synchronization, validation and final loss evaluation. Warm time sums blocks 2–20, which cover 950 updates. BLAS and OpenMP use one thread where their runtimes honor the environment settings. XLA uses the same CPU runtime for both compiled CPU arms.
- DeepXDE 1.15.1 uses its public PyTorch FNN and Hessian API with an optimizer and fixed clouds supplied by the replay. The JAX control differentiates its Hessian with forward-mode AD and compiles each Adam block. The MLX control uses nested Jacobian-vector products and a compiled Adam step. NVIDIA and Apple GPU timings use live GPU execution. The PyTorch Metal process disables CPU fallback and both MLX routes use full float32.
- Host memory is peak RSS for the process. The device value is each runtime's allocated-memory peak where available. PyTorch MPS exposes a sampled driver allocation in its raw rows; it uses a different accounting method from the MLX allocator.

## Matched performance

Times and memory are medians across three runs. The two error columns use separate analytic field norms. All methods first reached the target at the 200-update check. CUDA compiled MLX had one 84.27 s fresh run. The raw file includes that run and the other observations.

| Device | Solver | Fresh s | Warm s | Target s | Final loss | Field u L2 | Field v L2 | Host MiB | Device MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | NeXDE NumPy | 9.425 | 8.844 | 1.973 | 9.7469e-05 | 0.108% | 0.216% | 140.4 | — |
| Apple CPU | NeXDE CPU-XLA | 4.835 | 3.379 | 1.980 | 9.7469e-05 | 0.108% | 0.216% | 331.0 | — |
| Apple CPU | Compiled JAX | 8.151 | 6.604 | 2.523 | 9.7469e-05 | 0.108% | 0.216% | 411.8 | — |
| Apple CPU | DeepXDE PyTorch | 31.081 | 27.745 | 7.810 | 9.7469e-05 | 0.108% | 0.216% | 699.0 | — |
| Linux CPU | NeXDE NumPy | 39.899 | 37.651 | 8.175 | 9.7469e-05 | 0.108% | 0.216% | 115.1 | — |
| Linux CPU | NeXDE CPU-XLA | 8.396 | 5.653 | 3.527 | 9.7469e-05 | 0.108% | 0.216% | 1013.2 | — |
| Linux CPU | Compiled JAX | 13.986 | 11.254 | 4.444 | 9.7469e-05 | 0.108% | 0.216% | 1113.0 | — |
| Linux CPU | DeepXDE PyTorch | 58.716 | 53.357 | 13.809 | 9.7469e-05 | 0.108% | 0.216% | 1044.4 | — |
| Apple Metal | NeXDE Metal | 3.407 | 0.705 | 2.803 | 9.7469e-05 | 0.108% | 0.216% | 78.9 | 270.5 |
| Apple Metal | Compiled MLX | 3.768 | 0.976 | 2.953 | 9.7469e-05 | 0.108% | 0.216% | 85.2 | 135.6 |
| Apple Metal | DeepXDE PyTorch | 6.230 | 4.161 | 2.719 | 9.7469e-05 | 0.108% | 0.216% | 545.5 | 42.7 sampled driver |
| NVIDIA CUDA | NeXDE CUDA MLX | 1.483 | 0.758 | 0.859 | 9.7469e-05 | 0.108% | 0.216% | 964.4 | 104.5 |
| NVIDIA CUDA | NeXDE CUDA XLA | 5.732 | 0.125 | 5.597 | 9.7469e-05 | 0.108% | 0.216% | 1460.5 | 162.9 |
| NVIDIA CUDA | Compiled JAX | 8.179 | 0.159 | 8.044 | 9.7469e-05 | 0.108% | 0.216% | 1580.9 | 172.0 |
| NVIDIA CUDA | Compiled MLX | 2.451 | 1.295 | 1.354 | 9.7469e-05 | 0.108% | 0.216% | 1025.1 | 58.3 |
| NVIDIA CUDA | DeepXDE PyTorch | 9.911 | 6.744 | 4.307 | 9.7469e-05 | 0.108% | 0.216% | 1495.9 | 55.8 |

### Paired change from the control

A negative percentage means less time for NeXDE. Each column is the median of the same-seed timing changes. The 15% target applies to the fresh column.

| Device | NeXDE route | Control | Fresh change | Warm change | Target change | Fixed fits that qualified |
|---|---|---|---:|---:|---:|---:|
| Apple CPU | NeXDE NumPy | Compiled JAX | +17.8% | +36.9% | -21.8% | 3/3 |
| Apple CPU | NeXDE NumPy | DeepXDE PyTorch | -69.7% | -68.1% | -74.7% | 3/3 |
| Apple CPU | NeXDE CPU-XLA | Compiled JAX | -39.5% | -47.7% | -21.1% | 3/3 |
| Apple CPU | NeXDE CPU-XLA | DeepXDE PyTorch | -84.4% | -87.8% | -74.7% | 3/3 |
| Linux CPU | NeXDE NumPy | Compiled JAX | +182.1% | +234.5% | +81.1% | 3/3 |
| Linux CPU | NeXDE NumPy | DeepXDE PyTorch | -32.0% | -29.1% | -40.8% | 3/3 |
| Linux CPU | NeXDE CPU-XLA | Compiled JAX | -39.8% | -49.8% | -21.1% | 3/3 |
| Linux CPU | NeXDE CPU-XLA | DeepXDE PyTorch | -85.8% | -89.4% | -74.5% | 3/3 |
| Apple Metal | NeXDE Metal | Compiled MLX | -10.3% | -27.7% | -6.1% | 3/3 |
| Apple Metal | NeXDE Metal | DeepXDE PyTorch | -46.1% | -83.2% | +1.5% | 3/3 |
| NVIDIA CUDA | NeXDE CUDA MLX | Compiled JAX | -81.8% | +391.9% | -89.3% | 3/3 |
| NVIDIA CUDA | NeXDE CUDA MLX | Compiled MLX | -39.7% | -39.6% | -38.4% | 3/3 |
| NVIDIA CUDA | NeXDE CUDA MLX | DeepXDE PyTorch | -85.0% | -89.2% | -79.7% | 3/3 |
| NVIDIA CUDA | NeXDE CUDA XLA | Compiled JAX | -30.1% | -20.1% | -30.6% | 3/3 |
| NVIDIA CUDA | NeXDE CUDA XLA | Compiled MLX | +122.7% | -90.2% | +293.5% | 3/3 |
| NVIDIA CUDA | NeXDE CUDA XLA | DeepXDE PyTorch | -42.2% | -98.2% | +32.4% | 3/3 |

## Installed-wheel verification

The 0.9.4.dev6 public example passed on nine installed routes. The highest independent per-field relative L2 error was 2.208%. Apple and Linux CPU plus CPU-XLA used float64. Metal, MPS, PyTorch CUDA, CUDA MLX and CUDA XLA used float32. Two-worker seeded runs agreed with serial fits on Apple and Linux NumPy, Metal, CUDA MLX and CUDA XLA. [Apple records](installed-apple.jsonl) · [Linux records](installed-linux.jsonl)

The Apple wheel passed 323 tests with 73 skips. The Linux wheel passed 347 tests with 49 skips. Three additional model-specific JSON and checkpoint tests passed on each wheel. A live Apple MCP client validated the activation schema and ran the packaged system. The migration replay recovered weights from pinnrun 0.1.6 and resumed pinnfit 0.6.0 to its original predictions. [Migration record](migration.json) · [Activation tests](../../../tests/test_activations.py)

The two-seed 8,192-point Apple CPU-XLA Poisson check retained identical losses and held-out errors from 0.9.4.dev5 to 0.9.4.dev6 with the default tanh network. Warm time changed by −0.5% and −1.2%. [Default activation replay](tanh-compatibility.jsonl)

The recorded phase used Apple M3 Max and Intel Xeon w7-2475X hosts and an NVIDIA RTX PRO 5000 Blackwell. Raw records contain exact package versions, measured wheel hashes, and individual runs. [Apple CPU](apple-cpu.jsonl) · [Linux CPU](linux-cpu.jsonl) · [Metal](metal.jsonl) · [CUDA](cuda.jsonl) · [Record checksums](SHA256SUMS)

The 0.9.4.dev7 stream fix was verified on Apple Metal with MLX 0.27.1 and 0.32.5 and on NVIDIA with MLX 0.32.5. The current MLX routes reproduced the dev6 public example's field errors and loss exactly. Two workers agreed exactly with serial predictions on those routes and on PyTorch CUDA. The timing tables above identify the dev6 wheels that were measured. [Stream compatibility and clean-install records](stream-compatibility.json)

The analytic expression replay uses the same system and counts 1,500 Adam updates in each arm. It compares the string-defined formula against DeepXDE and compiled Hessian controls. [Equal-update times and final losses](expression.md)

## Reproduce

Install the wheel to replay and run from the repository. Use environments with the versions in each raw file's metadata. Build and run each device on the corresponding hardware. [Replay source](replay.py)

The original replay and verifier are preserved at commit `3b9d586`. Verify the historical checksum manifest using the replay at commit `864a496`. The current runner accepts optional trainable scales and expression activations. [Original replay](https://github.com/Lakshay-13/NeXDE/blob/3b9d58662edbdd9e2225da911a0dc3d404ca84d2/benchmarks/experimental/activations/replay.py) · [Original verifier](https://github.com/Lakshay-13/NeXDE/blob/3b9d58662edbdd9e2225da911a0dc3d404ca84d2/benchmarks/experimental/activations/verify.py) · [Trainable scale replay](../adaptive-activations/README.md)

```sh
python -m pip install /path/to/nexde.whl
python benchmarks/experimental/activations/replay.py --device cpu --wheel /path/to/nexde.whl
python benchmarks/experimental/activations/replay.py --device metal --wheel /path/to/nexde.whl
python benchmarks/experimental/activations/replay.py --device cuda --wheel /path/to/nexde.whl
python benchmarks/experimental/activations/verify.py --device cpu --wheel /path/to/nexde.whl --repeats
```
