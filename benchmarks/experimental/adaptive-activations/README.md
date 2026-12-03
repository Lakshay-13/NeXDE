# Trainable activation scales on a coupled periodic PDE

The 0.9.4.dev9 preview learns one scale per hidden layer in a 4,096-point periodic PDE with two coupled fields and mixed derivatives. Every paired comparison met the fixed-work and time-to-target accuracy checks. Final common losses were within `1e-9` of each other at the reported median, and independent field errors agreed to three decimal places in percentage points. [Public example](../../../examples/activation_system.py) · [Python, JSON, and CLI](../../../docs/python.md#train-activation-scales)

## Matched method

The benchmark uses the frozen sine/GELU workload and adds two trainable preactivation scales, initialized to one in every arm. The solvers share the points, conditioned network, initial weights, 1,000-update Adam schedule and sum of two mean squared PDE residuals. Field accuracy is checked against analytic solutions at 1,024 separate points. The target is at most 2.5% relative L2 error for each field and the pooled norm. Every arm first passed at the 200-update check. CPU uses float64. Metal and CUDA use full float32. [Frozen parameters and checks](../activations/protocol.json)

The DeepXDE 1.15.1 arm uses the released PyTorch FNN and Hessian API with the same scale parameters registered in the network. The compiled JAX Hessian and MLX Hessian controls differentiate the same preactivations and fit the same trainable quantities. NeXDE folds the scales into the affine maps and reuses its native coordinate derivative and parameter-gradient routines. MPS fallback is disabled and each accelerator arm verifies its route and dtype. [Replay source](../activations/replay.py)

Fresh time includes process startup, setup, compilation, training synchronization, and validation. Warm fit sums blocks 2 through 20. Time to target includes setup and the first passing held-out check. Memory is peak host RSS and peak device allocation when available. MPS reports sampled driver allocation, which uses different accounting from MLX and JAX.

## Solvers, errors, and memory

The table gives medians across three seeds. All rows reached about 0.105% independent error for field `u` and 0.184% for field `v`. Full-precision outcomes, block timings and process conditions appear in the raw records. The individual Apple Metal fresh runs ranged from 1.709 to 4.039 s for NeXDE and 4.293 to 7.379 s for compiled MLX.

| Host or device | Solver | Fresh s | Warm s | Target s | Final loss | Field u L2 | Field v L2 | Host MiB | Device MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | NeXDE native CPU | 6.959 | 6.512 | 1.483 | 9.12109e-5 | 0.1046% | 0.1838% | 118.7 | — |
| Apple CPU | NeXDE CPU-XLA | 4.959 | 3.480 | 2.007 | 9.12109e-5 | 0.1046% | 0.1838% | 338.9 | — |
| Apple CPU | Compiled JAX Hessian | 8.885 | 7.328 | 2.693 | 9.12109e-5 | 0.1046% | 0.1838% | 438.0 | — |
| Apple CPU | DeepXDE PyTorch | 32.595 | 29.092 | 7.964 | 9.12109e-5 | 0.1046% | 0.1838% | 733.0 | — |
| Linux CPU | NeXDE native CPU | 30.447 | 28.757 | 6.185 | 9.12109e-5 | 0.1046% | 0.1838% | 105.4 | — |
| Linux CPU | NeXDE CPU-XLA | 8.705 | 5.805 | 3.806 | 9.12109e-5 | 0.1046% | 0.1838% | 970.2 | — |
| Linux CPU | Compiled JAX Hessian | 14.467 | 11.435 | 4.851 | 9.12109e-5 | 0.1046% | 0.1838% | 1,141.7 | — |
| Linux CPU | DeepXDE PyTorch | 68.961 | 62.885 | 15.775 | 9.12109e-5 | 0.1046% | 0.1838% | 1,062.1 | — |
| Apple Metal | NeXDE Metal | 3.688 | 0.725 | 3.070 | 9.12113e-5 | 0.1046% | 0.1838% | 80.5 | 219.6 |
| Apple Metal | Compiled MLX Hessian | 4.389 | 1.268 | 3.313 | 9.12114e-5 | 0.1046% | 0.1838% | 88.8 | 150.5 |
| Apple Metal | DeepXDE PyTorch | 6.594 | 4.401 | 2.859 | 9.12113e-5 | 0.1046% | 0.1838% | 545.4 | 58.7 sampled |
| NVIDIA CUDA | NeXDE CUDA MLX | 1.682 | 0.859 | 0.927 | 9.12115e-5 | 0.1046% | 0.1838% | 976.5 | 85.7 |
| NVIDIA CUDA | NeXDE CUDA XLA | 5.835 | 0.132 | 5.689 | 9.12115e-5 | 0.1046% | 0.1837% | 1,464.1 | 162.9 |
| NVIDIA CUDA | Compiled JAX Hessian | 7.347 | 0.175 | 7.192 | 9.12113e-5 | 0.1046% | 0.1837% | 1,568.2 | 172.0 |
| NVIDIA CUDA | Compiled MLX Hessian | 2.518 | 1.527 | 1.219 | 9.12115e-5 | 0.1046% | 0.1838% | 1,068.3 | 69.2 |
| NVIDIA CUDA | DeepXDE PyTorch | 10.613 | 7.289 | 4.394 | 9.12115e-5 | 0.1046% | 0.1838% | 1,497.3 | 66.3 |

## Paired changes

Each column gives the median change across the same-seed pairs. Negative percentages mean less time for NeXDE. These are single-workload comparisons. The representative suite has its own acceptance criteria. [Representative device gates](../../representative-dev35.md)

| Host or device | NeXDE route | Control | Fresh change | Warm change | Target change | Fixed fits qualified |
|---|---|---|---:|---:|---:|---:|
| Apple CPU | Native CPU | Compiled JAX Hessian | −21.6% | −10.9% | −44.9% | 3/3 |
| Apple CPU | Native CPU | DeepXDE PyTorch | −78.6% | −77.6% | −81.3% | 3/3 |
| Apple CPU | CPU-XLA | Compiled JAX Hessian | −44.2% | −52.4% | −25.5% | 3/3 |
| Apple CPU | CPU-XLA | DeepXDE PyTorch | −84.7% | −88.0% | −75.0% | 3/3 |
| Linux CPU | Native CPU | Compiled JAX Hessian | +115.9% | +152.3% | +38.4% | 3/3 |
| Linux CPU | Native CPU | DeepXDE PyTorch | −51.0% | −51.7% | −57.0% | 3/3 |
| Linux CPU | CPU-XLA | Compiled JAX Hessian | −39.7% | −49.3% | −21.3% | 3/3 |
| Linux CPU | CPU-XLA | DeepXDE PyTorch | −87.4% | −90.8% | −76.0% | 3/3 |
| Apple Metal | Metal | Compiled MLX Hessian | −14.1% | −42.6% | −4.8% | 3/3 |
| Apple Metal | Metal | DeepXDE PyTorch | −44.1% | −83.5% | +7.4% | 3/3 |
| NVIDIA CUDA | CUDA MLX | Compiled JAX Hessian | −77.0% | +390.6% | −87.1% | 3/3 |
| NVIDIA CUDA | CUDA MLX | Compiled MLX Hessian | −35.8% | −43.8% | −25.3% | 3/3 |
| NVIDIA CUDA | CUDA MLX | DeepXDE PyTorch | −83.9% | −88.2% | −79.2% | 3/3 |
| NVIDIA CUDA | CUDA XLA | Compiled JAX Hessian | −22.8% | −24.6% | −23.2% | 3/3 |
| NVIDIA CUDA | CUDA XLA | Compiled MLX Hessian | +124.1% | −91.4% | +348.9% | 3/3 |
| NVIDIA CUDA | CUDA XLA | DeepXDE PyTorch | −45.0% | −98.2% | +29.5% | 3/3 |

All 48 fresh processes finished and all 48 fixed-work pairs qualified across the four device configurations. Selecting the fastest eligible fresh control per seed gives 44.2% less time for Apple CPU-XLA, 39.7% less for Linux CPU-XLA, 14.1% less for Metal, and 35.8% less for CUDA MLX. The Metal route needed 7.4% more time than DeepXDE to reach the held-out target. CUDA MLX used 23.9% less time than the fastest qualifying target control per seed. CUDA XLA used 24.6% less warm time than compiled JAX, the fastest external warm control, and 124.1% more fresh time than the fastest fresh control per seed. [Apple CPU](apple-cpu.jsonl) · [Linux CPU](linux-cpu.jsonl) · [Metal](metal.jsonl) · [CUDA](cuda.jsonl)

## Installed-wheel checks

Shared and layer-wise scaling passed all 18 public PDE checks across the two hosts. CPU and CPU-XLA used float64. Apple Metal and MPS, PyTorch CUDA, CUDA MLX and CUDA XLA used float32. The maximum independent field error was 1.143%. Two seeded worker processes produced predictions identical to serial fits on both CPUs, Apple Metal and CUDA MLX. The separate bundle checks recovered exponential decays at unseen initial values and rates. [Apple installed runs](installed-apple.jsonl) · [Linux and NVIDIA installed runs](installed-linux.jsonl) · [Bundle and derivative tests](../../../tests/test_adaptive_activations.py)

The wheel suites passed 359 tests on Apple silicon and 384 tests on Linux with NVIDIA CUDA. Clean wheel installs exercised JSON validation, checkpoint resume and the lowercase CLI. The live MCP tests on both machines validated the connector schema and solved the periodic system with trainable scales. The Apple wheel and source archive passed strict distribution metadata checks. A pinned legacy replay reproduced all stored pinnrun 0.1.6 predictions and resumed a pinnfit 0.6.0 optimizer checkpoint with exact prediction agreement. [Verification and artifact hashes](verification.json) · [Legacy replay](migration.json)

## Reproduce

Install the tested wheel and the dependency versions from the raw metadata. Use the corresponding accelerator hardware and select one NVIDIA device with `CUDA_VISIBLE_DEVICES`. Substitute `metal` or `cuda` for the replay. For installed correctness, select any available NeXDE route. [Record checksums](SHA256SUMS)

```sh
python benchmarks/experimental/activations/replay.py --device cpu \
  --wheel /path/to/nexde.whl --adaptive-activation layerwise
python benchmarks/experimental/activations/verify.py --device cpu \
  --wheel /path/to/nexde.whl --adaptive-activation layerwise --repeats
python examples/activation_system.py --adaptive-activation shared
```
