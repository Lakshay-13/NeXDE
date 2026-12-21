# NeXDE 0.14 tensor graphs and startup

We compare the value and all input gradients of the same function on the same float64 arrays. The [tensor protocol](../tensor-protocol.md) and [existing controls](../autodiff-protocol.md) specify the objectives, seeds, timing and tolerances. Both hosts were shared. These are measurements on specific machines, with one CPU thread per workload. They are unsuitable for predicting a fixed speedup on other systems.

**Reading the tables.** NeXDE uses `compile_value_and_grad` for the reusable CPU graph. Each comparison is the median of three paired time ratios, baseline divided by NeXDE. Values below one favor the baseline. Timings include the first evaluation for seed 7, with tracing or compilation, and the median warm evaluation across seeds 7, 19 and 41. Imports and common input generation are outside these timings. Inductor starts with an empty cache per script and can reuse compilation across seeds. Every tensor trial measures nine blocks of 50 calls following three warmups. Max Δ is the largest absolute discrepancy across every implementation and seed against direct eager PyTorch.

The existing PINN control uses 80 Adam steps with the same initial weights and extra data penalty on both sides. Its warm time is a second 80-step block. The original 257-point evaluation grid includes all training sites at 128 rows and none at 1,024 or 4,096 rows. We report its grid RMSE and a [disjoint replay](#disjoint-evaluation) separately. CPU-XLA startup measures another workload, Poisson, end to end. It includes startup, imports, 80 Adam steps, validation and interpreter exit in a fresh process with the same seed. The prepared run uses the cache from a separate one-step fit. This moves work earlier. It adds cost if the environment is prepared for a single fit and then discarded. The 80-step run tests startup and numerical agreement and does not reach the example's 0.02 accuracy target.

**Why the results differ.** The graph evaluator shares identical operations, releases temporary slots after their final read and reuses a fixed program on later calls. It still dispatches array operations separately. CPU softmax uses a native row reduction and a fused terminal gradient. Small fixed powers avoid general exponentiation. Contiguous arrays can use Accelerate on Apple silicon or the system vector sine and cosine functions on compatible glibc x86-64 hosts. Inductor can fuse more operations into one generated kernel. On the Xeon it wins the two nonlinear and two repeated-expression comparisons. For one call, creating a graph can cost more than direct eager execution.

In a separate diagnostic run we enabled `JAX_LOG_COMPILES=1 JAX_EXPLAIN_CACHE_MISSES=1` on a fresh 80-step call after priming. The Apple CPU reused 72 entries and the NVIDIA RTX PRO 5000 reused 74. Both logs showed a hit for the training block and zero persistent cache misses. This checks reuse on CUDA without estimating a speed ratio. [Cache hits and validation](cache-check.json)

### Reproduce

Install the tagged package with `torch` and `xla` extras. Use a recent CPU PyTorch build with an available Inductor compiler. For device checks add the matching device extras and `pytest`. From the checkout root on a POSIX host run the following commands with the installed interpreter.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" python benchmarks/tensor_ops.py tensors.json
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" python benchmarks/autodiff.py control.json
python benchmarks/startup.py startup.json
python benchmarks/tensor_devices.py cpu-xla metal mps
# On the NVIDIA host, use cpu-xla cuda cuda-xla cuda-mlx instead.
python benchmarks/tensor-014/report.py
```

[Apple tensors](mac-tensors.json) · [Linux tensors](linux-tensors.json) · [Apple CPU controls](control.json) · [Apple startup](mac-startup.json) · [Linux startup](linux-startup.json) · [Apple devices](mac-devices.json) · [NVIDIA devices](linux-devices.json) · [Candidate wheel and source hashes](builds.json) · [Development runs](development/README.md)

## Apple M3 Max CPU

Each cell gives first observed / warm time in µs.

| Case | Rows | NeXDE | NeXDE eager | PyTorch eager | Inductor | vs eager | vs Inductor | Max Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nonlinear | 128 | 749.17 / 26.11 | 129.83 / 58.52 | 31,689.33 / 63.97 | 7,949,154.08 / 34.44 | 2.42× | 1.32× | 2.2e-16 |
| nonlinear | 4,096 | 1,486.92 / 329.78 | 810.33 / 384.30 | 965.75 / 812.55 | 781,157.71 / 683.60 | 2.45× | 2.07× | 2.4e-15 |
| probabilities | 128 | 293.79 / 11.82 | 74.33 / 26.91 | 1,404.21 / 23.96 | 792,688.37 / 19.88 | 2.01× | 1.58× | 6.9e-18 |
| probabilities | 4,096 | 544.00 / 105.38 | 209.66 / 127.24 | 334.29 / 174.87 | 796,474.71 / 128.39 | 1.65× | 1.22× | 2.8e-17 |
| repeated | 128 | 418.00 / 22.43 | 129.42 / 63.04 | 2,074.54 / 65.31 | 871,450.67 / 27.00 | 2.92× | 1.21× | 8.9e-16 |
| repeated | 4,096 | 1,340.21 / 249.43 | 557.83 / 438.17 | 1,184.46 / 902.95 | 826,304.46 / 415.33 | 3.62× | 1.67× | 8.9e-16 |

**CPU-XLA startup** took 1.219 s with an empty cache and 0.482 s after preparation (2.52× median paired ratio). Preparation itself took 1.382 s. The median combined cost was 1.874 s. The prepared cache contained 72 entries (234,884 bytes). The 80-step loss was 1.87130140 and the relative L2 error was 0.07441548.

## Intel Xeon w7-2475X CPU

Each cell gives first observed / warm time in µs.

| Case | Rows | NeXDE | NeXDE eager | PyTorch eager | Inductor | vs eager | vs Inductor | Max Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nonlinear | 128 | 612.04 / 29.04 | 205.26 / 87.17 | 37,704.78 / 99.68 | 19,250,712.88 / 30.19 | 3.36× | 0.91× | 2.2e-16 |
| nonlinear | 4,096 | 2,735.98 / 384.05 | 792.92 / 539.27 | 1,330.67 / 601.96 | 767,949.42 / 285.00 | 1.59× | 0.74× | 4.4e-16 |
| probabilities | 128 | 318.98 / 18.41 | 82.63 / 48.06 | 442.96 / 56.50 | 775,315.62 / 41.08 | 3.05× | 2.23× | 1e-17 |
| probabilities | 4,096 | 908.10 / 257.43 | 378.74 / 302.80 | 887.98 / 729.95 | 716,515.01 / 716.34 | 2.87× | 2.78× | 2.4e-17 |
| repeated | 128 | 778.11 / 41.95 | 191.59 / 113.32 | 720.42 / 111.87 | 724,497.42 / 22.90 | 2.63× | 0.54× | 4.4e-16 |
| repeated | 4,096 | 1,673.60 / 348.23 | 936.08 / 590.89 | 1,064.09 / 475.06 | 826,240.22 / 205.29 | 1.36× | 0.58× | 6.7e-16 |

**CPU-XLA startup** took 3.383 s with an empty cache and 1.900 s after preparation (1.76× median paired ratio). Preparation itself took 3.675 s. The median combined cost was 5.439 s. The prepared cache contained 72 entries (269,617 bytes). The 80-step loss was 1.87130140 and the relative L2 error was 0.07441548.

## Existing tensor and PINN controls on Apple CPU

Each cell gives first observed / warm time in µs.

| Case | Rows | NeXDE | NeXDE eager | PyTorch eager | Inductor | vs eager | vs Inductor | Max Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pointwise | 128 | 429.79 / 19.93 | 334.96 / 45.48 | 11,259.67 / 45.33 | 3,964,142.96 / 28.56 | 2.30× | 1.36× | 1.3e-15 |
| pointwise | 4,096 | 1,047.54 / 230.78 | 802.96 / 274.55 | 737.63 / 518.33 | 772,302.46 / 417.66 | 2.25× | 1.81× | 7.1e-15 |
| residual | 128 | 432.25 / 38.87 | 354.96 / 61.55 | 2,535.67 / 67.09 | 3,413,972.71 / 48.17 | 1.73× | 1.22× | 1.1e-16 |
| residual | 4,096 | 1,271.38 / 327.78 | 788.25 / 360.96 | 994.62 / 584.30 | 3,490,066.17 / 566.01 | 1.78× | 1.72× | 9.4e-16 |

Each cell gives first observed / warm time in ms.

| Case | Rows | NeXDE | NeXDE Torch | PyTorch eager | Inductor | vs eager | vs Inductor | Max Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pinn | 128 | 33.24 / 10.57 | 36.73 / 29.95 | 23.54 / 20.19 | 4,691.48 / 12.37 | 1.91× | 1.17× | 4.4e-16 |
| pinn | 1,024 | 19.16 / 17.83 | 51.46 / 48.62 | 36.05 / 35.35 | 6,001.27 / 36.01 | 1.98× | 2.02× | 5.8e-16 |
| pinn | 4,096 | 158.63 / 51.53 | 111.42 / 104.62 | 82.58 / 81.86 | 4,730.43 / 116.47 | 1.59× | 2.26× | 7.8e-16 |

Median loss / grid RMSE after the first 80 steps across the same three seeds.

| Rows | NeXDE | NeXDE Torch | PyTorch eager | Inductor |
|---:|---:|---:|---:|---:|
| 128 | 0.1203311 / 0.0915268 | 0.1203311 / 0.0915268 | 0.1203311 / 0.0915268 | 0.1203311 / 0.0915268 |
| 1,024 | 0.1203323 / 0.0915252 | 0.1203323 / 0.0915252 | 0.1203323 / 0.0915252 | 0.1203323 / 0.0915252 |
| 4,096 | 0.1203323 / 0.0915252 | 0.1203323 / 0.0915252 | 0.1203323 / 0.0915252 | 0.1203323 / 0.0915252 |

## Disjoint evaluation

We repeated the Apple M3 Max CPU PINN comparison with the published 0.14.0 wheel. The new grid has 258 points and zero training-site overlap at every size. All training losses matched the original records at both checkpoints within the protocol tolerances. First use includes the first 80 updates and endpoint checks on seed 7. Warm time covers the next 80 updates. Loss and held-out RMSE are medians after the first block. The ratio is the median paired warm time divided by native NeXDE time. [Protocol](../disjoint-pinn.md) · [Driver](../disjoint_pinn.py) · [Raw results](disjoint.json)

| Points | Route | First (ms) | Warm (ms) | Ratio | Loss | Held-out RMSE |
|---:|---|---:|---:|---:|---:|---:|
| 128 | NeXDE | 42.57 | 11.06 | 1.00× | 0.12033106 | 0.09152625 |
| 128 | NeXDE Torch | 33.52 | 29.85 | 2.68× | 0.12033106 | 0.09152625 |
| 128 | PyTorch eager | 572.02 | 20.22 | 1.81× | 0.12033106 | 0.09152625 |
| 128 | Inductor | 10123.36 | 12.61 | 1.15× | 0.12033106 | 0.09152625 |
| 1,024 | NeXDE | 19.49 | 17.74 | 1.00× | 0.12033231 | 0.09152460 |
| 1,024 | NeXDE Torch | 52.06 | 51.16 | 2.82× | 0.12033231 | 0.09152460 |
| 1,024 | PyTorch eager | 37.88 | 35.67 | 2.01× | 0.12033231 | 0.09152460 |
| 1,024 | Inductor | 6054.47 | 37.14 | 2.09× | 0.12033231 | 0.09152460 |
| 4,096 | NeXDE | 57.56 | 53.37 | 1.00× | 0.12033232 | 0.09152458 |
| 4,096 | NeXDE Torch | 116.77 | 110.37 | 2.06× | 0.12033232 | 0.09152458 |
| 4,096 | PyTorch eager | 87.70 | 85.11 | 1.59× | 0.12033232 | 0.09152458 |
| 4,096 | Inductor | 6244.24 | 121.78 | 2.31× | 0.12033232 | 0.09152458 |

## Installed device checks

A four-feature head uses SiLU, Softplus, GELU, softmax, a reversed cumulative sum and log-softmax. Fit a mixed derivative with an extra derivative loss in float32. Compare two Adam steps with one step plus a saved and resumed step at two held-out points. The final column checks an independent PyTorch-only penalty on supported devices. These are correctness checks.

| Host | Device | Loss | Max prediction change on resume | Torch penalty fit loss |
|---|---|---:|---:|---:|
| mac | cpu | 7.7930002 | 0 | 1.0562643 |
| mac | cpu-xla | 7.7930002 | 0 | — |
| mac | metal | 7.7929997 | 0 | — |
| mac | mps | 7.7929997 | 0 | 1.0562642 |
| linux | cpu | 7.7929993 | 0 | 1.0562642 |
| linux | cpu-xla | 7.7930002 | 0 | — |
| linux | cuda | 7.7930002 | 0 | 1.0562642 |
| linux | cuda-xla | 7.7930002 | 0 | — |
| linux | cuda-mlx | 7.7929997 | 0 | — |
