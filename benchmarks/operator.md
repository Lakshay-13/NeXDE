# nexde 0.9.0 results

## Installed workflows

The local release adds `operator_solver`, a trainable DeepONet with one or more sensor branches, exact partials, constraints, checkpoint/resume, Python process repeats and JSON tooling. All 24 packaged workflows passed on each of seven Apple CPU/Metal and eight Linux NVIDIA route/precision runs. The NVIDIA sweeps overlap on one compiled PyTorch route. The installed MCP server executes the operator example using the same published request schema as the CLI. The migration check against separately installed `pinnrun` 0.1.6 and `pinnfit` 0.6.0 wheels found zero prediction difference for both direct loading and resumed training. [Workflow matrix](../docs/feature-matrix.md) · [Apple logs](data/nexde-090-workflows-local.jsonl) · [NVIDIA logs](data/nexde-090-workflows-cuda.jsonl) · [Compiled NVIDIA logs](data/nexde-090-workflows-cuda-compiled.jsonl)

Linux single fits, serial repeats, and two-process repeats passed on the Xeon CPU and the RTX PRO 5000 Blackwell using `cuda-mlx`. For the analytic bundle, prediction differences against the exact solution remained within the same tolerance across processes.

## Matched neural-operator comparison

All 72 trials completed. The larger forced-rod case reached the 4% independent field-error target in two of three seeds for each arm and device. The smaller case missed the target in every arm. The candidate and each comparator passed the starting loss and full parameter-gradient checks. On the larger case, median final training losses were near `0.000430` across the devices. Median held-out errors were near 1.9%. The third seed's held-out error was around 4.8% on all routes.

With the same 1,500 updates, nexde used less fresh and warm time than the published DeepXDE adapter on each device. On the larger problem, native CPU used 0.683 s fresh versus 8.280 s for DeepXDE and 1.656 s for compiled JAX. The Apple Metal and NVIDIA controls using compiled MLX retained an advantage on some clocks. The fastest CUDA fresh implementation varied by seed, and the compiled JAX control used the least warm fit time on the RTX PRO 5000. These operator runs do not establish the 15% matched-accuracy gate because the common target was missed in four of six planned pairs. [Protocol](operator-protocol.md)

The tables show medians over all available seeds. The target column includes runs that hit the common field-error target. Ratios divide nexde time by reference time within each seed and then take the median. The fresh and warm ratios retain all pairs with matching initial objectives. The qualification count additionally requires both arms to reach the frozen target and meet the matched final error tolerance. Memory is median process peak RSS and peak device allocation as reported by each backend. PyTorch MPS driver allocation at the end appears in the raw record.

Both operator implementations reuse the Cartesian grid and differentiate the same field. The DeepXDE adapter differentiates the coordinate trunk with PyTorch and then differentiates the resulting loss with respect to model parameters. nexde propagates the required input partials directly and uses their explicit parameter pullback. In a separate PINN ablation, replacing DeepXDE's derivative interface with direct PyTorch changed warm time by less than 2%. The compiled JAX and MLX controls in the operator tables show how much stronger the reference can be when the same workload is compiled. [DeepXDE ablation](deepxde-ablation.md#why-the-deepxde-result-is-larger)

### CPU

| Collocation rows | Implementation | Fresh s | Warm fit s | Final loss | Held-out L2 | Target s | Hit target | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | nexde | 0.525 | 0.432 | 0.000309 | 7.159% | — | 0/3 | 44.0 | — |
| 1,024 | nexde XLA | 1.745 | 0.102 | 0.000309 | 7.159% | — | 0/3 | 361.3 | — |
| 1,024 | DeepXDE 1.15.1 | 8.144 | 2.467 | 0.000309 | 7.159% | — | 0/3 | 501.9 | — |
| 1,024 | JAX JVP | 1.551 | 0.127 | 0.000309 | 7.159% | — | 0/3 | 327.7 | — |
| 6,144 | nexde | 0.683 | 0.581 | 0.0004304 | 1.866% | 0.241 | 2/3 | 47.8 | — |
| 6,144 | nexde XLA | 1.964 | 0.248 | 0.0004304 | 1.866% | 1.736 | 2/3 | 360.5 | — |
| 6,144 | DeepXDE 1.15.1 | 8.280 | 2.640 | 0.0004305 | 1.866% | 6.270 | 2/3 | 506.7 | — |
| 6,144 | JAX JVP | 1.656 | 0.206 | 0.0004304 | 1.866% | 1.489 | 2/3 | 325.4 | — |

| Collocation rows | Candidate | Comparator | Fresh ratio | Warm ratio | Target ratio | Qualified |
|---:|---|---|---:|---:|---:|---:|
| 1,024 | nexde | DeepXDE 1.15.1 | 0.065 | 0.176 | — | 0/3 |
| 1,024 | nexde | JAX JVP | 0.340 | 3.439 | — | 0/3 |
| 1,024 | nexde XLA | DeepXDE 1.15.1 | 0.218 | 0.041 | — | 0/3 |
| 1,024 | nexde XLA | JAX JVP | 1.128 | 0.812 | — | 0/3 |
| 6,144 | nexde | DeepXDE 1.15.1 | 0.082 | 0.220 | 0.038 | 2/3 |
| 6,144 | nexde | JAX JVP | 0.413 | 2.826 | 0.162 | 2/3 |
| 6,144 | nexde XLA | DeepXDE 1.15.1 | 0.237 | 0.094 | 0.277 | 2/3 |
| 6,144 | nexde XLA | JAX JVP | 1.197 | 1.207 | 1.166 | 2/3 |

### Apple Metal

| Collocation rows | Implementation | Fresh s | Warm fit s | Final loss | Held-out L2 | Target s | Hit target | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | nexde | 0.893 | 0.720 | 0.0003189 | 7.172% | — | 0/3 | 69.9 | 3.3 |
| 1,024 | DeepXDE 1.15.1 | 18.285 | 12.256 | 0.0003186 | 7.090% | — | 0/3 | 548.2 | — |
| 1,024 | MLX JVP | 0.777 | 0.612 | 0.000319 | 7.162% | — | 0/3 | 73.4 | 1.4 |
| 6,144 | nexde | 0.904 | 0.719 | 0.00043 | 1.871% | 0.525 | 2/3 | 70.5 | 9.3 |
| 6,144 | DeepXDE 1.15.1 | 18.979 | 12.935 | 0.0004303 | 1.901% | 9.271 | 2/3 | 548.9 | — |
| 6,144 | MLX JVP | 0.816 | 0.648 | 0.0004301 | 1.873% | 0.354 | 2/3 | 74.1 | 3.2 |

| Collocation rows | Candidate | Comparator | Fresh ratio | Warm ratio | Target ratio | Qualified |
|---:|---|---|---:|---:|---:|---:|
| 1,024 | nexde | DeepXDE 1.15.1 | 0.048 | 0.058 | — | 0/3 |
| 1,024 | nexde | MLX JVP | 1.149 | 1.180 | — | 0/3 |
| 6,144 | nexde | DeepXDE 1.15.1 | 0.048 | 0.056 | 0.057 | 2/3 |
| 6,144 | nexde | MLX JVP | 1.108 | 1.091 | 1.443 | 2/3 |

### NVIDIA CUDA

| Collocation rows | Implementation | Fresh s | Warm fit s | Final loss | Held-out L2 | Target s | Hit target | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | nexde | 2.485 | 1.379 | 0.0003189 | 7.173% | — | 0/3 | 1144.4 | 7.7 |
| 1,024 | nexde XLA | 7.762 | 0.403 | 0.0003188 | 7.151% | — | 0/3 | 1473.6 | 128.3 |
| 1,024 | DeepXDE 1.15.1 | 9.703 | 6.479 | 0.0003184 | 7.171% | — | 0/3 | 1401.5 | 17.4 |
| 1,024 | JAX JVP | 8.399 | 0.116 | 0.0003187 | 7.171% | — | 0/3 | 1519.5 | 160.1 |
| 1,024 | MLX JVP | 2.334 | 1.291 | 0.0003182 | 7.170% | — | 0/3 | 1056.1 | 7.6 |
| 6,144 | nexde | 2.100 | 1.288 | 0.0004301 | 1.875% | 2.640 | 2/3 | 1138.9 | 19.2 |
| 6,144 | nexde XLA | 8.748 | 0.448 | 0.0004302 | 1.880% | 8.374 | 2/3 | 1590.5 | 128.9 |
| 6,144 | DeepXDE 1.15.1 | 9.862 | 6.536 | 0.0004304 | 1.899% | 4.781 | 2/3 | 1396.0 | 17.6 |
| 6,144 | JAX JVP | 11.277 | 0.145 | 0.0004302 | 1.876% | 11.066 | 2/3 | 1614.4 | 160.2 |
| 6,144 | MLX JVP | 2.243 | 1.230 | 0.0004302 | 1.812% | 1.257 | 2/3 | 1050.4 | 14.8 |

| Collocation rows | Candidate | Comparator | Fresh ratio | Warm ratio | Target ratio | Qualified |
|---:|---|---|---:|---:|---:|---:|
| 1,024 | nexde | DeepXDE 1.15.1 | 0.247 | 0.210 | — | 0/3 |
| 1,024 | nexde | JAX JVP | 0.294 | 11.371 | — | 0/3 |
| 1,024 | nexde | MLX JVP | 1.000 | 1.068 | — | 0/3 |
| 1,024 | nexde XLA | DeepXDE 1.15.1 | 0.810 | 0.062 | — | 0/3 |
| 1,024 | nexde XLA | JAX JVP | 0.924 | 3.481 | — | 0/3 |
| 1,024 | nexde XLA | MLX JVP | 3.366 | 0.306 | — | 0/3 |
| 6,144 | nexde | DeepXDE 1.15.1 | 0.221 | 0.202 | 0.558 | 2/3 |
| 6,144 | nexde | JAX JVP | 0.166 | 8.876 | 0.240 | 2/3 |
| 6,144 | nexde | MLX JVP | 1.015 | 1.103 | 2.103 | 2/3 |
| 6,144 | nexde XLA | DeepXDE 1.15.1 | 0.887 | 0.069 | 1.751 | 2/3 |
| 6,144 | nexde XLA | JAX JVP | 0.744 | 4.461 | 0.757 | 2/3 |
| 6,144 | nexde XLA | MLX JVP | 3.863 | 0.351 | 6.663 | 2/3 |

## Local artifacts
