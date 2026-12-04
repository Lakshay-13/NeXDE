# NVIDIA inverse benchmark at 1,500 Adam iterations

The RTX PRO 5000 Blackwell replay completed all 78 processes across three paired seeds. Each Adam arm used the same float32 model, initial weights, sampled points, learning-rate schedule, and 1,500 iterations. The runner records completed optimizer blocks and independent validations every 100 iterations. These historical binaries did not emit a separate optimizer-state counter. The two L-BFGS controls ran 150 iterations and contribute to the separate target comparison. [Frozen protocol](../../nexde-protocol.md) · [Raw trials](eager-dev22-inverse-adam.jsonl.gz) · [Strict score](eager-dev22-inverse-adam-score.json)

Compiled JAX jet AD was the fastest eligible control for all six pairs on all three clocks. Eager NeXDE used 34.0% less median fresh time through final validation and reached the held-out target 58.1% sooner. Its warm fit took 22.32 times as long. CUDA XLA used 0.4% more fresh time and 36.6% more warm time. All six final common losses on the eager path were within 0.34% of JAX on the same seed. The largest relative loss difference on CUDA XLA was 0.38%. The two-workload replay leaves the representative 15% throughput gate open.

| Workload | Eager fresh | Eager warm | Eager target | CUDA XLA fresh | CUDA XLA warm | CUDA XLA target |
|---|---:|---:|---:|---:|---:|---:|
| Inverse diffusion | 0.691 | 23.538 | 0.421 | 0.999 | 1.390 | 0.995 |
| Inverse field | 0.638 | 21.023 | 0.417 | 1.018 | 1.357 | 1.012 |

Ratios are NeXDE divided by its paired control, taking the median across seeds. Fresh charges startup, preparation, compilation, training, synchronization, and validation. Warm removes the first optimizer block. Target time ends at the first eligible independent validation.

## Times and final losses by optimizer

Values are medians of the three runs for each arm. Raw results retain per-seed field and coefficient errors, peak memory, and target qualification. The two L-BFGS arms are displayed with their own iteration budgets and losses.

### Inverse diffusion

| Method | Iterations | Fresh s | Warm s | Target s | Common loss | Held-out relative L2 | Host / device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeXDE dev22 compiled MLX | 1500 | 22.433 | 0.632 | 21.985 | 0.00266994885 | 0.0012218 | 1186 / 15 |
| NeXDE dev22 eager MLX | 1500 | 4.378 | 2.273 | 2.625 | 0.00267018797 | 0.0012246 | 952 / 14 |
| NeXDE dev22 CUDA XLA | 1500 | 6.310 | 0.132 | 6.201 | 0.0026643842 | 0.0012165 | 1497 / 160 |
| NeXDE dev21 compiled MLX | 1500 | 22.453 | 0.678 | 21.964 | 0.00266994885 | 0.0012218 | 1186 / 18 |
| Compiled MLX generic AD | 1500 | 54.297 | 1.027 | 53.500 | 0.00268523768 | 0.0012326 | 1365 / 17 |
| Compiled MLX jet AD | 1500 | 40.840 | 1.106 | 40.012 | 0.00266401353 | 0.0012159 | 1243 / 29 |
| Compiled MLX generic AD, direct | 1500 | 54.235 | 0.928 | 53.509 | 0.00268523768 | 0.0012326 | 1359 / 16 |
| Compiled MLX jet AD, direct | 1500 | 41.000 | 1.011 | 40.225 | 0.00266401353 | 0.0012159 | 1237 / 24 |
| Compiled JAX JVP | 1500 | 6.726 | 0.131 | 6.627 | 0.0026544251 | 0.0012098 | 1505 / 130 |
| Compiled JAX jet AD | 1500 | 6.332 | 0.095 | 6.252 | 0.00266306032 | 0.0012158 | 1487 / 129 |
| PINNx 0.0.4 | 1500 | 11.702 | 0.153 | 11.594 | 0.00275669829 | 0.0012603 | 2182 / 160 |
| MLX generic AD L-BFGS, direct | 150 | 40.200 | 0.175 | 40.086 | 0.00121398992 | 0.002441 | 1329 / 10 |
| MLX jet AD L-BFGS, direct | 150 | 29.622 | 0.150 | 29.546 | 0.000859285414 | 0.0011735 | 1213 / 19 |

### Inverse field

| Method | Iterations | Fresh s | Warm s | Target s | Common loss | Held-out relative L2 | Host / device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeXDE dev22 compiled MLX | 1500 | 31.533 | 0.891 | 30.914 | 0.00673798565 | 0.0086182 | 1248 / 10 |
| NeXDE dev22 eager MLX | 1500 | 4.532 | 2.326 | 2.951 | 0.00673798705 | 0.0086182 | 1096 / 10 |
| NeXDE dev22 CUDA XLA | 1500 | 7.226 | 0.149 | 7.090 | 0.00673799636 | 0.0086182 | 1555 / 144 |
| NeXDE dev21 compiled MLX | 1500 | 31.533 | 0.892 | 30.909 | 0.00673798565 | 0.0086182 | 1247 / 10 |
| Compiled MLX generic AD | 1500 | 49.383 | 1.842 | 48.160 | 0.00673798518 | 0.0086182 | 1481 / 14 |
| Compiled MLX jet AD | 1500 | 40.424 | 1.253 | 39.578 | 0.00673799077 | 0.0086182 | 1272 / 14 |
| Compiled MLX generic AD, direct | 1500 | 49.240 | 1.659 | 48.073 | 0.00673798518 | 0.0086182 | 1473 / 14 |
| Compiled MLX jet AD, direct | 1500 | 40.571 | 1.226 | 39.710 | 0.00673799077 | 0.0086182 | 1294 / 13 |
| Compiled JAX JVP | 1500 | 8.965 | 0.180 | 8.821 | 0.00673797959 | 0.0086181 | 1575 / 130 |
| Compiled JAX jet AD | 1500 | 7.100 | 0.111 | 7.008 | 0.00673799822 | 0.0086182 | 1536 / 129 |
| PINNx 0.0.4 | 1500 | 11.970 | 0.214 | 11.818 | 0.00673800195 | 0.0086183 | 2227 / 144 |
| MLX generic AD L-BFGS, direct | 150 | 33.118 | 0.209 | 33.009 | 6.42009327e-05 | 0.00053155 | 1437 / 10 |
| MLX jet AD L-BFGS, direct | 150 | 28.161 | 0.177 | 28.069 | 5.77245046e-05 | 0.00053388 | 1238 / 8 |

## Reproduce the scoring

The uncompressed result has SHA-256 `e65cc6346122ad9cc8529d92387a4550fc20471f8d7e59f63e29bcb296f6bdcb`. The replay metadata supplies wheel, script, and dependency hashes. The recorded driver and current driver schedule the same trials. The driver patch preserves the original scoring implementation, which predated the explicit common-loss check. [Recorded driver patch](inverse-adam-recorded-driver.patch) · [Replay and current scorer](replay_public_eager.py)

```sh
gzip -dc benchmarks/experimental/cuda-affine-mse/eager-dev22-inverse-adam.jsonl.gz > inverse-adam.jsonl
python benchmarks/experimental/cuda-affine-mse/replay_public_eager.py --summary inverse-adam.jsonl
```
