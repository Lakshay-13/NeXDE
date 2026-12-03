# CPU affine residual reuse at 1,500 updates

NeXDE binds eligible affine residuals and hard constraints into fixed pointwise weights once. CPU Adam uses those weights to evaluate the residual and its transpose after each network pass. General residuals, trainable coefficients, and groups with different derivative support use the expression graph.

The installed 0.9.4.dev28 replay completed 120 fresh trials on an Apple M3 Max. All 24 pairs against dev27 passed the 1,500-update gate, the final common-loss gate, and the independent field and coefficient checks. The largest same-seed relative final-loss difference was 0.258%, on heat. The initial parameter gradients differed by at most `1.86e-16` in relative norm. [Frozen protocol](PROTOCOL.md) · [All trials and pairs](apple.jsonl) · [Hashes](SHA256SUMS)

## Native CPU and compiled CPU-XLA

The first three numeric columns show the median paired dev28 to dev27 time ratio for the native CPU. The final two columns compare dev28 CPU-XLA with the faster qualifying compiled JAX JVP or JAX jet control for each seed and clock. A ratio below 1 means NeXDE used less time.

| Workload | Native fresh | Native warm | Native target | CPU-XLA fresh vs JAX | CPU-XLA warm vs JAX |
|---|---:|---:|---:|---:|---:|
| 1D Poisson, 1,024 points | 0.971 | 0.958 | 0.991 | 0.894 | 0.858 |
| 2D Poisson, 8,192 points | 1.024 | 1.023 | 1.032 | 0.785 | 0.720 |
| Heat, 4,096 points | 0.973 | 0.969 | 0.976 | 0.844 | 0.778 |
| Inverse diffusion | 1.002 | 1.001 | 1.004 | 0.941 | 0.939 |
| Fourth-order clamped beam | 0.971 | 0.962 | 0.994 | 0.587 | 0.392 |
| Condition bundle | 0.959 | 0.947 | 0.965 | 0.984 | 1.028 |
| Spherical shell | 0.889 | 0.872 | 0.925 | 0.833 | 0.763 |
| Index-1 system | 0.934 | 0.902 | 0.973 | 0.940 | 0.853 |

Native CPU used 3.1% less fresh time and 4.2% less warm time across the 24 pairs against dev27. The spherical shell and index-1 system used 12.8% and 9.8% less warm time. On the 8,192-point Poisson fit, native CPU took 2.3% more warm time than dev27. CPU-XLA used 21.5% less fresh time and 28.0% less warm time than the faster tested JAX control on that workload.

Across these eight workloads, CPU-XLA's paired median warm ratio against the two JAX controls was 0.814, with a one-sided 95% upper ratio of 0.816. Its fresh ratio of 0.877 missed the 0.85 threshold. The native CPU ratio against the same controls was 0.527 fresh and 1.221 warm. These results cover the CPU development suite. [Cross-device representative results](../equal-updates.md)

## Final common loss and memory

Each cell lists the medians for dev27 native CPU, dev28 native CPU, and dev28 CPU-XLA, in that order. The raw trials also retain the absolute timings, reference losses, per-seed held-out errors, and coefficient errors.

| Workload | Final common loss | Held-out relative L2 | Peak host MiB |
|---|---:|---:|---:|
| 1D Poisson | 6.93031e-4 / 6.93031e-4 / 6.93031e-4 | 0.0136% / 0.0136% / 0.0136% | 57.6 / 58.0 / 314.1 |
| 2D Poisson, 8,192 points | 0.02085539 / 0.02085539 / 0.02085540 | 1.196% / 1.196% / 1.196% | 117.5 / 118.0 / 356.8 |
| Heat, 4,096 points | 0.00362443 / 0.00362367 / 0.00362357 | 0.8995% / 0.8995% / 0.8978% | 78.9 / 78.9 / 331.1 |
| Inverse diffusion | 0.00189622 / 0.00189622 / 0.00189622 | 0.1189% / 0.1189% / 0.1191% | 65.0 / 58.2 / 318.2 |
| Fourth-order clamped beam | 1.70801e-5 / 1.70801e-5 / 1.70801e-5 | 0.0429% / 0.0429% / 0.0429% | 71.6 / 61.6 / 324.2 |
| Condition bundle | 0.00119961 / 0.00119961 / 0.00119961 | 1.7337% / 1.7337% / 1.7337% | 57.8 / 57.8 / 313.2 |
| Spherical shell | 0.00119490 / 0.00119490 / 0.00119490 | 0.6646% / 0.6646% / 0.6646% | 78.1 / 78.8 / 345.4 |
| Index-1 system | 2.19348e-5 / 2.19348e-5 / 2.19348e-5 | 0.2939% / 0.2939% / 0.2939% | 59.5 / 55.1 / 302.3 |

## Reproduce

Install the dev27 and dev28 wheels in separate environments with the numerical dependency versions recorded in the metadata. Run the replay with dev28's Python. The original one-seed experiment predates the installed confirmation and has its own raw records. [Prototype](pilot/screen.py) · [Pilot trials](pilot/screen.jsonl)

The final verification wheel adds a guard for explicitly typed NumPy loss weights. Across 49 CPU case and seed checks, the timing and verification wheels selected the same residual paths and produced identical loss, gradients, parameters, and predictions after 17 updates. [Wheel hashes and installed checks](../data/nexde-094dev28-verification.json)

```sh
python benchmarks/cpu-affine-mse/replay.py --wheel "$NEW_WHEEL" \
  --stock-python "$DEV27_PYTHON" --stock-wheel "$DEV27_WHEEL" > cpu-affine.jsonl
```
