# Compiled CUDA mesh loss at 1,500 Adam updates

The replay ran 36 fits with the installed dev57 and dev58 wheels on an NVIDIA RTX PRO 5000 Blackwell. All 24 same-seed comparisons passed, and each fit completed exactly 1,500 Adam updates. The public `mesh_operator_solver(...).fit(...)` call used 30.8% less total time for the triangular case and 28.0% less for the tetrahedral case than dev57. The largest absolute relative final-loss difference in any pair was 0.000472%. The largest independent single-field error was 4.635%. [Frozen replay](LOSS_REPLAY.md) · [Raw records](loss-replay-dev58.jsonl)

A separate dev57 profile attributed 3.6 seconds in 2D and 3.5 seconds in 3D to the first standalone loss evaluation after the optimizer executable was available. Dev58 reads the scalar objective from the compiled Adam executable for eligible mesh fits. It discards the hypothetical update and preserves the stored weights, moments, and iteration. Regression tests check the optimizer state, objective replacement, and custom loss dispatch in float32 and float64. [Regression tests](../../../tests/test_mesh_operator.py)

## Compiled controls

The two JAX controls differentiate the same mesh equations, quadrature, and training objective and use the same compiled Adam loop and starting weights. **JAX reuse** reads the objective from that optimizer executable. **JAX value-only** compiles a separate objective function. Each percentage is the median of the three same-seed time ratios subtracted from one. A negative value indicates a longer time for dev58. The fastest JAX row uses the faster qualified comparator per seed and per clock.

| Case | Comparator | Qualified | Total time saved | Warm time saved | Target time saved | Max absolute relative loss difference |
|---|---|---:|---:|---:|---:|---:|
| 2D | NeXDE dev57 | 3/3 | 35.9% | −0.1% | −0.1% | 0.000159% |
| 2D | JAX reuse | 3/3 | 3.1% | 10.2% | 2.8% | 0.000232% |
| 2D | JAX value-only | 3/3 | 9.3% | 9.3% | 3.8% | 0.000384% |
| 2D | Fastest JAX per clock | 3/3 | 3.1% | 8.4% | 1.1% | — |
| 3D | NeXDE dev57 | 3/3 | 34.7% | 0.5% | 1.2% | 0.000103% |
| 3D | JAX reuse | 3/3 | 6.6% | 7.4% | 6.5% | 0.000269% |
| 3D | JAX value-only | 3/3 | 15.7% | 7.6% | 7.2% | 0.000144% |
| 3D | Fastest JAX per clock | 3/3 | 6.6% | 7.4% | 6.5% | — |

Both cases fell short of 15% on all three clocks against the fastest JAX control. The replay includes fresh process startup, compilation, fitting, and independent validation in total time. Warm time sums the synchronized update blocks after the first 50 updates. Target time includes everything through the first independent validation at or below 10% relative L2 for every field. The standalone dev57 loss evaluation occurs after the target check in this harness.

| Case | Method | Total s | Warm s | Target s | Final common loss | Held-out L2 | Host / device MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 2D | NeXDE dev57 | 9.943 | 0.389 | 6.064 | 0.000219960348 | 1.899% | 1686.4 / 133.8 |
| 2D | NeXDE dev58 | 6.369 | 0.389 | 6.019 | 0.000219960697 | 1.899% | 1574.5 / 133.2 |
| 2D | JAX reuse | 6.576 | 0.439 | 6.199 | 0.000219960188 | 1.899% | 1583.9 / 133.2 |
| 2D | JAX value-only | 6.943 | 0.435 | 6.206 | 0.000219959853 | 1.899% | 1586.2 / 133.2 |
| 3D | NeXDE dev57 | 10.180 | 0.452 | 6.344 | 0.000509696489 | 1.901% | 1732.2 / 133.7 |
| 3D | NeXDE dev58 | 6.649 | 0.452 | 6.269 | 0.000509697013 | 1.901% | 1629.1 / 133.7 |
| 3D | JAX reuse | 7.212 | 0.488 | 6.751 | 0.000509697013 | 1.901% | 1655.8 / 133.7 |
| 3D | JAX value-only | 7.890 | 0.492 | 6.755 | 0.000509697187 | 1.901% | 1661.9 / 133.7 |

## Public Python fit

Each value is a median across the same three seeds. The fit-phase clock can include first-block compilation. Dev58 can compile at the initial loss in the prepare phase and use that executable for fitting. The total clock captures both phases and validation. The fixed-step public fit reports accuracy after update 1,500.

| Case | Wheel | Total s | Prepare s | Fit phase s | Final common loss | Held-out L2 | Host / device MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 2D | NeXDE dev57 | 11.967 | 5.630 | 3.676 | 0.000219960086 | 1.899% | 1776.8 / 133.9 |
| 2D | NeXDE dev58 | 8.438 | 5.083 | 0.402 | 0.000219960726 | 1.899% | 1646.0 / 133.9 |
| 3D | NeXDE dev57 | 12.235 | 5.629 | 3.982 | 0.000509696256 | 1.901% | 1831.4 / 133.9 |
| 3D | NeXDE dev58 | 8.784 | 5.442 | 0.467 | 0.000509697478 | 1.901% | 1674.3 / 133.9 |

## Reproduce

The replay uses float32 and disables TF32, CUDA and JAX compilation caches, and XLA preallocation. It verifies both installed wheels against their supplied archives and records the wheel and workload hashes. The 2D case has 840 training rows and 462 held-out rows. The 3D case has 1,557 training rows and 1,198 held-out rows. Both use independent trajectories in rotated coordinate frames. [Runtime metadata and installation checks](loss-replay-installed.json) · [Original CPU, Metal, and CUDA comparison](RESULTS.md)

```sh
CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" python benchmarks/graph/temporal/replay_loss.py \
  --wheel "$DEV58_WHEEL" --reference-python "$DEV57_PYTHON" --reference-wheel "$DEV57_WHEEL"
```
