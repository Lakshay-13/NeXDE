# Analytic activation in a periodic two-field PDE

This installed-wheel replay changes the first hidden layer from sine to `sin(z) + 0.05*z³` and uses GELU in the second layer. The coupled equations include mixed second derivatives and have the independent targets `sin(x+y)` and `0.5*cos(x-y)`. NeXDE takes the formula as a string. DeepXDE uses the same function as a callable in its PyTorch FNN and evaluates the equations through its Hessian API. The compiled JAX and MLX controls use array autodiff for the mixed Hessian and the parameter gradient. [Frozen protocol](expression-protocol.json) · [Runner](replay.py)

All arms start with the same weights, collocation points, `4–32–32–2` network, mean-square residual objective, and learning-rate schedule for a given seed. The runner verifies 1,500 completed Adam updates per arm. Every 100 updates it checks both fields on 1,024 independent points. The fixed-budget loss is the sum of the two mean squared residuals at update 1,500. CPU uses float64. Metal and CUDA use float32.

Fresh time includes process startup, preparation, compilation, optimizer updates, synchronization, and validation. Warm time sums updates after the first 50. Time to target ends at the first held-out check with both field errors and the pooled error at or below 2.5%. Host memory is peak RSS. Device memory uses the runtime allocation counter where available. DeepXDE on Metal reports sampled MPS driver allocation.

## Same-update times and losses

The cells show separate medians across three seeds. Speed changes below the table use the median of paired ratios. Those ratios can differ from dividing the two time medians.

| Device | Method | Fresh s | Warm s | Target s | Final common loss | Field u L2 | Field v L2 | Host MiB | Device MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | NeXDE NumPy | 12.935 | 12.392 | 1.799 | 7.4970327e-05 | 0.103% | 0.159% | 168.8 | — |
| Apple CPU | NeXDE CPU-XLA | 5.560 | 4.253 | 1.716 | 7.4970327e-05 | 0.103% | 0.159% | 335.6 | — |
| Apple CPU | Compiled JAX Hessian | 11.985 | 10.505 | 2.519 | 7.4970327e-05 | 0.103% | 0.159% | 441.3 | — |
| Apple CPU | DeepXDE PyTorch | 54.546 | 48.420 | 10.960 | 7.4970327e-05 | 0.103% | 0.159% | 750.3 | — |
| Apple Metal | NeXDE Metal | 4.180 | 1.050 | 3.237 | 7.4970500e-05 | 0.103% | 0.159% | 80.8 | 254.4 |
| Apple Metal | Compiled MLX Hessian | 4.901 | 1.506 | 3.555 | 7.4970412e-05 | 0.103% | 0.159% | 89.8 | 148.8 |
| Apple Metal | DeepXDE PyTorch | 11.249 | 6.626 | 5.290 | 7.4970427e-05 | 0.103% | 0.159% | 583.2 | 58.7 sampled |
| NVIDIA CUDA | NeXDE CUDA MLX | 1.875 | 0.981 | 0.930 | 7.4970449e-05 | 0.103% | 0.159% | 973.8 | 117.1 |
| NVIDIA CUDA | NeXDE CUDA XLA | 5.742 | 0.191 | 5.518 | 7.4970478e-05 | 0.103% | 0.159% | 1456.0 | 162.9 |
| NVIDIA CUDA | Compiled JAX Hessian | 7.343 | 0.232 | 7.127 | 7.4970507e-05 | 0.103% | 0.159% | 1533.1 | 172.0 |
| NVIDIA CUDA | Compiled MLX Hessian | 3.332 | 2.243 | 1.300 | 7.4970529e-05 | 0.103% | 0.159% | 1078.5 | 65.8 |
| NVIDIA CUDA | DeepXDE PyTorch | 15.657 | 12.343 | 4.475 | 7.4970347e-05 | 0.103% | 0.159% | 1497.1 | 65.8 |

On Apple CPU, NeXDE CPU-XLA used 53.7% less fresh time, 59.5% less warm fit time, and 31.9% less time to target than compiled JAX. The NumPy route took 7.7% more fresh time and 17.7% more warm time than compiled JAX. On Apple Metal, NeXDE used 5.1% less fresh time and 30.3% less warm time than compiled MLX. It took 4.3% more time to target at the paired median. [Apple CPU raw records](expression-cpu.jsonl) · [Apple Metal raw records](expression-metal.jsonl)

On NVIDIA, NeXDE CUDA MLX used 39.6% less fresh time at the paired median against the fastest eligible external control per seed. Its warm fit took 4.22 times as long as compiled JAX. NeXDE CUDA XLA used 17.5% less warm time than compiled JAX and 69.4% more fresh time than compiled MLX at the paired median. The CUDA record includes a slow first compiled MLX trial. All 36 paired comparisons across the three devices qualified, and the largest same-seed final loss difference was below 0.00018%. Every fit first reached the independent target at update 200. [CUDA raw records](expression-cuda.jsonl)

## Installed analytic ODE

The installed public Python and CLI example fits a separate ODE with analytic solution `sin(x) + 0.05*x³`. The same activation works in a local MCP fit request and survives checkpoint save and resume. The ODE passed with independent relative L2 below `4.55e-7` on Apple and Linux CPU and CPU-XLA, Apple Metal and MPS, and NVIDIA PyTorch CUDA eager and compiled, CUDA MLX, and CUDA XLA. The full installed test suites passed 479 tests on Apple and 516 on Linux, with the usual unavailable-device skips. The legacy replay reproduced the weights from pinnrun 0.1.6 and the resumed predictions from pinnfit 0.6.0 exactly. [Example](../../../examples/expression_activation.py) · [Regression tests](../../../tests/test_activations.py) · [Installed checks and artifact hashes](expression-installed.jsonl)

Two process workers completed the two seeded fits on Apple CPU and Metal. On Linux, the public `solve` call produced the same predictions with one serial worker and two processes on CPU, CPU-XLA, PyTorch CUDA and CUDA MLX. On CUDA XLA the largest prediction difference was `5.96e-8`. Every repeated fit used the same two seeds, 14063 and 4202800060. [Repeat API](../../../docs/python.md#repeat-a-fit) · [Per-route discrepancies](expression-installed.jsonl)

## Reproduce

Install the measured preview wheel and the dependency versions in the raw metadata. Run on an idle target device, with the GPU selected by its UUID when measuring CUDA. [Source and raw checksums](expression.SHA256SUMS)

```sh
python benchmarks/experimental/activations/replay.py --expression-activation --device cpu --wheel "$WHEEL"
python benchmarks/experimental/activations/replay.py --expression-activation --device metal --wheel "$WHEEL"
python benchmarks/experimental/activations/replay.py --expression-activation --device cuda --wheel "$WHEEL"
```
