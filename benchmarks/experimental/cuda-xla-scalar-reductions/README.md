# CUDA scalar reduction and optimizer block screens

On an NVIDIA RTX PRO 5000 Blackwell, all 96 fresh processes completed 1,500 observed float32 Adam updates. All 180 same-seed comparisons passed the initial loss and gradient, final common loss, and held-out accuracy checks. The largest change in final loss from installed NeXDE dev49 was 0.922%, for the condition bundle. The independent controls used the same models, data, weights, update count, precision, and optimizer settings. The Caputo, heat and inverse guard runs retained the existing routes. [Scalar plan](PLAN.md) · [Block plan](LOOP_PLAN.md) · [Scalar records](scalar.jsonl) · [Block records](loop.jsonl)

The tables show medians of the paired ratios at two seeds per workload. The first number is fresh time relative to installed dev49, the second is warm time relative to dev49, and the third is warm time relative to the fastest qualifying compiled JAX control. The two screens use different seeds.

| Scalar reduction screen | Beam fresh / warm / JAX warm | Bundle fresh / warm / JAX warm |
|---|---:|---:|
| Installed dev49 | 1.000 / 1.000 / 1.005 | 1.000 / 1.000 / 1.105 |
| Thin affine reductions | 1.096 / 1.030 / 1.035 | 1.121 / 0.931 / 1.022 |
| Fixed affine residual table | 0.981 / 0.984 / 0.988 | 1.043 / 0.972 / 1.069 |
| Both reductions | 1.001 / 0.976 / 0.981 | 1.064 / 0.970 / 1.065 |
| Both reductions and fourth-order tanh transpose | 0.966 / 0.965 / 0.969 | 1.089 / 0.919 / 1.012 |

| Optimizer block screen | Beam fresh / warm / JAX warm | Bundle fresh / warm / JAX warm |
|---|---:|---:|
| Installed dev49 | 1.000 / 1.000 / 1.032 | 1.000 / 1.000 / 1.042 |
| Direct univariate tanh | 0.979 / 0.981 / 1.013 | 1.031 / 1.004 / 1.047 |
| Fixed full loop with exact partial loop | 1.173 / 1.043 / 1.077 | 1.122 / 1.212 / 1.263 |
| Packed Adam state | 0.951 / 1.024 / 1.057 | 0.981 / 1.356 / 1.413 |
| Direct tanh and fixed full loop | 1.129 / 1.035 / 1.068 | 1.102 / 1.130 / 1.178 |

Both screens missed the planned 10% warm improvement gate. The best warm beam arm used 3.5% less warm time and 3.4% less fresh time than dev49. The best warm bundle arm used 8.1% less warm time and took 8.9% longer fresh. CPU-XLA independently checked the direct first- and fourth-order Taylor derivatives and their transposes in float32 and float64. The largest absolute float32 transpose difference was 1.2 × 10⁻⁶. Both block variants agreed with the Adam recurrence at every count from 1 through 50.

## Reproduce

Install the Linux dev49 wheel named in the records and select the authorized GPU by UUID. The code uses the public training path with candidate changes applied only inside its benchmark process.

```sh
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
probe=benchmarks/experimental/cuda-xla-scalar-reductions
python "$probe/screen.py" --wheel "$NEXDE_WHEEL" > scalar.jsonl
python "$probe/loop_screen.py" --wheel "$NEXDE_WHEEL" > loop.jsonl
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```
