# One derivative plan for large CUDA PDE batches

The installed dev46 Linux wheel ran 50 fresh processes on the RTX PRO 5000 Blackwell. All completed exactly 1,500 observed full-batch float32 Adam updates. All 60 candidate-control comparisons passed the initial-gradient, common final-loss, and independent accuracy checks. The shared derivative plan activated on the eight 4,096- and 8,192-point Poisson and heat pairs. The inverse-diffusion and small Poisson guards selected the existing route. [Frozen plan](PLAN.md) · [Raw timings, errors, memory, and wheel hash](shared-jets.jsonl)

Across the eight active pairs, the common plan saved 4.3% median fresh time and added 3.1% median warm time against installed dev46. The maximum absolute relative final-loss difference from dev46 was 4.29%. Against the fastest qualifying compiled JAX arm for each clock, median fresh time fell 29.1% and warm time fell 5.7%. The installed route remained faster in warm fitting on seven of the eight active pairs. [Run and comparison records](shared-jets.jsonl)

| Workload | Extra point–derivative rows | Fresh / warm ratio vs installed dev46 | Fresh / warm ratio vs compiled JAX |
|---|---:|---:|---:|
| 2D Poisson, 4,096 points | 25.0% | 0.910 / 1.033 | 0.702 / 0.952 |
| 2D Poisson, 8,192 points | 25.0% | 0.963 / 1.028 | 0.681 / 0.834 |
| Heat, 4,096 points | 17.6% | 0.927 / 1.031 | 0.713 / 0.973 |
| Heat, 8,192 points | 17.6% | 1.001 / 1.019 | 0.688 / 0.957 |

CPU-XLA compared the same two loss and gradient implementations in float32. Initial relative gradient discrepancies were below 2.7 × 10⁻⁷ on the four large fits. The installed grouped route remains the warm-fitting baseline for CUDA. [Independent math check](verify_math.py) · [Proof output](verify-math.log) · [Representative CUDA timing scores](../cuda-beam-control/README.md)

## Reproduce

Use the installed Linux wheel and dependency versions recorded in the metadata. Set `CUDA_VISIBLE_DEVICES` to a single NVIDIA GPU UUID and `CUDA_HOME` to the CUDA installation.

```sh
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-shared-jets
python "$probe/replay.py" --wheel "$DEV46_WHEEL" > shared-jets.jsonl
python "$probe/verify_math.py"
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```
