# Contracting second-order scalar operators on CUDA

The contracted route keeps the first partials required by the chain rule and carries one combination of derivatives through each hidden layer. For 2D Poisson it replaces the two second partials with one Laplacian. For heat it combines the first time partial and second spatial partial. The original point sets, loss reduction, boundary conditions and Adam updates remain in use. [Frozen plan](PLAN.md) · [Implementation](operator_contraction.py)

## Equal-update measurements

All 55 fresh processes completed 1,500 observed float32 Adam updates on an NVIDIA RTX PRO 5000 Blackwell. All 66 comparisons qualified on same-seed loss and independent accuracy. The contraction reduced Poisson warm time by 9.4–12.5% at the two case medians and increased heat warm time by 20.9–24.4%. Across the eight active pairs, fresh time rose 1.4% and warm time rose 6.7%. The largest relative final-loss difference from installed dev46 was 1.91%. The broad route missed the development threshold. [Per-seed times, losses, errors and memory](operator-contraction.jsonl)

Time ratios use the contracted fit as the numerator. The external denominator is the fastest qualifying compiled JAX control for each seed and clock. Loss columns report the median common objective at update 1,500.

| Workload | Derivative planes | Fresh / warm vs dev46 | Fresh / warm vs JAX | Final loss dev46 / contraction |
|---|---:|---:|---:|---:|
| 4,096-point 2D Poisson | 5 → 4 | 0.962 / 0.906 | 0.690 / 0.827 | 0.011165755 / 0.011230094 |
| 8,192-point 2D Poisson | 5 → 4 | 0.968 / 0.875 | 0.703 / 0.741 | 0.012432095 / 0.012432777 |
| 4,096-point heat | 4 → 3 | 1.038 / 1.209 | 0.782 / 1.172 | 0.004046813 / 0.004063754 |
| 8,192-point heat | 4 → 3 | 1.088 / 1.244 | 0.754 / 1.172 | 0.004692819 / 0.004659702 |

The small 1D Poisson, inverse diffusion and condition-bundle controls used the installed route and returned the same final loss as dev46. Their timings are included in the raw record.

## Independent derivative check

CPU-XLA checked the initial and trained states of Poisson, heat and a differential operator containing a mixed partial, first derivative and value term. The largest relative difference from independent JAX autodiff was 1.29 × 10⁻⁶ in float32 and 2.03 × 10⁻¹⁵ in float64. At update 57, the public trainer evaluated the original residual and the contracted residual to within 9.62 × 10⁻⁸ relative loss difference. [Verification source](verify_math.py) · [Proof output](verify-math.log)

## Reproduce

Install the dev46 Linux wheel and the versions from the run metadata. Set `CUDA_VISIBLE_DEVICES` to one NVIDIA GPU UUID and `CUDA_HOME` to the CUDA installation. [Equal-update rules](../../equal-updates.md)

```sh
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-contracted-operator
python "$probe/run_screen.py" --wheel "$DEV46_WHEEL" > operator-contraction.jsonl
python "$probe/verify_math.py"
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```
