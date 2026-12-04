# Narrow affine products on CUDA XLA

NeXDE dev47 replaces the narrow coordinate and scalar output products with fixed-shape reductions on eligible grouped CUDA XLA float32 networks on Blackwell. The first layer accumulates coordinate weights, bias and derivative contributions together. The scalar readout uses a dot reduction and a broadcast for its adjoint. The hidden-layer matrix products and group-local derivatives remain in use. [Frozen development plan](PLAN.md)

## Development screen

All 90 fresh processes completed 1,500 observed Adam updates. All 135 same-seed comparisons qualified on common final loss and independent accuracy. Across the eight active narrow-product pairs, dev46 with the new reductions used 19.8% less warm time and 0.4% less fresh time than the installed dev46 wheel at the paired medians. Time to target rose 1.1%. The largest absolute same-seed final-loss difference was 2.47%. [All trials, final losses, and peak memory](small-products.jsonl)

Against the fastest qualifying compiled JAX control for each clock, the same eight development pairs used 27.3% less fresh time, 26.6% less warm time, and 23.7% less time to target at the medians. The largest absolute same-seed final-loss difference against the warm controls was 2.88%.

| Workload | Fresh / warm / target ratio versus installed dev46 | Largest final loss difference |
|---|---:|---:|
| 4,096-point 2D Poisson | 0.939 / 0.837 / 0.946 | 1.33% |
| 8,192-point 2D Poisson | 0.996 / 0.785 / 1.015 | 1.82% |
| 4,096-point heat | 0.994 / 0.815 / 1.005 | 2.47% |
| 8,192-point heat | 1.017 / 0.772 / 1.044 | 1.54% |

The smaller differential operator also qualified on the two large Poisson cases and used 11.6% less warm time than dev46 at the four-pair median. The affine reductions accelerated both Poisson and heat and are used in the installed preview. Caputo uses a first derivative inside its quadrature and retained the existing schedule under the value-only guard. The beam, bundle, and inverse guard also used the existing route. The raw rows retain those observations. [Earlier operator and heat measurements](../cuda-xla-contracted-operator/README.md) · [Earlier loop measurements](../cuda-xla-loop-schedule/README.md)

CPU-XLA compared initialized and trained states with independent autodiff. The largest relative gradient discrepancy was 2.33 × 10⁻⁶ in float32 and 4.03 × 10⁻¹⁵ in float64. [Verification source](verify_math.py) · [Proof output](verify-math.log)

## Installed dev47 on the large PDEs

The Linux wheel activated the reductions on all 12 large-PDE seeds. All 60 processes completed 1,500 observed updates and all 48 same-seed comparisons passed the accuracy and common final-loss checks. At the paired medians, dev47 used 30.4% less fresh time, 26.6% less warm fitting time, and 27.7% less time to target than the fastest qualifying compiled JAX control for each clock. The largest absolute final-loss difference against the selected controls was 2.10%. Warm fitting used 20.0% less time than installed dev46. [Paired scores](installed-large-pde-score.json) · [All times, final losses, errors, memory, and wheel hashes](installed-large-pde.jsonl)

Each cell lists the dev47 median followed by the median for the fastest qualifying warm control. The paired speed change uses the three seed ratios.

| Workload | Warm s | Less warm time | Final common loss | Independent field L₂ |
|---|---:|---:|---:|---:|
| 4,096-point 2D Poisson | 0.1403 / 0.1817 | 22.3% | 0.0245256107 / 0.0244402438 | 1.124% / 1.123% |
| 8,192-point 2D Poisson | 0.1897 / 0.2901 | 34.6% | 0.0219165757 / 0.0217847712 | 1.287% / 1.281% |
| 4,096-point heat | 0.1228 / 0.1621 | 23.4% | 0.0053021791 / 0.0052829790 | 1.144% / 1.146% |
| 8,192-point heat | 0.1652 / 0.2328 | 28.9% | 0.0049644085 / 0.0049800165 | 1.158% / 1.158% |

## Reproduce

Select one NVIDIA device with `CUDA_VISIBLE_DEVICES`, set `CUDA_HOME`, and install the versions from the run metadata. The installed confirmation repeats the prior full roster with a longer timeout for the compiled MLX beam controls. [Installed plan](INSTALLED_PLAN.md)

```sh
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-small-products
python "$probe/run_screen.py" --wheel "$DEV46_WHEEL" > small-products.jsonl
python "$probe/verify_math.py"
python "$probe/replay_wheel.py" --focus-large --wheel "$DEV47_WHEEL" \
  --reference-python "$DEV46_PYTHON" --reference-wheel "$DEV46_WHEEL" > installed-large-pde.jsonl
python "$probe/replay_wheel.py" --wheel "$DEV47_WHEEL" \
  --reference-python "$DEV46_PYTHON" --reference-wheel "$DEV46_WHEEL" --timeout 420 > installed.jsonl
python "$probe/replay_wheel.py" --score installed.jsonl --markdown
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```
