# Equal-update speed and loss audit

The primary score pairs the same seed, data, model, precision, and optimizer budget. Both arms must finish the same number of planned updates and meet the independent field and coefficient checks. For each pair, NeXDE's final common loss may exceed the reference loss by at most the greater of 5% or the numerical floor of `1e-12` in float64 and `1e-8` in float32. The scorer applies these rules per pair before aggregating the times. [Protocol](nexde-protocol.md) · [Scoring code](summarize_nexde.py)

All 42 published-library pairs passed at 1,500 Adam updates. The largest absolute relative difference in final common loss was 0.198%, in a Poisson pair. NeXDE used less fresh time against all seven tested libraries on both equations. TorchPhysics led one of the 14 warm comparisons, on the 4,096-point heat equation, by 0.2%. [Every library's times, losses, and errors](published-cpu-dev8.md)

The dev28 follow-up verified each optimizer's count on one seed against all seven libraries. The dev29 moving-domain replay counted each optimizer invocation and recorded accepted line-search steps separately. [Verified Adam counts](published-cpu-dev28.md) · [Counted L-BFGS runs](moving-quadrature/README.md)

The 13-workload dev12 representative replay has 39 qualified equal-update pairs on each platform. Each timing ratio is the median NeXDE time divided by the fastest eligible comparator time for that seed and clock. The 15% gate needs the one-sided 95% upper ratio to be at most 0.85.

| Device | Fresh ratio / upper | Warm ratio / upper | Target ratio / upper |
|---|---:|---:|---:|
| Apple CPU | **0.644 / 0.659** | 0.927 / 0.935 | **0.316 / 0.340** |
| Apple Metal | **0.659 / 0.706** | **0.613 / 0.627** | **0.787 / 0.789** |
| NVIDIA CUDA | **0.757 / 0.769** | 2.744 / 2.755 | 0.859 / 0.861 |

The current scorer gives the two staged inverse fits in dev12 a target-time result. Their 220-update budgets leave six of the 39 staged-policy pairs without an equal-update score on each device. CPU and CUDA warm fitting remain above the 15% goal in the original 1,500-update suite. [Representative raw data](data/representative-dev12/) · [Earlier staged experiment](representative-dev12.md)

The dev22 CUDA follow-up replayed both inverse problems using 1,500 Adam iterations and three paired seeds per problem. Eager NeXDE used 34.0% less fresh time than compiled JAX jet AD and took 22.32 times the warm fit time. Final common loss was within 0.34% for every eager pair. [CUDA inverse times and losses](experimental/cuda-affine-mse/eager-dev22-inverse-adam.md)

On the dev28 CUDA heat and inverse replay, both NeXDE routes and PINNx reported 1,500 completed updates. NeXDE MLX took 1.81 and 4.66 times PINNx’s warm fit time on heat and inverse diffusion respectively. The per-seed paired loss and independent field and coefficient gates passed on both cases against PINNx. [Installed wheel results](cuda-dev28/README.md)

The installed dev30 CUDA stencil replay records 1,500 optimizer updates on every arm. Across 12 same-seed pairs, the packaged stencils reduced warm time by 38.7% against the eager array route at identical loss. Compiled JAX led the warm clock, and its final losses were within 1.88% of the ordered CUDA route. [Installed stencil comparisons](experimental/eager-derivatives/cuda-installed.md)

The CUDA command-buffer experiment ran six workloads at the same 1,500 observed Adam updates and completed every loss and accuracy check. Warm time against the fastest compiled JAX control was 7.7% lower at the median, with misses on the beam and Caputo. [Times, final losses, and raw pairs](experimental/cuda-xla-state/command-buffer.md)

The frozen follow-up qualified all 39 equal-update pairs over 13 CUDA workloads. Relative to the fastest compiled JAX control, the experimental loop used 13.3% less total time and 9.2% less warm fit time. The beam, Caputo, and condition bundle lost the warm comparison. Its largest absolute same-seed final loss difference was 3.01%. [Full matrix, loss, and memory](experimental/cuda-xla-state/confirmation.md)

## Reproduce

```sh
python benchmarks/summarize_nexde.py --markdown benchmarks/data/published-dev8/*.jsonl \
  benchmarks/data/representative-dev12/cpu.jsonl benchmarks/data/representative-dev12/metal.jsonl \
  benchmarks/data/representative-dev12/cuda.jsonl
python benchmarks/compare_representative_schedules.py \
  --summary benchmarks/data/representative-dev12/cuda.jsonl --markdown
```
