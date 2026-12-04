# Installed ordered CUDA derivatives

The NeXDE 0.9.4.dev30 Linux wheel completed 36 fresh processes on an RTX PRO 5000 Blackwell. Each arm ran 1,500 counted Adam iterations on every seed, with the same float32 problem, model, initial weights, learning rates, and collocation samples. Final loss uses the same weighted objective for all arms. The eager array control uses the same installed wheel with the stencil loader disabled during trainer creation. [Per-seed results](cuda-installed.jsonl) · [Replay driver](cuda_timing.py) · [Artifact and test verification](dev30-verification.json)

All 12 pairs against the eager array path finished with identical parameters, Adam moments, final loss, and held-out checks. The packaged stencils used 20.7% less median fresh time and 38.7% less median warm fit time. Against compiled JAX jet AD, all 12 pairs passed the field, coefficient, and same-seed loss gates. The largest final loss difference was 1.88%. NeXDE used 58.0% less median fresh time and reached the independent target 70.2% sooner. Its warm fit took 11.35 times as long.

## Paired time ratios

Each ratio is the median of the NeXDE ordered-CUDA time divided by the corresponding same-seed control time. Fresh includes process setup and compilation through final validation. Warm excludes the first block. The target clock ends at the first independent validation that passes the common field and coefficient limits.

| Workload | Eager array fresh | Eager array warm | Eager array target | JAX fresh | JAX warm | JAX target |
|---|---:|---:|---:|---:|---:|---:|
| 2D Poisson, 8,192 points | 0.766 | 0.556 | 0.875 | 0.375 | 4.893 | 0.288 |
| Heat, 4,096 points | 0.831 | 0.661 | 0.943 | 0.403 | 8.908 | 0.272 |
| Fourth-order clamped beam | 0.592 | 0.316 | 0.960 | 0.458 | 13.638 | 0.330 |
| Inverse diffusion | 0.879 | 0.745 | 0.960 | 0.597 | 17.644 | 0.411 |

## Time, loss, accuracy, and memory

Values are medians across three seeds. The full records retain each seed and coefficient error.

| Workload | Arm | Fresh s | Warm s | Target s | Common loss | Held-out relative L2 | Host / GPU MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 2D Poisson, 8,192 points | NeXDE ordered CUDA | 3.541 | 1.407 | 2.673 | 0.0221155807 | 0.01294 | 992 / 148 |
| 2D Poisson, 8,192 points | NeXDE eager array | 4.624 | 2.475 | 3.070 | 0.0221155807 | 0.01294 | 988 / 410 |
| 2D Poisson, 8,192 points | Compiled JAX jet AD | 9.352 | 0.287 | 9.116 | 0.0217847712 | 0.012812 | 1576 / 130 |
| Heat, 4,096 points | NeXDE ordered CUDA | 3.565 | 1.406 | 2.363 | 0.00525778066 | 0.011475 | 990 / 44 |
| Heat, 4,096 points | NeXDE eager array | 4.252 | 2.107 | 2.507 | 0.00525778066 | 0.011475 | 986 / 82 |
| Heat, 4,096 points | Compiled JAX jet AD | 8.836 | 0.158 | 8.696 | 0.00528297899 | 0.011456 | 1568 / 130 |
| Fourth-order clamped beam | NeXDE ordered CUDA | 3.142 | 1.003 | 2.165 | 4.2657819e-05 | 0.00080576 | 957 / 18 |
| Fourth-order clamped beam | NeXDE eager array | 5.344 | 3.189 | 2.253 | 4.2657819e-05 | 0.00080576 | 963 / 33 |
| Fourth-order clamped beam | Compiled JAX jet AD | 6.939 | 0.074 | 6.855 | 4.26578918e-05 | 0.00080574 | 1479 / 130 |
| Inverse diffusion | NeXDE ordered CUDA | 3.790 | 1.706 | 2.590 | 0.00267018797 | 0.0012246 | 975 / 9 |
| Inverse diffusion | NeXDE eager array | 4.341 | 2.241 | 2.639 | 0.00267018797 | 0.0012246 | 952 / 14 |
| Inverse diffusion | Compiled JAX jet AD | 6.387 | 0.097 | 6.307 | 0.00266306032 | 0.0012158 | 1481 / 129 |

The activation fusion uses the same native derivative plan and float32 operation order as the eager array route. The measured work includes the fourth-order beam, and the comparison keeps the remaining compiled-JAX throughput gap visible. [Precision checks and prototype](README.md)

Across these workloads, median NeXDE setup through the initial gradient was 2.05–2.08 seconds. The same interval took 4.80–7.07 seconds for compiled JAX, followed by a 0.48–0.85 second first optimizer block. These costs are included in fresh time. [Per-trial setup and iteration timings](cuda-installed.jsonl)

## Reproduce

Use the Linux wheel with the recorded MLX, JAX, and NumPy versions. Set `NEXDE_CUDA_DEVICE` to the index or UUID of one physical GPU.

```sh
export CUDA_VISIBLE_DEVICES="$NEXDE_CUDA_DEVICE"
"$NEXDE_DEV30_PYTHON" benchmarks/experimental/eager-derivatives/cuda_timing.py --installed --frozen-seeds \
  --wheel "$NEXDE_DEV30_WHEEL" \
  --compile-report benchmarks/experimental/eager-derivatives/portable-cuda.json > cuda-installed.jsonl
```
