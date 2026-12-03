# Stationary L-BFGS replay in NeXDE 0.9.3.dev23

Every paired fit reached its independent target. Within each pair, the final common loss, held-out relative field error, coefficient error where applicable, and update count were identical. Timings include startup, setup, fitting, and synchronized validation. Fit time is the solver's timed training interval. Values are medians of three paired seeds.

| Device | Problem | dev22 fresh s | dev23 fresh s | dev22 fit s | dev23 fit s | Final common loss | Held-out relative L2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Apple CPU | Beam | 0.180 | 0.184 | 0.090 | 0.092 | 1.39e-8 | 1.18e-5 |
| Apple CPU | Coupled inverse | 0.384 | 0.108 | 0.293 | 0.018 | 8.57e-32 | 2.73e-16 |
| Linux CPU | Beam | 0.378 | 0.418 | 0.255 | 0.281 | 1.39e-8 | 1.18e-5 |
| Linux CPU | Coupled inverse | 0.137 | 0.141 | 0.014 | 0.016 | 6.52e-32 | 2.63e-16 |
| Apple Metal | Beam | 0.263 | 0.437 | 0.166 | 0.335 | 1.46e-8 | 6.84e-6 |
| Apple Metal | Coupled inverse | 1.503 | 0.251 | 1.405 | 0.150 | 3.13e-14 | 9.60e-8 |
| Apple Metal replay | Beam | 0.302 | 0.248 | 0.160 | 0.155 | 1.46e-8 | 6.84e-6 |
| Apple Metal replay | Coupled inverse | 1.437 | 0.231 | 1.346 | 0.142 | 3.13e-14 | 9.60e-8 |
| NVIDIA CUDA MLX | Beam | 0.821 | 0.784 | 0.620 | 0.581 | 3.12e-8 | 2.55e-5 |
| NVIDIA CUDA MLX | Coupled inverse | 1.768 | 0.783 | 1.543 | 0.541 | 1.25e-14 | 9.60e-8 |

The Metal beam timing varied between rounds. The inverse gains persisted on Metal, and CUDA MLX used 55.7% less median fresh time for the same coupled inverse fit. These gains compare two NeXDE releases on the unchanged equations and say how much the stationary optimization improved that workflow. The [mesh comparison](SCORES.md) scores external controls separately.

The records include per-seed timings, loss, independent errors, process RSS, and the exact measured wheel hashes. [Apple CPU](stationary-apple-cpu.jsonl) · [Linux CPU](stationary-linux-cpu.jsonl) · [Metal](stationary-apple-metal.jsonl) · [Metal replay](stationary-apple-metal-replay.jsonl) · [NVIDIA CUDA MLX](stationary-linux-cuda-mlx.jsonl)

Reproduce the paired replays with two environments that contain their corresponding wheels, matching device packages, and the same selected accelerator. The [stationary replay protocol](STATIONARY_PROTOCOL.md) links to the frozen workloads and targets.

```sh
python benchmarks/graph/compare_stationary.py metal "$DEV23_WHEEL" \
  --old-python "$DEV22_ENV/bin/python" --old-wheel "$DEV22_WHEEL"
```
