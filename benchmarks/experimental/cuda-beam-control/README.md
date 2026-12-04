# Recovered compiled CUDA beam comparisons

All three compiled MLX autodiff controls finished at the extended 420-second cap on the original RTX PRO 5000 Blackwell. Every control and its new dev43 NeXDE pair completed 1,500 observed float32 Adam updates. The repeated NeXDE objective and validation values matched its original run exactly at each seed. The original 140-second timeout records remain in the CUDA panel. [Frozen recovery plan](PLAN.md) · [Original CUDA panel](../../representative-dev43-cuda-xla.md) · [Supplemental raw records](beam-control.jsonl)

| Seed | Fresh s, NeXDE / MLX | Warm s, NeXDE / MLX | Final common loss, NeXDE / MLX | Held-out L2, NeXDE / MLX |
|---:|---:|---:|---:|---:|
| 80311 | 2.098 / 314.157 | 0.084 / 4.155 | 4.265778261e-05 / 4.265782991e-05 | 0.081% / 0.081% |
| 80317 | 1.987 / 313.464 | 0.085 / 4.698 | 5.566279287e-05 / 5.566272375e-05 | 0.096% / 0.096% |
| 80329 | 1.998 / 311.394 | 0.083 / 4.310 | 5.817497367e-06 / 5.817435976e-06 | 0.028% / 0.028% |

The MLX setup phase took 299.0 to 301.8 seconds. The first training block added 8.1 to 8.2 seconds. The supplemental comparisons passed the initial gradient, final loss and independent field checks. The strongest compiled JAX control remained faster than these recovered MLX runs on every clock. [Raw setup, validation and memory](beam-control.jsonl)

## Representative score with the complete comparator roster

The supplemental scorer verifies matching wheel and source hashes, dependency versions, device, counted updates, and repeated NeXDE numerics. It fills the three missing control measurements in memory and retains all original NeXDE timings. The selected comparator stayed the same for every workload, seed, and clock. All 39 pairs qualified. [Score and input digests](scores.json) · [Scoring code](score.py)

| Clock | Median ratio | One-sided 95% upper ratio | 15% gate |
|---|---:|---:|---|
| Fresh through final validation | 0.82414 | 0.82806 | Passed |
| Warm fit | 0.87457 | 0.88970 | Missed |
| Time to the independent target | 0.83213 | 0.83798 | Passed |

## Reproduce

Use the original installed dev43 Linux wheel, the dependencies in the recorded metadata, and the NVIDIA device UUID. The compiled MLX arms run serially and take about five minutes each on this device.

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID CUDA_HOME=/path/to/cuda
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-beam-control
python "$probe/replay.py" --wheel "$DEV43_WHEEL" > beam-control.jsonl
python "$probe/score.py" benchmarks/data/representative-dev43-cuda-xla/cuda.jsonl beam-control.jsonl
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```
