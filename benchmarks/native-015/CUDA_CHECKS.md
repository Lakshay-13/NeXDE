# CUDA startup and repeatability

These diagnostics are separate from the [primary results](RESULTS.md). They retain the same clocks, model, quality gates and update counts. See the primary report for the column definitions.

## Compiled PyTorch Adam with empty compiler caches

[Design](CACHES.md) · [Per-seed ratios](isolated/pairs.json) · [Records](isolated/trials.jsonl.gz)

### poisson2d at 1500 steps

| Method | Fresh s | Exit s | Warm s | RAM MiB | GPU MiB | Loss | L2 % | Steps | Calls | Hits | Hit s | Matched | Faster | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE 0.14.2 torch | 13.361 | 14.424 | 0.938 | 1370.6 | 111.4 | 0.0209485 | 1.3478 | 1500 | — | 3 | 12.734 | 3 | 2 | 1.01× |
| NeXDE 0.15.0 torch | 12.980 | 14.022 | 0.799 | 1369.9 | 111.4 | 0.0209485 | 1.3478 | 1500 | — | 3 | 12.354 | — | — | — |

### heat1d-large at 1500 steps

| Method | Fresh s | Exit s | Warm s | RAM MiB | GPU MiB | Loss | L2 % | Steps | Calls | Hits | Hit s | Matched | Faster | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE 0.14.2 torch | 12.297 | 13.327 | 0.755 | 1394.2 | 124.7 | 0.00527484 | 1.1434 | 1500 | — | 3 | 11.679 | 3 | 1 | 1.00× |
| NeXDE 0.15.0 torch | 12.340 | 13.373 | 0.815 | 1391.4 | 124.7 | 0.00527484 | 1.1434 | 1500 | — | 3 | 11.564 | — | — | — |

## CUDA-XLA and shared SciPy with fixed compiler settings

[Design](XLA.md) · [Per-seed deltas](xla-fixed/pairs.json) · [Records](xla-fixed/trials.jsonl.gz)

### poisson2d at 600 steps

| Method | Fresh s | Exit s | Warm s | RAM MiB | GPU MiB | Loss | L2 % | Steps | Calls | Hits | Hit s | Matched | Faster | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE 0.14.2 | 4.092 | 4.409 | 1.162 | 966.0 | 8.1 | 0.00102807 | 0.2143 | 600 | 649 | 3 | 3.217 | 3 | 1 | 0.99× |
| NeXDE 0.15.0 | 4.126 | 4.456 | 1.155 | 967.7 | 8.1 | 0.00102807 | 0.2143 | 600 | 649 | 3 | 3.259 | — | — | — |

### heat1d-large at 150 steps

| Method | Fresh s | Exit s | Warm s | RAM MiB | GPU MiB | Loss | L2 % | Steps | Calls | Hits | Hit s | Matched | Faster | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE 0.14.2 | 3.114 | 3.422 | 0.347 | 973.9 | 32.2 | 0.0012864 | 0.5574 | 150 | 167 | 3 | 2.916 | 3 | 1 | 0.99× |
| NeXDE 0.15.0 | 3.138 | 3.464 | 0.362 | 971.4 | 32.2 | 0.0012864 | 0.5574 | 150 | 167 | 3 | 2.943 | — | — | — |
