# CPU collocation blocks

The experiment split the existing Poisson and heat interior losses into independent point blocks and scaled each block mean by its share of the original points. Every run used the installed 0.9.3.dev34 wheel, one CPU thread, float64, 400 updates and development seed 87349. The published target suite still uses its original longer schedule and three separate seeds. [Frozen workloads and scoring](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

The table shows warm / fresh seconds and process peak memory in MiB. The block size is the fastest measured warm configuration for each row among splits smaller than the full interior cloud. The raw records include every tested size, its final loss, its held-out error, and the JAX memory figures. [Apple trials](apple.jsonl) · [Linux trials](linux.jsonl)

| CPU | Workload | Block size | NeXDE | Point blocks | Compiled JAX | NeXDE / blocks, MiB |
|---|---|---:|---:|---:|---:|---:|
| Apple | Poisson 4,096 | 2,048 | 1.144 / 1.417 | 1.096 / 1.348 | 0.602 / 1.522 | 78.9 / 63.4 |
| Apple | Poisson 8,192 | 2,048 | 2.248 / 2.677 | 2.111 / 2.520 | 1.182 / 2.113 | 117.8 / 69.2 |
| Apple | Heat 4,096 | 2,048 | 0.937 / 1.175 | 0.895 / 1.108 | 0.554 / 1.413 | 72.5 / 71.8 |
| Apple | Heat 8,192 | 2,048 | 1.690 / 2.057 | 1.673 / 2.014 | 0.976 / 1.910 | 105.0 / 72.1 |
| Linux | Poisson 4,096 | 2,048 | 5.273 / 6.628 | 5.542 / 6.497 | 0.989 / 3.274 | 74.9 / 57.8 |
| Linux | Poisson 8,192 | 4,096 | 14.869 / 17.326 | 10.605 / 12.256 | 1.535 / 4.050 | 108.4 / 74.5 |
| Linux | Heat 4,096 | 2,048 | 4.099 / 4.902 | 4.466 / 5.252 | 0.882 / 3.152 | 68.3 / 55.3 |
| Linux | Heat 8,192 | 4,096 | 9.000 / 10.499 | 8.444 / 9.971 | 1.310 / 3.761 | 96.6 / 69.1 |

The largest Linux Poisson case saved 29.3% fresh time and 33.9 MiB compared with the installed native CPU fit. Its fresh time was still 3.03 times the compiled JAX control. All 24 blocked comparisons reproduced the initial gradients within a relative difference of `4.2e-15` and final losses within `6.9e-10` of the installed unblocked path. The heat cases reached their independent field target. The Poisson cases ended above their target at 400 updates.

```sh
PYTHONPATH=benchmarks OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python benchmarks/experimental/cpu-tiles/probe_cpu_tiles.py --wheel "$WHEEL"
```
