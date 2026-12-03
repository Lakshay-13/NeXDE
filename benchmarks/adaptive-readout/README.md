# Readout with adaptive quadrature

NeXDE 0.9.4.dev27 supports applying its dense readout optimizer to adaptive collocation and loss weighting. Changing the sample rows or weights rebuilds the least-squares problem. The optimizer carries the count of accepted updates through rebinding and checkpoint resume. [Implementation](../../src/nexde/solver.py) · [Run the analytic example](../../examples/adaptive_readout.py)

The installed wheel completed 216 runs on Apple CPU and Metal. At four readout updates, every adaptive comparison with the fastest fixed rule passed the independent field and common-loss gates. Fixed rules finished sooner on all eight device and workload combinations. On the time-extruded annulus, adaptive readout used 2,000 nodes and the best fixed radial rule used 4,165. CPU held-out field error was about `7.3e-7` for adaptive readout and `4.5e-4` for the fixed rule. Both common losses were about `0.06560825`. [Frozen comparison](PROTOCOL.md) · [Every loss, time, and miss](TIMINGS.md) · [CPU records](cpu.jsonl) · [Metal records](metal.jsonl)

Each ratio divides the adaptive readout time through independent validation by a paired control time. All rows contain three seeds for each reported ratio.

| Device | Workload | Four updates, adaptive / fastest fixed | Target, adaptive / fastest fixed | Target, adaptive readout / adaptive L-BFGS |
|---|---|---:|---:|---:|
| CPU | Elliptic Poisson | 1.044 | 1.026 | 0.991 |
| CPU | Radial peak | 1.039 | 1.017 | 0.951 |
| CPU | Angular peak | 1.023 | 1.023 | 0.993 |
| CPU | Time-extruded annulus | 1.030 | 1.005 | 1.001 |
| Metal | Elliptic Poisson | 1.039 | 1.033 | 0.562 |
| Metal | Radial peak | 1.111 | 1.044 | 0.974 |
| Metal | Angular peak | 1.129 | 1.070 | 1.008 |
| Metal | Time-extruded annulus | 1.101 | 1.050 | 0.987 |

On Metal, adaptive readout reached the elliptic Poisson target in 43.8% less time than adaptive L-BFGS. This is a time-to-target comparison between two different optimizers and update counts. The equal-update claim uses the four-readout-update columns. [Timing scope and precision](PROTOCOL.md)

## Reproduce

Install the matching wheel in a clean environment. For NVIDIA, select one physical GPU with `CUDA_VISIBLE_DEVICES` and use `--device cuda-mlx`. [Installed verification](verification.json) · [Source and record checksums](SHA256SUMS)

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MLX_ENABLE_TF32=0 JAX_ENABLE_COMPILATION_CACHE=false
for route in cpu metal; do
  python benchmarks/compare_adaptive_readout.py --device "$route" --wheel "$NEXDE_WHEEL" > "$route.jsonl"
done
python benchmarks/summarize_adaptive_readout.py cpu.jsonl metal.jsonl
```
