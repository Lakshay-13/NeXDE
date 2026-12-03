# Curved-domain volume quadrature

NeXDE 0.9.4.dev25 trains with fixed or adaptive volume quadrature on ellipsoids, concentric ellipsoidal shells, and their extrusions. The geometry map sends quadrature nodes to physical coordinates. Its Jacobian weights give a volume average, including when the coarse and fine adaptive rules approximate different volumes. [Python and CLI examples](../../examples/curved_quadrature.py) · [Quadrature API](../../docs/python.md#refine-quadrature-during-training)

The dev26 replay tests a directional split on the same curved quadrature path and includes an additional angular peak. [Paired directional results](directional/README.md)

## Installed verification

The elliptic Poisson fit and an annular projection both matched independent analytic references on Apple CPU and CPU-XLA in float64, and Metal and MPS in float32. The largest relative L2 error across those checks was `2.20e-5`. CPU and Metal two-worker runs reproduced serial predictions exactly. A box checkpoint written by dev24 resumed with 101 identical predictions and 675 identical quadrature rows and weights. The curved-shell tests also check exact resume and rejection of a changed geometry. [Installed routes and repeats](installed-routes.json) · [Legacy box checkpoint check](box-compatibility.json) · [Regression tests](../../tests/test_adaptive_quadrature.py) · [Build and test record](verification.json)

## Timing and accuracy

The replay ran 162 fresh processes on an Apple M3 Max using the same installed wheel, three seeds, and two curved problems. The two clocks cover identical 40-update L-BFGS budgets and stopping at a common independent field accuracy. The target clock also includes a fixed-rule readout control. Validated time includes startup, setup, fitting, and the independent field and loss checks. Warm optimizer time excludes the first update after objective preparation and charges adaptive refinement and validation to the full clock. The same normalizing physical measure applies across rules. [Timing tables and misses](TIMINGS.md) · [CPU](cpu.jsonl) · [CPU-XLA](cpu-xla.jsonl) · [Metal](metal.jsonl)

Each ratio divides adaptive time by the fastest accurate tested control for that seed and clock. The median spans three pairs. The holdout was a separate radial and azimuth rule. It uses `sqrt(q)` with uniform squared radius `q`, and the annulus has analytic projection moments. The registered thresholds were `5e-5` relative L2 for Poisson and `0.008` for the annulus. [Benchmark driver and frozen input values](../compare_curved_quadrature.py)

| Workload | Device | Fixed-work ratio | Time-to-target ratio |
|---|---|---:|---:|
| Elliptic Poisson | CPU | 1.139 | 1.002 |
| Elliptic Poisson | CPU-XLA | 1.378 | 1.076 |
| Elliptic Poisson | Metal | 1.273 | 2.236 |
| Narrow annulus | CPU | 1.590 | 1.148 |
| Narrow annulus | CPU-XLA | 1.302 | 1.192 |
| Narrow annulus | Metal | 0.958 | 1.413 |

The adaptive fits reached all held-out field targets. On the narrow annulus, the 7- and 17-node fixed radial rules missed every accuracy check. The 49-node radial rule reached the target sooner than adaptive quadrature on all three routes. Adaptive fitting reached a relative L2 error of around `5e-6` at full work across all three routes, compared with about `4.4e-4` for the 49-node rule. Its error estimator still reached the 1,800-point cap before meeting the requested integration tolerance. [All trials](TIMINGS.md)

## Reproduce

Install the recorded 0.9.4.dev25 wheel in an isolated environment with the dependencies listed in the raw metadata. Use the same environment for each arm. For a CUDA replay, select one physical GPU using `CUDA_VISIBLE_DEVICES` and use `--device cuda-mlx`. [Source and data checksums](SHA256SUMS)

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MLX_ENABLE_TF32=0 JAX_ENABLE_COMPILATION_CACHE=false
python benchmarks/verify_curved_quadrature.py --device cpu cpu-xla metal mps --repeat-device cpu metal
for route in cpu cpu-xla metal; do
  python benchmarks/compare_curved_quadrature.py --device "$route" --wheel "$NEXDE_WHEEL" > "$route.jsonl"
done
python benchmarks/summarize_curved_quadrature.py cpu.jsonl cpu-xla.jsonl metal.jsonl
```
