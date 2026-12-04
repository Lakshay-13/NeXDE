# NeXDE dev46 at 1,500 updates on Apple Metal

The installed dev46 wheel completed 117 fresh processes on the Apple M3 Max with MLX 0.32.5. The 13 ODE, PDE, and DAE workloads ran over three matched seeds at exactly 1,500 observed full-batch float32 Adam updates. The compiler and validation costs are included in fresh time. Each run uses the system's existing Metal shader cache. [Frozen workloads](target_suite.json) · [Raw runs, memory, losses, and hashes](data/representative-dev46-metal/)

All 39 same-seed pairs passed the final common-loss and independent field and coefficient checks. Median fresh time fell 31.3%, warm time fell 37.6%, and time to the independent target fell 20.9%. The one-sided 95% upper timing ratios were 0.72109, 0.62976, and 0.82207, respectively. Fresh fitting led 31 comparisons, warm fitting led all 39, and time to target led 28. The largest absolute relative final common-loss difference was 3.16%. The oscillator, inverse field, and index-one DAE had slower fresh workload medians. [Equal-update rules](equal-updates.md) · [Earlier Metal panel and target-time miss](representative-dev44-metal.md)

Dev46 applies a fixed affine residual or local quadrature to hidden features before the scalar readout for eligible compiled Metal Adam fits. The earlier matched prototype replay separated the change from the installed dev45 baseline. It measured 22.2% less warm time on nine active workload-seed pairs and retained the first-use beam compiler cost. The installed regression tests cover weighted pointwise and quadrature objectives, final predictions, checkpoint resume, and use of the ordinary route for other objectives. [Prototype timings and CUDA crossover](experimental/cuda-xla-readout-projection/README.md) · [Runtime regression tests](../tests/test_readout_projection.py)

The installed runtime passed 554 tests on Apple silicon and 584 on Linux. A Linux retry with a fresh MLX cache and explicit JAX memory settings passed after an earlier mixed-runtime process encountered an illegal CUDA address. The source archive passed 29 focused checks from an extracted tree. CPU and CUDA CLI examples reached their held-out targets, and the projected Metal beam produced identical predictions and losses with one and two Python workers. Legacy checkpoint migration reproduced the original weights and resumed predictions exactly. [Build source, device checks, and wheel hashes](data/representative-dev46-metal/verification.json)

Reproduce with the wheel and package versions in the recorded metadata. The source archive includes the benchmark driver and its inputs.

```sh
python benchmarks/compare_nexde.py --device metal --wheel "$DEV46_WHEEL" > metal.jsonl
python benchmarks/summarize_nexde.py --markdown metal.jsonl
```

## Results on Apple Metal

| Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 39/39 | 0.687 | 0.721 | Passed |
| Warm fit | 39/39 | 0.624 | 0.630 | Passed |
| Time to target | 39/39 | 0.791 | 0.822 | Passed |

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.733 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.635 (3/3 · mlx-ad ×3) | 0.852 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.0 / 72.5 | 47.2 / 51.5 |
| poisson2d-4096 | nexde | 0.533 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.544 (3/3 · mlx-ad ×3) | 0.698 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0248 | 1.126% / 1.129% | 72.8 / 79.0 | 211.7 / 195.1 |
| poisson2d-8192 | nexde | 0.642 (3/3 · mlx-ad ×3) | 0.582 (3/3 · mlx-ad ×3) | 0.640 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.5 / 79.3 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.734 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.635 (3/3 · mlx-ad ×3) | 0.970 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 73.1 / 79.0 | 186.5 / 163.4 |
| heat1d-8192 | nexde | 0.721 (3/3 · mlx-ad ×3) | 0.673 (3/3 · mlx-ad ×3) | 0.791 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 73.7 / 79.6 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.882 (3/3 · mlx-ad ×3) | 0.636 (3/3 · mlx-ad ×3) | 0.990 (3/3 · mlx-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 72.8 / 76.2 | 42.8 / 37.6 |
| damped-oscillator | nexde | 1.059 (3/3 · mlx-jet-ad ×3) | 0.687 (3/3 · mlx-jet-ad ×3) | 1.399 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 73.0 / 74.4 | 31.7 / 45.7 |
| clamped-beam | nexde | 0.300 (3/3 · mlx-jet-ad ×3) | 0.221 (3/3 · mlx-jet-ad ×3) | 0.566 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 70.7 / 82.1 | 125.5 / 101.4 |
| caputo | nexde | 0.609 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.537 (3/3 · mlx-ad ×3) | 0.739 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 70.4 / 71.9 | 100.8 / 61.2 |
| condition-bundle | nexde | 0.471 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.498 (3/3 · mlx-ad ×3) | 0.422 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 70.7 / 72.1 | 107.5 / 87.7 |
| spherical-shell | nexde | 0.703 (3/3 · mlx-jet-ad ×3) | 0.535 (3/3 · mlx-jet-ad ×3) | 0.822 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.7 / 81.2 | 49.1 / 134.5 |
| inverse-field | nexde | 1.032 (3/3 · mlx-jet-ad ×3) | 0.732 (3/3 · mlx-jet-ad ×3) | 1.213 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 74.2 / 74.9 | 22.7 / 34.5 |
| index1-dae | nexde | 1.027 (3/3 · mlx-jet-ad ×3) | 0.628 (3/3 · mlx-jet-ad ×3) | 1.556 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.6 / 72.1 | 33.6 / 36.3 |
