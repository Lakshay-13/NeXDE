# Analytic Fourier decoder differentiation

NeXDE dev36 differentiates the latent grid first and propagates the requested partials through the pointwise decoder and exact output constraints. The periodic path can share one spectrum across requested derivatives. The nonperiodic path uses local finite-difference stencils on the latent grid. Both paths use NeXDE's native coordinate derivative and parameter adjoint code. [Python interface](../../docs/python.md#fit-a-physics-informed-fourier-operator) · [PhysicsNeMo PINO derivative options](https://docs.nvidia.com/physicsnemo/25.08/physicsnemo-sym/user_guide/neural_operators/darcy_pino.html)

## Installed Darcy verification

The Darcy example fits pressure on eight training grids and verifies unseen coefficients on a different grid. The installed wheel passed all five Apple routes in the table. Held-out pressure relative L2 was 3.56%. The largest relative error across the two first, two pure second, and one mixed second derivative was 16.76%. The imposed boundary values were exact. A separate fixed-weight test checks the chain rule against analytic mixed derivatives on a new grid. [Darcy example](../../examples/fourier_operator.py) · [JSON and MCP request](../../examples/fourier_request.json) · [Derivative and adjoint tests](../../tests/test_fourier_operator.py)

| Device | Precision | Execution |
|---|---|---|
| Apple CPU | float64 | Native |
| Apple CPU-XLA | float64 | Compiled |
| Apple Metal | float32 | Eager and compiled |
| Apple MPS | float32 | Eager |

The macOS wheel passed 510 tests with 116 skips. The CLI and live MCP returned the same predictions as Python. A clean source distribution install ran the JSON example. Legacy `pinnrun` weights, a resumed `pinnfit` optimizer checkpoint, and a pre-decoder Fourier checkpoint all reproduced their reference predictions exactly. [Installed reports](installed-apple.jsonl)

## Same-update comparisons

The screened Poisson suite uses four input function realizations per grid size, three paired seeds, float64 CPU or float32 Metal, identical initial parameters, and exactly 1,500 observed Adam updates. The problem and reference fields are analytic. The optimizer uses a fixed schedule and the same weighted residual and data loss in each pair. JAX and MLX use independent compiled training loops. The PhysicsNeMo arm uses the released Fourier derivative helper with the same spectral trunk and tanh decoder and a PyTorch Adam fit. [Matched driver](compare.py) · [PhysicsNeMo derivative implementation](https://docs.nvidia.com/physicsnemo/26.11/_modules/physicsnemo/nn/module/spectral_layers.html)

All 24 Apple pairs passed the same-update, initial gradient, final common-loss, and independent field gates. The largest relative loss difference was 0.00046% on CPU and 0.0453% on Metal. Median held-out error was about 0.074% on the 1,024-row case and 0.072% on the 4,096-row case. Each absolute time and loss cell lists NeXDE / control. The change columns use the median of per-seed time ratios.

| Route and control | Rows | Fresh s | Warm s | Fresh / warm change | Final common loss |
|---|---:|---:|---:|---:|---:|
| Native CPU / compiled JAX | 1,024 | 2.183 / 2.397 | 2.011 / 0.580 | −9.3% / +246.9% | 7.946190e-7 / 7.946227e-7 |
| Native CPU / compiled JAX | 4,096 | 5.234 / 3.567 | 4.952 / 1.792 | +46.8% / +176.4% | 7.889063e-7 / 7.889078e-7 |
| CPU-XLA / compiled JAX | 1,024 | 2.436 / 2.187 | 0.658 / 0.577 | +12.2% / +13.8% | 7.946207e-7 / 7.946227e-7 |
| CPU-XLA / compiled JAX | 4,096 | 4.010 / 3.554 | 2.029 / 1.782 | +12.8% / +13.8% | 7.889046e-7 / 7.889078e-7 |
| Metal / compiled MLX | 1,024 | 3.568 / 3.140 | 1.099 / 0.850 | +7.0% / +29.9% | 7.944317e-7 / 7.940726e-7 |
| Metal / compiled MLX | 4,096 | 3.713 / 3.345 | 1.110 / 0.867 | −8.1% / +28.0% | 7.892107e-7 / 7.893165e-7 |
| Native CPU / PhysicsNeMo 2.3.0 | 1,024 | 2.192 / 4.330 | 2.009 / 1.894 | −49.4% / +6.4% | 7.946190e-7 / 7.946220e-7 |
| Native CPU / PhysicsNeMo 2.3.0 | 4,096 | 5.249 / 6.781 | 4.945 / 4.244 | −22.5% / +16.5% | 7.889063e-7 / 7.889069e-7 |

PhysicsNeMo's process and setup time was 2.36–2.37 s at the median. NeXDE's setup took 0.106–0.109 s in that environment. Metal fresh ratios varied from 0.395 to 3.462 across the six pairs. Warm times were more consistent and the compiled MLX control led in each pair. Raw rows retain time to the independent error target, per-seed losses and errors, and peak host and device memory. [Native CPU](cpu.jsonl) · [CPU-XLA](cpu-xla.jsonl) · [Metal](metal.jsonl) · [Released PhysicsNeMo helper](physicsnemo-cpu.jsonl)

## Batched Fourier transform experiment

A separate single-seed experiment batched the inverse periodic transforms and the forward transforms of their adjoints. The candidate reproduced a mixed periodic and nonperiodic forward and transpose calculation and passed all six counted-update accuracy pairs. Warm time improved by up to 4.8% on Metal and 2.8% on CPU-XLA, with a 0.2% warm regression on the large CPU-XLA case. The implementation stays in the benchmark. [Source](fft_ablation.py) · [All 12 trials](fft-ablation.jsonl)

## Reproduce

Use an installed wheel whose SHA-256 matches the raw results. The released PhysicsNeMo run used Python 3.11 and PhysicsNeMo 2.3.0. The other Apple runs used Python 3.13. The driver records dependency versions before running the frozen seeds and budget. [Checksums](SHA256SUMS)

```sh
export PYTHONPATH=benchmarks
python benchmarks/fourier-decoder/compare.py --device cpu-xla --wheel "$WHEEL" > cpu-xla.jsonl
python benchmarks/fourier-decoder/compare.py --device metal --wheel "$WHEEL" > metal.jsonl
python benchmarks/fourier-decoder/compare.py --device physicsnemo-cpu --wheel "$WHEEL_311" > physicsnemo-cpu.jsonl
python benchmarks/fourier-decoder/fft_ablation.py > fft-ablation.jsonl
```
