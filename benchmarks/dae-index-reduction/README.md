# Installed index-three DAE verification

The NeXDE 0.9.4.dev37 preview adds automatic constraint differentiation and consistent initialization for semi-explicit DAEs. The unit-circle example starts at `(x, y, vx, vy) = (1, 0, 0, 1)` and supplies the radius constraint `x²+y²−1=0`. NeXDE differentiates it twice and derives the algebraic initial value `lam=1`. The fitted fields are evaluated against cosine, sine, their derivatives, and the constant multiplier. The Python, CLI and MCP tests also verify the order of the generated residuals, consistent and inconsistent starts, an inverse coefficient, and exact checkpoint resume. [Public example](../../examples/index_reduced_dae.py) · [DAE tests](../../tests/test_dae.py) · [MCP tests](../../tests/test_public_tools.py)

## Installed device checks

The packaged example completed 400 L-BFGS iterations in every configuration. The initial values were exact and every route passed its independent relative L2 target. The maximum error column uses the largest absolute difference in any field across 193 separately sampled times. CUDA ran on an RTX PRO 5000 Blackwell and verified physical GPU placement. [Per-route reports and wheel hashes](device-checks.json)

| Host | Device | Precision | Mode | Final training loss | Held-out maximum error |
|---|---|---|---|---:|---:|
| Apple M3 Max | CPU | float64 | Native | 1.73e-6 | 3.84e-4 |
| Apple M3 Max | CPU | float32 | Native | 1.51e-6 | 2.37e-4 |
| Apple M3 Max | CPU-XLA | float64 | Compiled | 5.44e-7 | 4.16e-4 |
| Apple M3 Max | CPU-XLA | float32 | Compiled | 6.64e-7 | 4.00e-4 |
| Apple M3 Max | Metal | float32 | Compiled | 1.80e-6 | 1.67e-4 |
| Apple M3 Max | Metal | float32 | Eager | 1.34e-6 | 1.52e-4 |
| Apple M3 Max | MPS | float32 | Eager | 7.86e-7 | 3.93e-4 |
| Linux | CPU | float64 | Native | 5.31e-7 | 5.65e-4 |
| Linux | CPU | float32 | Native | 8.59e-7 | 3.35e-4 |
| Linux | CPU-XLA | float64 | Compiled | 1.04e-6 | 4.45e-4 |
| Linux | CPU-XLA | float32 | Compiled | 1.57e-6 | 5.53e-4 |
| Linux | PyTorch CUDA | float32 | Compiled | 1.47e-6 | 2.37e-4 |
| Linux | PyTorch CUDA | float32 | Eager | 5.82e-7 | 4.50e-4 |
| Linux | CUDA MLX | float32 | Compiled | 6.31e-7 | 8.05e-4 |
| Linux | CUDA MLX | float32 | Eager | 6.18e-7 | 3.29e-4 |
| Linux | CUDA XLA | float32 | Compiled | 1.05e-6 | 2.26e-4 |
| Linux | CUDA XLA | float64 | Compiled | 8.17e-7 | 4.00e-4 |

The installed Apple wheel, a separate clean install from the source distribution, and the Python 3.10 wheel with NumPy 1.26.4 passed `nexde demo dae-index3`. The Linux wheel passed `nexde validate` and `nexde demo`. Migration recovered the 0.1.6 `pinnrun` predictions and the 0.6.0 `pinnfit` optimizer continuation with zero observed difference. The [verification driver](verify.py) runs one installed device configuration at a time.

The full installed test suites passed with 527 passes and 119 skips on Apple, and 568 passes and 78 skips on Linux. With seeds 1021 and 1033 and 31 Adam updates per fit, two workers reproduced the serial predictions exactly on Apple CPU, Metal, Linux CPU, and NVIDIA CUDA MLX. [Verification records](device-checks.json)

## Timing at 1,500 observed Adam updates

The fitting comparison uses the same circle DAE on two collocation sizes and three paired seeds. NeXDE lowers the declared DAE, including the one-time algebraic initialization on the host. Control implementations use independently written equations. All completed runs reached the fixed optimizer budget. Each eligible pair shares the same model, weights, precision, residual normalization, training points, and independent validation. The full optimizer run continues after the first passing target check. [Frozen plan](PLAN.md)

Each time, loss, and error cell gives NeXDE / the fastest eligible control for that clock. Timing changes are paired medians computed before aggregating the seconds. Loss and held-out relative L2 use the fresh-process reference. The strongest CPU control on this problem was JAX autodiff over analytic coordinate jets. PINNx and the other controls are in the raw records.

| Host and NeXDE route | Interior points | Fresh process s | Warm fit s | Fresh / warm change | Target s | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU, native | 256 | 0.705 / 1.433 | 0.584 / 0.260 | −50.5% / +124.7% | 0.168 / 1.129 | 4.5718e-5 / 4.5718e-5 | 0.139% / 0.139% |
| Apple CPU, XLA | 256 | 1.311 / 1.433 | 0.232 / 0.260 | −8.5% / −10.7% | 1.022 / 1.129 | 4.5718e-5 / 4.5718e-5 | 0.139% / 0.139% |
| Apple CPU, native | 4,096 | 3.090 / 3.933 | 2.884 / 2.707 | −21.8% / +6.0% | 0.487 / 1.430 | 4.5957e-5 / 4.5957e-5 | 0.123% / 0.123% |
| Apple CPU, XLA | 4,096 | 2.504 / 3.933 | 1.393 / 2.707 | −36.7% / −48.6% | 1.159 / 1.430 | 4.5957e-5 / 4.5957e-5 | 0.123% / 0.123% |
| Linux CPU, native | 256 | 1.483 / 2.903 | 1.284 / 0.406 | −48.8% / +215.7% | 0.304 / 2.256 | 4.5718e-5 / 4.5718e-5 | 0.139% / 0.139% |
| Linux CPU, XLA | 256 | 2.679 / 2.903 | 0.309 / 0.406 | −7.7% / −23.9% | 2.086 / 2.256 | 4.5718e-5 / 4.5718e-5 | 0.139% / 0.139% |
| Linux CPU, native | 4,096 | 11.564 / 6.043 | 11.000 / 3.442 | +91.2% / +218.1% | 1.646 / 2.666 | 4.5957e-5 / 4.5957e-5 | 0.123% / 0.123% |
| Linux CPU, XLA | 4,096 | 4.852 / 6.043 | 2.399 / 3.442 | −20.2% / −30.3% | 2.344 / 2.666 | 4.5957e-5 / 4.5957e-5 | 0.123% / 0.123% |
| Apple Metal | 256 | 1.357 / 1.332 | 0.675 / 0.636 | −9.5% / +7.7% | 0.715 / 0.601 | 4.5718e-5 / 4.5718e-5 | 0.139% / 0.139% |
| Apple Metal | 4,096 | 1.216 / 1.370 | 0.676 / 0.644 | −11.5% / +5.0% | 0.577 / 0.731 | 4.5957e-5 / 4.5957e-5 | 0.123% / 0.123% |
| NVIDIA CUDA, MLX | 256 | 2.062 / 2.355 | 1.139 / 0.069 | −12.4% / +1,538.7% | 0.851 / 0.923 | 4.5718e-5 / 4.5718e-5 | 0.139% / 0.139% |
| NVIDIA CUDA, XLA | 256 | 4.811 / 2.355 | 0.071 / 0.069 | +95.6% / +2.9% | 4.343 / 0.923 | 4.5718e-5 / 4.5718e-5 | 0.139% / 0.139% |
| NVIDIA CUDA, MLX | 4,096 | 2.099 / 2.393 | 1.087 / 0.108 | −12.7% / +902.3% | 0.867 / 0.924 | 4.5957e-5 / 4.5957e-5 | 0.123% / 0.123% |
| NVIDIA CUDA, XLA | 4,096 | 4.604 / 2.393 | 0.140 / 0.108 | +94.4% / +29.7% | 4.090 / 0.924 | 4.5957e-5 / 4.5957e-5 | 0.123% / 0.123% |

All 72 CPU pairings passed the same-update, loss, and field gates. Apple used an M3 Max and Linux used a Xeon w7-2475X. CPU-XLA cleared the 15% fresh and warm thresholds at 4,096 points on both hosts. The native Linux CPU path was slower at 4,096 points. At 256 points native CPU was substantially faster fresh and CPU-XLA was faster warm. [Apple CPU trials](apple-cpu.jsonl) · [Linux CPU trials](linux-cpu.jsonl)

The scalar-coordinate MLX autodiff control failed to compile its repeated optimizer step in all six original Metal and six original CUDA trials. The records retain those failures. The Metal rows use a fresh replay with a compiled batched coordinate JVP and the jet control. All its pairs passed. Metal missed the 15% fresh and warm thresholds with that stronger control. Warm NVIDIA XLA was within 3% of the fastest compiled JAX reference at 256 points and 30% slower at 4,096. [Original Apple Metal trials](apple-metal.jsonl) · [Apple Metal JVP replay](apple-metal-recheck.jsonl) · [Original CUDA trials](linux-cuda.jsonl) · [MLX JVP API](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.jvp.html)

The NVIDIA MLX recheck compared NeXDE with the batched JVP and jet controls in the same fresh trial blocks. At 256 points, the updated control pool turned the earlier fresh gain into 6.3% more process time and 16.7% more warm time. At 4,096 points, NeXDE used 10.3% more process time and 19.3% more warm time. The comparative final losses were 4.57179e-5 / 4.57180e-5 at 256 and 4.59571e-5 / 4.59571e-5 at 4,096. All 12 pairs passed the loss and field gates. [NVIDIA MLX JVP replay](linux-cuda-mlx-recheck.jsonl)

Across both experiments, 156 of 168 trials completed and all 174 pairings between completed arms passed the update, loss, and accuracy gates. Raw trials include per-seed losses, independent errors, startup and training times, and peak host and device memory where available. Stack traces omit local checkout path prefixes. In the 4,096-point Apple CPU-XLA comparison, median peak host RSS was 291 MiB for NeXDE and 314 MiB for the fastest fresh control. [Checksums](SHA256SUMS)

## Reproduce

Install the preview wheel for your platform and the corresponding array runtime. Check the Python example and the installed command interface. Run the equal-update runner with `--device cpu`, `--device metal`, or `--device cuda` and the wheel you installed. Select the CUDA card by UUID and record the package versions and target GPU. The frozen plan gives the field target, shared objective, optimizer budget, and seed list. [Frozen comparison plan](PLAN.md)

```sh
nexde demo dae-index3
python examples/index_reduced_dae.py --device cpu
python benchmarks/dae-index-reduction/verify.py --device cpu-xla --dtype float64 --compile
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
python benchmarks/dae-index-reduction/compare.py --device cpu --wheel "$WHEEL" > dae-cpu.jsonl
python benchmarks/dae-index-reduction/mlx_recheck.py --device metal --wheel "$WHEEL" > dae-metal-recheck.jsonl
python benchmarks/dae-index-reduction/mlx_recheck.py --device cuda --wheel "$WHEEL" > dae-cuda-mlx-recheck.jsonl
```

Use the earlier benchmark adapter from commit `8935bca` for the original pre-JVP results. The hash of the adapter lives in the individual raw metadata. The JVP replay uses the adapter version with the added batched-coordinate method.
