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

The installed Apple wheel and a separate clean install from the source distribution passed `nexde demo dae-index3`. The Linux wheel passed `nexde validate` and `nexde demo`. Migration recovered the 0.1.6 `pinnrun` predictions and the 0.6.0 `pinnfit` optimizer continuation with zero observed difference. The [verification driver](verify.py) runs one installed device configuration at a time.

## Reproduce

Install the preview wheel for your platform and the corresponding array runtime. Check the Python example and the installed command interface. Run the equal-update runner with `--device cpu`, `--device metal`, or `--device cuda` and the wheel you installed. Select the CUDA card by UUID and record the package versions and target GPU. The frozen plan gives the field target, shared objective, optimizer budget, and seed list. [Frozen comparison plan](PLAN.md)

```sh
nexde demo dae-index3
python examples/index_reduced_dae.py --device cpu
python benchmarks/dae-index-reduction/verify.py --device cpu-xla --dtype float64 --compile
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
python benchmarks/dae-index-reduction/compare.py --device cpu --wheel "$WHEEL" > dae-cpu.jsonl
```
