# Rotation-equivariant mesh at 1,500 Adam updates

All 48 runs completed 1,500 observed full-batch Adam updates. The 24 same-seed pairs share the model, starting weights, meshes, dtype, optimizer, and common loss. All pairs passed the gradient, frame-symmetry, final-loss, and independent held-out accuracy checks. Final held-out relative L2 ranged from 0.639% to 3.610%. The largest absolute same-seed difference in final loss was 0.000546%. [Frozen plan](PLAN.md) · [Manufactured equations and reference](../../../examples/equivariant_mesh.py)

The 3D fit used 25.8% less fresh and 34.4% less warm time on Apple CPU and 22.5% less fresh and 30.4% less warm time on Linux CPU. The 2D CPU cases and both cases on Metal and CUDA stayed below 15% on both fixed-update clocks. The Linux CPU 2D time-to-target median rose 2.9%. [Apple CPU runs](apple-cpu.jsonl) · [Apple Metal runs](apple-metal.jsonl) · [Linux CPU runs](linux-cpu.jsonl) · [NVIDIA CUDA runs](nvidia-cuda.jsonl)

## Same-seed comparisons

Changes are the medians of the per-seed NeXDE-to-autodiff time ratios minus one. Negative values indicate time saved. The controls use the same NeXDE forward model and optimizer with compiled JAX or MLX autodiff in place of the explicit parameter adjoint. The timing comparison isolates training gradients on these two manufactured problems. The feature matrix documents released-library workflow coverage. [Feature matrix](../../../docs/feature-matrix.md)

| Device | Case | Qualified | Fresh change | Warm change | Target change | Max final-loss difference |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU XLA | 2D | 3/3 | −3.2% | −3.0% | −4.2% | 2.89e-13% |
| Apple CPU XLA | 3D | 3/3 | −25.8% | −34.4% | −12.4% | 2.89e-13% |
| Apple Metal | 2D | 3/3 | −2.4% | −3.5% | −0.4% | 0.00025% |
| Apple Metal | 3D | 3/3 | −3.4% | −8.6% | −1.8% | 0.000238% |
| Linux CPU XLA | 2D | 3/3 | −4.0% | −9.1% | +2.9% | 5.33e-13% |
| Linux CPU XLA | 3D | 3/3 | −22.5% | −30.4% | −13.0% | 4.22e-13% |
| NVIDIA CUDA XLA | 2D | 3/3 | −2.1% | −1.1% | −1.0% | 0.000546% |
| NVIDIA CUDA XLA | 3D | 3/3 | −1.4% | −9.3% | −2.7% | 0.000177% |

## Time, final loss, and memory

Each value is a median across three seeds. Fresh time includes process startup, setup, compilation as incurred, fitting, and validation. Warm fit time sums the synchronized fit blocks after the first 50 updates. Target time ends at the first qualifying validation at or below 10% relative field error, checked every 150 updates. Every fit continued to 1,500 updates. The 2D case trained on 288 vertices and checked 98 independent vertices. The 3D case trained on 756 vertices and checked 341 independent vertices. A dash indicates that the backend did not report peak device allocation.

| Device | Case | Arm | Fresh s | Warm s | Target s | Final loss | Held-out L2 | Host / device peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Apple CPU XLA | 2D | NeXDE | 3.399 | 1.493 | 1.314 | 2.10032191e-05 | 1.942% | 387.8 / — |
| Apple CPU XLA | 2D | Compiled JAX autodiff | 3.495 | 1.538 | 1.371 | 2.10032191e-05 | 1.942% | 400.0 / — |
| Apple CPU XLA | 3D | NeXDE | 6.297 | 4.080 | 1.478 | 7.40896734e-05 | 0.726% | 449.0 / — |
| Apple CPU XLA | 3D | Compiled JAX autodiff | 8.487 | 6.213 | 1.686 | 7.40896734e-05 | 0.726% | 470.7 / — |
| Apple Metal | 2D | NeXDE | 4.378 | 1.479 | 3.006 | 2.10033941e-05 | 1.942% | 86.5 / 12.0 |
| Apple Metal | 2D | Compiled MLX autodiff | 4.455 | 1.544 | 3.329 | 2.10033813e-05 | 1.942% | 87.3 / 15.4 |
| Apple Metal | 3D | NeXDE | 4.826 | 1.804 | 3.144 | 7.40899777e-05 | 0.726% | 94.4 / 52.9 |
| Apple Metal | 3D | Compiled MLX autodiff | 4.977 | 1.964 | 3.152 | 7.40899704e-05 | 0.726% | 94.7 / 69.3 |
| Linux CPU XLA | 2D | NeXDE | 7.278 | 3.165 | 3.185 | 2.10032191e-05 | 1.942% | 958.3 / — |
| Linux CPU XLA | 2D | Compiled JAX autodiff | 7.476 | 3.556 | 2.946 | 2.10032191e-05 | 1.942% | 972.8 / — |
| Linux CPU XLA | 3D | NeXDE | 14.092 | 9.421 | 3.437 | 7.40896734e-05 | 0.726% | 1037.6 / — |
| Linux CPU XLA | 3D | Compiled JAX autodiff | 18.186 | 13.532 | 3.783 | 7.40896734e-05 | 0.726% | 1015.8 / — |
| NVIDIA CUDA XLA | 2D | NeXDE | 9.065 | 0.309 | 5.309 | 2.10033104e-05 | 1.942% | 1693.7 / 129.5 |
| NVIDIA CUDA XLA | 2D | Compiled JAX autodiff | 9.260 | 0.312 | 5.471 | 2.1003425e-05 | 1.942% | 1693.8 / 129.5 |
| NVIDIA CUDA XLA | 3D | NeXDE | 9.974 | 0.497 | 5.836 | 7.40899559e-05 | 0.726% | 1701.5 / 133.7 |
| NVIDIA CUDA XLA | 3D | Compiled JAX autodiff | 10.112 | 0.545 | 5.946 | 7.40900869e-05 | 0.726% | 1702.4 / 133.7 |

On NVIDIA, the 3D warm fit accounted for about 5% of NeXDE's fresh run. Both arms spent most of the total time in setup and independent validation, including compilation of the validation predictions.

The runner left the Metal system shader cache enabled. First-block times ranged from 0.071 to 2.887 seconds, consistent with some processes paying kernel compilation. The warm comparisons exclude the first block on every arm. [MLX compiler-cache documentation](https://ml-explore.github.io/mlx/build/html/install.html#binary-size-minimization)

A supplemental Metal rerun used the same plan, wheel, and 1,500-update budget after the device checks. All six same-seed pairs again matched final loss and held-out accuracy. In 2D, median fresh time fell 28.9% and warm time fell 3.2%. In 3D, fresh time rose 5.7% and warm time fell 4.0%. Its first blocks ranged from 0.075 to 4.284 seconds. The fresh-time advantage varied across the two replays, and the warm gains stayed below 15% in both. [Supplemental per-seed records](apple-metal-repeat.jsonl)

## Reproduce and verify

These runs used an Apple M3 Max and an Intel Xeon w7-2475X with one NVIDIA RTX PRO 5000 Blackwell. Each CPU pair used float64. GPU pairs used float32 with TF32 disabled. Use the recorded wheel and backend versions in an isolated environment. The runner checks the installed wheel contents and records their hashes.

```sh
python benchmarks/graph/equivariance/compare.py --device cpu --wheel "$WHEEL"
python benchmarks/graph/equivariance/compare.py --device metal --wheel "$WHEEL"
CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" python benchmarks/graph/equivariance/compare.py --device cuda --wheel "$WHEEL"
python examples/equivariant_mesh.py --dimensions 3 --device cpu
python examples/equivariant_mesh.py --request | nexde fit-mesh-predict -
```

The installed verification checks both analytic systems on Apple and Linux CPU, CPU XLA, Apple Metal, MPS, PyTorch CUDA, CUDA MLX, and CUDA XLA. It records dtype and compilation mode, serial and two-worker predictions, legacy mesh checkpoint resume, and the clean-install JSON CLI and MCP tests. The installed suites passed 622 tests on Apple and 660 on Linux. Linux resumed at the first unfinished test after the initial run reached its time limit. [Installed checks and artifact hashes](installed.json)
