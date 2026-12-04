# Moving mesh trajectories at 1,500 Adam updates

The installed NeXDE 0.9.4.dev59 wheels ran 66 coupled diffusion fits on moving triangular and tetrahedral meshes. All 42 same-seed pairs completed 1,500 observed Adam updates and passed the common loss and independent accuracy checks. The largest absolute relative final-loss difference was 0.000510678%. The largest held-out single-field error was 2.628%. [Frozen protocol](MOVING_PLAN.md) · [Manufactured equations](../../../examples/moving_mesh.py)

## Fixed-update and target timing

Each cell is the median paired time saved against the fastest eligible compiled control for that case, seed, and clock. A negative value means NeXDE took longer. The CPU panels compare both NeXDE CPU implementations with compiled JAX. Metal compares compiled MLX implementations. CUDA compares a compiled JAX control that reuses the optimizer to read the loss and a second control with a compiled value function.

| Device | Case | Total time saved | Warm time saved | Target time saved |
|---|---|---:|---:|---:|
| Apple CPU | 2D | +27.5% | +33.7% | +40.6% |
| Apple CPU | 3D | +62.0% | +67.3% | +45.4% |
| Linux CPU | 2D | +21.1% | +27.9% | +44.6% |
| Linux CPU | 3D | +38.3% | +45.7% | +23.5% |
| Apple Metal | 2D | +3.0% | +8.7% | +0.1% |
| Apple Metal | 3D | +3.0% | +6.5% | −0.7% |
| NVIDIA CUDA | 2D | +8.5% | +26.7% | +5.7% |
| NVIDIA CUDA | 3D | +2.4% | −6.7% | +1.7% |

## Times, final losses, and device memory

Each row shows medians across three seeds. Total time includes process startup, preparation, compilation, all updates, and independent validation. Warm time measures synchronized update blocks after the first 50 updates. The target clock ends at the first checkpoint with at most 8% relative L2 for every held-out field. Host memory is process peak RSS. Device memory is peak allocated bytes from JAX or MLX. The 2D case has 840 training rows and 432 held-out rows. The 3D case has 1,557 training rows and 1,134 held-out rows. All training sets use six prescribed trajectories.

| Device | Case | Method | Total s | Warm s | Target s | Final common loss | Held-out L2 | Host / device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Apple CPU | 2D | NeXDE XLA | 5.173 | 3.649 | 1.184 | 0.0002450587048 | 1.386% | 383.4 / — |
| Apple CPU | 2D | NeXDE NumPy/C++ | 6.786 | 6.384 | 0.825 | 0.0002450587048 | 1.386% | 92.8 / — |
| Apple CPU | 2D | Compiled JAX | 7.135 | 5.504 | 1.395 | 0.0002450587048 | 1.386% | 395.1 / — |
| Apple CPU | 3D | NeXDE XLA | 10.423 | 8.008 | 2.058 | 0.0003503707341 | 1.997% | 568.7 / — |
| Apple CPU | 3D | NeXDE NumPy/C++ | 18.410 | 17.415 | 2.151 | 0.0003503707341 | 1.997% | 157.9 / — |
| Apple CPU | 3D | Compiled JAX | 27.433 | 24.457 | 3.769 | 0.0003503707341 | 1.997% | 582.2 / — |
| Linux CPU | 2D | NeXDE XLA | 10.859 | 6.981 | 3.088 | 0.0002450587048 | 1.386% | 978.0 / — |
| Linux CPU | 2D | NeXDE NumPy/C++ | 16.174 | 15.303 | 1.854 | 0.0002450587048 | 1.386% | 68.0 / — |
| Linux CPU | 2D | Compiled JAX | 13.768 | 9.684 | 3.322 | 0.0002450587048 | 1.386% | 997.7 / — |
| Linux CPU | 3D | NeXDE XLA | 19.502 | 13.950 | 4.412 | 0.0003503707341 | 1.997% | 1149.9 / — |
| Linux CPU | 3D | NeXDE NumPy/C++ | 41.964 | 39.936 | 4.962 | 0.0003503707341 | 1.997% | 97.8 / — |
| Linux CPU | 3D | Compiled JAX | 31.433 | 25.878 | 5.686 | 0.0003503707341 | 1.997% | 1130.8 / — |
| Apple Metal | 2D | NeXDE | 3.580 | 1.234 | 2.426 | 0.0002450587053 | 1.385% | 92.4 / 57.6 |
| Apple Metal | 2D | Compiled MLX | 3.699 | 1.350 | 2.436 | 0.0002450592874 | 1.385% | 91.6 / 58.7 |
| Apple Metal | 3D | NeXDE | 5.053 | 2.663 | 2.564 | 0.0003503720218 | 1.997% | 134.3 / 162.9 |
| Apple Metal | 3D | Compiled MLX | 5.210 | 2.848 | 2.564 | 0.0003503718472 | 1.997% | 133.3 / 170.0 |
| NVIDIA CUDA | 2D | NeXDE | 5.497 | 0.362 | 5.155 | 0.0002450579777 | 1.386% | 1499.2 / 133.5 |
| NVIDIA CUDA | 2D | Compiled JAX | 6.003 | 0.504 | 5.527 | 0.000245058065 | 1.385% | 1514.2 / 133.5 |
| NVIDIA CUDA | 2D | Compiled JAX, separate value graph | 6.271 | 0.498 | 5.475 | 0.0002450592292 | 1.386% | 1526.5 / 133.5 |
| NVIDIA CUDA | 3D | NeXDE | 6.142 | 0.387 | 5.775 | 0.0003503716725 | 1.997% | 1596.5 / 124.6 |
| NVIDIA CUDA | 3D | Compiled JAX | 6.287 | 0.373 | 5.943 | 0.0003503714106 | 1.997% | 1604.5 / 124.6 |
| NVIDIA CUDA | 3D | Compiled JAX, separate value graph | 6.711 | 0.364 | 5.874 | 0.0003503713815 | 1.997% | 1652.6 / 124.6 |

The raw records retain every route, seed, final common loss, independent validation checkpoint, and paired time. [Apple CPU](apple-cpu-moving.jsonl) · [Linux CPU](linux-cpu-moving.jsonl) · [Apple Metal](apple-metal-moving.jsonl) · [NVIDIA CUDA](nvidia-cuda-moving.jsonl)

## Installed route checks

The analytic examples passed 14 Apple and 22 Linux device, precision, and dimension combinations. The largest relative L2 error for one field was 2.767%. Separate 4,914-row checks verified temporal and mixed derivatives with Metal and NVIDIA CUDA XLA. The installed CLI passed on both accelerators, and the installed MCP server accepted the shared moving-mesh request. Two-worker runs were checked against serial fits. Clean installs exercised the lowercase package, legacy imports, and checkpoint prediction. [Device and package records](moving-installed.json)

## Reproduce

The runs used an Apple M3 Max and an Intel Xeon w7-2475X with an NVIDIA RTX PRO 5000 Blackwell. CPU uses float64. Metal and CUDA use float32. The runner disables TF32 and the JAX and CUDA compilation caches. Metal uses the runtime's system shader cache. [Installed wheel hashes and device checks](moving-installed.json)

```sh
python benchmarks/graph/temporal/compare_moving.py --device cpu --wheel "$WHEEL"
python benchmarks/graph/temporal/compare_moving.py --device metal --wheel "$WHEEL"
CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" python benchmarks/graph/temporal/compare_moving.py --device cuda --wheel "$WHEEL"
python examples/moving_mesh.py --request | nexde fit-mesh-predict -
```
