# Time-dependent meshes at 1,500 Adam updates

Installed NeXDE 0.9.4.dev57 completed 48 fits of two coupled time-dependent diffusion systems on triangular and tetrahedral meshes. All 24 same-seed pairs passed the initial-gradient, frame-symmetry, final-loss, and independent accuracy checks. The largest relative difference in final loss was 0.000371%. Held-out relative L2 ranged from 1.241% to 2.450%. The largest single-field error was 4.635%. [Frozen plan](PLAN.md) · [Manufactured equations](../../../examples/temporal_mesh.py)

At the same update count, the 3D fit used 46.7% less total time on Apple CPU and 24.0% less on Linux CPU. Its warm fit used 16.1% less time on Metal. CUDA warm fitting used 10.3% less time in 2D and 5.3% less in 3D. [Apple CPU raw runs](apple-cpu.jsonl) · [Apple Metal raw runs](apple-metal.jsonl) · [Linux CPU raw runs](linux-cpu.jsonl) · [NVIDIA CUDA raw runs](nvidia-cuda.jsonl)

Dev58 replayed the CUDA cases with two compiled JAX controls and tested both wheels through the public Python fit. [Dev58 results](LOSS_RESULTS.md)

## Paired timings

Each time change is the median of the three per-seed ratios, minus one. Negative values indicate time saved. Both arms use the same temporal graph, equations, quadrature weights, Adam implementation, initial weights, and validation data. The control computes the parameter gradient with backend autodiff. The comparison measures this change in gradient execution.

| Route | Case | Qualified | Total change | Warm change | Target change | Max loss difference |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU XLA | 2D | 3/3 | −3.3% | −3.7% | −3.8% | 8.22e-13% |
| Apple CPU XLA | 3D | 3/3 | −46.7% | −57.6% | −27.0% | 3.22e-13% |
| Apple Metal | 2D | 3/3 | −19.9% | −10.9% | −23.2% | 0.000219% |
| Apple Metal | 3D | 3/3 | −6.6% | −16.1% | +2.4% | 0.000223% |
| Linux CPU XLA | 2D | 3/3 | −6.6% | −10.9% | −4.6% | 6.66e-13% |
| Linux CPU XLA | 3D | 3/3 | −24.0% | −33.7% | −12.2% | 8.77e-13% |
| NVIDIA CUDA XLA | 2D | 3/3 | −2.4% | −10.3% | −2.8% | 0.000371% |
| NVIDIA CUDA XLA | 3D | 3/3 | −5.1% | −5.3% | −6.7% | 0.000145% |

## Time, final loss, and memory

Each value is a median across three seeds. Total time includes process startup, setup, compilation, 1,500 updates, and independent validation. Warm fit time sums the synchronized optimizer blocks after the first 50 updates. Both arms use one compiled predictor for the original and rotated validation frames. Target time ends at the first validation checkpoint at or below 10% relative error for every field. Every fit continued to 1,500 updates. The 2D case uses 840 training rows and 462 held-out rows. The 3D case uses 1,557 training rows and 1,198 held-out rows. A dash marks an unavailable device memory counter.

| Route | Case | Method | Total s | Warm s | Target s | Final common loss | Held-out L2 | Host / device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Apple CPU XLA | 2D | NeXDE | 5.965 | 3.874 | 1.865 | 0.000219959746 | 1.899% | 438.4 / — |
| Apple CPU XLA | 2D | Compiled JAX autodiff | 6.147 | 4.037 | 1.930 | 0.000219959746 | 1.899% | 465.9 / — |
| Apple CPU XLA | 3D | NeXDE | 10.069 | 6.234 | 2.325 | 0.000509695024 | 1.901% | 706.8 / — |
| Apple CPU XLA | 3D | Compiled JAX autodiff | 18.854 | 14.687 | 3.183 | 0.000509695024 | 1.901% | 776.3 / — |
| Apple Metal | 2D | NeXDE | 4.357 | 1.714 | 2.754 | 0.000219959969 | 1.899% | 91.5 / 47.5 |
| Apple Metal | 2D | Compiled MLX autodiff | 4.941 | 1.930 | 3.543 | 0.000219960377 | 1.899% | 91.7 / 56.8 |
| Apple Metal | 3D | NeXDE | 5.386 | 2.523 | 3.024 | 0.000509696896 | 1.901% | 122.4 / 127.3 |
| Apple Metal | 3D | Compiled MLX autodiff | 5.779 | 3.013 | 2.957 | 0.00050969678 | 1.901% | 122.8 / 156.3 |
| Linux CPU XLA | 2D | NeXDE | 13.094 | 8.356 | 4.454 | 0.000219959746 | 1.899% | 1032.1 / — |
| Linux CPU XLA | 2D | Compiled JAX autodiff | 14.021 | 9.432 | 4.157 | 0.000219959746 | 1.899% | 1068.1 / — |
| Linux CPU XLA | 3D | NeXDE | 18.416 | 10.739 | 4.667 | 0.000509695024 | 1.901% | 1316.2 / — |
| Linux CPU XLA | 3D | Compiled JAX autodiff | 24.256 | 16.201 | 5.256 | 0.000509695024 | 1.901% | 1315.0 / — |
| NVIDIA CUDA XLA | 2D | NeXDE | 9.941 | 0.389 | 6.080 | 0.000219960348 | 1.899% | 1686.5 / 133.8 |
| NVIDIA CUDA XLA | 2D | Compiled JAX autodiff | 10.181 | 0.440 | 6.283 | 0.000219960275 | 1.899% | 1703.5 / 133.8 |
| NVIDIA CUDA XLA | 3D | NeXDE | 10.224 | 0.459 | 6.301 | 0.000509696139 | 1.901% | 1749.2 / 133.7 |
| NVIDIA CUDA XLA | 3D | Compiled JAX autodiff | 10.776 | 0.491 | 6.739 | 0.000509696314 | 1.901% | 1759.0 / 133.7 |


The Metal runner left the system shader cache enabled. The repeated runs retain the first-block timing variation. [MLX compiler cache documentation](https://ml-explore.github.io/mlx/build/html/install.html#binary-size-minimization)

In the supplemental Metal replay, all six pairs passed again. The 2D fit used 1.7% less total time and 10.6% less warm time. The 3D fit used 6.3% less total time and 15.8% less warm time. [Supplemental Metal records](apple-metal-repeat.jsonl)


## Reproduce and verify

The benchmark used an Apple M3 Max and an Intel Xeon w7-2475X with an NVIDIA RTX PRO 5000 Blackwell. CPU arms used float64 and GPU arms used float32 with TF32 disabled. Install the recorded wheel and backend versions in an isolated environment. The runner compares installed files with the wheel and puts the workload hashes in the raw data.

```sh
python benchmarks/graph/temporal/compare.py --device cpu --wheel "$WHEEL"
python benchmarks/graph/temporal/compare.py --device metal --wheel "$WHEEL"
CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" python benchmarks/graph/temporal/compare.py --device cuda --wheel "$WHEEL"
python examples/temporal_mesh.py --dimensions 3 --device cpu
python examples/temporal_mesh.py --request | nexde fit-mesh-predict -
```

Installed checks cover both analytic examples on CPU, CPU XLA, Metal, MPS, PyTorch CUDA, CUDA MLX, and CUDA XLA. Additional checks cover time-space derivatives, equivariance, checkpoint compatibility, two seeded process workers, and the shared Python, CLI, and MCP contract. [Installed device checks and hashes](installed.json)
