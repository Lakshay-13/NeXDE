# Multiscale graph fitting at 600 Adam updates

Installed NeXDE 0.9.4.dev54 completed all 36 runs in the frozen screened-diffusion comparison. On every device, each arm processed the same 4,981 training vertices for exactly 600 observed full-batch Adam updates. Each of the three seeds shared the initial weights, objective, sample weights, and learning-rate schedule across arms. All 27 comparisons met the final-loss and held-out error gates. The largest absolute same-seed relative difference in final loss was 0.000050%. Final relative L2 errors on unseen meshes ranged from 9.31% to 10.56%. Every arm first reached the 11.5% validation target at the 120-update checkpoint and continued to 600. [Frozen workload and gates](PLAN.md)

The closest Apple CPU route used 4.7% more fresh time and 8.6% more warm time than compiled JAX. Linux CPU XLA used 1.0% less fresh time and 2.9% more warm time. Metal used 29.7% less fresh time and 8.4% less warm time than compiled MLX. The Metal fresh-time reductions across the three seeds ranged from 10.0% to 30.8%. CUDA XLA used 13.9% less fresh time and 4.4% more warm time than compiled JAX. The fastest route on NVIDIA was XLA. The CUDA MLX arms spent most of their fresh time in setup and the first block with empty compiler caches. [Per-seed Apple CPU](apple-cpu.jsonl) · [Apple Metal](apple-metal.jsonl) · [Linux CPU](linux-cpu.jsonl) · [NVIDIA CUDA](nvidia-cuda.jsonl)

An Apple CPU development profile used seed 882, 4,954 vertices, and a 30-update block after warmup. The NumPy forward and reverse message passes took 0.817 s of the 0.875 s block. The stencil kernels accounted for 0.019 s. A separate warm screen on the development case measured up to a 3.2% median time reduction from blocking complete meshes. [Profile and development trials](installed.json)

## Elapsed time, final loss, and accuracy

Each cell is a median across the three seeds. Fresh time includes startup, setup, compilation, fitting, and validation. Warm time is the sum of fit blocks after the first block, with device synchronization. Target time is elapsed fresh time at the first observed validation checkpoint at or below 11.5% relative L2. Host RSS and device allocator peaks use runtime-specific counters. A dash indicates an unavailable device counter.

| Device and route | Updates | Fresh s | Warm s | Target s | Final loss | Held-out L2 | Host / device peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU, NeXDE NumPy | 600 | 13.306 | 12.268 | 2.936 | 0.0018681836 | 9.959% | 167.3 / — |
| Apple CPU, NeXDE XLA | 600 | 6.405 | 4.195 | 2.849 | 0.0018681836 | 9.959% | 476.4 / — |
| Apple CPU, Compiled JAX | 600 | 6.117 | 3.888 | 2.856 | 0.0018681836 | 9.959% | 535.1 / — |
| Apple Metal, NeXDE MLX | 600 | 3.289 | 1.836 | 1.725 | 0.0018681838 | 9.959% | 101.4 / 273.4 |
| Apple Metal, Compiled MLX | 600 | 3.655 | 2.070 | 1.881 | 0.0018681840 | 9.959% | 98.4 / 292.7 |
| Linux CPU, NeXDE NumPy | 600 | 23.864 | 22.135 | 5.190 | 0.0018681836 | 9.959% | 109.9 / — |
| Linux CPU, NeXDE XLA | 600 | 9.684 | 5.551 | 4.907 | 0.0018681836 | 9.959% | 1065.2 / — |
| Linux CPU, Compiled JAX | 600 | 9.815 | 5.394 | 5.253 | 0.0018681836 | 9.959% | 1055.4 / — |
| NVIDIA CUDA, NeXDE MLX | 600 | 45.128 | 0.684 | 44.589 | 0.0018681840 | 9.959% | 1299.7 / 136.4 |
| NVIDIA CUDA, NeXDE XLA | 600 | 6.421 | 0.186 | 6.259 | 0.0018681842 | 9.959% | 1635.6 / 150.2 |
| NVIDIA CUDA, Compiled MLX | 600 | 44.783 | 0.505 | 44.353 | 0.0018681833 | 9.959% | 1326.9 / 149.1 |
| NVIDIA CUDA, Compiled JAX | 600 | 7.489 | 0.178 | 7.334 | 0.0018681842 | 9.959% | 1587.9 / 148.8 |

## Paired comparisons

Time changes are medians of the per-seed ratios minus one. Negative values are time saved. The loss-difference column is the largest absolute relative difference as a fraction. The comparison tests one workload across three seeds.

| Device | NeXDE route | Comparator | Qualified | Fresh change | Warm change | Target change | Largest loss difference |
|---|---|---|---:|---:|---:|---:|---:|
| Apple CPU | NeXDE NumPy | Compiled JAX | 3/3 | +117.7% | +215.5% | +2.8% | 6.66e-16 |
| Apple CPU | NeXDE XLA | Compiled JAX | 3/3 | +4.7% | +8.6% | +0.3% | 8.88e-16 |
| Apple Metal | NeXDE MLX | Compiled MLX | 3/3 | −29.7% | −8.4% | −42.4% | 3.95e-07 |
| Linux CPU | NeXDE NumPy | Compiled JAX | 3/3 | +142.0% | +307.4% | −0.2% | 6.66e-16 |
| Linux CPU | NeXDE XLA | Compiled JAX | 3/3 | −1.0% | +2.9% | −3.7% | 1.11e-15 |
| NVIDIA CUDA | NeXDE MLX | Compiled MLX | 3/3 | +0.4% | +35.3% | +0.1% | 3.74e-07 |
| NVIDIA CUDA | NeXDE MLX | Compiled JAX | 3/3 | +501.1% | +284.5% | +506.2% | 2.3e-07 |
| NVIDIA CUDA | NeXDE XLA | Compiled MLX | 3/3 | −85.6% | −63.6% | −85.8% | 4.99e-07 |
| NVIDIA CUDA | NeXDE XLA | Compiled JAX | 3/3 | −13.9% | +4.4% | −14.3% | 2.3e-07 |

## Reproduce and verify

The Apple CPU and Metal runs used an M3 Max. The Linux CPU runs used a Xeon w7-2475X, and the NVIDIA runs selected one RTX PRO 5000 Blackwell. The runner caps OpenBLAS, Accelerate, and OpenMP threads at one. XLA uses its own runtime settings. CPU uses float64, and GPU uses float32 with TF32 disabled. CUDA arms start with an empty MLX PTX cache and the driver compilation cache disabled. The raw records contain package versions and input and wheel hashes. The graph forward pass and optimizer in the compiled autodiff controls are independent of NeXDE's training code and share the hierarchy, derivative stencils, and objective definition.

Install the recorded wheel and the relevant device runtime in an isolated environment. Run on the matching host, with one assigned GPU visible for the CUDA command.

```sh
python benchmarks/graph/multiscale/compare.py --device cpu --wheel "$WHEEL"
python benchmarks/graph/multiscale/compare.py --device metal --wheel "$WHEEL"
CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" python benchmarks/graph/multiscale/compare.py --device cuda --wheel "$WHEEL"
python examples/mesh_operator.py --graph-levels 4 --device cpu
nexde fit-mesh-predict examples/mesh_request.json
```

The installed checks passed across 18 device, precision, and compilation configurations. They covered mixed polynomial derivatives, checkpoint loading, and the held-out screened-diffusion example. The Apple suite recorded 606 passes and 131 skips. Linux recorded 642 passes and 95 skips across the initial 15-minute run and a run of the remaining tests. [Installed verification and artifact hashes](installed.json) · [Device verifier](../verify_mesh.py) · [Published-library comparison at 1,500 updates](../../published-cpu-dev52-three-seed.md) · [Single-scale mesh comparisons](../message-blocks/RESULTS.md)
