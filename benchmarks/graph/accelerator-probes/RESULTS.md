# Accelerator mesh experiments

These installed-wheel experiments used the two frozen screened-diffusion workloads and development seeds 50951 and 81049. Each attempt ran all 180 updates and checked the same analytic fields on independent meshes. The driver paired each candidate with the released 0.9.3.dev27 wheel and compiled MLX. The standalone CUDA kernel check also compared the discrete mixed partial and full optimizer adjoint with the array implementation. [Scored protocol](../PROTOCOL.md) · [Benchmark driver](probe_mesh_wheels.py)

| Experiment | Device | Vertices | Fresh / release | Fresh / MLX | Warm fit / release | Warm fit / MLX | Accuracy vs MLX |
|---|---|---:|---:|---:|---:|---:|---:|
| Bind prescribed input derivatives during preparation | Metal | 1,670 | 1.870 | 1.901 | 0.973 | 0.911 | 1/2 |
| Bind prescribed input derivatives during preparation | Metal | 4,981 | 0.883 | 1.016 | 0.962 | 1.108 | 2/2 |
| Bind prescribed input derivatives during preparation | CUDA | 1,670 | 1.932 | 2.244 | 0.979 | 1.059 | 1/2 |
| Bind prescribed input derivatives during preparation | CUDA | 4,981 | 0.976 | 1.055 | 0.859 | 1.002 | 2/2 |
| Segmented reductions and stencils | CUDA | 1,670 | 4.097 | 4.293 | 0.927 | 1.136 | 1/2 |
| Segmented reductions and stencils | CUDA | 4,981 | 3.343 | 3.717 | 0.998 | 1.148 | 2/2 |
| Fused sender and receiver transpose sums | Metal | 1,670 | 2.236 | 2.436 | 1.054 | 0.919 | 1/2 |
| Fused sender and receiver transpose sums | Metal | 4,981 | 1.002 | 0.974 | 0.959 | 0.943 | 2/2 |
| Identical release wheel rerun | Metal | 1,670 | 1.121 | 1.039 | 1.069 | 1.278 | 2/2 |
| Identical release wheel rerun | Metal | 4,981 | 1.045 | 1.041 | 1.101 | 1.105 | 2/2 |
| Bounded padded gathers for low-degree reductions | Metal | 1,670 | 1.156 | 1.254 | 0.964 | 1.065 | 2/2 |
| Bounded padded gathers for low-degree reductions | Metal | 4,981 | 0.955 | 0.936 | 0.988 | 1.084 | 2/2 |
| Bounded padded gathers for low-degree reductions | CUDA | 1,670 | 1.680 | 1.899 | 1.115 | 1.317 | 2/2 |
| Bounded padded gathers for low-degree reductions | CUDA | 4,981 | 1.027 | 1.128 | 1.049 | 1.167 | 2/2 |

Prescribed-input binding shortened the larger CUDA warm fit by 14.1% compared with the release. Its larger CUDA warm time was within 0.2% of compiled MLX. The smaller case missed one paired accuracy check on each accelerator. [Patch](fixed-fields.patch) · [Metal trials](fixed-metal.jsonl) · [CUDA trials](fixed-cuda.jsonl)

The segmented CUDA kernel had relative gradient error of `1.30e-7` and maximum absolute mixed-derivative error of `2.33e-5` in the standalone check. Its four paired setups took 4.48–4.79 s with just-in-time kernel compilation. The released setups took 0.73–1.14 s. The warm comparison still favored compiled MLX. [Patch](cuda-segments.patch) · [Trials](segmented-cuda.jsonl)

The fused Metal transpose matched the release's larger-case held-out field error on both seeds. Its warm gain was smaller than the variation in the identical-wheel control. On the 1,670-vertex mesh, the identical-wheel rerun changed the held-out relative L2 from 6.102% to 6.896% on seed 50951. Every fresh observation, including slow setups, is retained. [Patch](metal-endpoints.patch) · [Endpoint trials](endpoint-metal.jsonl) · [Identical-wheel trials](repeat-metal.jsonl)

The padded gather preserved all eight paired initial checks, final common losses, and field accuracy gates. Its standalone row sums matched the Metal reference exactly and agreed with the CUDA reference to within `9.54e-7` on 770 rows. Both accelerator warm comparisons favored compiled MLX. [Patch](padded-gather.patch) · [Metal trials](padded-metal.jsonl) · [CUDA trials](padded-cuda.jsonl)

The development runs leave the released GPU training path in place. The candidate wheels, numeric checks, and original process records are retained in the local `benchmarks/results/nexde-093dev28-30-development` and `benchmarks/results/nexde-093dev32-development` directories. Apply a patch to `v0.9.3.dev27` to reconstruct the corresponding candidate. Both installed environments must supply the same MLX release. For example:

```sh
python benchmarks/graph/accelerator-probes/probe_mesh_wheels.py \
  benchmarks/graph/compare_graph.py cuda \
  "$REFERENCE_PYTHON" "$REFERENCE_WHEEL" "$CANDIDATE_PYTHON" "$CANDIDATE_WHEEL"
```
