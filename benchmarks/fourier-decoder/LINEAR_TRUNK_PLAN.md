# Periodic linear Fourier trunk replay

Replay the [whole-grid screened Poisson workload](DEVICE_SHARING_PLAN.md) with two installed NeXDE wheels and independent compiled controls. The equation, model, learning rates, weighted objective, and 4% held-out field target are unchanged. Benchmark seeds are 108427, 108433, and 108439. Development seed 109039 is excluded. Run exactly 1,500 full-batch Adam updates with the same starting parameters in each pair. The analytic field is evaluated on separate input functions at a different spatial resolution.

| Panel | Cases | Independent controls |
|---|---|---|
| Apple and Linux CPU-XLA | 1,024, 4,096, and 9,216 rows in float64, plus 4,096 rows in float32 | Compiled JAX on one and two logical devices |
| Apple Metal | 1,024, 4,096, and 9,216 rows in float32 | Compiled MLX |
| NVIDIA CUDA XLA | 1,024, 4,096, and 9,216 rows in float32 | Compiled JAX on one physical GPU |

Both NeXDE installs run on the same device configurations as their XLA controls. The prior CUDA replay established compiled JAX as the fastest independent control for every grid and clock. That replay retains compiled CUDA MLX timings and losses. [Prior control data](DEVICE_SHARING_RESULTS.md#timings-final-loss-held-out-error-and-memory)

Every pair must pass the shared initial loss and full gradient tolerances, final common loss, observed update count, and relative and absolute independent error checks. Keep all results, including failed checks and slower runs. Report the median same-seed ratio against the matching dev62 route and against the fastest qualifying independent control for each clock. Label a case as clearing 15% in every observed seed only when all three ratios are at most 0.85. Three paired seeds give a case-level check. This replay does not rescore the representative 13-workload confidence gate. [Pairing rules](../equal-updates.md)

Each trial starts in a fresh process with the same thread limits and accelerator precision settings. Total time includes startup, setup, compilation, all updates, and validation. Warm time sums the synchronized 50-update blocks after the first block. Time to the target uses independent checks every 100 updates. Report common final loss, held-out error, host RSS, and available device allocator peaks. The runner verifies installed wheel payloads and saves dependency versions and input hashes.
