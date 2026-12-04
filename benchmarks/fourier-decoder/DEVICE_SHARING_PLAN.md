# Whole-grid Fourier training comparison

Fit the same analytic screened Poisson problem with the spectral trunk and tanh decoder from the [decoder comparison](README.md). Each size uses four independent functions on `16 × 16`, `32 × 32`, or `48 × 48` periodic grids, with 1,024, 4,096, or 9,216 training rows. An independent set of four functions at a different grid resolution supplies held-out values. All arms start from identical weights and use the same observations, forcing, weighted residuals, full-batch Adam, and learning-rate schedule. Each fit performs 1,500 updates across three seeds. [Workload definition](compare.py) · [Runner](compare_device_sharing.py)

| Route | Precision | Arms |
|---|---|---|
| Apple and Linux CPU-XLA | float64 for all sizes and float32 at 4,096 rows | Native and independent compiled JAX, both with one and two local devices |
| Apple Metal | float32 | Native and independent compiled MLX |
| One NVIDIA GPU | float32 | Native CUDA-XLA and independent compiled JAX and MLX |
| Two NVIDIA GPUs, when authorized | float32 | Native and independent compiled JAX, both with one and two physical devices |

In a shared arm, each device processes two complete grids. The independent shared JAX arm differentiates the mean of the two local objectives through the collective. Both JAX controls compile the full Adam block and record the update count from its loop. The released PhysicsNeMo spectral derivative comparison is linked in the decoder report.

Report every case and seed, including missed gates. Initial loss and full gradients must meet the repository's precision-specific limits. All paired fields must meet the independent 4% relative L2 target, and the candidate error must be at most 1.10 times the control error plus `1e-5`. Final common loss must be at most the control loss plus the greater of 5% or the absolute precision floor. Pair at identical dtype and observed update count. [Pairing rules](../compare_nexde.py) · [Initial tolerances](../matched_targets.py)

Total time includes startup, setup, compilation, fitting, and validation. Warm time sums synchronized 50-update blocks after the first one. Validate every 100 updates and report time to the first qualifying held-out check separately. Compare native sharing with native single-device training and report the fastest eligible independent control for each seed and clock. Retain host RSS, active devices, available accelerator allocation peaks, dependency versions, source hashes, and the installed wheel hash.

CUDA MLX trials use a fresh PTX cache per process. The independent CUDA MLX control supplies the transpose of complex parameter packing explicitly to avoid an implicit-cast error during CUDA kernel compilation. Its initial loss, full gradient, final loss, and held-out accuracy use the same gates as the other controls.

Logical CPU devices share one physical host. Set `CUDA_VISIBLE_DEVICES` to the authorized NVIDIA GPU UUIDs for a CUDA run. Physical scaling needs two visible NVIDIA devices and the `--device cuda-shared` panel.
