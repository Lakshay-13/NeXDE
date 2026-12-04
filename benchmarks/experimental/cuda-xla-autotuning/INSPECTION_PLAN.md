# CUDA loss inspection and optimizer compilation

The static vendor loop shortened the fresh clock and lengthened warm fitting. Isolate the standalone loss-and-gradient inspection from the optimizer compile. Apply vendor GEMM or eager JAX only at inspection and leave the optimizer unchanged. Use a separate policy that switches only the fixed-size optimizer loop to vendor GEMM.

Use installed dev45, the same four workloads and seeds from the static loop screen, and the same three independent JAX controls. Run 1,500 observed full-batch float32 Adam updates and preserve the common initial gradient, final loss, and independent field and coefficient tests. Record fresh, setup, first block, warm fit, and time to target so any work shifted between inspection and the first block remains visible. [Static screen plan](STATIC_PLAN.md) · [Equal-update criteria](../../equal-updates.md)
