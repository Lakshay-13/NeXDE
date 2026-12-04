# Static CUDA XLA vendor optimizer screen

The first optimizer screen found that a captured vendor loop reduced fresh time on the inverse and coupled fits. Its warm time rose on several cases. Test the existing constant-count full-block loop with vendor GEMM and compare the effect of command buffers and vendor heuristic selection.

Use the installed dev45 wheel on the same RTX PRO 5000 Blackwell. Run inverse diffusion at seed 80329, and inverse field, index-one DAE and damped oscillator at seed 146183. Keep float32, the same frozen model and batches, and exactly 1,500 observed Adam updates. The other arms are the installed default, the captured vendor loop, and the three compiled JAX controls from the first screen. Compute fresh, warm and time-to-target ratios separately against the fastest eligible comparator for each clock. Keep the final common-loss and independent coefficient and field tolerances. [First screen plan](PLAN.md) · [Equal-update criteria](../../equal-updates.md)
