# XLA multiscale mesh replay

Reuse the frozen 4,981-vertex screened diffusion case, held-out analytic meshes, three seeds, precision, learning rates, and 600 full-batch Adam updates. Keep the 30-update fitting blocks and the 60-update validation interval. Run the dev54 and dev55 wheels and the independent compiled JAX control in separate fresh processes with identical runtime dependencies. Use dev54 to run the JAX control. [Original plan](PLAN.md)

The scope is Apple CPU XLA, Linux CPU XLA, and NVIDIA CUDA XLA. Each pair must pass the existing initial-gradient, observed-update, final-loss, and independent error gates. Report fresh time through the final validation, warm fit time after the first block, time to the common target, host and device memory, and any regressions. The speed target for a device and clock is at least 15% lower median paired time than compiled JAX.

The development case has 4,954 vertices and uses seeds 882 and 9299. It evaluates host preparation of fixed mesh quantities, bounded CPU graph batches, and several edge projections and reductions. The independent scored case uses only the version-selected defaults and runs once per arm and seed. Retain every scored run, including misses.
