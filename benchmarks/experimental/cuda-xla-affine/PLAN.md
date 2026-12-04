# Counted CUDA training experiments

Measure the synchronized optimizer work at 1,500 observed Adam updates. Use the same network, float32 arithmetic, initial parameters, points, step-size schedule, and validation for every arm. Check the initial common loss and gradient and require the matched final loss and independent held-out field and coefficient gates. Record fresh process time, elapsed time through final validation, warm fit after the first block, time to a common held-out target, and memory. [Equal-update rules](../../equal-updates.md) · [Frozen configuration](../../nexde_compare.json) · [Workloads](../../target_suite.json)

## Development

Profile a single 50-update block after 150 updates on Caputo, the clamped beam, the condition bundle, and 4,096-point heat at seed 113017. Keep these traces separate from uninstrumented timings. Compare the standard NeXDE loop, the same loop with graph capture enabled, and compiled JAX.

Run the reduction and affine-objective screen at seed 113039. Run the static-loop screen at seed 113051. Both screens include Caputo, clamped beam, the condition bundle, 8,192-point Poisson, 4,096-point heat, and inverse diffusion. Keep the same default and graph-captured JAX controls for both development screens. Select a product change only after the whole update budget passes the existing accuracy checks.

## Installed-wheel confirmation

Use all 13 workloads and three seeds from the representative protocol. Pair the candidate CUDA XLA route with the installed dev37 CUDA XLA wheel. The external roster includes default compiled JAX, untuned compiled JAX with a shared inspection executable, released PINNx, and compiled MLX with analytic coordinate jets. Record the candidate's separate CUDA MLX route as well. Select the quickest eligible external control independently for each clock, and retain losses and missed checks. The 15% suite threshold requires the one-sided 95% upper paired ratio to be at most 0.85 on the corresponding qualifying clock. [Protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

## Fresh compiler diagnostic

Use seed 113071 on 1D Poisson, 4,096-point heat, the clamped beam, and Caputo. Keep the installed static loop and compare default compilation, disabled autotuning, cuBLAS with Triton GEMM disabled, classic cuBLAS with cuBLASLt disabled as well, and disabled autotuning on the gradient inspection executable alone. Compiled JAX receives the matching library choices, plus the default and untuned shared-inspection controls. Fresh timing starts before process startup and counts all compilation. Warm and final common loss checks are the same as in the development screen.

## Size-guard replay

Replay the eight installed screening workloads with the same seeds after adding the derivative-row cutoff. Check the shipped CUDA XLA route against dev37, the default compiled JAX control, and the untuned JAX control with shared inspection. The separate broad screening run records PINNx and MLX. This replay verifies the size cutoff and remains a diagnostic for the representative gate.
