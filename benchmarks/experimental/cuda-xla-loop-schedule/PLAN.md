# CUDA Adam loop scheduling

The installed dev46 CUDA route uses a captured exact-count while loop for fixed scalar float32 Adam fits. Trace one 50-update block, after 150 updates, on the RTX PRO 5000 Blackwell. Compare the installed route with the strongest compiled JAX warm reference. Use the instrumentation to look for device-side delays between updates.

Test two alternatives through the existing installed-wheel fit and inspection entry points. The fixed scan masks idle updates and lets XLA schedule a known-length loop without the GPU while command buffer. The paired loop schedules two consecutive Adam updates in one GPU while iteration and masks the extra result on odd counts. Both call the installed objective, derivative pullback, and Adam update with the existing corrections.

The development screen uses seeds 153019 and 153023 on 1D Poisson, 8,192-point 2D Poisson, 4,096- and 8,192-point heat, clamped beam, Caputo, and the condition bundle. Inverse diffusion at seed 80329 exercises the ordinary route. Compare each method at 1,500 observed updates with installed dev46, compiled JAX default, and the two compiled JAX vendor GEMM controls. Use the same float32 data, model, initialization, optimizer schedule, final-loss tolerance, and independent validation. Record fresh, warm, and time to target separately.

Promote an alternative to full installed-wheel confirmation only if every active pair qualifies against the selected references, its paired median warm improvement over dev46 is at least 8%, and its paired median fresh cost grows at most 3%. Repeatability, partial updates, zero-rate gradient inspection, and resume must also pass before the representative device gate. [Equal-update rules](../../equal-updates.md)
