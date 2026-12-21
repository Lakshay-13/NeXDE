# Tensor and graph checks for 0.14

Freeze before timing. Reuse [the existing CPU protocol](autodiff-protocol.md) for the tensor and custom-network control. Use the same versions, CPU, one BLAS thread, seeds 7, 19, 41, float64 and width eight, with 128 and 4096 rows. Add three scalar objectives with gradients over every input.

- Nonlinearities use `mean((sinh(0.2x) + atan(x) + expm1(-x²))²)`.
- Probabilities use `mean(softmax(x)²)` along the last dimension.
- Repeated expressions use `mean((sin(x)+tanh(x))² + (sin(x)+tanh(x))³)`. Repeat the same source expression in each implementation.

Compare `nx.compile_value_and_grad` with independent PyTorch autograd and CPU Inductor using the same timing and correctness thresholds as the existing protocol. Include eager NeXDE, report both first observed and repeated execution, log all failed gates. Warm parity requires a median paired ratio of at least 1.0 per objective and size vs eager PyTorch. Report compiled controls separately.

For startup, use a fresh local XLA cache and a separate Python process for every run. Compare identical CPU-XLA Poisson fits of 80 Adam steps at seed 7 with and without the prepared cache. Include interpreter launch, imports, validation and shutdown. Use three alternating pairs. Charge preparation separately and compare losses and validation error at rtol 1e-7, atol 1e-9. This is a same-machine reuse study. Record cache size, implementation versions, hashes and all observations.
