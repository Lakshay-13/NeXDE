# Bayesian inverse fits with inferred measurement noise

The example estimates a physical coefficient, latent field, and measurement noise for `u'(x)=k`. It uses eight field measurements, a fixed physics noise scale of 0.3, and an inverse-gamma variance prior with shape 3 and scale 0.08 for the measurements. The independent reference conditions the affine parameters on each noise scale and integrates over that scale on a one-dimensional grid. The reference noise standard deviation has posterior mean 0.152232 and posterior standard deviation 0.034430. [Python example and reference](../../examples/bayesian_noise.py) · [CLI and MCP request](../../examples/bayesian_noise.json)

All 19 installed-wheel checks passed with 200 warmup transitions and 700 retained draws per chain. The estimated mean measurement noise ranged from 0.150953 to 0.152857. Across noise, coefficient, and both field queries, the largest mean error was 0.126 reference standard deviations and the largest relative standard-deviation error was 7.76%. The lowest chain acceptance rate was 90.3%. [Per-device results and wheel hashes](installed.jsonl)

| Runtime | Precision | Verified samplers |
|---|---|---|
| Apple and Linux CPU | float64 | HMC and NUTS |
| Apple and Linux CPU-XLA | float64 | HMC and NUTS |
| Apple MLX Metal and PyTorch MPS | float32 | HMC and NUTS |
| NVIDIA PyTorch CUDA, CUDA MLX, and CUDA XLA | float32 | HMC and NUTS |
| NVIDIA PyTorch CUDA compiled gradients | float32 | HMC |

Regression tests check a shared variance across weighted scalar and tensor residuals, separate inferred scales with a fixed covariance on another term, seeded replay, and the shared CLI and MCP schema.

The installed-wheel suites passed 499 tests on macOS and 537 on Linux, with 114 and 76 skips respectively. The CPU example and CLI also passed with CPython 3.10 and NumPy 1.26.4, and a fit with both an inferred noise scale and a learned dense mass matrix passed on CPU and Metal. A clean source distribution install ran the same JSON example. Legacy `pinnrun` weights and a resumed `pinnfit` optimizer checkpoint both reproduced the reference predictions exactly.

## Reproduce

Install the wheel and the optional runtime for the selected device. Each Python run checks the estimated field, coefficient, and noise moments against the independent reference. The CLI reports inferred noise under `posterior.noise`. [Sampling API](../../docs/python.md#sample-a-bayesian-posterior)

```sh
python examples/bayesian_noise.py --method hmc --device cpu
python examples/bayesian_noise.py --method nuts --device metal
python examples/bayesian_noise.py --method nuts --device cuda-xla
nexde sample-predict examples/bayesian_noise.json
```
