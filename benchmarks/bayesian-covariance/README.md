# Bayesian inverse ODE with correlated observations

The fit uses the equation `u'(x) = k` and five observations of the latent field. The physics residual has independent Gaussian noise with standard deviation 0.3. The observation covariance has variance `0.25²` and correlations `exp(-|xᵢ - xⱼ|/0.35)`. The model is affine, so the joint posterior over its slope, intercept, and physical coefficient has a closed form. The example checks the coefficient and field moments against that reference. [Runnable Python example](../../examples/bayesian_inverse.py) · [CLI and MCP request](../../examples/bayesian_correlated.json)

Separate runs used fixed-length HMC and NUTS with two chains. HMC kept 320 draws per chain after 100 warmup transitions. NUTS kept 480 after 160 warmup transitions. The reference mean and standard deviation for the coefficient are 1.756920 and 0.350205. The field checks evaluate the latent solution at `x = 0.17` and `x = 0.68`.

All 19 installed-wheel checks passed. The largest coefficient mean deviation was 0.041 and its largest relative standard deviation deviation was 10.6%. The largest field mean deviation was 0.0164 and its largest relative standard deviation deviation was 6.35%. The NUTS runs reported zero divergences. [Per-device estimates and wheel hashes](installed.jsonl)

| Runtime | Precision | Verified samplers |
|---|---|---|
| Apple and Linux CPU | float64 | HMC and NUTS |
| Apple and Linux CPU-XLA | float64 | HMC and NUTS |
| Apple MLX Metal and PyTorch MPS | float32 | HMC and NUTS |
| NVIDIA PyTorch CUDA, CUDA MLX, and CUDA XLA | float32 | HMC and NUTS |
| NVIDIA PyTorch CUDA compiled | float32 | HMC |

The installed test suites passed 487 tests on macOS and 524 on Linux, with 111 and 74 skips respectively. The source distribution passed a clean install and the correlated JSON CLI example. The legacy migration checks reproduced pinnrun 0.1.6 weights and pinnfit 0.6.0 resumed predictions exactly. [Verification record](installed.jsonl) · [Checksums](SHA256SUMS)

## Reproduce

Install the wheel with the optional runtime for the selected device. The Python example checks expected moments independently of the sampler. The JSON entry point accepts the same correlated likelihood and provides numerical summaries.

```sh
python examples/bayesian_inverse.py --correlated --device cpu
python examples/bayesian_inverse.py --correlated --device metal --method nuts
python examples/bayesian_inverse.py --correlated --device cuda-xla --method nuts
nexde sample-predict examples/bayesian_correlated.json
```
