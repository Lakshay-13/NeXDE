# Dense mass adaptation for Bayesian inverse equations

The dev33 wheel learns a dense inverse mass during HMC and NUTS warmup. The analytic example uses `u'(x) = k`, with independent physics residuals, five measurements with correlated Gaussian errors, and a joint posterior over the affine field's slope, intercept, and physical coefficient. Two chains each used 240 warmup transitions and 600 retained draws. [Python example](../../examples/bayesian_inverse.py) · [CLI and MCP request](../../examples/bayesian_dense.json)

All 19 installed-wheel checks passed. The coefficient's reference mean and standard deviation are 1.756920 and 0.350205. The largest coefficient mean deviation was 0.0477, and its largest relative standard deviation deviation was 5.04%. The field moment checks on two independent coordinates had a maximum absolute mean deviation of 0.0186 and a maximum relative standard deviation deviation of 8.85%. All learned matrices were positive definite. Their slope–coefficient correlations were at least 0.813, and the retained NUTS samples recorded zero divergences. [Per-device estimates and SHA-256 hashes](installed.jsonl)

| Runtime | Precision | Verified samplers |
|---|---|---|
| Apple and Linux CPU | float64 | HMC and NUTS |
| Apple and Linux CPU-XLA | float64 | HMC and NUTS |
| Apple MLX Metal and PyTorch MPS | float32 | HMC and NUTS |
| NVIDIA PyTorch CUDA, CUDA MLX, and CUDA XLA | float32 | HMC and NUTS |
| NVIDIA PyTorch CUDA compiled | float32 | HMC |

The focused tests check covariances against an independent Gaussian reference, NUTS dynamics under a non-diagonal whitening transform, frozen multi-fidelity blocks, and the shared CLI and MCP schema. The full installed suites passed 494 tests on macOS and 532 on Linux, with 114 and 76 skips respectively. The source distribution installed cleanly and passed the dense-mass CLI request. Migration reproduced pinnrun 0.1.6 weight predictions and pinnfit 0.6.0 resumed predictions exactly. [Verification record](installed.jsonl) · [Checksums](SHA256SUMS)

## Reproduce

Install the wheel and the optional package for the selected device. Dense warmup computes the covariance and factorization on the host. Trajectory gradients and integration use the selected device. The matrix has quadratic storage in the number of active parameters. [Python API](../../docs/python.md#sample-a-bayesian-posterior)

```sh
python examples/bayesian_inverse.py --correlated --dense-mass --device cpu
python examples/bayesian_inverse.py --correlated --dense-mass --method nuts --device metal
python examples/bayesian_inverse.py --correlated --dense-mass --method nuts --device cuda-xla
nexde sample-predict examples/bayesian_dense.json
```
