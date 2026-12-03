# Reuse of affine readout Jacobians

NeXDE 0.9.4.dev12 builds and scales the readout Jacobian once when every residual is affine in the fitted weights and coefficients. It evaluates the actual residual and the trial update at each step. The trainer rebuilds the Jacobian when hidden weights change. [Optimizer source](../../../src/nexde/_readout.py) · [Cache and resume tests](../../../tests/test_readout.py)

## Installed wheel comparison

The paired replay uses newly held-out seeds 99707, 99709, and 99713 and the same models, collocation, dtype, initialization, and update budget for dev11 and dev12. Each fit starts in a fresh process. The reference is the installed dev11 readout. The candidate is the installed dev12 readout. Fresh time pays for startup, initialization, fitting, and validation. Warm time excludes the first synchronized update. Time to target pays through the final independent check for these readout budgets. The runner verifies runtime versions, wheel bytes, and the selected physical CUDA device. It checks a digest of the entire held-out prediction array alongside the initial gradient, common loss, independent field and coefficient errors, and allocator peak counters. [Replay driver](compare_cache_wheels.py)

All 120 processes finished and the 60 pairs qualified. Every pair gave bit-identical held-out field predictions, initial and final losses, and recorded validation errors. Rows give median paired changes and median final metrics. A negative time change indicates a reduction with dev12. These are comparisons between preview wheels on five readout workloads.

[Apple CPU](../../data/affine-readout-dev12/apple-cpu.jsonl) · [Linux CPU](../../data/affine-readout-dev12/linux-cpu.jsonl) · [Metal](../../data/affine-readout-dev12/metal.jsonl) · [CUDA](../../data/affine-readout-dev12/cuda.jsonl)

| Device | Case | Fresh change | Warm change | Target change | Common final loss | Held-out relative L2 |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU | clamped-beam | -1.6% | -26.4% | -1.1% | 1.367e-12 | 0.000004% |
| Apple CPU | caputo | -1.2% | -54.2% | -1.2% | 2.146e-09 | 0.003979% |
| Apple CPU | condition-bundle | -4.0% | -19.6% | -4.1% | 1.012e-05 | 0.145471% |
| Apple CPU | inverse-field | -17.1% | -37.3% | -17.3% | 1.37e-16 | 0.000000% |
| Apple CPU | index1-dae | -12.3% | -41.1% | -12.4% | 5.616e-07 | 0.043197% |
| Linux CPU | clamped-beam | -2.7% | -34.9% | -2.7% | 1.367e-12 | 0.000004% |
| Linux CPU | caputo | -3.3% | -62.3% | -3.4% | 2.146e-09 | 0.003979% |
| Linux CPU | condition-bundle | +3.7% | -32.5% | +3.6% | 1.012e-05 | 0.145471% |
| Linux CPU | inverse-field | -17.0% | -48.9% | -17.2% | 1.37e-16 | 0.000000% |
| Linux CPU | index1-dae | -3.6% | -48.9% | -3.7% | 5.616e-07 | 0.043197% |
| Apple Metal | clamped-beam | -2.2% | -12.7% | -1.9% | 1.331e-12 | 0.000013% |
| Apple Metal | caputo | +0.1% | -3.7% | +0.0% | 7.049e-10 | 0.001916% |
| Apple Metal | condition-bundle | -4.5% | -10.3% | -4.6% | 6.879e-07 | 0.043973% |
| Apple Metal | inverse-field | -1.0% | -0.7% | -0.8% | 3.627e-13 | 0.000013% |
| Apple Metal | index1-dae | -2.8% | -2.5% | -2.8% | 7.897e-07 | 0.032137% |
| NVIDIA CUDA | clamped-beam | -10.9% | -6.8% | -10.9% | 1.332e-12 | 0.000013% |
| NVIDIA CUDA | caputo | -3.1% | -16.3% | -3.1% | 7.047e-10 | 0.001916% |
| NVIDIA CUDA | condition-bundle | +0.3% | -5.3% | +0.3% | 6.872e-07 | 0.043939% |
| NVIDIA CUDA | inverse-field | -9.3% | -21.3% | -9.3% | 2.103e-13 | 0.000009% |
| NVIDIA CUDA | index1-dae | -1.1% | -5.8% | -1.0% | 7.856e-07 | 0.032308% |

## Installed verification

The installed suites passed 381 tests on macOS and 408 on Linux. Clean wheel and source archive installations ran the manufactured weak, integral, and fractional examples. Live MCP checks reproduced the periodic PDE solution and verified the schema. Two local worker processes preserved the serial predictions on Apple and Linux CPU, Metal, PyTorch CUDA, and MLX CUDA. Checkpoints from pinnrun 0.1.6 and pinnfit 0.6.0 reproduced the original predictions exactly. [Installed results and artifact hashes](../../data/affine-readout-dev12/verification.json)

## Development controls

The installed dev11 screens used a GPU Cholesky solve of the damped normal equations with an original-matrix stationarity check and a QR fallback. The guarded method passed all 30 paired accuracy checks across Apple Metal and NVIDIA CUDA. It rarely accepted a step on the fitted systems. The CUDA runtime-compiled kernel took at least 2.12 times as long on every fresh-time case median.

A second screen used tiled Householder QR and a portable CUDA PTX image. It passed all 30 paired accuracy checks. It used 85.5% less warm time on the two-update CUDA Caputo case, where the warm clock measures one update. Its fresh fit took 8.4% longer on that case. The inverse field and DAE shapes kept their ordinary QR path. Dev12 ships Jacobian reuse with QR.

A separate Metal screen isolated compiled array primitives and an eager Adam step that retained the activation kernels. It ran 75 fresh trials at the fixed 1,500-update budget. Both alternatives were slower on all five case medians through the common target. The established compiled route led that screen. The process-fresh runs could reuse operating-system shader caches. [Development source, raw trials, and checksums](affine-cache-development.tar.gz)
