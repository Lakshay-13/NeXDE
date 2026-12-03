# Matched Caputo readout fits

NeXDE 0.9.4.dev11 carries native derivatives through a fixed-order Caputo quadrature rule. The equation has independent solution `u(x)=x²`. Its exact initial condition is built into the output as the factor `x²`, so the correct field is available through a constant readout. The readout optimizer can recover it by adjusting the last layer with damped least squares. The external controls and NeXDE Adam use the same network, initial weights, collocation, precision, loss, and 1,500-update Adam schedule. [Frozen method](../../nexde-protocol.md#caputo-readout-replay)

The eight-update fit used 95.2% less median fresh time on Apple CPU, 96.0% less on Linux CPU, 74.7% less on Apple Metal, and 44.6% less on NVIDIA CUDA. Every fit met the matched field accuracy check. CUDA reached the common target 9.4% sooner, below the 15% gate for that clock in this replay.

The follow-up initialized the readout trainer directly and used two updates. Apple Metal used 47.0% less median time to the common target and passed its gate. CUDA used 48.0% less fresh time and 14.8% less time to target. The upper ratio for CUDA time to target was 1.0303, so that gate remains open. All six direct fits qualified, and the largest final relative field error was 0.0025%. [Direct replay](caputo_direct.py)

## Paired ratios

Cells show median paired time ratios and one-sided 95% upper bounds against the fastest eligible control for each clock. Bold cells cleared the 15% gate. The fixed-budget Adam arms are separate from the variable-budget readout arms. Fresh time charges startup, compilation, training, final independent validation, and objective inspection. Warm time excludes each arm's first synchronized training block. Common-target time pays through the first passing independent check.

| Device | Readout budget | Fresh median / upper | Warm median / upper | Target median / upper |
|---|---:|---:|---:|---:|
| Apple CPU | 8 | **0.0476 / 0.0498** | **0.0038 / 0.0039** | **0.0770 / 0.0792** |
| Linux CPU | 8 | **0.0401 / 0.0420** | **0.0038 / 0.0041** | **0.0583 / 0.0663** |
| Apple Metal | 8 | **0.2532 / 0.3097** | **0.1050 / 0.1103** | **0.6436 / 0.8496** |
| NVIDIA CUDA | 8 | **0.5541 / 0.5734** | **0.2413 / 0.2610** | 0.9062 / 0.9254 |
| Apple Metal | 2 | **0.1850 / 0.1908** | **0.0157 / 0.0240** | **0.5303 / 0.5493** |
| NVIDIA CUDA | 2 | **0.5205 / 0.6259** | **0.0803 / 0.0851** | 0.8515 / 1.0303 |

## Installed verification

The wheel passed 380 tests on Apple and 407 on Linux with a physical NVIDIA device. Apple CPU and CPU-XLA and Linux CPU and CPU-XLA passed in float64. Apple Metal, MPS, PyTorch CUDA, CUDA MLX, and CUDA XLA passed in float32. Each route ran manufactured weak Poisson, Volterra, Caputo, and spatial fractional equations and recovered the trainable fractional order on independently checked points. Periodic MSE worked through the JSON CLI and live MCP server. The nonlinear stochastic-moment fit used a 100-update Adam warm start.

Clean CPU-only wheels on Apple and Linux and an Apple install from the source distribution ran the real nonlocal example. The historical weight and optimizer checkpoints had zero prediction differences after migration. The seeded single-process, serial repeat, and two-worker checks passed on Apple CPU and Metal and on Linux CPU, PyTorch CUDA, and CUDA MLX. [Device results, test counts, and artifact hashes](../../data/nonlocal-readout-dev11/verification.json)

## Detailed timings and final losses

Each absolute time, loss, error, and memory number is the median of that arm's three runs. The paired ratios above select controls independently for each seed and clock. The Apple runs used an M3 Max. The Linux CPU was an Intel Xeon w7-2475X. The NVIDIA runs used an RTX PRO 5000 Blackwell. Host memory is peak RSS, and device memory is the runtime allocator's peak where available. [Raw runs and checked inputs](../../data/nonlocal-readout-dev11/)

| Device | Readout budget | Arm | Fresh s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | 8 | nexde-readout | 0.095 | 0.00350 | 0.094 | 3.2e-12 | 0.000117% | 49.2 | — |
| Apple CPU | 8 | nexde | 1.369 | 1.23358 | 0.426 | 1.54e-05 | 0.385594% | 55.2 | — |
| Apple CPU | 8 | jax-jvp | 1.948 | 0.91094 | 1.239 | 1.54e-05 | 0.385594% | 278.2 | — |
| Apple CPU | 8 | jax-jet-ad | 2.039 | 0.94054 | 1.303 | 1.54e-05 | 0.385594% | 291.9 | — |
| Apple CPU | 8 | pinnx | 4.132 | 1.17675 | 3.234 | 1.54e-05 | 0.385594% | 607.9 | — |
| Linux CPU | 8 | nexde-readout | 0.139 | 0.00566 | 0.136 | 3.2e-12 | 0.000117% | 50.7 | — |
| Linux CPU | 8 | nexde | 5.010 | 4.72328 | 1.408 | 1.54e-05 | 0.385594% | 48.7 | — |
| Linux CPU | 8 | jax-jvp | 3.458 | 1.47261 | 2.332 | 1.54e-05 | 0.385594% | 865.4 | — |
| Linux CPU | 8 | jax-jet-ad | 3.942 | 1.78330 | 2.582 | 1.54e-05 | 0.385594% | 908.7 | — |
| Linux CPU | 8 | pinnx | 7.271 | 2.28132 | 5.360 | 1.54e-05 | 0.385594% | 1281.8 | — |
| Apple Metal | 8 | nexde-readout | 0.204 | 0.05016 | 0.202 | 2.448e-14 | 0.000016% | 70.4 | 15.8 |
| Apple Metal | 8 | nexde | 0.673 | 0.32813 | 0.396 | 4.253e-06 | 0.198444% | 70.3 | 78.0 |
| Apple Metal | 8 | mlx-ad | 1.032 | 0.46535 | 0.652 | 4.253e-06 | 0.198442% | 70.8 | 66.0 |
| Apple Metal | 8 | mlx-jet-ad | 1.235 | 0.68653 | 0.669 | 4.253e-06 | 0.198442% | 71.8 | 118.3 |
| NVIDIA CUDA | 8 | nexde-readout | 0.701 | 0.04278 | 0.700 | 2.265e-14 | 0.000014% | 1029.1 | 9.2 |
| NVIDIA CUDA | 8 | nexde | 1.124 | 0.48059 | 0.717 | 4.253e-06 | 0.198443% | 939.7 | 27.4 |
| NVIDIA CUDA | 8 | mlx-ad | 1.259 | 0.58440 | 0.775 | 4.253e-06 | 0.198444% | 941.5 | 30.6 |
| NVIDIA CUDA | 8 | mlx-jet-ad | 1.453 | 0.78944 | 0.782 | 4.253e-06 | 0.198444% | 921.8 | 44.8 |
| NVIDIA CUDA | 8 | pinnx | 12.639 | 0.17731 | 12.494 | 4.253e-06 | 0.198444% | 2146.1 | 160.2 |
| NVIDIA CUDA | 8 | nexde-cuda-torch | 6.162 | 0.42506 | 5.805 | 4.253e-06 | 0.198443% | 1327.5 | 108.0 |
| Apple Metal | 2 | nexde-readout | 0.159 | 0.00756 | 0.158 | 5.708e-10 | 0.001938% | 68.5 | 16.0 |
| Apple Metal | 2 | nexde | 0.834 | 0.33070 | 0.549 | 4.253e-06 | 0.198444% | 70.1 | 77.9 |
| Apple Metal | 2 | mlx-ad | 1.044 | 0.48075 | 0.642 | 4.253e-06 | 0.198442% | 71.2 | 66.4 |
| Apple Metal | 2 | mlx-jet-ad | 0.846 | 0.66494 | 0.293 | 4.253e-06 | 0.198442% | 71.5 | 118.3 |
| NVIDIA CUDA | 2 | nexde-readout | 0.661 | 0.01372 | 0.660 | 5.705e-10 | 0.001939% | 1028.5 | 9.2 |
| NVIDIA CUDA | 2 | nexde | 1.164 | 0.46868 | 0.752 | 4.253e-06 | 0.198443% | 938.2 | 27.4 |
| NVIDIA CUDA | 2 | mlx-ad | 1.239 | 0.56840 | 0.769 | 4.253e-06 | 0.198444% | 941.8 | 26.8 |
| NVIDIA CUDA | 2 | mlx-jet-ad | 1.391 | 0.73521 | 0.798 | 4.253e-06 | 0.198444% | 921.7 | 42.0 |
| NVIDIA CUDA | 2 | pinnx | 12.253 | 0.16809 | 12.106 | 4.253e-06 | 0.198444% | 2149.8 | 160.2 |
| NVIDIA CUDA | 2 | nexde-cuda-torch | 6.266 | 0.43530 | 5.906 | 4.253e-06 | 0.198443% | 1369.7 | 108.0 |
