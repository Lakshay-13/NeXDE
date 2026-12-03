# Joint readout refinement for inverse PINNs

NeXDE 0.9.4.dev10 fits a dense network with Adam, then refines its final affine layer and trainable physical coefficients together. On two inverse problems, the staged fit took 43.7–44.0% less fresh CUDA time than the fastest eligible external Adam controls. All six CUDA staged fits passed the existing paired accuracy check. The case that missed the strict coefficient check under Adam alone finished at 1.07 ppm with readout refinement. [CUDA raw runs](cuda.jsonl) · [Production optimizer](../../../src/nexde/_readout.py)

## Matched method

Both cases use the frozen collocation and observation points, initial parameters, network architecture, MSE normalization, precision, independent validation, and three seeds from the representative benchmark. The staged arm runs 200 Adam updates and 20 damped readout steps. The control arms run the frozen 1,500-step Adam schedule, including a same-wheel Adam arm. Each step of the readout optimizer uses NeXDE's coordinate derivatives and the residual Jacobian with respect to the final layer and coefficients. It solves the damped system with QR or a direct least-squares solver on the selected device, with no accelerator fallback. [Schedule and driver](compare.py) · [Original fixed-budget protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

Fresh time starts before process launch and ends after the last validation and objective evaluation. The warm comparison charges training after the first Adam block. For staged fits, a separate warm column also excludes readout setup and its first update. The time-to-target clock checks the same absolute field and coefficient bounds every 100 updates and after each arm's final update. These bounds are separate from the tighter paired coefficient and field checks at the end of a fit. The staged replay and the 1,500-step representative replay retain separate scores.

The Apple M3 Max CPU uses float64. Apple Metal and the NVIDIA RTX PRO 5000 Blackwell use full float32. Each arm runs in a fresh process, with synchronization at each boundary. The CUDA driver and JAX persistent compilation caches are disabled. Metal's system shader cache may persist across processes. The raw files record each arm's timing, environment, independent errors, training loss, and memory. [CPU](cpu.jsonl) · [Metal](metal.jsonl) · [CUDA](cuda.jsonl)

## Timing, loss, and accuracy

Values are medians across three seeds. The field and coefficient columns use independent analytic references. Host memory is peak RSS. GPU memory is each runtime's peak allocator counter. The staged run's warm column includes the cost of starting the readout stage.

| Device | Case | Method | Fresh s | Warm s | Target s | Final loss | Field L2 (%) | Coeff. ppm | Host MiB | GPU MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | Diffusion | NeXDE Adam and readout | 0.256 | 0.126 | 0.256 | 2.54e-9 | 4.33e-5 | 0.666 | 55.6 | — |
| Apple CPU | Diffusion | NeXDE Adam | 1.208 | 1.078 | 0.466 | 0.001863 | 0.0952 | 202.26 | 55.5 | — |
| Apple CPU | Diffusion | JAX forward AD | 1.867 | 0.779 | 1.327 | 0.001863 | 0.0952 | 202.26 | 289.6 | — |
| Apple CPU | Diffusion | JAX jet AD | 2.158 | 0.999 | 1.442 | 0.001863 | 0.0952 | 202.26 | 306.9 | — |
| Apple CPU | Diffusion | PINNx | 4.345 | 1.181 | 3.620 | 0.001863 | 0.0952 | 202.26 | 626.2 | — |
| Apple CPU | Coupled field | NeXDE Adam and readout | 0.303 | 0.180 | 0.302 | 2.77e-13 | 1.16e-6 | 0.00459 | 53.4 | — |
| Apple CPU | Coupled field | NeXDE Adam | 1.066 | 0.936 | 0.483 | 0.017643 | 1.6042 | 2,869.70 | 50.7 | — |
| Apple CPU | Coupled field | JAX forward AD | 2.313 | 1.048 | 1.655 | 0.017643 | 1.6042 | 2,869.70 | 301.7 | — |
| Apple CPU | Coupled field | JAX jet AD | 2.067 | 0.819 | 1.537 | 0.017643 | 1.6042 | 2,869.70 | 302.8 | — |
| Apple CPU | Coupled field | PINNx | 4.361 | 1.052 | 3.705 | 0.017643 | 1.6042 | 2,869.70 | 641.0 | — |
| Apple Metal | Diffusion | NeXDE Adam and readout | 2.184 | 0.687 | 2.183 | 4.42e-9 | 0.001521 | 4.888 | 75.3 | 42.9 |
| Apple Metal | Diffusion | NeXDE Adam | 0.683 | 0.468 | 0.279 | 0.002684 | 0.1226 | 141.98 | 70.5 | 40.0 |
| Apple Metal | Diffusion | MLX AD | 2.924 | 0.749 | 2.415 | 0.002665 | 0.1216 | 145.08 | 75.3 | 43.4 |
| Apple Metal | Diffusion | MLX jet AD | 2.367 | 0.818 | 1.761 | 0.002662 | 0.1216 | 145.55 | 73.4 | 75.7 |
| Apple Metal | Coupled field | NeXDE Adam and readout | 2.310 | 0.782 | 2.309 | 8.26e-13 | 1.58e-5 | 0.23842 | 78.5 | 48.2 |
| Apple Metal | Coupled field | NeXDE Adam | 0.818 | 0.632 | 0.373 | 0.006738 | 0.8618 | 2,122.50 | 72.4 | 22.7 |
| Apple Metal | Coupled field | MLX AD | 3.608 | 1.174 | 2.808 | 0.006738 | 0.8618 | 2,122.40 | 76.3 | 24.9 |
| Apple Metal | Coupled field | MLX jet AD | 2.780 | 0.884 | 2.157 | 0.006738 | 0.8618 | 2,122.50 | 74.6 | 36.0 |
| NVIDIA CUDA | Diffusion | NeXDE Adam and readout | 0.975 | 0.315 | 0.974 | 4.78e-9 | 0.001278 | 1.073 | 1,229.3 | 13.0 |
| NVIDIA CUDA | Diffusion | NeXDE Adam | 1.377 | 0.689 | 0.853 | 0.002670 | 0.1222 | 146.51 | 960.8 | 14.8 |
| NVIDIA CUDA | Diffusion | MLX AD | 1.739 | 0.984 | 0.982 | 0.002685 | 0.1233 | 146.75 | 999.7 | 16.9 |
| NVIDIA CUDA | Diffusion | MLX jet AD | 1.777 | 1.054 | 0.958 | 0.002664 | 0.1216 | 145.79 | 959.3 | 27.0 |
| NVIDIA CUDA | Diffusion | PINNx | 11.723 | 0.152 | 11.610 | 0.002757 | 0.1260 | 142.81 | 2,197.9 | 160.2 |
| NVIDIA CUDA | Coupled field | NeXDE Adam and readout | 1.129 | 0.373 | 1.128 | 2.75e-13 | 1.01e-5 | 0.11921 | 1,233.1 | 19.7 |
| NVIDIA CUDA | Coupled field | NeXDE Adam | 1.754 | 0.972 | 1.070 | 0.006738 | 0.8618 | 2,122.40 | 1,107.7 | 9.8 |
| NVIDIA CUDA | Coupled field | MLX AD | 2.556 | 1.719 | 1.368 | 0.006738 | 0.8618 | 2,122.30 | 1,170.8 | 15.1 |
| NVIDIA CUDA | Coupled field | MLX jet AD | 2.017 | 1.203 | 1.190 | 0.006738 | 0.8618 | 2,122.40 | 1,113.6 | 14.2 |
| NVIDIA CUDA | Coupled field | PINNx | 12.179 | 0.218 | 12.023 | 0.006738 | 0.8618 | 2,122.30 | 2,229.4 | 144.5 |

### Paired changes against the strongest controls

For each seed and clock, select the fastest external control that clears the initial and independent accuracy checks. The percentage is the median of same-seed changes. Negative values mean less time for the staged fit. All 84 processes completed. The final paired accuracy check passed in all 18 comparisons against the selected fresh controls.

| Device | Case | Fresh | Warm incl. readout start | Warm excl. readout start | Common target | Final accuracy |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU | Diffusion | −86.30% | −83.86% | −84.03% | −80.09% | 3/3 |
| Apple CPU | Coupled field | −85.34% | −78.19% | −78.77% | −80.01% | 3/3 |
| Apple Metal | Diffusion | −10.55% | −8.24% | −79.08% | +13.02% | 3/3 |
| Apple Metal | Coupled field | −15.98% | −11.52% | −73.74% | +7.79% | 3/3 |
| NVIDIA CUDA | Diffusion | −43.68% | +106.89% | +8.82% | −0.12% | 3/3 |
| NVIDIA CUDA | Coupled field | −44.04% | +71.60% | +28.12% | −5.41% | 3/3 |

The existing Metal diffusion route reached the absolute target earlier, and the staged diffusion fit missed the 15% fresh threshold. The Metal first Adam block was variable across fresh processes. PINNx led the CUDA warm clock in both cases. On frozen CUDA diffusion seed 80329, NeXDE Adam reached 34.87 ppm in 1.377 s and compiled MLX AD reached 12.46 ppm in 1.739 s. The staged fit reached 1.07 ppm in 0.958 s, within the unchanged 23.70 ppm paired coefficient limit.

### Eager Metal follow-up

A separate Metal replay ran both stages with `compile=False` on the GPU and kept the compiled Adam controls. Against the fastest eligible external controls, paired fresh time was 25.61% lower on diffusion and 15.81% lower on the coupled field. Warm time fell 71.66% and 60.51%, respectively. NeXDE took 14.15% and 31.79% more time to reach the common absolute accuracy target. All six final field and coefficient comparisons passed. [All 24 runs](metal-eager.jsonl) · [Eager Metal driver](eager_metal.py)

| Case | Method | Fresh s | Warm s | Target s | Final loss | Field L2 (%) | Coeff. ppm | Host MiB | GPU MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Diffusion | Eager NeXDE Adam and readout | 1.369 | 0.224 | 1.366 | 4.41e-9 | 0.001413 | 15.020 | 74.4 | 40.0 |
| Diffusion | NeXDE Adam | 0.693 | 0.501 | 0.297 | 0.002684 | 0.1226 | 141.98 | 69.8 | 40.0 |
| Diffusion | MLX AD | 2.022 | 0.791 | 1.474 | 0.002665 | 0.1216 | 145.08 | 74.8 | 43.0 |
| Diffusion | MLX jet AD | 1.888 | 0.860 | 1.216 | 0.002662 | 0.1216 | 145.56 | 73.6 | 75.5 |
| Coupled field | Eager NeXDE Adam and readout | 1.540 | 0.368 | 1.539 | 1.74e-12 | 1.66e-5 | 0.11921 | 77.2 | 21.5 |
| Coupled field | NeXDE Adam | 0.830 | 0.642 | 0.380 | 0.006738 | 0.8618 | 2,122.46 | 71.9 | 22.7 |
| Coupled field | MLX AD | 2.310 | 1.185 | 1.482 | 0.006738 | 0.8618 | 2,122.40 | 76.1 | 25.4 |
| Coupled field | MLX jet AD | 1.839 | 0.896 | 1.174 | 0.006738 | 0.8618 | 2,122.46 | 73.7 | 36.0 |

## Installed verification

The full installed suites passed 370 tests on Apple silicon and 396 tests on Linux with live NVIDIA CUDA. The runnable inverse PDE passed on nine host and device configurations. The largest independent field error was 0.87 ppm and the largest coefficient error was 0.60 ppm. CPU and CPU-XLA used float64. Metal, MPS and the three CUDA routes used float32. Clean wheel installations passed the JSON CLI, and both hosts passed a live MCP fit using the readout schema. The legacy replay reproduced saved pinnrun 0.1.6 predictions and the pinnfit 0.6.0 optimizer continuation exactly. [Device and artifact record](verification.json) · [Legacy replay](migration.json) · [SHA-256 checksums](SHA256SUMS)

## Reproduce

Install the tested NeXDE wheel and the versions recorded in the raw data. Use the matching device. Set `CUDA_VISIBLE_DEVICES` to one physical NVIDIA GPU UUID for the CUDA command.

```sh
python benchmarks/experimental/joint-readout/compare.py --device cpu --wheel /path/to/nexde.whl
python benchmarks/experimental/joint-readout/compare.py --device metal --wheel /path/to/nexde.whl
python benchmarks/experimental/joint-readout/eager_metal.py --wheel /path/to/nexde.whl
python benchmarks/experimental/joint-readout/compare.py --device cuda --wheel /path/to/nexde.whl
python examples/readout_refinement.py --device cuda-mlx
```
