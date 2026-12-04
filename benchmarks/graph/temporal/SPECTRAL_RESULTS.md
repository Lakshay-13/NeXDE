# Spectral mesh trajectories at 1,500 Adam updates

NeXDE 0.9.4.dev60 completed 78 of 78 planned fits. 60 of 60 same-seed pairs matched loss and held-out accuracy at 1,500 observed Adam updates. The largest absolute relative final-loss difference in a qualified pair was 0.767866%. The largest final held-out single-field error across completed fits was 1.742%. [Frozen protocol](SPECTRAL_PLAN.md) · [Manufactured case](../../../examples/spectral_mesh.py)

## Paired total, warm, and target time

Each percentage is the median saved time against the fastest eligible compiled control per seed and clock. Negative values indicate longer time for NeXDE. The 2D runs use regular fixed triangles and compare the equivalent compiled FFT. The 3D runs use irregular time samples on prescribed moving tetrahedra. The Metal autodiff arms use the native segmented sum and its exact gather transpose.

| Device | Case | Total time saved | Warm time saved | Target time saved |
|---|---|---:|---:|---:|
| Apple CPU | 2D | +7.2% | +9.1% | +6.0% |
| Apple CPU | 3D | +60.5% | +65.4% | +47.3% |
| Linux CPU | 2D | +10.4% | +16.2% | +7.7% |
| Linux CPU | 3D | +33.3% | +39.2% | +23.2% |
| Apple Metal | 2D | −47.3% | +13.8% | −493.1% |
| Apple Metal | 3D | +6.1% | +7.0% | +3.7% |
| NVIDIA CUDA | 2D | −11.8% | +4.8% | −15.3% |
| NVIDIA CUDA | 3D | +0.4% | −2.6% | +0.5% |

## Time, loss, held-out error, and memory

Rows show medians across completed seeds. Total time includes process startup, preparation, compilation, fitting, and independent validation. The warm clock sums synchronized update blocks after the first 50 updates. Target time ends at the first independent check at or below 10% relative L2 for both fields. Every run continues to 1,500 updates. Host memory is peak process RSS. Device memory is peak allocation from the active backend.

| Device | Case | Method | Total s | Warm s | Target s | Final common loss | Held-out L2 | Host / device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Apple CPU | 2D | NeXDE XLA | 9.756 | 6.152 | 2.027 | 0.0002961727354 | 0.828% | 708.6 / — |
| Apple CPU | 2D | NeXDE NumPy/C++ | 21.470 | 20.522 | 2.263 | 0.0002961727354 | 0.828% | 153.8 / — |
| Apple CPU | 2D | Compiled JAX projection | 10.508 | 6.770 | 2.163 | 0.0002961727354 | 0.828% | 746.6 / — |
| Apple CPU | 2D | Compiled JAX FFT | 13.143 | 8.482 | 2.359 | 0.0002961727354 | 0.828% | 798.9 / — |
| Apple CPU | 3D | NeXDE XLA | 21.906 | 17.089 | 3.804 | 0.001493936582 | 1.351% | 991.6 / — |
| Apple CPU | 3D | NeXDE NumPy/C++ | 43.346 | 41.130 | 4.782 | 0.001491423978 | 1.351% | 324.1 / — |
| Apple CPU | 3D | Compiled JAX projection | 55.344 | 49.345 | 7.216 | 0.001495457803 | 1.350% | 991.5 / — |
| Linux CPU | 2D | NeXDE XLA | 18.125 | 10.459 | 4.350 | 0.0002961727354 | 0.828% | 1303.6 / — |
| Linux CPU | 2D | NeXDE NumPy/C++ | 48.876 | 46.977 | 5.119 | 0.0002961727354 | 0.828% | 93.1 / — |
| Linux CPU | 2D | Compiled JAX projection | 20.662 | 12.446 | 4.716 | 0.0002961727354 | 0.828% | 1314.2 / — |
| Linux CPU | 2D | Compiled JAX FFT | 25.777 | 15.402 | 5.220 | 0.0002961727354 | 0.828% | 1377.3 / — |
| Linux CPU | 3D | NeXDE XLA | 40.291 | 30.219 | 7.557 | 0.001497224084 | 1.351% | 1492.3 / — |
| Linux CPU | 3D | NeXDE NumPy/C++ | 106.113 | 100.086 | 11.578 | 0.00149635354 | 1.351% | 160.2 / — |
| Linux CPU | 3D | Compiled JAX projection | 60.299 | 49.761 | 9.550 | 0.001494008957 | 1.351% | 1499.4 / — |
| Apple Metal | 2D | NeXDE | 5.739 | 2.457 | 3.446 | 0.0002961743739 | 0.828% | 97.7 / 114.8 |
| Apple Metal | 2D | Compiled MLX projection | 4.017 | 2.849 | 1.356 | 0.000296172715 | 0.828% | 97.2 / 108.4 |
| Apple Metal | 2D | Compiled MLX FFT | 6.784 | 3.444 | 3.568 | 0.0002961732389 | 0.828% | 103.5 / 113.9 |
| Apple Metal | 3D | NeXDE | 6.968 | 5.337 | 1.979 | 0.001455255435 | 1.357% | 207.0 / 249.3 |
| Apple Metal | 3D | Compiled MLX projection | 7.428 | 5.740 | 2.062 | 0.001444166177 | 1.357% | 206.5 / 247.8 |
| NVIDIA CUDA | 2D | NeXDE | 8.725 | 0.543 | 8.216 | 0.0002961744322 | 0.828% | 1702.0 / 133.8 |
| NVIDIA CUDA | 2D | Compiled JAX projection | 9.033 | 0.569 | 8.497 | 0.0002961740829 | 0.828% | 1697.5 / 133.8 |
| NVIDIA CUDA | 2D | Compiled JAX projection, separate value graph | 9.539 | 0.574 | 8.500 | 0.0002961730061 | 0.828% | 1717.4 / 133.8 |
| NVIDIA CUDA | 2D | Compiled JAX FFT | 7.770 | 0.731 | 7.100 | 0.0002961742866 | 0.828% | 1656.9 / 133.8 |
| NVIDIA CUDA | 3D | NeXDE | 9.708 | 0.717 | 9.033 | 0.001444869675 | 1.357% | 1852.6 / 141.0 |
| NVIDIA CUDA | 3D | Compiled JAX projection | 9.745 | 0.703 | 9.082 | 0.001445828471 | 1.358% | 1846.9 / 141.0 |
| NVIDIA CUDA | 3D | Compiled JAX projection, separate value graph | 10.680 | 0.698 | 9.147 | 0.001443419023 | 1.357% | 1946.8 / 141.0 |

The 2D case has 2,430 training rows and 1,212 held-out rows. The 3D case has 3,195 training rows and 2,332 held-out rows. Raw data retain every same-seed pair. [Apple CPU](apple-cpu-spectral.jsonl) · [Linux CPU](linux-cpu-spectral.jsonl) · [Apple Metal](apple-metal-spectral.jsonl) · [NVIDIA CUDA](nvidia-cuda-spectral.jsonl)

## Metal repeat and CUDA setup

The repeat qualified 9 same-seed pairs. In 2D, NeXDE used 42.9% more total time and 13.3% less warm time. In 3D it used 5.8% less total time and 7.0% less warm time. All 2D Metal arms in the primary replay reached the target at update 150. The initial native update block took 2.80–2.93 seconds in that replay. [Metal repeat records](apple-metal-spectral-repeat.jsonl)

The regular CUDA case took 7.175 seconds through setup and its first gradient on the native route. The compiled FFT control took 6.197 seconds on that clock. The respective median warm times were 0.543 and 0.731 seconds. The projection autodiff controls had the fastest warm clock. [CUDA records](nvidia-cuda-spectral.jsonl)

## Installed checks

The two analytic examples passed all 36 device, precision, and compilation checks across installed Apple and Linux packages. Independent float32 derivative checks on Metal and CUDA XLA covered 4,242 rows at 101 timestamps, with maximum absolute differences of 0.000661 and 0.000604. Two-worker predictions matched the serial fits exactly on Linux and within 2.39e-7 on Metal. The receipt records clean installation, CLI fits, legacy checkpoint resume, and the exact distribution and workload hashes. [Installed verification](spectral-installed.json)

## Reproduce

CPU runs use float64. Metal and CUDA use float32 with TF32 disabled. The runner checks installed wheel hashes and disables persistent JAX and CUDA compilation caches. Use the backend versions in the installed verification.

```sh
python benchmarks/graph/temporal/compare_spectral.py --device cpu --wheel "$WHEEL"
python benchmarks/graph/temporal/compare_spectral.py --device metal --wheel "$WHEEL"
CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" python benchmarks/graph/temporal/compare_spectral.py --device cuda --wheel "$WHEEL"
python examples/spectral_mesh.py --request | nexde fit-mesh-predict -
```
