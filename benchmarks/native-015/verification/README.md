# Installed device and checkpoint verification

Each row ran the same 39 public workflow checks. CPU automatic selection uses the default executor. The CPU off setting is an explicit NumPy reference. The CUDA float32 compiled check occurs in two groups and appears once here. All requested devices were available. The relative L2 column reports the adaptive operator example. Its pre-existing independent field tolerance is 2%.

| Host | Device | Dtype | Compile | Workflows | Adaptive operator L2 |
|---|---|---|---|---:|---:|
| Apple | cpu | float64 | auto | 39/39 | 0.2144% |
| Apple | cpu | float32 | auto | 39/39 | 0.2144% |
| Apple | cpu | float64 | off | 39/39 | 0.2144% |
| Apple | cpu | float32 | off | 39/39 | 0.2144% |
| Apple | cpu-xla | float64 | on | 39/39 | 0.2144% |
| Apple | cpu-xla | float32 | on | 39/39 | 0.2144% |
| Apple | metal | float32 | on | 39/39 | 0.2144% |
| Apple | metal | float32 | off | 39/39 | 0.2144% |
| Apple | mps | float32 | off | 39/39 | 0.2144% |
| Linux | cpu | float64 | auto | 39/39 | 0.2144% |
| Linux | cpu | float32 | auto | 39/39 | 0.2144% |
| Linux | cuda | float32 | off | 39/39 | 0.2144% |
| Linux | cuda | float64 | off | 39/39 | 0.2144% |
| Linux | cuda | float32 | on | 39/39 | 0.2144% |
| Linux | cuda-mlx | float32 | on | 39/39 | 0.2144% |
| Linux | cuda-mlx | float32 | off | 39/39 | 0.2144% |
| Linux | cuda-xla | float32 | on | 39/39 | 0.2144% |
| Linux | cuda-xla | float64 | on | 39/39 | 0.2144% |

## What ran

`poisson`, `inverse`, `beam`, `hard-periodic`, `heat`, `disk`, `periodic`, `interface`, `mesh`, `moving`, `operator`, `adaptive-operator`, `stochastic`, `stochastic-moments`, `fokker-planck`, `cubature`, `ellipsoid-poisson`, `adaptive-readout`, `multifidelity`, `dgm`, `coupled-heat`, `activation-system`, `first-order-wave`, `moving-quadrature`, `expression-activation`, `dae-index3`, `bundle`, `spherical`, `inverse_field`, `index1_dae`, `complex_ode`, `custom_objective`, `weak_poisson`, `volterra`, `caputo`, `fractional_laplacian`, `inverse_fractional_order`, `bundle_resume`, `adaptive_resume`.

The [initial GPU run](linux-first-workflows.jsonl) recorded an undefined target as a miss for the adaptive operator. The [Python example](../../../examples/adaptive_operator.py) already checked four independent profiles against a 2% limit. We added that target to the packaged example and repeated the device checks. No solver, fixtures, update counts or scoring tolerances changed. The [wheel digests](wheels.json) separate performance builds from the validation build and source release.

[Apple automatic](apple-native.jsonl) · [Apple array and GPU](apple-workflows.jsonl) · [Linux automatic](linux-native.jsonl) · [NVIDIA routes](linux-workflows.jsonl)

## Migration from 0.14.2

All model, optimizer and configuration entries matched exactly at load after seven updates. The next step was checked against a separate continuation of 0.14.2. Re-saving, restoring and continuing for three more steps produced identical state on each device. The table gives the maximum absolute difference for that first cross-version step over all stored arrays.

| Host | Device | Precision | Adam | L-BFGS |
|---|---|---|---:|---:|
| Apple | cpu | float64 | 5.55e-17 | 1.67e-16 |
| Apple | cpu-xla | float64 | 0 | 0 |
| Apple | metal | float32 | 0 | 9.31e-10 |
| Apple | mps | float32 | 0 | 0 |
| Linux | cpu | float64 | 1.39e-17 | 1.67e-16 |
| Linux | cpu-xla | float64 | 0 | 0 |
| Linux | cuda | float32 | 0 | 0 |
| Linux | cuda-mlx | float32 | 3.73e-09 | 7.82e-08 |
| Linux | cuda-xla | float64 | 0 | 0 |

[Apple states](apple-checkpoints.jsonl) · [Linux and NVIDIA states](linux-checkpoints.jsonl) · [Historical weight and optimizer migration](legacy.json) · [One- and two-worker repeats](repeats.jsonl)
