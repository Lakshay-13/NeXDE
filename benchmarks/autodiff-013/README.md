# Direct PyTorch comparisons for NeXDE 0.13.0

The [CPU study](../autodiff-protocol.md) compares two real tensor functions and a PINN. The [GPU supplement](../autodiff-gpu-protocol.md) runs the same PINN in float32. The study covers this small network on an Apple M3 Max and two NVIDIA GPUs. They do not imply a speedup on every problem.

The network learns `sin(x)` on (0,1) from `u'' + sin(x)` and an additional observation loss. The implementation uses `tanh(x @ W + b) @ V + c + 0.1x` with width 16. Independent PyTorch computes both derivatives with autograd. The CPU Inductor control uses nested JVPs and functional gradients with the same Adam settings. The optional NeXDE PyTorch backend measures interoperability overhead separately. GPU controls use eager PyTorch. There is no compiled GPU comparison here.

- **First use** is the first observed construction and call for each shape (seed 7), including any compilation in that call. Imports, common data, GPU context selection and synchronization before the timer are excluded. This is an in-process measure. Caches can already be populated. The median setup + run column includes separate calls for all three seeds, which can reuse compiler caches.
- **Warm** is a second block of 80 Adam steps on the same trainer. For tensors it is a repeated value and gradient call. The warm ratio is the median of three paired implementation times divided by native NeXDE time. Above 1 means native NeXDE took less time. Ratios can differ from the ratio of the medians.
- **Loss** and **grid RMSE** are after the first 80 steps. The 257-point evaluation grid overlaps all 128 training sites in the smallest case. It is disjoint at 1,024 and 4,096 points. The frozen protocol originally described the grid as independent at every size. We preserve its measurements and report a [separate CPU replay on disjoint sites](../tensor-014/README.md#disjoint-evaluation). This tests speed at a fixed budget. RMSE near 0.092 indicates an unfinished fit. The raw records include both blocks. Each run checks all four arrays, gradients, losses and predictions against PyTorch at both 80 and 160 steps. The largest absolute discrepancy over all checks was 7.11e-15 on CPU, 4.18e-7 on Metal and 4.18e-7 on the RTX PRO 5000.
- Use eager `nx.grad` for one evaluation. Tracing a reusable function can cost more than one PyTorch backward pass. The native solver was faster in each warm median here. Some individual calls were slower, especially when MLX first compiled a shape on Metal. PyTorch inside NeXDE has additional overhead. The native speedups do not apply to that adapter.

Run [autodiff.py](../autodiff.py) and [autodiff_gpu.py](../autodiff_gpu.py) according to the protocols. Run `python benchmarks/autodiff-013/report.py` to print the report. Versions, seeds, protocol hashes, timing blocks and discrepancies are in the raw [CPU](cpu.json), [Metal](apple.json) and [CUDA](nvidia.json) records. macOS used an M3 Max with PyTorch 2.15.0 and NumPy 2.5.5. Linux used PyTorch 2.10.0+cu130 and NumPy 2.4.6. The hosts had other processes. The first CUDA run selected a [shared RTX PRO 6000](nvidia-shared.json) because CUDA and the management utility enumerated devices differently. Its results are shown separately. The second run selected the RTX PRO 5000 with `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Both framework device names were checked. Caches were not purged between GPU runs.

The initial [CPU development profile](cpu-development.json) found a 153 ms vs 84 ms warm loss at 4,096 points. The final native path shares coordinates across the two objectives, precomputes the fixed skip branch, and reuses the CPU derivative kernels. The final Inductor control also avoids retaining an outer autograd graph. Treat the development profile as diagnostic. Timings used the installed candidate wheel on macOS (SHA-256 `2763ce7b022e4edf0524fccd755b1f0f4cb56591ebda3e82a434fc45930d45fa`) and an installation from its source distribution on Linux. The 0.13.1 release fixes repeat-worker handling and lazy PyTorch factory seeding outside these single-run paths.

[Device checks](../autodiff_devices.py) compare mixed derivatives with float64 CPU, then compare 3+3 steps against six uninterrupted steps. Passed on CPU float64 (native and torch), CPU-XLA float64, Metal float32, MPS float32 (native and torch), CUDA float32 and float64 (native and torch), CUDA-XLA and CUDA-MLX float32. The device checks use a separate two-input problem.

## Apple M3 Max CPU

### Tensor times in µs

| Case | Rows | Implementation | First use | Median setup + run | Warm | Warm ratio | Loss or value | Grid RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pointwise | 128 | NeXDE native | 411.58 | 235.29 | 24.71 | 1.00× | 4.2968816 | — |
| pointwise | 128 | PyTorch eager | 14152.21 | 294.42 | 50.25 | 2.05× | 4.2968816 | — |
| pointwise | 128 | PyTorch Inductor | 5493573.58 | 169.17 | 28.30 | 1.15× | 4.2968816 | — |
| pointwise | 128 | NeXDE eager | 334.37 | 169.54 | 44.61 | 1.86× | 4.2968816 | — |
| pointwise | 4,096 | NeXDE native | 1133.33 | 784.88 | 264.50 | 1.00× | 4.6130575 | — |
| pointwise | 4,096 | PyTorch eager | 785.04 | 785.04 | 539.20 | 2.04× | 4.6130575 | — |
| pointwise | 4,096 | PyTorch Inductor | 779352.63 | 582.75 | 433.64 | 1.64× | 4.6130575 | — |
| pointwise | 4,096 | NeXDE eager | 784.08 | 434.17 | 286.27 | 1.08× | 4.6130575 | — |
| residual | 128 | NeXDE native | 371.17 | 364.04 | 41.58 | 1.00× | 0.22793698 | — |
| residual | 128 | PyTorch eager | 320.21 | 320.21 | 68.90 | 1.65× | 0.22793698 | — |
| residual | 128 | PyTorch Inductor | 3432913.25 | 232.00 | 48.99 | 1.20× | 0.22793698 | — |
| residual | 128 | NeXDE eager | 344.58 | 212.58 | 61.69 | 1.48× | 0.22793698 | — |
| residual | 4,096 | NeXDE native | 1283.29 | 1050.66 | 345.86 | 1.00× | 0.21028859 | — |
| residual | 4,096 | PyTorch eager | 882.08 | 882.08 | 598.97 | 1.73× | 0.21028859 | — |
| residual | 4,096 | PyTorch Inductor | 3423782.96 | 837.67 | 599.92 | 1.77× | 0.21028859 | — |
| residual | 4,096 | NeXDE eager | 758.25 | 505.21 | 374.01 | 1.08× | 0.21028859 | — |

### PINN times in ms

| Case | Rows | Implementation | First use | Median setup + run | Warm | Warm ratio | Loss or value | Grid RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pinn | 128 | NeXDE native | 43.68 | 13.27 | 12.04 | 1.00× | 0.12033106 | 0.091526838 |
| pinn | 128 | PyTorch eager | 25.59 | 24.11 | 21.43 | 1.82× | 0.12033106 | 0.091526838 |
| pinn | 128 | PyTorch Inductor | 4794.33 | 15.08 | 14.65 | 1.21× | 0.12033106 | 0.091526838 |
| pinn | 128 | NeXDE PyTorch backend | 42.74 | 35.24 | 34.10 | 2.80× | 0.12033106 | 0.091526838 |
| pinn | 1,024 | NeXDE native | 21.20 | 21.06 | 19.12 | 1.00× | 0.12033231 | 0.09152519 |
| pinn | 1,024 | PyTorch eager | 40.33 | 40.33 | 38.23 | 2.01× | 0.12033231 | 0.09152519 |
| pinn | 1,024 | PyTorch Inductor | 6271.23 | 40.62 | 41.41 | 2.15× | 0.12033231 | 0.09152519 |
| pinn | 1,024 | NeXDE PyTorch backend | 55.19 | 56.43 | 52.35 | 2.74× | 0.12033231 | 0.09152519 |
| pinn | 4,096 | NeXDE native | 169.24 | 77.18 | 60.60 | 1.00× | 0.12033232 | 0.091525166 |
| pinn | 4,096 | PyTorch eager | 89.04 | 93.55 | 92.88 | 1.53× | 0.12033232 | 0.091525166 |
| pinn | 4,096 | PyTorch Inductor | 4892.87 | 128.12 | 131.90 | 2.03× | 0.12033232 | 0.091525166 |
| pinn | 4,096 | NeXDE PyTorch backend | 129.39 | 138.26 | 122.53 | 2.09× | 0.12033232 | 0.091525166 |

## Apple M3 Max Metal

### PINN times in ms

| Case | Rows | Implementation | First use | Median setup + run | Warm | Warm ratio | Loss or value | Grid RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pinn | 128 | NeXDE native | 2632.42 | 21.95 | 16.14 | 1.00× | 0.12033111 | 0.091526881 |
| pinn | 128 | PyTorch eager | 665.13 | 42.07 | 37.74 | 2.34× | 0.12033106 | 0.091526859 |
| pinn | 1,024 | NeXDE native | 505.38 | 22.95 | 15.51 | 1.00× | 0.12033238 | 0.091525257 |
| pinn | 1,024 | PyTorch eager | 43.70 | 41.46 | 37.00 | 2.35× | 0.12033233 | 0.091525227 |
| pinn | 4,096 | NeXDE native | 526.03 | 24.87 | 15.66 | 1.00× | 0.12033239 | 0.091525219 |
| pinn | 4,096 | PyTorch eager | 69.90 | 42.30 | 36.35 | 2.31× | 0.12033235 | 0.091525212 |

## NVIDIA RTX PRO 5000

### PINN times in ms

| Case | Rows | Implementation | First use | Median setup + run | Warm | Warm ratio | Loss or value | Grid RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pinn | 128 | NeXDE native | 515.87 | 40.85 | 27.29 | 1.00× | 0.1203311 | 0.091526881 |
| pinn | 128 | PyTorch eager | 789.70 | 76.75 | 76.69 | 2.70× | 0.12033105 | 0.091526844 |
| pinn | 1,024 | NeXDE native | 95.09 | 52.05 | 39.79 | 1.00× | 0.12033235 | 0.091525264 |
| pinn | 1,024 | PyTorch eager | 78.48 | 78.48 | 79.50 | 1.99× | 0.1203323 | 0.091525227 |
| pinn | 4,096 | NeXDE native | 66.75 | 50.97 | 28.33 | 1.00× | 0.12033238 | 0.091525234 |
| pinn | 4,096 | PyTorch eager | 95.45 | 80.38 | 73.24 | 2.60× | 0.12033232 | 0.09152519 |

## Shared RTX PRO 6000 Max-Q

### PINN times in ms

| Case | Rows | Implementation | First use | Median setup + run | Warm | Warm ratio | Loss or value | Grid RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| pinn | 128 | NeXDE native | 7684.47 | 44.66 | 31.61 | 1.00× | 0.1203311 | 0.091526881 |
| pinn | 128 | PyTorch eager | 870.57 | 86.12 | 76.83 | 2.39× | 0.12033105 | 0.091526844 |
| pinn | 1,024 | NeXDE native | 2650.63 | 77.51 | 29.67 | 1.00× | 0.12033235 | 0.091525264 |
| pinn | 1,024 | PyTorch eager | 80.66 | 95.37 | 87.91 | 2.77× | 0.1203323 | 0.091525227 |
| pinn | 4,096 | NeXDE native | 2694.00 | 50.72 | 30.72 | 1.00× | 0.12033238 | 0.091525234 |
| pinn | 4,096 | PyTorch eager | 98.02 | 87.76 | 75.36 | 2.39× | 0.12033232 | 0.09152519 |
