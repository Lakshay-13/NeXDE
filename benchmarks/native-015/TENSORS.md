# CPU differentiation checks

Apple M3 Max, one numerical thread, float64 and seeds 7, 19 and 41. Each time cell shows the median first call / warm time. These are in-process clocks. Compilers can reuse work between seeds, with separate empty Inductor cache directories for each wheel. Speed is the median same-seed ratio of the corresponding PyTorch time to NeXDE 0.15.0 warm time. Max delta is the largest absolute discrepancy from eager PyTorch across all checked results and seeds.

## Standalone value and gradient in microseconds

Use the [tensor protocol](../autodiff-protocol.md) with PyTorch 2.12.0 and NumPy 2.4.6. PyTorch 2.12.0 could not compile the additional custom PINN control because its backward pass attempted to mutate a ZeroTensor. We keep those records without scoring the failed route.

| Task | Rows | 0.14.2 | 0.15.0 | Eager Torch | Inductor | vs eager | vs Inductor | Max delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pointwise | 128 | 303.58 / 20.66 | 362.67 / 10.02 | 305.79 / 49.83 | 184.75 / 31.78 | 4.97× | 3.17× | 4.4e-16 |
| pointwise | 4,096 | 832.96 / 239.06 | 961.83 / 242.41 | 725.25 / 536.31 | 693.79 / 457.04 | 2.27× | 1.87× | 8.9e-16 |
| residual | 128 | 427.63 / 38.66 | 446.29 / 20.56 | 314.83 / 69.06 | 194.96 / 54.48 | 3.36× | 2.65× | 1.1e-16 |
| residual | 4,096 | 1,008.62 / 341.62 | 1,377.54 / 296.19 | 792.83 / 599.07 | 769.21 / 597.35 | 2.02× | 2.02× | 9.4e-16 |

## Custom PINN in milliseconds

For the [disjoint-grid replay](../disjoint-pinn.md) use PyTorch 2.15.0 and NumPy 2.5.5. A fit uses a skip connection, a second spatial derivative and an extra observation loss. The warm block is 80 further updates on the same trainer. Both trajectories are checked against PyTorch at 258 points disjoint from the training sites.

| Task | Rows | 0.14.2 | 0.15.0 | Eager Torch | Inductor | vs eager | vs Inductor | Max delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pinn | 128 | 12.64 / 10.71 | 12.87 / 11.11 | 21.77 / 20.36 | 13.71 / 12.44 | 1.83× | 1.10× | 3.3e-16 |
| pinn | 1,024 | 19.97 / 17.61 | 20.80 / 18.54 | 37.48 / 35.43 | 38.72 / 37.38 | 1.90× | 2.06× | 5.6e-16 |
| pinn | 4,096 | 55.87 / 51.29 | 56.34 / 51.31 | 85.43 / 83.61 | 125.02 / 118.61 | 1.63× | 2.31× | 4.2e-16 |

[Version 0.14.2 tensors](verification/autodiff-old.json) · [0.15.0 tensors](verification/autodiff-new.json) · [0.14.2 custom networks](verification/disjoint-old.json) · [0.15.0 custom networks](verification/disjoint-new.json)
