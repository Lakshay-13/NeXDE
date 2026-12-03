## Native mesh replay against dev21

Each row reports three paired seeds. Fresh time includes startup, preparation, fit and validation. Calls count evaluations of the loss and gradient during the fresh optimizer blocks.

| Device | Nodes | dev21 fresh s | dev22 fresh s | Fresh change | dev21 warm s | dev22 warm s | dev21 calls | dev22 calls | Accuracy pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | 1,670 | 1.692 | 0.935 | -46.5% | 1.458 | 0.706 | 387 | 213 | 3/3 |
| Apple CPU | 4,981 | 4.779 | 2.530 | -45.9% | 4.381 | 2.088 | 381 | 207 | 3/3 |
| Apple Metal | 1,670 | 1.413 | 0.818 | -42.1% | 1.113 | 0.479 | 396 | 218 | 3/3 |
| Apple Metal | 4,981 | 1.681 | 1.087 | -39.0% | 1.240 | 0.498 | 393 | 221 | 3/3 |
| Linux CPU | 1,670 | 3.358 | 1.960 | -42.4% | 3.032 | 1.625 | 389 | 215 | 3/3 |
| Linux CPU | 4,981 | 11.127 | 6.431 | -42.2% | 10.608 | 5.749 | 389 | 215 | 3/3 |
| NVIDIA CUDA | 1,670 | 1.545 | 1.319 | -14.6% | 0.630 | 0.448 | 387 | 222 | 3/3 |
| NVIDIA CUDA | 4,981 | 1.898 | 1.679 | -14.0% | 0.673 | 0.454 | 392 | 214 | 3/3 |

## Public beam and coupled inverse replays

The solver used 4,096 beam or 2,048 inverse collocation points in the unchanged packaged objective. The reported field error uses a separate analytic grid.

| Device | Problem | dev21 fresh s | dev22 fresh s | Fresh change | dev21 field L2 | dev22 field L2 | dev21 objective | dev22 objective | Accuracy pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | beam | 0.256 | 0.186 | -27.2% | 1.18e-05 | 1.18e-05 | 1.39e-08 | 1.39e-08 | 3/3 |
| Apple CPU | inverse-field | 0.408 | 0.389 | -2.4% | 2.73e-16 | 2.73e-16 | 8.57e-32 | 8.57e-32 | 3/3 |
| Apple Metal | beam | 0.395 | 0.404 | -3.1% | 6.84e-06 | 6.84e-06 | 1.46e-08 | 1.46e-08 | 3/3 |
| Apple Metal | inverse-field | 1.164 | 1.508 | +29.5% | 9.6e-08 | 9.6e-08 | 3.13e-14 | 3.13e-14 | 3/3 |
| Linux CPU | beam | 0.496 | 0.376 | -23.9% | 1.18e-05 | 1.18e-05 | 1.39e-08 | 1.39e-08 | 3/3 |
| Linux CPU | inverse-field | 0.184 | 0.120 | -9.8% | 2.63e-16 | 2.63e-16 | 6.52e-32 | 6.52e-32 | 3/3 |
| NVIDIA CUDA | beam | 0.857 | 0.867 | -9.4% | 2.55e-05 | 2.55e-05 | 3.12e-08 | 3.12e-08 | 3/3 |
| NVIDIA CUDA | inverse-field | 1.361 | 1.782 | +47.2% | 9.6e-08 | 9.6e-08 | 1.25e-14 | 1.25e-14 | 3/3 |
