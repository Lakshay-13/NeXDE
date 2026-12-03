## Fixed 180-update results

Medians across the successful processes. Target time includes preparation, compilation, fit and validation up to the first 30-step check at the shared target. Its count includes all attempted runs. Device memory shows framework allocator peaks when available.

| Device | Vertices | Method | Fresh s | Warm fit s | Final common loss | Held-out L2 % | Final target | Target s (hits) | RSS MiB | Allocator MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 1670 | nexde | 0.767 | 0.595 | 0.00143 | 7.182 | 3/3 | 0.278 (3/3) | 73.5 | — |
| Apple CPU | 1670 | nexde-xla | 2.653 | 0.641 | 0.00145 | 7.120 | 3/3 | 2.119 (3/3) | 391 | — |
| Apple CPU | 1670 | jax | 2.169 | 0.642 | 0.00143 | 7.276 | 3/3 | 1.737 (3/3) | 329 | — |
| Apple CPU | 1670 | physicsnemo-eager | 6.392 | 3.004 | 0.00154 | 8.946 | 3/3 | 4.142 (3/3) | 590 | — |
| Apple CPU | 1670 | pina-eager | 2.438 | 0.572 | 0.000871 | 8.940 | 3/3 | 2.036 (3/3) | 386 | — |
| Apple CPU | 4981 | nexde | 2.000 | 1.693 | 0.00165 | 9.637 | 3/3 | 0.854 (3/3) | 110 | — |
| Apple CPU | 4981 | nexde-xla | 3.267 | 1.075 | 0.00165 | 9.907 | 3/3 | 2.539 (3/3) | 432 | — |
| Apple CPU | 4981 | jax | 2.616 | 1.037 | 0.00166 | 9.627 | 3/3 | 1.913 (3/3) | 366 | — |
| Apple CPU | 4981 | physicsnemo-eager | 12.937 | 9.115 | 0.00172 | 10.653 | 3/3 | 5.065 (3/3) | 644 | — |
| Apple CPU | 4981 | pina-eager | 3.721 | 1.592 | 0.00151 | 10.667 | 3/3 | 2.399 (3/3) | 404 | — |
| Linux CPU | 1670 | nexde | 1.635 | 1.241 | 0.00142 | 7.261 | 3/3 | 0.587 (3/3) | 58.2 | — |
| Linux CPU | 1670 | nexde-xla | 5.607 | 1.465 | 0.00141 | 7.335 | 3/3 | 4.313 (3/3) | 1.05e+03 | — |
| Linux CPU | 1670 | jax | 4.628 | 1.494 | 0.00144 | 7.417 | 3/3 | 3.458 (3/3) | 981 | — |
| Linux CPU | 1670 | physicsnemo-eager | 7.939 | 3.501 | 0.00154 | 9.553 | 3/3 | 5.207 (3/3) | 1.08e+03 | — |
| Linux CPU | 1670 | pina-eager | 3.366 | 0.822 | 0.000854 | 8.963 | 3/3 | 2.736 (3/3) | 809 | — |
| Linux CPU | 4981 | nexde | 3.478 | 3.101 | 0.00166 | 9.728 | 3/3 | 1.442 (3/3) | 81.2 | — |
| Linux CPU | 4981 | nexde-xla | 6.406 | 2.261 | 0.00165 | 9.496 | 3/3 | 4.867 (3/3) | 1.23e+03 | — |
| Linux CPU | 4981 | jax | 5.457 | 2.116 | 0.00165 | 9.654 | 3/3 | 3.865 (3/3) | 1.13e+03 | — |
| Linux CPU | 4981 | physicsnemo-eager | 16.040 | 11.519 | 0.00173 | 10.472 | 3/3 | 6.809 (3/3) | 1.14e+03 | — |
| Linux CPU | 4981 | pina-eager | 5.372 | 2.513 | 0.00147 | 9.898 | 3/3 | 3.291 (3/3) | 822 | — |
| Apple Metal | 1670 | nexde | 0.767 | 0.506 | 0.00144 | 7.231 | 3/3 | 0.510 (3/3) | 76.1 | 12.8 |
| Apple Metal | 1670 | mlx | 0.765 | 0.483 | 0.00147 | 7.058 | 3/3 | 0.428 (3/3) | 76.3 | 11.5 |
| Apple Metal | 4981 | nexde | 0.865 | 0.551 | 0.00166 | 9.576 | 3/3 | 0.512 (3/3) | 90.5 | 38.3 |
| Apple Metal | 4981 | mlx | 0.859 | 0.542 | 0.00166 | 9.466 | 3/3 | 0.513 (3/3) | 90.5 | 34.5 |
| NVIDIA CUDA | 1670 | nexde | 1.275 | 0.411 | 0.00145 | 7.189 | 3/3 | 0.962 (3/3) | 999 | 16 |
| NVIDIA CUDA | 1670 | mlx | 1.131 | 0.338 | 0.00148 | 6.981 | 3/3 | 0.883 (3/3) | 971 | 14.8 |
| NVIDIA CUDA | 4981 | nexde | 1.417 | 0.441 | 0.00166 | 9.636 | 3/3 | 1.087 (3/3) | 1e+03 | 44.2 |
| NVIDIA CUDA | 4981 | mlx | 1.360 | 0.390 | 0.00166 | 9.692 | 3/3 | 1.042 (3/3) | 974 | 40.6 |

## Paired score against the fastest eligible control

Ratios are nexde divided by the best eligible control for each metric. Lower is faster. The frozen score uses the full-work fresh ratio and the paired post-fit accuracy gate. Warm fit and time to a common field error are shown independently.

| Device | Accuracy pairs | Median fresh ratio | Median warm ratio | Median target ratio | 15% fresh gate | Raw runs |
| --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 6/6 | 0.548 | 1.327 | 0.267 | Met | [JSONL](apple-cpu.jsonl) |
| Linux CPU | 3/6 | 0.579 | 1.471 | 0.274 | Missed | [JSONL](linux-cpu.jsonl) |
| Apple Metal | 6/6 | 1.004 | 1.042 | 0.988 | Missed | [JSONL](apple-metal.jsonl) |
| NVIDIA CUDA | 6/6 | 1.099 | 1.118 | 1.085 | Missed | [JSONL](linux-cuda.jsonl) |

### Individual fresh pairs

| Device | Vertices | Seed | nexde route | Control | Fresh ratio | Warm ratio | Target ratio | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 1670 | 61739 | nexde | jax | 0.300 | 1.041 | 0.132 | Met |
| Apple CPU | 1670 | 71863 | nexde | jax | 0.353 | 1.018 | 0.169 | Met |
| Apple CPU | 1670 | 91621 | nexde | jax | 0.370 | 1.105 | 0.214 | Met |
| Apple CPU | 4981 | 61739 | nexde | jax | 0.734 | 1.652 | 0.419 | Met |
| Apple CPU | 4981 | 71863 | nexde | jax | 0.727 | 1.549 | 0.320 | Met |
| Apple CPU | 4981 | 91621 | nexde | jax | 0.782 | 1.740 | 0.447 | Met |
| Linux CPU | 1670 | 61739 | nexde | pina-eager | 0.479 | 1.396 | 0.172 | Missed |
| Linux CPU | 1670 | 71863 | nexde | pina-eager | 0.492 | 1.597 | 0.214 | Missed |
| Linux CPU | 1670 | 91621 | nexde | pina-eager | 0.507 | 1.477 | 0.265 | Missed |
| Linux CPU | 4981 | 61739 | nexde | jax | 0.654 | 1.465 | 0.448 | Met |
| Linux CPU | 4981 | 71863 | nexde | pina-eager | 0.650 | 1.465 | 0.283 | Met |
| Linux CPU | 4981 | 91621 | nexde | pina-eager | 0.710 | 1.542 | 0.417 | Met |
| Apple Metal | 1670 | 61739 | nexde | mlx | 0.617 | 1.015 | 0.536 | Met |
| Apple Metal | 1670 | 71863 | nexde | mlx | 0.964 | 1.062 | 0.978 | Met |
| Apple Metal | 1670 | 91621 | nexde | mlx | 1.016 | 1.048 | 1.190 | Met |
| Apple Metal | 4981 | 61739 | nexde | mlx | 1.020 | 1.100 | 0.998 | Met |
| Apple Metal | 4981 | 71863 | nexde | mlx | 1.066 | 1.036 | 0.975 | Met |
| Apple Metal | 4981 | 91621 | nexde | mlx | 0.992 | 1.003 | 1.065 | Met |
| NVIDIA CUDA | 1670 | 61739 | nexde | mlx | 1.144 | 1.223 | 1.100 | Met |
| NVIDIA CUDA | 1670 | 71863 | nexde | mlx | 1.130 | 1.063 | 1.109 | Met |
| NVIDIA CUDA | 1670 | 91621 | nexde | mlx | 1.111 | 1.187 | 1.089 | Met |
| NVIDIA CUDA | 4981 | 61739 | nexde | mlx | 1.087 | 1.071 | 1.073 | Met |
| NVIDIA CUDA | 4981 | 71863 | nexde | mlx | 1.042 | 1.166 | 0.971 | Met |
| NVIDIA CUDA | 4981 | 91621 | nexde | mlx | 1.087 | 1.019 | 1.080 | Met |
