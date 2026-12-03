## Fixed 180-update results

Medians across the successful processes. Target time includes preparation, compilation, fit and validation up to the first 30-step check at the shared target. Its count includes all attempted runs. Device memory shows framework allocator peaks when available.

| Device | Vertices | Method | Fresh s | Warm fit s | Final common loss | Held-out L2 % | Final target | Target s (hits) | RSS MiB | Allocator MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 1670 | nexde | 0.935 | 0.706 | 0.00143 | 7.182 | 3/3 | 0.340 (3/3) | 78.2 | — |
| Apple CPU | 1670 | nexde-xla | 2.794 | 0.626 | 0.00145 | 7.120 | 3/3 | 2.283 (3/3) | 391 | — |
| Apple CPU | 1670 | jax | 2.302 | 0.653 | 0.00143 | 7.276 | 3/3 | 1.848 (3/3) | 329 | — |
| Apple CPU | 1670 | physicsnemo-eager | 6.455 | 3.027 | 0.00154 | 8.946 | 3/3 | 4.174 (3/3) | 590 | — |
| Apple CPU | 1670 | pina-eager | 2.513 | 0.571 | 0.000871 | 8.940 | 3/3 | 2.021 (3/3) | 389 | — |
| Apple CPU | 4981 | nexde | 2.530 | 2.088 | 0.00165 | 9.637 | 3/3 | 1.094 (3/3) | 125 | — |
| Apple CPU | 4981 | nexde-xla | 3.399 | 1.083 | 0.00165 | 9.907 | 3/3 | 2.678 (3/3) | 430 | — |
| Apple CPU | 4981 | jax | 2.945 | 1.095 | 0.00166 | 9.627 | 3/3 | 2.193 (3/3) | 363 | — |
| Apple CPU | 4981 | physicsnemo-eager | 12.168 | 8.884 | 0.00172 | 10.653 | 3/3 | 5.527 (3/3) | 645 | — |
| Apple CPU | 4981 | pina-eager | 4.093 | 1.572 | 0.00151 | 10.667 | 3/3 | 2.777 (3/3) | 403 | — |
| Linux CPU | 1670 | nexde | 1.960 | 1.625 | 0.00142 | 7.493 | 3/3 | 0.626 (3/3) | 60.6 | — |
| Linux CPU | 1670 | nexde-xla | 5.686 | 1.518 | 0.00141 | 7.335 | 3/3 | 4.429 (3/3) | 1.05e+03 | — |
| Linux CPU | 1670 | jax | 4.463 | 1.460 | 0.00144 | 7.417 | 3/3 | 3.238 (3/3) | 978 | — |
| Linux CPU | 1670 | physicsnemo-eager | 7.824 | 3.571 | 0.00154 | 9.553 | 3/3 | 5.024 (3/3) | 1.08e+03 | — |
| Linux CPU | 1670 | pina-eager | 3.370 | 0.823 | 0.000854 | 8.963 | 3/3 | 2.809 (3/3) | 808 | — |
| Linux CPU | 4981 | nexde | 6.431 | 5.749 | 0.00166 | 9.681 | 3/3 | 2.503 (3/3) | 92.7 | — |
| Linux CPU | 4981 | nexde-xla | 6.646 | 2.213 | 0.00165 | 9.496 | 3/3 | 5.030 (3/3) | 1.22e+03 | — |
| Linux CPU | 4981 | jax | 5.464 | 2.072 | 0.00165 | 9.654 | 3/3 | 3.928 (3/3) | 1.11e+03 | — |
| Linux CPU | 4981 | physicsnemo-eager | 16.227 | 11.434 | 0.00173 | 10.472 | 3/3 | 6.753 (3/3) | 1.14e+03 | — |
| Linux CPU | 4981 | pina-eager | 5.380 | 2.441 | 0.00147 | 9.898 | 3/3 | 3.204 (3/3) | 823 | — |
| Apple Metal | 1670 | nexde | 0.818 | 0.479 | 0.00143 | 7.068 | 3/3 | 0.436 (3/3) | 76.6 | 12.8 |
| Apple Metal | 1670 | mlx | 0.741 | 0.471 | 0.00147 | 7.101 | 3/3 | 0.468 (3/3) | 76.8 | 11.5 |
| Apple Metal | 1670 | physicsnemo-mps | 5.479 | 1.852 | 0.00158 | 9.884 | 3/3 | 4.220 (3/3) | 713 | — |
| Apple Metal | 1670 | pina-mps | 3.109 | 0.912 | 0.000861 | 9.299 | 3/3 | 2.528 (3/3) | 525 | — |
| Apple Metal | 4981 | nexde | 1.087 | 0.498 | 0.00166 | 9.576 | 3/3 | 0.690 (3/3) | 88.3 | 38.3 |
| Apple Metal | 4981 | mlx | 1.010 | 0.498 | 0.00166 | 9.638 | 3/3 | 0.673 (3/3) | 88.6 | 34.5 |
| Apple Metal | 4981 | physicsnemo-mps | 5.677 | 1.904 | 0.00173 | 10.533 | 3/3 | 4.313 (3/3) | 720 | — |
| Apple Metal | 4981 | pina-mps | 3.475 | 0.974 | 0.00151 | 9.448 | 3/3 | 2.686 (3/3) | 535 | — |
| NVIDIA CUDA | 1670 | nexde | 1.319 | 0.448 | 0.00144 | 6.961 | 3/3 | 0.952 (3/3) | 998 | 14.2 |
| NVIDIA CUDA | 1670 | nexde-xla | 8.345 | 1.551 | 0.00144 | 7.489 | 3/3 | 7.175 (3/3) | 1.58e+03 | 145 |
| NVIDIA CUDA | 1670 | mlx | 1.255 | 0.378 | 0.00147 | 7.135 | 3/3 | 0.895 (3/3) | 970 | 14.8 |
| NVIDIA CUDA | 1670 | jax | 7.486 | 1.568 | 0.00145 | 7.376 | 3/3 | 6.264 (3/3) | 1.51e+03 | 145 |
| NVIDIA CUDA | 1670 | physicsnemo-eager | 5.659 | 1.023 | 0.00156 | 8.816 | 3/3 | 4.882 (3/3) | 1.81e+03 | 74.4 |
| NVIDIA CUDA | 1670 | physicsnemo-compiled | 17.007 | 0.804 | 0.00158 | 9.155 | 2/3 | 16.969 (2/3) | 1.73e+03 | 170 |
| NVIDIA CUDA | 1670 | pina-eager | 3.416 | 0.476 | 0.00084 | 8.665 | 3/3 | 3.089 (3/3) | 1.53e+03 | 66.9 |
| NVIDIA CUDA | 1670 | pina-compiled | 9.304 | 0.339 | 0.000856 | 9.102 | 3/3 | 9.083 (3/3) | 1.48e+03 | 162 |
| NVIDIA CUDA | 4981 | nexde | 1.679 | 0.454 | 0.00165 | 9.532 | 3/3 | 1.334 (3/3) | 1e+03 | 43.8 |
| NVIDIA CUDA | 4981 | nexde-xla | 8.866 | 1.521 | 0.00166 | 9.621 | 3/3 | 7.779 (3/3) | 1.6e+03 | 145 |
| NVIDIA CUDA | 4981 | mlx | 1.594 | 0.380 | 0.00166 | 9.692 | 3/3 | 1.274 (3/3) | 974 | 40.6 |
| NVIDIA CUDA | 4981 | jax | 7.718 | 1.514 | 0.00166 | 9.611 | 3/3 | 6.678 (3/3) | 1.55e+03 | 148 |
| NVIDIA CUDA | 4981 | physicsnemo-eager | 6.209 | 1.239 | 0.00172 | 10.454 | 3/3 | 5.353 (3/3) | 1.82e+03 | 95.8 |
| NVIDIA CUDA | 4981 | physicsnemo-compiled | 16.857 | 0.727 | 0.00173 | 10.552 | 3/3 | 16.355 (3/3) | 1.7e+03 | 189 |
| NVIDIA CUDA | 4981 | pina-eager | 3.764 | 0.570 | 0.00148 | 9.452 | 3/3 | 3.384 (3/3) | 1.54e+03 | 72.9 |
| NVIDIA CUDA | 4981 | pina-compiled | 9.586 | 0.307 | 0.0016 | 9.483 | 3/3 | 9.374 (3/3) | 1.49e+03 | 165 |

## Paired score against the fastest eligible control

Ratios are nexde divided by the best eligible control for each metric. Lower is faster. The frozen score uses the full-work fresh ratio and the paired post-fit accuracy gate. Warm fit and time to a common field error are shown independently.

| Device | Accuracy pairs | Median fresh ratio | Median warm ratio | Median target ratio | 15% fresh gate | Raw runs |
| --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 6/6 | 0.634 | 1.602 | 0.333 | Missed | [JSONL](apple-cpu.jsonl) |
| Linux CPU | 3/6 | 0.887 | 2.379 | 0.416 | Missed | [JSONL](linux-cpu.jsonl) |
| Apple Metal | 6/6 | 1.026 | 1.018 | 1.009 | Missed | [JSONL](apple-metal.jsonl) |
| NVIDIA CUDA | 6/6 | 1.083 | 1.411 | 1.064 | Missed | [JSONL](linux-cuda.jsonl) |

### Individual fresh pairs

| Device | Vertices | Seed | nexde route | Control | Fresh ratio | Warm ratio | Target ratio | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 1670 | 61739 | nexde | jax | 0.321 | 1.238 | 0.144 | Met |
| Apple CPU | 1670 | 71863 | nexde | jax | 0.428 | 1.193 | 0.209 | Met |
| Apple CPU | 1670 | 91621 | nexde | jax | 0.421 | 1.296 | 0.250 | Met |
| Apple CPU | 4981 | 61739 | nexde | jax | 0.841 | 1.935 | 0.499 | Met |
| Apple CPU | 4981 | 71863 | nexde | jax | 0.859 | 1.907 | 0.416 | Met |
| Apple CPU | 4981 | 91621 | nexde | jax | 0.887 | 2.032 | 0.529 | Met |
| Linux CPU | 1670 | 61739 | nexde | pina-eager | 0.544 | 1.962 | 0.201 | Missed |
| Linux CPU | 1670 | 71863 | nexde | pina-eager | 0.570 | 1.821 | 0.223 | Missed |
| Linux CPU | 1670 | 91621 | nexde | pina-eager | 0.606 | 1.999 | 0.324 | Missed |
| Linux CPU | 4981 | 61739 | nexde | jax | 1.167 | 2.798 | 0.785 | Met |
| Linux CPU | 4981 | 71863 | nexde | pina-eager | 1.235 | 2.758 | 0.508 | Met |
| Linux CPU | 4981 | 91621 | nexde | pina-eager | 1.268 | 2.775 | 0.783 | Met |
| Apple Metal | 1670 | 61739 | nexde | mlx | 0.719 | 0.816 | 0.729 | Met |
| Apple Metal | 1670 | 71863 | nexde | mlx | 1.189 | 1.202 | 1.037 | Met |
| Apple Metal | 1670 | 91621 | nexde | mlx | 0.969 | 1.017 | 0.932 | Met |
| Apple Metal | 4981 | 61739 | nexde | mlx | 1.076 | 0.951 | 1.039 | Met |
| Apple Metal | 4981 | 71863 | nexde | mlx | 1.069 | 1.069 | 1.001 | Met |
| Apple Metal | 4981 | 91621 | nexde | mlx | 0.982 | 1.018 | 1.017 | Met |
| NVIDIA CUDA | 1670 | 61739 | nexde | mlx | 1.047 | 1.506 | 1.064 | Met |
| NVIDIA CUDA | 1670 | 71863 | nexde | mlx | 1.129 | 1.345 | 1.064 | Met |
| NVIDIA CUDA | 1670 | 91621 | nexde | mlx | 1.094 | 1.274 | 1.066 | Met |
| NVIDIA CUDA | 4981 | 61739 | nexde | mlx | 1.096 | 1.532 | 1.089 | Met |
| NVIDIA CUDA | 4981 | 71863 | nexde | mlx | 1.072 | 1.161 | 1.018 | Met |
| NVIDIA CUDA | 4981 | 91621 | nexde | mlx | 1.013 | 1.478 | 0.999 | Met |
