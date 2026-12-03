## Fixed 180-update results

Medians across the successful processes. Target time includes preparation, compilation, fit and validation up to the first 30-step check at the shared target. Its count includes all attempted runs. Device memory shows framework allocator peaks when available.

| Device | Vertices | Method | Fresh s | Warm fit s | Final common loss | Held-out L2 % | Final target | Target s (hits) | RSS MiB | Allocator MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple Metal | 1670 | nexde | 2.312 | 0.454 | 0.00145 | 7.216 | 3/3 | 2.028 (3/3) | 76.7 | 12.6 |
| Apple Metal | 1670 | mlx | 0.680 | 0.375 | 0.00146 | 7.510 | 3/3 | 0.425 (3/3) | 76 | 11.3 |
| Apple Metal | 1670 | physicsnemo-mps | 5.556 | 2.078 | 0.00155 | 8.895 | 3/3 | 3.998 (3/3) | 711 | — |
| Apple Metal | 1670 | pina-mps | 3.056 | 0.921 | 0.000915 | 9.401 | 3/3 | 2.551 (3/3) | 526 | — |
| Apple Metal | 4981 | nexde | 2.280 | 0.341 | 0.00166 | 9.568 | 3/3 | 2.068 (3/3) | 91.4 | 38.2 |
| Apple Metal | 4981 | mlx | 2.270 | 0.306 | 0.00165 | 9.639 | 3/3 | 1.957 (3/3) | 89.3 | 34.3 |
| Apple Metal | 4981 | physicsnemo-mps | 5.236 | 1.882 | 0.00172 | 10.526 | 3/3 | 3.977 (3/3) | 721 | — |
| Apple Metal | 4981 | pina-mps | 3.307 | 1.101 | 0.00151 | 10.005 | 3/3 | 2.454 (3/3) | 537 | — |
| NVIDIA CUDA | 1670 | nexde | 1.104 | 0.311 | 0.00146 | 7.449 | 3/3 | 0.850 (3/3) | 960 | 15.9 |
| NVIDIA CUDA | 1670 | nexde-xla | 8.422 | 1.536 | 0.00143 | 7.246 | 3/3 | 7.108 (3/3) | 1.59e+03 | 145 |
| NVIDIA CUDA | 1670 | mlx | 1.037 | 0.271 | 0.00149 | 7.284 | 3/3 | 0.827 (3/3) | 939 | 14.6 |
| NVIDIA CUDA | 1670 | jax | 7.393 | 1.591 | 0.00144 | 7.217 | 3/3 | 6.092 (3/3) | 1.51e+03 | 145 |
| NVIDIA CUDA | 1670 | physicsnemo-eager | 5.741 | 1.090 | 0.00154 | 9.345 | 3/3 | 4.995 (3/3) | 1.81e+03 | 74.4 |
| NVIDIA CUDA | 1670 | physicsnemo-compiled | 16.653 | 0.728 | 0.00158 | 8.447 | 3/3 | 16.290 (3/3) | 1.69e+03 | 170 |
| NVIDIA CUDA | 1670 | pina-eager | 3.398 | 0.560 | 0.000805 | 9.107 | 3/3 | 3.051 (3/3) | 1.53e+03 | 66.9 |
| NVIDIA CUDA | 1670 | pina-compiled | 9.447 | 0.330 | 0.000885 | 8.878 | 3/3 | 9.269 (3/3) | 1.48e+03 | 162 |
| NVIDIA CUDA | 4981 | nexde | 1.287 | 0.335 | 0.00166 | 9.574 | 3/3 | 1.024 (3/3) | 963 | 44.1 |
| NVIDIA CUDA | 4981 | nexde-xla | 8.665 | 1.525 | 0.00166 | 9.515 | 3/3 | 7.504 (3/3) | 1.6e+03 | 145 |
| NVIDIA CUDA | 4981 | mlx | 1.216 | 0.287 | 0.00166 | 9.699 | 3/3 | 1.007 (3/3) | 942 | 40.4 |
| NVIDIA CUDA | 4981 | jax | 7.482 | 1.560 | 0.00166 | 9.640 | 3/3 | 6.339 (3/3) | 1.55e+03 | 148 |
| NVIDIA CUDA | 4981 | physicsnemo-eager | 6.422 | 1.279 | 0.00173 | 10.416 | 3/3 | 5.450 (3/3) | 1.82e+03 | 95.8 |
| NVIDIA CUDA | 4981 | physicsnemo-compiled | 16.720 | 0.725 | 0.00174 | 10.489 | 3/3 | 16.193 (3/3) | 1.74e+03 | 189 |
| NVIDIA CUDA | 4981 | pina-eager | 3.750 | 0.525 | 0.00149 | 9.537 | 3/3 | 3.345 (3/3) | 1.54e+03 | 72.9 |
| NVIDIA CUDA | 4981 | pina-compiled | 9.833 | 0.357 | 0.00149 | 9.965 | 3/3 | 9.598 (3/3) | 1.49e+03 | 165 |

## Paired score against the fastest eligible control

Ratios are nexde divided by the best eligible control for each metric. Lower is faster. The frozen score uses the full-work fresh ratio and the paired post-fit accuracy gate. Warm fit and time to a common field error are shown independently.

| Device | Accuracy pairs | Median fresh ratio | Median warm ratio | Median target ratio | 15% fresh gate | Raw runs |
| --- | --- | --- | --- | --- | --- | --- |
| Apple Metal | 6/6 | 2.196 | 1.144 | 2.768 | Missed | [JSONL](apple-metal.jsonl) |
| NVIDIA CUDA | 5/6 | 1.061 | 1.155 | 1.037 | Missed | [JSONL](linux-cuda.jsonl) |

### Individual fresh pairs

| Device | Vertices | Seed | nexde route | Control | Fresh ratio | Warm ratio | Target ratio | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple Metal | 1670 | 61739 | nexde | mlx | 4.557 | 1.311 | 6.977 | Met |
| Apple Metal | 1670 | 71863 | nexde | mlx | 0.300 | 1.209 | 0.173 | Met |
| Apple Metal | 1670 | 91621 | nexde | mlx | 3.399 | 1.128 | 4.775 | Met |
| Apple Metal | 4981 | 61739 | nexde | mlx | 0.992 | 1.035 | 0.996 | Met |
| Apple Metal | 4981 | 71863 | nexde | mlx | 0.305 | 1.160 | 0.200 | Met |
| Apple Metal | 4981 | 91621 | nexde | mlx | 3.445 | 1.044 | 4.541 | Met |
| NVIDIA CUDA | 1670 | 61739 | nexde | mlx | 1.045 | 1.265 | 1.062 | Missed |
| NVIDIA CUDA | 1670 | 71863 | nexde | mlx | 1.065 | 1.105 | 1.028 | Met |
| NVIDIA CUDA | 1670 | 91621 | nexde | mlx | 1.100 | 1.181 | 1.083 | Met |
| NVIDIA CUDA | 4981 | 61739 | nexde | mlx | 1.000 | 1.141 | 0.971 | Met |
| NVIDIA CUDA | 4981 | 71863 | nexde | mlx | 1.057 | 1.112 | 1.046 | Met |
| NVIDIA CUDA | 4981 | 91621 | nexde | mlx | 1.067 | 1.168 | 1.002 | Met |
