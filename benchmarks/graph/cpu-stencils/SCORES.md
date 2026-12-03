## Fixed 180-update results

Medians across the successful processes. Target time includes preparation, compilation, fit and validation up to the first 30-step check at the shared target. Its count includes all attempted runs. Device memory shows framework allocator peaks when available.

| Device | Vertices | Method | Fresh s | Warm fit s | Final common loss | Held-out L2 % | Final target | Target s (hits) | RSS MiB | Allocator MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 1670 | nexde | 0.815 | 0.590 | 0.00143 | 7.182 | 3/3 | 0.323 (3/3) | 74.6 | — |
| Apple CPU | 1670 | nexde-xla | 2.691 | 0.641 | 0.00145 | 7.120 | 3/3 | 2.156 (3/3) | 390 | — |
| Apple CPU | 1670 | jax | 2.250 | 0.631 | 0.00143 | 7.276 | 3/3 | 1.816 (3/3) | 328 | — |
| Apple CPU | 1670 | physicsnemo-eager | 6.415 | 3.024 | 0.00154 | 8.946 | 3/3 | 4.111 (3/3) | 594 | — |
| Apple CPU | 1670 | pina-eager | 2.462 | 0.582 | 0.000871 | 8.940 | 3/3 | 2.056 (3/3) | 386 | — |
| Apple CPU | 4981 | nexde | 2.143 | 1.718 | 0.00165 | 9.637 | 3/3 | 0.981 (3/3) | 109 | — |
| Apple CPU | 4981 | nexde-xla | 3.401 | 1.078 | 0.00165 | 9.907 | 3/3 | 2.673 (3/3) | 429 | — |
| Apple CPU | 4981 | jax | 2.896 | 1.064 | 0.00166 | 9.627 | 3/3 | 2.184 (3/3) | 362 | — |
| Apple CPU | 4981 | physicsnemo-eager | 12.731 | 9.241 | 0.00172 | 10.653 | 3/3 | 5.403 (3/3) | 649 | — |
| Apple CPU | 4981 | pina-eager | 3.659 | 1.585 | 0.00151 | 10.667 | 3/3 | 2.319 (3/3) | 404 | — |
| Linux CPU | 1670 | nexde | 1.758 | 1.469 | 0.00142 | 7.493 | 3/3 | 0.599 (3/3) | 61.7 | — |
| Linux CPU | 1670 | nexde-xla | 5.490 | 1.516 | 0.00141 | 7.335 | 3/3 | 4.207 (3/3) | 826 | — |
| Linux CPU | 1670 | jax | 4.485 | 1.489 | 0.00144 | 7.417 | 3/3 | 3.325 (3/3) | 748 | — |
| Linux CPU | 1670 | physicsnemo-eager | 8.042 | 3.576 | 0.00154 | 9.553 | 3/3 | 5.107 (3/3) | 1.03e+03 | — |
| Linux CPU | 1670 | pina-eager | 3.366 | 0.829 | 0.000854 | 8.963 | 3/3 | 2.781 (3/3) | 761 | — |
| Linux CPU | 4981 | nexde | 5.814 | 5.089 | 0.00166 | 9.681 | 3/3 | 2.316 (3/3) | 94.3 | — |
| Linux CPU | 4981 | nexde-xla | 6.525 | 2.244 | 0.00165 | 9.496 | 3/3 | 4.950 (3/3) | 1.04e+03 | — |
| Linux CPU | 4981 | jax | 5.654 | 2.134 | 0.00165 | 9.654 | 3/3 | 4.235 (3/3) | 921 | — |
| Linux CPU | 4981 | physicsnemo-eager | 15.849 | 11.442 | 0.00173 | 10.472 | 3/3 | 6.886 (3/3) | 1.09e+03 | — |
| Linux CPU | 4981 | pina-eager | 5.159 | 2.468 | 0.00147 | 9.898 | 3/3 | 3.218 (3/3) | 776 | — |

## Paired score against the fastest eligible control

Ratios are nexde divided by the best eligible control for each metric. Lower is faster. The frozen score uses the full-work fresh ratio and the paired post-fit accuracy gate. Warm fit and time to a common field error are shown independently.

| Device | Accuracy pairs | Median fresh ratio | Median warm ratio | Median target ratio | 15% fresh gate | Raw runs |
| --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 6/6 | 0.553 | 1.339 | 0.300 | Met | [JSONL](apple-cpu.jsonl) |
| Linux CPU | 3/6 | 0.786 | 2.143 | 0.397 | Missed | [JSONL](linux-cpu.jsonl) |

### Individual fresh pairs

| Device | Vertices | Seed | nexde route | Control | Fresh ratio | Warm ratio | Target ratio | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple CPU | 1670 | 61739 | nexde | jax | 0.341 | 1.006 | 0.176 | Met |
| Apple CPU | 1670 | 71863 | nexde | jax | 0.359 | 1.014 | 0.188 | Met |
| Apple CPU | 1670 | 91621 | nexde | jax | 0.374 | 1.099 | 0.230 | Met |
| Apple CPU | 4981 | 61739 | nexde | jax | 0.732 | 1.691 | 0.449 | Met |
| Apple CPU | 4981 | 71863 | nexde | jax | 0.740 | 1.579 | 0.369 | Met |
| Apple CPU | 4981 | 91621 | nexde | jax | 0.764 | 1.669 | 0.475 | Met |
| Linux CPU | 1670 | 61739 | nexde | pina-eager | 0.487 | 1.902 | 0.188 | Missed |
| Linux CPU | 1670 | 71863 | nexde | pina-eager | 0.522 | 1.695 | 0.215 | Missed |
| Linux CPU | 1670 | 91621 | nexde | pina-eager | 0.534 | 1.664 | 0.291 | Missed |
| Linux CPU | 4981 | 61739 | nexde | pina-eager | 1.038 | 2.397 | 0.720 | Met |
| Linux CPU | 4981 | 71863 | nexde | pina-eager | 1.134 | 2.385 | 0.503 | Met |
| Linux CPU | 4981 | 91621 | nexde | pina-eager | 1.133 | 2.436 | 0.681 | Met |
