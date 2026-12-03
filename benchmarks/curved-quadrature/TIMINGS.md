## cpu

Times and losses are medians over successful executions. Target hits use independent volume validation.

### ellipsoid-poisson

| Clock | Method | Validated s | Warm optimizer s | Fit loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-work | adaptive | 0.1073 | 0.0130 | 4.3026e-31 | 5.7444e-31 | 0.000% | 100 | 66.1 | — | 3/3 |
| fixed-work | fixed-7 | 0.0942 | 0.0035 | 4.5742e-31 | 5.7444e-31 | 0.000% | 77 | 63.8 | — | 3/3 |
| fixed-work | fixed-17 | 0.0949 | 0.0042 | 5.5406e-31 | 5.7444e-31 | 0.000% | 289 | 63.7 | — | 3/3 |
| fixed-work | fixed-49 | 0.0962 | 0.0051 | 5.3875e-31 | 5.7444e-31 | 0.000% | 833 | 64.2 | — | 3/3 |
| target | adaptive | 0.0913 | 0.0004 | 5.5502e-27 | 5.5138e-27 | 0.000% | 35 | 73.7 | — | 3/3 |
| target | fixed-7 | 0.0913 | 0.0004 | 2.315e-27 | 2.3326e-27 | 0.000% | 77 | 73.8 | — | 3/3 |
| target | fixed-17 | 0.0913 | 0.0004 | 2.3006e-27 | 2.2952e-27 | 0.000% | 289 | 73.5 | — | 3/3 |
| target | fixed-49 | 0.0920 | 0.0005 | 2.3363e-27 | 2.3326e-27 | 0.000% | 833 | 73.9 | — | 3/3 |
| target | fixed-readout | 0.0918 | 0.0004 | 5.3875e-31 | 5.7444e-31 | 0.000% | 833 | 74.3 | — | 3/3 |

- fixed-work adaptive / fastest qualifying control 1.139 across 3 pairs (fixed-7 ×3).
- target adaptive / fastest qualifying control 1.002 across 3 pairs (fixed-readout ×1, fixed-17 ×1, fixed-7 ×1).

### annulus-peak

| Clock | Method | Validated s | Warm optimizer s | Fit loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-work | adaptive | 0.1393 | 0.0007 | 0.036217 | 0.036219 | 0.001% | 1800 | 50.5 | — | 3/3 |
| fixed-work | fixed-7 | 0.0865 | 0.0003 | 8.8639e-07 | 0.039159 | 99.083% | 77 | 49.0 | — | 0/3 |
| fixed-work | fixed-17 | 0.0866 | 0.0005 | 0.0015449 | 0.03759 | 67.670% | 289 | 49.2 | — | 0/3 |
| fixed-work | fixed-49 | 0.0876 | 0.0006 | 0.035355 | 0.036219 | 0.045% | 833 | 49.2 | — | 3/3 |
| target | adaptive | 0.1044 | 0.0005 | 0.036217 | 0.036219 | 0.001% | 1800 | 50.2 | — | 3/3 |
| target | fixed-7 | 0.0873 | 0.0003 | 8.8639e-07 | 0.039159 | 99.083% | 77 | 48.9 | — | 0/3 |
| target | fixed-17 | 0.0950 | 0.0005 | 0.0015449 | 0.03759 | 67.670% | 289 | 49.3 | — | 0/3 |
| target | fixed-49 | 0.0941 | 0.0002 | 0.035355 | 0.036219 | 0.042% | 833 | 49.3 | — | 3/3 |
| target | fixed-readout | 0.0937 | 0.0002 | 0.035355 | 0.036219 | 0.045% | 833 | 49.3 | — | 3/3 |

- fixed-work adaptive / fastest qualifying control 1.590 across 3 pairs (fixed-49 ×3).
- target adaptive / fastest qualifying control 1.148 across 3 pairs (fixed-readout ×3).

## cpu-xla

Times and losses are medians over successful executions. Target hits use independent volume validation.

### ellipsoid-poisson

| Clock | Method | Validated s | Warm optimizer s | Fit loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-work | adaptive | 2.2567 | 0.0709 | 4.394e-31 | 6.9862e-31 | 0.000% | 100 | 443.4 | — | 3/3 |
| fixed-work | fixed-7 | 1.7983 | 0.0670 | 7.6252e-31 | 6.9862e-31 | 0.000% | 77 | 394.3 | — | 3/3 |
| fixed-work | fixed-17 | 1.6641 | 0.0653 | 5.5406e-31 | 5.7444e-31 | 0.000% | 289 | 393.1 | — | 3/3 |
| fixed-work | fixed-49 | 1.6418 | 0.0636 | 5.3875e-31 | 5.7444e-31 | 0.000% | 833 | 390.7 | — | 3/3 |
| target | adaptive | 1.7475 | 0.0569 | 5.5502e-27 | 5.5138e-27 | 0.000% | 35 | 394.7 | — | 3/3 |
| target | fixed-7 | 1.7770 | 0.0543 | 2.315e-27 | 2.3326e-27 | 0.000% | 77 | 398.6 | — | 3/3 |
| target | fixed-17 | 1.6499 | 0.0560 | 2.3582e-27 | 2.3326e-27 | 0.000% | 289 | 391.3 | — | 3/3 |
| target | fixed-49 | 1.6375 | 0.0539 | 2.3363e-27 | 2.3326e-27 | 0.000% | 833 | 390.3 | — | 3/3 |
| target | fixed-readout | 1.8237 | 0.0068 | 5.3875e-31 | 5.7444e-31 | 0.000% | 833 | 414.2 | — | 3/3 |

- fixed-work adaptive / fastest qualifying control 1.378 across 3 pairs (fixed-49 ×3).
- target adaptive / fastest qualifying control 1.076 across 3 pairs (fixed-49 ×3).

### annulus-peak

| Clock | Method | Validated s | Warm optimizer s | Fit loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-work | adaptive | 1.2899 | 0.0609 | 0.036217 | 0.036219 | 0.001% | 1800 | 282.4 | — | 3/3 |
| fixed-work | fixed-7 | 0.9741 | 0.0564 | 8.8639e-07 | 0.039159 | 99.083% | 77 | 263.9 | — | 0/3 |
| fixed-work | fixed-17 | 0.9753 | 0.0616 | 0.0015449 | 0.03759 | 67.670% | 289 | 263.7 | — | 0/3 |
| fixed-work | fixed-49 | 0.9911 | 0.0582 | 0.035355 | 0.036219 | 0.045% | 833 | 264.4 | — | 3/3 |
| target | adaptive | 1.1608 | 0.0594 | 0.036217 | 0.036219 | 0.001% | 1800 | 281.6 | — | 3/3 |
| target | fixed-7 | 0.9814 | 0.0584 | 8.8639e-07 | 0.039159 | 99.083% | 77 | 264.5 | — | 0/3 |
| target | fixed-17 | 0.9802 | 0.0596 | 0.0015449 | 0.03759 | 67.670% | 289 | 264.0 | — | 0/3 |
| target | fixed-49 | 0.9741 | 0.0567 | 0.035355 | 0.036219 | 0.042% | 833 | 263.8 | — | 3/3 |
| target | fixed-readout | 1.2114 | 0.0022 | 0.035355 | 0.036219 | 0.045% | 833 | 304.5 | — | 3/3 |

- fixed-work adaptive / fastest qualifying control 1.302 across 3 pairs (fixed-49 ×3).
- target adaptive / fastest qualifying control 1.192 across 3 pairs (fixed-49 ×3).

## metal

Times and losses are medians over successful executions. Target hits use independent volume validation.

### ellipsoid-poisson

| Clock | Method | Validated s | Warm optimizer s | Fit loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-work | adaptive | 0.2379 | 0.0555 | 8.5408e-14 | 2.2082e-13 | 0.000% | 100 | 70.7 | 18.6 | 3/3 |
| fixed-work | fixed-7 | 0.1761 | 0.0305 | 8.3754e-14 | 2.2082e-13 | 0.000% | 77 | 70.2 | 18.6 | 3/3 |
| fixed-work | fixed-17 | 0.1889 | 0.0308 | 1.3794e-13 | 1.3414e-13 | 0.000% | 289 | 70.0 | 18.7 | 3/3 |
| fixed-work | fixed-49 | 0.1888 | 0.0301 | 1.4398e-13 | 1.3414e-13 | 0.000% | 833 | 70.1 | 18.7 | 3/3 |
| target | adaptive | 0.3287 | 0.0040 | 1.1186e-13 | 2.2082e-13 | 0.000% | 35 | 70.0 | 18.6 | 3/3 |
| target | fixed-7 | 0.1489 | 0.0039 | 1.4236e-13 | 1.3414e-13 | 0.000% | 77 | 70.1 | 18.6 | 3/3 |
| target | fixed-17 | 0.1481 | 0.0038 | 1.3794e-13 | 1.3414e-13 | 0.000% | 289 | 70.0 | 18.6 | 3/3 |
| target | fixed-49 | 0.1786 | 0.0040 | 1.4398e-13 | 1.3414e-13 | 0.000% | 833 | 70.2 | 18.7 | 3/3 |
| target | fixed-readout | 0.3297 | 0.0053 | 1.4398e-13 | 1.3414e-13 | 0.000% | 833 | 69.4 | 16.1 | 3/3 |

- fixed-work adaptive / fastest qualifying control 1.273 across 3 pairs (fixed-17 ×2, fixed-7 ×1).
- target adaptive / fastest qualifying control 2.236 across 3 pairs (fixed-17 ×3).

### annulus-peak

| Clock | Method | Validated s | Warm optimizer s | Fit loss | Common loss | Held-out L2 | Nodes | Host MiB | Device MiB | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-work | adaptive | 0.3379 | 0.0121 | 0.036217 | 0.036219 | 0.001% | 1800 | 69.5 | 2.7 | 3/3 |
| fixed-work | fixed-7 | 0.1380 | 0.0037 | 8.8637e-07 | 0.039159 | 99.083% | 77 | 67.5 | 2.7 | 0/3 |
| fixed-work | fixed-17 | 0.3936 | 0.2600 | 0.0015449 | 0.03759 | 67.670% | 289 | 68.1 | 2.7 | 0/3 |
| fixed-work | fixed-49 | 0.3552 | 0.2210 | 0.035354 | 0.036219 | 0.044% | 833 | 68.2 | 2.7 | 3/3 |
| target | adaptive | 0.1957 | 0.0080 | 0.036217 | 0.036219 | 0.000% | 1800 | 68.9 | 2.8 | 3/3 |
| target | fixed-7 | 0.1450 | 0.0038 | 8.8637e-07 | 0.039159 | 99.083% | 77 | 67.5 | 2.6 | 0/3 |
| target | fixed-17 | 0.4008 | 0.2600 | 0.0015449 | 0.03759 | 67.670% | 289 | 68.4 | 2.7 | 0/3 |
| target | fixed-49 | 0.1379 | 0.0037 | 0.035355 | 0.036219 | 0.042% | 833 | 67.5 | 2.7 | 3/3 |
| target | fixed-readout | 0.1403 | 0.0044 | 0.035355 | 0.036219 | 0.045% | 833 | 69.0 | 2.7 | 3/3 |

- fixed-work adaptive / fastest qualifying control 0.958 across 3 pairs (fixed-49 ×3).
- target adaptive / fastest qualifying control 1.413 across 3 pairs (fixed-49 ×3).
