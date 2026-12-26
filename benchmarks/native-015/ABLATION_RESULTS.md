# CPU execution with the same wheel

Each line uses three additional seeds on the same 0.15.0 wheel. Times are median seconds. The ratio is the geometric mean of C++ / NumPy launch-to-validation time across all seeds. Lower is faster. A speed claim requires 3/3 matched pairs. See the [protocol](ABLATION.md) and [per-seed checks](summary.json).

| Host | Equation | Updates | C++ fresh | NumPy fresh | C++ warm | NumPy warm | Ratio | Matched |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Apple | poisson2d | Adam 1500 | 0.936 | 1.240 | 0.797 | 1.090 | 0.753 | 3/3 |
| Apple | heat1d-large | Adam 1500 | 2.744 | 3.339 | 2.541 | 3.118 | 0.938 | 3/3 |
| Apple | poisson2d | L-BFGS 600 | 0.792 | 0.963 | 0.444 | 0.599 | 0.856 | 3/3 |
| Apple | heat1d-large | L-BFGS 150 | 0.665 | 0.720 | 0.325 | 0.371 | 0.920 | 3/3 |
| Linux | poisson2d | Adam 1500 | 2.193 | 7.323 | 1.939 | 6.914 | 0.301 | 3/3 |
| Linux | heat1d-large | Adam 1500 | 7.348 | 14.143 | 6.913 | 13.444 | 0.517 | 3/3 |
| Linux | poisson2d | L-BFGS 600 | 1.571 | 4.421 | 0.998 | 3.537 | 0.358 | 3/3 |
| Linux | heat1d-large | L-BFGS 150 | 1.619 | 2.701 | 1.048 | 1.849 | 0.611 | 3/3 |
