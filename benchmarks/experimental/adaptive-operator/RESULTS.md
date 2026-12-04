# Adaptive operator timings and loss

Each method row shows the median across three independently launched seeds. Target time uses runs that reached the common held-out error. Pair rows show median changes within a seed and the largest absolute relative final-loss difference. A minus sign means less time for NeXDE. The final-loss gate accepts lower values and uses the frozen numerical floor. Each final row uses 1,500 observed Adam updates. [Protocol and replay instructions](README.md)

## NeXDE 0.9.4.dev52

### Apple CPU

[Per-seed records](dev52-apple-cpu.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 0.596 | 0.487 | 8.71309e-05 | 0.295% | 1.956% | 0.462 | 2/3 | 45.2 | — |
| 384 | NeXDE XLA | 1.336 | 0.061 | 8.71346e-05 | 0.296% | 1.956% | 1.320 | 2/3 | 349.5 | — |
| 384 | DeepXDE 1.15.1 | 8.849 | 5.358 | 8.71456e-05 | 0.295% | 1.956% | 7.280 | 2/3 | 566.4 | — |
| 384 | Compiled JAX JVP | 1.163 | 0.059 | 8.70813e-05 | 0.295% | 1.956% | 1.160 | 2/3 | 318.0 | — |
| 6,144 | NeXDE | 0.778 | 0.651 | 0.00020958 | 0.176% | 1.112% | 0.443 | 3/3 | 48.2 | — |
| 6,144 | NeXDE XLA | 1.511 | 0.135 | 0.00020958 | 0.176% | 1.114% | 1.383 | 3/3 | 350.8 | — |
| 6,144 | DeepXDE 1.15.1 | 9.169 | 5.596 | 0.00020958 | 0.176% | 1.124% | 6.248 | 3/3 | 566.3 | — |
| 6,144 | Compiled JAX JVP | 1.261 | 0.126 | 0.00020958 | 0.175% | 1.133% | 1.173 | 3/3 | 318.3 | — |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -93.2% | -90.9% | -93.7% | 0.819% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled JAX JVP | -49.1% | +720.7% | -60.3% | 1.299% | 3/3 | 2/3 |
| 384 | NeXDE XLA | DeepXDE 1.15.1 | -85.0% | -98.9% | -81.8% | 0.845% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled JAX JVP | +14.1% | +4.2% | +13.8% | 0.374% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -91.6% | -88.7% | -92.9% | 0.127% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled JAX JVP | -38.7% | +404.7% | -62.3% | 0.359% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | DeepXDE 1.15.1 | -83.7% | -97.6% | -79.3% | 0.136% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled JAX JVP | +18.8% | +7.9% | +18.7% | 0.367% | 3/3 | 3/3 |

### Apple Metal

[Per-seed records](dev52-apple-metal.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 1.592 | 1.044 | 8.64028e-05 | 0.293% | 1.956% | 1.397 | 2/3 | 77.0 | 2.2 |
| 384 | DeepXDE 1.15.1 | 11.983 | 8.077 | 8.64966e-05 | 0.293% | 1.956% | 10.446 | 2/3 | 584.9 | — |
| 384 | Compiled MLX JVP | 1.302 | 0.897 | 8.64789e-05 | 0.293% | 1.956% | 3.332 | 2/3 | 82.0 | 0.5 |
| 6,144 | NeXDE | 1.634 | 0.941 | 0.000209578 | 0.177% | 1.000% | 1.169 | 3/3 | 77.3 | 5.3 |
| 6,144 | DeepXDE 1.15.1 | 12.109 | 8.144 | 0.00020958 | 0.177% | 1.000% | 8.137 | 3/3 | 586.7 | — |
| 6,144 | Compiled MLX JVP | 1.470 | 0.890 | 0.000209582 | 0.177% | 1.000% | 0.982 | 3/3 | 82.1 | 1.7 |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -86.7% | -87.1% | -86.6% | 0.885% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled MLX JVP | +19.7% | +15.5% | -26.1% | 1.787% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -86.5% | -88.4% | -85.6% | 0.208% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled MLX JVP | +11.1% | +5.8% | +13.0% | 0.049% | 3/3 | 3/3 |

### Linux CPU

[Per-seed records](dev52-linux-cpu.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 0.951 | 0.782 | 8.71111e-05 | 0.296% | 1.956% | 0.742 | 2/3 | 44.6 | — |
| 384 | NeXDE XLA | 3.316 | 0.141 | 8.71453e-05 | 0.296% | 1.956% | 3.247 | 2/3 | 914.1 | — |
| 384 | DeepXDE 1.15.1 | 12.506 | 9.551 | 8.71435e-05 | 0.295% | 1.956% | 9.856 | 2/3 | 946.5 | — |
| 384 | Compiled JAX JVP | 2.754 | 0.141 | 8.71456e-05 | 0.295% | 1.956% | 2.736 | 2/3 | 882.0 | — |
| 6,144 | NeXDE | 1.644 | 1.444 | 0.00020958 | 0.176% | 1.108% | 0.986 | 3/3 | 46.3 | — |
| 6,144 | NeXDE XLA | 3.377 | 0.268 | 0.00020958 | 0.175% | 1.130% | 3.255 | 3/3 | 908.4 | — |
| 6,144 | DeepXDE 1.15.1 | 12.980 | 10.045 | 0.00020958 | 0.176% | 1.118% | 8.195 | 3/3 | 946.9 | — |
| 6,144 | Compiled JAX JVP | 2.936 | 0.246 | 0.00020958 | 0.176% | 1.122% | 2.805 | 3/3 | 888.5 | — |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -92.4% | -91.8% | -92.5% | 0.746% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled JAX JVP | -65.7% | +455.9% | -72.9% | 0.844% | 3/3 | 2/3 |
| 384 | NeXDE XLA | DeepXDE 1.15.1 | -73.5% | -98.6% | -66.9% | 0.656% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled JAX JVP | +20.3% | -2.6% | +18.7% | 0.754% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -87.2% | -85.7% | -88.0% | 0.152% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled JAX JVP | -44.6% | +485.9% | -64.9% | 0.141% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | DeepXDE 1.15.1 | -74.0% | -97.3% | -60.3% | 0.087% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled JAX JVP | +15.7% | +9.0% | +15.3% | 0.099% | 3/3 | 3/3 |

### NVIDIA CUDA

[Per-seed records](dev52-nvidia-cuda.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 41.301 | 1.586 | 8.64694e-05 | 0.294% | 2.110% | 40.787 | 2/3 | 1389.9 | 1.4 |
| 384 | NeXDE XLA | 5.051 | 0.131 | 8.641e-05 | 0.293% | 1.956% | 5.014 | 2/3 | 1320.1 | 176.0 |
| 384 | DeepXDE 1.15.1 | 19.039 | 15.440 | 8.64359e-05 | 0.293% | 1.956% | 15.566 | 2/3 | 1475.8 | 17.4 |
| 384 | Compiled JAX JVP | 4.743 | 0.091 | 8.63351e-05 | 0.294% | 2.097% | 4.703 | 2/3 | 1290.0 | 208.0 |
| 384 | Compiled MLX JVP | 87.216 | 1.441 | 8.64732e-05 | 0.293% | 1.981% | 86.917 | 2/3 | 1395.0 | 0.3 |
| 6,144 | NeXDE | 41.359 | 1.517 | 0.000209575 | 0.176% | 1.000% | 40.507 | 3/3 | 1367.4 | 2.9 |
| 6,144 | NeXDE XLA | 5.481 | 0.131 | 0.000209577 | 0.177% | 1.000% | 5.375 | 3/3 | 1456.9 | 160.5 |
| 6,144 | DeepXDE 1.15.1 | 19.727 | 16.255 | 0.000209583 | 0.177% | 1.000% | 11.534 | 3/3 | 1463.9 | 17.6 |
| 6,144 | Compiled JAX JVP | 5.277 | 0.111 | 0.000209583 | 0.177% | 1.000% | 5.203 | 3/3 | 1412.8 | 160.1 |
| 6,144 | Compiled MLX JVP | 87.173 | 1.561 | 0.000209585 | 0.177% | 1.000% | 86.266 | 3/3 | 1377.6 | 1.2 |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | +116.9% | -89.7% | +163.6% | 6.420% | 3/3 | 1/3 |
| 384 | NeXDE | Compiled JAX JVP | +763.2% | +1612.1% | +767.3% | 0.450% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled MLX JVP | -52.7% | +11.2% | -53.1% | 3.746% | 3/3 | 2/3 |
| 384 | NeXDE XLA | DeepXDE 1.15.1 | -73.6% | -99.1% | -67.6% | 1.419% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled JAX JVP | +6.5% | +42.7% | +6.6% | 4.870% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled MLX JVP | -94.2% | -90.9% | -94.2% | 1.399% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | +110.2% | -90.6% | +252.7% | 0.528% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled JAX JVP | +685.7% | +1296.8% | +681.9% | 0.334% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled MLX JVP | -52.6% | -1.8% | -53.2% | 0.484% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | DeepXDE 1.15.1 | -72.2% | -99.2% | -53.4% | 0.056% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled JAX JVP | +3.9% | +18.0% | +3.3% | 0.251% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled MLX JVP | -93.7% | -91.6% | -93.8% | 0.100% | 3/3 | 3/3 |

[Device memory and utilization samples](dev52-nvidia-telemetry.csv)

## NeXDE 0.9.4.dev51

### Apple CPU

[Per-seed records](dev51-apple-cpu.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 0.577 | 0.476 | 8.71309e-05 | 0.295% | 1.956% | 0.446 | 2/3 | 45.4 | — |
| 384 | NeXDE XLA | 1.228 | 0.056 | 8.71346e-05 | 0.296% | 1.956% | 1.187 | 2/3 | 348.1 | — |
| 384 | DeepXDE 1.15.1 | 8.421 | 5.154 | 8.71456e-05 | 0.295% | 1.956% | 6.994 | 2/3 | 565.1 | — |
| 384 | Compiled JAX JVP | 1.061 | 0.059 | 8.70813e-05 | 0.295% | 1.956% | 1.044 | 2/3 | 316.0 | — |
| 6,144 | NeXDE | 0.734 | 0.624 | 0.00020958 | 0.176% | 1.112% | 0.431 | 3/3 | 47.0 | — |
| 6,144 | NeXDE XLA | 1.269 | 0.128 | 0.00020958 | 0.176% | 1.114% | 1.198 | 3/3 | 352.9 | — |
| 6,144 | DeepXDE 1.15.1 | 8.598 | 5.339 | 0.00020958 | 0.176% | 1.124% | 5.999 | 3/3 | 566.3 | — |
| 6,144 | Compiled JAX JVP | 1.122 | 0.125 | 0.00020958 | 0.175% | 1.133% | 1.054 | 3/3 | 318.1 | — |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -93.1% | -90.7% | -93.6% | 0.819% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled JAX JVP | -45.3% | +703.7% | -57.3% | 1.299% | 3/3 | 2/3 |
| 384 | NeXDE XLA | DeepXDE 1.15.1 | -85.4% | -98.9% | -83.0% | 0.845% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled JAX JVP | +16.3% | -5.6% | +13.7% | 0.374% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -91.5% | -88.3% | -92.8% | 0.127% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled JAX JVP | -34.3% | +399.9% | -59.1% | 0.359% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | DeepXDE 1.15.1 | -85.3% | -97.6% | -80.0% | 0.136% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled JAX JVP | +13.1% | +2.0% | +13.1% | 0.367% | 3/3 | 3/3 |

### Apple Metal

[Per-seed records](dev51-apple-metal.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 1.456 | 0.919 | 8.64522e-05 | 0.296% | 2.242% | 1.267 | 2/3 | 75.3 | 1.2 |
| 384 | DeepXDE 1.15.1 | 11.476 | 7.790 | 8.64966e-05 | 0.293% | 1.956% | 9.864 | 2/3 | 585.8 | — |
| 384 | Compiled MLX JVP | 1.248 | 0.855 | 8.64789e-05 | 0.293% | 1.956% | 3.238 | 2/3 | 80.1 | 0.3 |
| 6,144 | NeXDE | 1.575 | 0.927 | 0.000209578 | 0.177% | 1.000% | 1.120 | 3/3 | 76.1 | 3.9 |
| 6,144 | DeepXDE 1.15.1 | 11.363 | 7.839 | 0.00020958 | 0.177% | 1.000% | 7.532 | 3/3 | 584.8 | — |
| 6,144 | Compiled MLX JVP | 1.419 | 0.865 | 0.000209582 | 0.177% | 1.000% | 0.943 | 3/3 | 80.4 | 1.1 |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -87.3% | -88.2% | -87.1% | 8.150% | 3/3 | 1/3 |
| 384 | NeXDE | Compiled MLX JVP | +15.4% | +7.4% | -30.7% | 8.986% | 3/3 | 1/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -86.2% | -88.2% | -85.1% | 0.208% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled MLX JVP | +11.0% | +7.2% | +12.3% | 0.049% | 3/3 | 3/3 |

## NeXDE 0.9.4.dev50

### Apple CPU

[Per-seed records](dev50-apple-cpu.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 0.682 | 0.577 | 8.71166e-05 | 0.295% | 1.956% | 0.523 | 2/3 | 46.0 | — |
| 384 | NeXDE XLA | 1.183 | 0.067 | 8.6945e-05 | 0.296% | 1.956% | 1.160 | 2/3 | 345.7 | — |
| 384 | DeepXDE 1.15.1 | 8.376 | 5.111 | 8.71456e-05 | 0.295% | 1.956% | 6.969 | 2/3 | 565.3 | — |
| 384 | Compiled JAX JVP | 1.051 | 0.060 | 8.70813e-05 | 0.295% | 1.956% | 1.034 | 2/3 | 314.8 | — |
| 6,144 | NeXDE | 2.514 | 2.342 | 0.00020958 | 0.176% | 1.124% | 1.380 | 3/3 | 50.3 | — |
| 6,144 | NeXDE XLA | 1.507 | 0.362 | 0.00020958 | 0.176% | 1.107% | 1.318 | 3/3 | 350.8 | — |
| 6,144 | DeepXDE 1.15.1 | 8.619 | 5.342 | 0.00020958 | 0.176% | 1.124% | 6.033 | 3/3 | 566.5 | — |
| 6,144 | Compiled JAX JVP | 1.125 | 0.124 | 0.00020958 | 0.175% | 1.133% | 1.062 | 3/3 | 319.8 | — |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -91.9% | -88.7% | -92.5% | 0.423% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled JAX JVP | -35.1% | +865.5% | -49.5% | 0.051% | 3/3 | 2/3 |
| 384 | NeXDE XLA | DeepXDE 1.15.1 | -85.9% | -98.7% | -83.3% | 0.618% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled JAX JVP | +12.6% | +11.0% | +12.3% | 0.156% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -70.9% | -56.2% | -77.1% | 0.012% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled JAX JVP | +123.8% | +1784.6% | +30.0% | 0.221% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | DeepXDE 1.15.1 | -82.6% | -93.2% | -78.2% | 0.151% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled JAX JVP | +34.0% | +187.2% | +24.2% | 0.382% | 3/3 | 3/3 |

### Apple Metal

[Per-seed records](dev50-apple-metal.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 3.572 | 1.017 | 8.64028e-05 | 0.293% | 1.956% | 3.304 | 2/3 | 75.5 | 1.6 |
| 384 | DeepXDE 1.15.1 | 11.505 | 7.833 | 8.64966e-05 | 0.293% | 1.956% | 10.193 | 2/3 | 584.6 | — |
| 384 | Compiled MLX JVP | 3.003 | 0.854 | 8.64789e-05 | 0.293% | 1.956% | 3.012 | 2/3 | 80.3 | 0.3 |
| 6,144 | NeXDE | 3.034 | 1.013 | 0.000209574 | 0.177% | 1.000% | 2.569 | 3/3 | 76.4 | 14.1 |
| 6,144 | DeepXDE 1.15.1 | 11.600 | 7.802 | 0.00020958 | 0.177% | 1.000% | 7.839 | 3/3 | 586.0 | — |
| 6,144 | Compiled MLX JVP | 2.711 | 0.863 | 0.000209582 | 0.177% | 1.000% | 2.136 | 3/3 | 81.0 | 1.5 |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -68.8% | -87.0% | -67.0% | 0.885% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled MLX JVP | +14.8% | +18.0% | +9.8% | 1.787% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -73.8% | -87.0% | -69.5% | 0.291% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled MLX JVP | +0.6% | +17.3% | -1.3% | 0.035% | 3/3 | 3/3 |

### Linux CPU

[Per-seed records](dev50-linux-cpu.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 1.089 | 0.900 | 8.71449e-05 | 0.295% | 1.956% | 0.845 | 2/3 | 45.3 | — |
| 384 | NeXDE XLA | 3.279 | 0.149 | 8.71443e-05 | 0.295% | 1.956% | 3.328 | 2/3 | 908.2 | — |
| 384 | DeepXDE 1.15.1 | 13.262 | 10.275 | 8.71435e-05 | 0.295% | 1.956% | 10.498 | 2/3 | 946.4 | — |
| 384 | Compiled JAX JVP | 2.798 | 0.141 | 8.71456e-05 | 0.295% | 1.956% | 2.852 | 2/3 | 878.3 | — |
| 6,144 | NeXDE | 4.899 | 4.567 | 0.00020958 | 0.176% | 1.111% | 2.585 | 3/3 | 48.7 | — |
| 6,144 | NeXDE XLA | 3.891 | 0.794 | 0.00020958 | 0.176% | 1.115% | 3.387 | 3/3 | 913.1 | — |
| 6,144 | DeepXDE 1.15.1 | 12.901 | 9.954 | 0.00020958 | 0.176% | 1.118% | 8.009 | 3/3 | 946.3 | — |
| 6,144 | Compiled JAX JVP | 2.997 | 0.248 | 0.00020958 | 0.176% | 1.122% | 2.866 | 3/3 | 886.6 | — |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | -91.7% | -91.2% | -91.9% | 0.259% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled JAX JVP | -61.6% | +538.1% | -70.4% | 0.357% | 3/3 | 2/3 |
| 384 | NeXDE XLA | DeepXDE 1.15.1 | -75.7% | -98.5% | -68.1% | 0.177% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled JAX JVP | +9.4% | +9.2% | +17.0% | 0.276% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | -62.1% | -53.7% | -67.7% | 0.139% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled JAX JVP | +63.4% | +1741.3% | -9.8% | 0.127% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | DeepXDE 1.15.1 | -69.6% | -92.0% | -56.5% | 0.035% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled JAX JVP | +29.3% | +220.3% | +21.7% | 0.023% | 3/3 | 3/3 |

### NVIDIA CUDA

[Per-seed records](dev50-nvidia-cuda.jsonl)

| Collocation rows | Solver | Fresh s | Warm s | Final loss | Held-out L2 | Worst profile L2 | Target s | Target passed | Host MiB | Device MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | 41.088 | 1.589 | 8.64694e-05 | 0.294% | 2.110% | 40.808 | 2/3 | 1387.6 | 1.3 |
| 384 | NeXDE XLA | 4.950 | 0.128 | 8.641e-05 | 0.293% | 1.956% | 4.806 | 2/3 | 1323.6 | 176.0 |
| 384 | DeepXDE 1.15.1 | 18.403 | 14.714 | 8.64359e-05 | 0.293% | 1.956% | 15.146 | 2/3 | 1475.8 | 17.4 |
| 384 | Compiled JAX JVP | 4.717 | 0.093 | 8.63351e-05 | 0.294% | 2.097% | 4.708 | 2/3 | 1292.1 | 208.0 |
| 384 | Compiled MLX JVP | 87.419 | 1.455 | 8.64732e-05 | 0.293% | 1.981% | 87.135 | 2/3 | 1396.1 | 0.3 |
| 6,144 | NeXDE | 41.110 | 1.585 | 0.00020958 | 0.177% | 0.999% | 40.278 | 3/3 | 1372.0 | 6.6 |
| 6,144 | NeXDE XLA | 5.385 | 0.115 | 0.000209577 | 0.176% | 0.999% | 5.304 | 3/3 | 1361.0 | 128.6 |
| 6,144 | DeepXDE 1.15.1 | 19.470 | 15.760 | 0.000209583 | 0.177% | 1.000% | 11.077 | 3/3 | 1462.7 | 17.6 |
| 6,144 | Compiled JAX JVP | 5.197 | 0.110 | 0.000209583 | 0.177% | 1.000% | 5.117 | 3/3 | 1415.9 | 160.1 |
| 6,144 | Compiled MLX JVP | 86.868 | 1.542 | 0.000209585 | 0.177% | 1.000% | 85.578 | 3/3 | 1377.9 | 1.2 |

| Collocation rows | Candidate | Comparator | Fresh change | Warm change | Target change | Largest loss difference | Final-loss passes | Qualified |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 384 | NeXDE | DeepXDE 1.15.1 | +123.0% | -89.1% | +169.8% | 6.420% | 3/3 | 1/3 |
| 384 | NeXDE | Compiled JAX JVP | +771.1% | +1625.5% | +766.9% | 0.450% | 3/3 | 2/3 |
| 384 | NeXDE | Compiled MLX JVP | -53.0% | +7.0% | -53.2% | 3.746% | 3/3 | 2/3 |
| 384 | NeXDE XLA | DeepXDE 1.15.1 | -72.7% | -99.1% | -68.3% | 1.419% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled JAX JVP | +5.0% | +36.5% | +2.1% | 4.870% | 3/3 | 2/3 |
| 384 | NeXDE XLA | Compiled MLX JVP | -94.3% | -91.2% | -94.5% | 1.399% | 3/3 | 2/3 |
| 6,144 | NeXDE | DeepXDE 1.15.1 | +110.8% | -90.0% | +263.6% | 0.093% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled JAX JVP | +691.2% | +1365.0% | +687.1% | 0.102% | 3/3 | 3/3 |
| 6,144 | NeXDE | Compiled MLX JVP | -52.4% | +2.8% | -53.1% | 0.049% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | DeepXDE 1.15.1 | -71.9% | -99.2% | -51.5% | 0.423% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled JAX JVP | +3.1% | +5.4% | +2.6% | 0.228% | 3/3 | 3/3 |
| 6,144 | NeXDE XLA | Compiled MLX JVP | -93.8% | -92.4% | -93.9% | 0.379% | 3/3 | 3/3 |

[Device memory and utilization samples](dev50-nvidia-telemetry.csv)

## Change from dev50 to dev52

The fixed-budget replays were run in separate sessions on the same machines. Each retained the same independent controls. These tables pair the previous and current NeXDE routes by seed and case.

### Apple CPU

| Collocation rows | Solver | Fresh change | Warm change | Largest loss difference |
|---:|---|---:|---:|---:|
| 384 | NeXDE | -12.6% | -15.5% | 1.247% |
| 384 | NeXDE XLA | +12.9% | -7.2% | 0.228% |
| 6,144 | NeXDE | -69.0% | -72.2% | 0.138% |
| 6,144 | NeXDE XLA | -0.6% | -62.6% | 0.015% |

### Apple Metal

| Collocation rows | Solver | Fresh change | Warm change | Largest loss difference |
|---:|---|---:|---:|---:|
| 384 | NeXDE | -54.2% | +2.7% | 0.000% |
| 6,144 | NeXDE | -46.0% | -7.1% | 0.083% |

### Linux CPU

| Collocation rows | Solver | Fresh change | Warm change | Largest loss difference |
|---:|---|---:|---:|---:|
| 384 | NeXDE | -12.6% | -14.7% | 0.489% |
| 384 | NeXDE XLA | +1.1% | -7.7% | 0.479% |
| 6,144 | NeXDE | -66.9% | -68.8% | 0.013% |
| 6,144 | NeXDE XLA | -12.2% | -66.2% | 0.122% |

### NVIDIA CUDA

| Collocation rows | Solver | Fresh change | Warm change | Largest loss difference |
|---:|---|---:|---:|---:|
| 384 | NeXDE | +0.5% | -0.2% | 0.000% |
| 384 | NeXDE XLA | +3.1% | +3.4% | 0.000% |
| 6,144 | NeXDE | -0.2% | -4.3% | 0.435% |
| 6,144 | NeXDE XLA | +1.3% | +11.3% | 0.481% |
