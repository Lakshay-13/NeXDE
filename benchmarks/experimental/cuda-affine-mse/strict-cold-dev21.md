# CUDA dev21 against external controls with cold compilation

The development replay ran 50 fresh processes on the NVIDIA RTX PRO 5000 Blackwell. Each of the four workloads used seed 106871. Every MLX process started with an empty PTX cache. The run disabled NVIDIA driver and JAX persistent compilation caches and used float32 with TF32 disabled. Other processes held memory on the selected GPU. [Driver](replay_wheels.py) · [Raw runs, software versions, and artifact hashes](../../data/cuda-affine-mse-dev21/wheel-external-dev.jsonl)

The NeXDE eager experiment in this replay used the installed dev21 wheel with a benchmark hook that skipped compiling the Adam step. It retained the same native derivative and affine-residual kernels. The compiled dev21 and dev20 arms used direct CUDA launches, and the MLX controls include both launch settings. DeepXDE and NeuroDiffEq use their installed PyTorch backends on eligible forward problems. JAX and PINNx used CUDA throughout the fit.

Each fixed schedule keeps the original initial weights, training points, objective, and independent validation. The NeXDE MLX inverse fit uses 200 Adam and 20 readout updates. The inverse Adam controls retain 1,500 updates. The inverse L-BFGS controls use 150 updates and qualify only for time to the common target. Fresh time charges process startup, compilation, fitting, and validation. For the staged inverse fit the warm column removes the first Adam block and the first readout update with its setup. The raw rows also preserve the clock that excludes only the first Adam block.

## Against the fastest eligible control

A ratio below one favors NeXDE. Fixed and warm comparisons apply paired final-accuracy checks. The target comparison selects the first passing independent field and coefficient check. The median spans four workloads with one seed each and serves as development evidence. [Frozen multi-seed CUDA benchmark](../../representative-dev17-cuda.md)

The eager experiment used 25.4% less median time to target across these four cases. It reached the target 21.3% sooner on the Poisson ODE, 29.5% sooner on heat, and 56.8% sooner on the differential-algebraic system. Inverse diffusion took 90.1% longer than compiled JAX jet AD. The first readout update and its setup took 9.698 seconds of the 12.028-second eager run. Compiled JAX led the warm clock in all four cases.

| Route and workload | Fresh ratio | Warm ratio | Time-to-target ratio |
|---|---|---|---|
| Poisson ODE · NeXDE dev21 compiled CUDA MLX | 1.969 (NeuroDiffEq 0.7.0) | 5.104 (Compiled JAX jet AD) | 3.275 (NeuroDiffEq 0.7.0) |
| Poisson ODE · NeXDE dev21 eager experiment | 0.676 (NeuroDiffEq 0.7.0) | 13.460 (Compiled JAX jet AD) | 0.787 (NeuroDiffEq 0.7.0) |
| Poisson ODE · NeXDE dev21 CUDA XLA | 1.108 (NeuroDiffEq 0.7.0) | 1.352 (Compiled JAX jet AD) | 1.887 (NeuroDiffEq 0.7.0) |
| Poisson ODE · NeXDE dev20 compiled CUDA MLX | 2.663 (NeuroDiffEq 0.7.0) | 5.923 (Compiled JAX jet AD) | 4.457 (NeuroDiffEq 0.7.0) |
| Heat PDE with 4,096 points · NeXDE dev21 compiled CUDA MLX | 1.869 (DeepXDE 1.15.1) | 3.791 (Compiled JAX jet AD) | 2.845 (NeuroDiffEq 0.7.0) |
| Heat PDE with 4,096 points · NeXDE dev21 eager experiment | 0.631 (DeepXDE 1.15.1) | 8.837 (Compiled JAX jet AD) | 0.705 (NeuroDiffEq 0.7.0) |
| Heat PDE with 4,096 points · NeXDE dev21 CUDA XLA | 1.223 (DeepXDE 1.15.1) | 1.260 (Compiled JAX jet AD) | 1.901 (NeuroDiffEq 0.7.0) |
| Heat PDE with 4,096 points · NeXDE dev20 compiled CUDA MLX | 3.482 (DeepXDE 1.15.1) | 4.369 (Compiled JAX jet AD) | 5.392 (NeuroDiffEq 0.7.0) |
| Inverse diffusion · NeXDE dev21 compiled CUDA MLX | 4.961 (Compiled JAX jet AD) | 1.620 (Compiled JAX jet AD) | 5.023 (Compiled JAX jet AD) |
| Inverse diffusion · NeXDE dev21 eager experiment | 1.878 (Compiled JAX jet AD) | 2.688 (Compiled JAX jet AD) | 1.901 (Compiled JAX jet AD) |
| Inverse diffusion · NeXDE dev21 CUDA XLA | 0.922 (Compiled JAX JVP) | 1.010 (Compiled JAX JVP) | 0.940 (Compiled JAX jet AD) |
| Inverse diffusion · NeXDE dev20 compiled CUDA MLX | 4.958 (Compiled JAX jet AD) | 1.597 (Compiled JAX jet AD) | 5.020 (Compiled JAX jet AD) |
| Index-1 differential-algebraic system · NeXDE dev21 compiled CUDA MLX | 1.234 (Compiled JAX jet AD) | 3.732 (Compiled JAX jet AD) | 1.206 (Compiled JAX jet AD) |
| Index-1 differential-algebraic system · NeXDE dev21 eager experiment | 0.563 (Compiled JAX jet AD) | 11.302 (Compiled JAX jet AD) | 0.432 (Compiled JAX jet AD) |
| Index-1 differential-algebraic system · NeXDE dev21 CUDA XLA | 1.040 (Compiled JAX jet AD) | 1.331 (Compiled JAX jet AD) | 1.025 (Compiled JAX jet AD) |
| Index-1 differential-algebraic system · NeXDE dev20 compiled CUDA MLX | 4.118 (Compiled JAX jet AD) | 6.688 (Compiled JAX jet AD) | 4.099 (Compiled JAX jet AD) |

## Poisson ODE

| Arm | Updates | Fresh s | Warm s | Target s | Final loss | Held-out field L2 | Coeff. error | Host RSS MiB | GPU allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE dev21 compiled CUDA MLX | 1500 | 10.229 | 0.489 | 9.787 | 0.00077856 | 0.00017238 | — | 1131.9 | 20.8 |
| NeXDE dev21 eager experiment | 1500 | 3.512 | 1.288 | 2.351 | 0.00077711 | 0.00017233 | — | 969.5 | 10.8 |
| NeXDE dev21 CUDA XLA | 1500 | 5.756 | 0.129 | 5.639 | 0.0007782 | 0.00017247 | — | 1445.8 | 160.2 |
| NeXDE dev20 compiled CUDA MLX | 1500 | 13.831 | 0.567 | 13.318 | 0.00077856 | 0.00017238 | — | 1150.8 | 16.7 |
| Compiled MLX AD | 1500 | 47.872 | 0.927 | 47.037 | 0.000779 | 0.00017241 | — | 1352.1 | 19.4 |
| Compiled MLX jet AD | 1500 | 31.796 | 1.053 | 30.842 | 0.00077662 | 0.00017222 | — | 1224.8 | 27.2 |
| Compiled MLX AD, direct launches | 1500 | 47.688 | 0.872 | 46.897 | 0.000779 | 0.00017241 | — | 1348.7 | 17.9 |
| Compiled MLX jet AD, direct launches | 1500 | 31.718 | 1.005 | 30.813 | 0.00077662 | 0.00017222 | — | 1220.3 | 31.6 |
| Compiled JAX JVP | 1500 | 7.315 | 0.135 | 7.190 | 0.00077962 | 0.00017198 | — | 1530.2 | 130.0 |
| Compiled JAX jet AD | 1500 | 6.566 | 0.096 | 6.471 | 0.00077603 | 0.00017364 | — | 1512.2 | 129.2 |
| PINNx 0.0.4 | 1500 | 12.609 | 0.155 | 12.463 | 0.00078131 | 0.00017308 | — | 2192.0 | 160.2 |
| DeepXDE 1.15.1 | 1500 | 5.446 | 2.409 | 3.287 | 0.00077922 | 0.00017227 | — | 1516.5 | 33.8 |
| NeuroDiffEq 0.7.0 | 1500 | 5.195 | 2.453 | 2.988 | 0.00077922 | 0.00017227 | — | 1492.7 | 32.8 |

## Heat PDE with 4,096 points

| Arm | Updates | Fresh s | Warm s | Target s | Final loss | Held-out field L2 | Coeff. error | Host RSS MiB | GPU allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE dev21 compiled CUDA MLX | 1500 | 10.442 | 0.589 | 9.986 | 0.0056366 | 0.012134 | — | 1150.0 | 81.2 |
| NeXDE dev21 eager experiment | 1500 | 3.523 | 1.373 | 2.474 | 0.0056195 | 0.012119 | — | 989.5 | 60.7 |
| NeXDE dev21 CUDA XLA | 1500 | 6.831 | 0.196 | 6.672 | 0.0056606 | 0.012156 | — | 1517.2 | 130.0 |
| NeXDE dev20 compiled CUDA MLX | 1500 | 19.453 | 0.679 | 18.928 | 0.0056418 | 0.012139 | — | 1180.7 | 73.7 |
| Compiled MLX AD | 1500 | 60.085 | 1.390 | 59.030 | 0.0056289 | 0.012127 | — | 1357.3 | 69.5 |
| Compiled MLX jet AD | 1500 | 38.489 | 1.284 | 37.506 | 0.0056882 | 0.01218 | — | 1245.6 | 167.9 |
| Compiled MLX AD, direct launches | 1500 | 59.943 | 1.251 | 59.014 | 0.0056289 | 0.012127 | — | 1381.0 | 69.4 |
| Compiled MLX jet AD, direct launches | 1500 | 38.325 | 1.385 | 37.283 | 0.0056882 | 0.01218 | — | 1240.6 | 331.5 |
| Compiled JAX JVP | 1500 | 9.471 | 0.476 | 9.084 | 0.0056365 | 0.012134 | — | 1563.7 | 130.0 |
| Compiled JAX jet AD | 1500 | 8.882 | 0.155 | 8.756 | 0.005659 | 0.012155 | — | 1558.9 | 129.9 |
| PINNx 0.0.4 | 1500 | 18.557 | 0.378 | 18.255 | 0.0056825 | 0.012176 | — | 2365.9 | 135.6 |
| DeepXDE 1.15.1 | 1500 | 5.587 | 2.568 | 3.621 | 0.0056179 | 0.012117 | — | 1533.8 | 74.7 |
| NeuroDiffEq 0.7.0 | 1500 | 5.745 | 2.933 | 3.510 | 0.0056398 | 0.012138 | — | 1511.9 | 78.6 |

## Inverse diffusion

| Arm | Updates | Fresh s | Warm s | Target s | Final loss | Held-out field L2 | Coeff. error | Host RSS MiB | GPU allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE dev21 compiled CUDA MLX | 220 | 31.777 | 0.152 | 31.776 | 4.7413e-09 | 1.0299e-05 | kappa 1.144e-05 | 1480.3 | 15.3 |
| NeXDE dev21 eager experiment | 220 | 12.028 | 0.252 | 12.027 | 3.1637e-09 | 1.0886e-05 | kappa 1.055e-05 | 1383.4 | 7.4 |
| NeXDE dev21 CUDA XLA | 1500 | 6.054 | 0.131 | 5.944 | 0.0032001 | 0.0015164 | kappa 0.0003967 | 1509.1 | 160.2 |
| NeXDE dev20 compiled CUDA MLX | 220 | 31.756 | 0.150 | 31.755 | 4.7413e-09 | 1.0299e-05 | kappa 1.144e-05 | 1514.8 | 17.3 |
| Compiled MLX AD | 1500 | 54.484 | 0.981 | 53.731 | 0.0032086 | 0.001515 | kappa 0.0003345 | 1367.5 | 17.9 |
| Compiled MLX jet AD | 1500 | 40.811 | 1.126 | 39.945 | 0.0032169 | 0.0015178 | kappa 0.000337 | 1244.5 | 26.3 |
| Compiled MLX AD, direct launches | 1500 | 54.058 | 0.920 | 53.357 | 0.0032086 | 0.001515 | kappa 0.0003345 | 1358.3 | 15.4 |
| Compiled MLX jet AD, direct launches | 1500 | 40.915 | 1.010 | 40.134 | 0.0032169 | 0.0015178 | kappa 0.000337 | 1237.6 | 23.8 |
| Compiled JAX JVP | 1500 | 6.564 | 0.130 | 6.457 | 0.0032019 | 0.0015178 | kappa 0.000407 | 1508.5 | 130.0 |
| Compiled JAX jet AD | 1500 | 6.406 | 0.094 | 6.326 | 0.0031872 | 0.0015082 | kappa 0.0003476 | 1480.9 | 129.2 |
| PINNx 0.0.4 | 1500 | 11.811 | 0.149 | 11.692 | 0.003177 | 0.0015054 | kappa 0.0003589 | 2177.0 | 160.2 |
| MLX AD L-BFGS, direct launches | 150 | 40.157 | 0.158 | 40.074 | 0.00067625 | 0.00069043 | kappa 0.0002913 | 1329.6 | 9.8 |
| MLX jet AD L-BFGS, direct launches | 150 | 30.087 | 0.177 | 29.996 | 0.00065705 | 0.0014828 | kappa 0.005439 | 1212.0 | 16.2 |

## Index-1 differential-algebraic system

| Arm | Updates | Fresh s | Warm s | Target s | Final loss | Held-out field L2 | Coeff. error | Host RSS MiB | GPU allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE dev21 compiled CUDA MLX | 1500 | 6.953 | 0.325 | 6.700 | 3.1992e-05 | 0.0056531 | — | 1094.0 | 20.4 |
| NeXDE dev21 eager experiment | 1500 | 3.173 | 0.985 | 2.399 | 3.1992e-05 | 0.0056531 | — | 1106.7 | 9.7 |
| NeXDE dev21 CUDA XLA | 1500 | 5.860 | 0.116 | 5.693 | 3.1992e-05 | 0.0056531 | — | 1495.3 | 128.8 |
| NeXDE dev20 compiled CUDA MLX | 1500 | 23.209 | 0.583 | 22.765 | 3.1992e-05 | 0.0056531 | — | 1213.2 | 11.5 |
| Compiled MLX AD | 1500 | 32.818 | 0.936 | 32.102 | 3.1992e-05 | 0.0056531 | — | 1377.5 | 11.0 |
| Compiled MLX jet AD | 1500 | 29.426 | 0.963 | 28.688 | 3.1992e-05 | 0.0056531 | — | 1242.9 | 20.9 |
| Compiled MLX AD, direct launches | 1500 | 33.262 | 0.910 | 32.568 | 3.1992e-05 | 0.0056531 | — | 1412.2 | 11.1 |
| Compiled MLX jet AD, direct launches | 1500 | 29.487 | 0.968 | 28.786 | 3.1992e-05 | 0.0056531 | — | 1235.7 | 39.8 |
| Compiled JAX JVP | 1500 | 10.422 | 0.114 | 10.315 | 3.1992e-05 | 0.0056531 | — | 1635.1 | 162.8 |
| Compiled JAX jet AD | 1500 | 5.636 | 0.087 | 5.553 | 3.1992e-05 | 0.0056531 | — | 1471.9 | 128.8 |
| PINNx 0.0.4 | 1500 | 12.335 | 0.126 | 12.233 | 3.1993e-05 | 0.0056531 | — | 2208.4 | 128.8 |

## Reproduce

Install the recorded dev20 and dev21 Linux wheels with matching Python, NumPy, MLX, and JAX versions. Use the public release versions in the raw metadata. Select one NVIDIA GPU and supply its UUID along with absolute interpreter and wheel paths. The summary command preserves the historical warm clock that removes the first Adam block. Use the raw `warm_adam_and_readout_s` field for the inverse warm clock in this report. [SHA-256 checksums](../../data/cuda-affine-mse-dev21/SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$PWD/benchmarks"
driver=benchmarks/experimental/cuda-affine-mse/replay_wheels.py
"$DEV21_PYTHON" "$driver" --reference "$DEV20_PYTHON" "$DEV20_WHEEL" \
  --candidate "$DEV21_PYTHON" "$DEV21_WHEEL" > wheel-external-dev.jsonl
"$DEV21_PYTHON" "$driver" --summary wheel-external-dev.jsonl
```
