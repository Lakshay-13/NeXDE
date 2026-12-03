# pinnfit 0.4.0 verification

The tested Mac wheel has SHA-256 `84d126845ac75ec21242577456852e121f52b82c95347e88a60ef7104af71eb4`. It adds simplex-mesh sampling, affine moving geometries, and trainable spatial fractional order in two and three dimensions.  · [Feature matrix](../docs/feature-matrix.md)

## Installed workflows

The clean installation passed 81 tests. Eight hardware tests skipped because neither local runtime could access NVIDIA CUDA. CPU and CPU-XLA passed in both supported dtypes. Compiled and eager Metal and PyTorch MPS passed. Both new geometry examples met their field targets in two-worker CLI runs. The inverse disk example recovered order 1.49113 from a target of 1.5 and had a held-out relative field error of 0.0000389. An original 0.1.6 checkpoint produced identical predictions at all 33 queries across two fields.

## Representative suite

The installed wheel replayed all ten frozen workloads. Median total time was 26.4% lower on CPU and 28.3% lower on Metal versus the fastest eligible controls. All 60 pairs qualified. The CPU-XLA warm ratio at 4,096 points was 0.855 versus the fastest qualified compiled controls (6/6). The native CPU route still lost on total time on the two 4,096-point rows.

### cpu

30/30 qualified pairs. Median total ratio 0.736. One-sided 95% upper ratio 0.744. Gate passed.

| Workload | Points | Qualified pairs | Fastest eligible control | Total ratio | Warm ratio | Paid seconds candidate / control | Peak host MiB candidate / control | Peak device MiB candidate / control | Max field error | Max coefficient error |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| poisson1d | 1024 | 3/3 | jax-jvp × 3 | 0.592 | 1.277 | 1.20 / 2.06 | 46.25 / 288.30 | — / — | 0.00013 | — |
| poisson2d | 1024 | 3/3 | jax-jvp × 3 | 0.755 | 1.398 | 1.71 / 2.26 | 50.22 / 292.36 | — / — | 0.02194 | — |
| heat1d | 1024 | 3/3 | jax-jvp × 3 | 0.715 | 1.330 | 1.63 / 2.23 | 56.91 / 287.67 | — / — | 0.01126 | — |
| burgers1d | 1024 | 3/3 | jax-jvp × 2, jax-jet-ad × 1 | 0.633 | 1.159 | 1.56 / 2.50 | 55.89 / 299.73 | — / — | 0.03288 | — |
| poisson2d-large | 4096 | 3/3 | jax-jvp × 3 | 1.605 | 2.253 | 6.09 / 3.80 | 90.91 / 319.92 | — / — | 0.01850 | — |
| heat1d-large | 4096 | 3/3 | jax-jvp × 3 | 1.422 | 2.103 | 4.63 / 3.28 | 83.66 / 299.56 | — / — | 0.01124 | — |
| inverse-diffusion | 1024 | 3/3 | jax-jvp × 3 | 0.647 | 1.408 | 1.20 / 1.85 | 53.16 / 286.80 | — / — | 0.00120 | 0.00036 |
| damped-oscillator | 1024 | 3/3 | jax-jet-ad × 3 | 0.438 | 0.864 | 0.85 / 1.96 | 49.14 / 286.52 | — / — | 0.00334 | — |
| clamped-beam | 1024 | 3/3 | jax-jvp × 3 | 0.988 | 1.531 | 4.54 / 4.58 | 79.36 / 341.16 | — / — | 0.00135 | — |
| caputo | 256 | 3/3 | jax-jvp × 3 | 0.814 | 1.675 | 1.63 / 2.02 | 61.80 / 271.34 | — / — | 0.00369 | — |

| Workload | Method coverage and absolute accuracy |
|---|---|
| poisson1d | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| poisson2d | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| heat1d | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| burgers1d | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| poisson2d-large | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| heat1d-large | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| inverse-diffusion | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 |
| damped-oscillator | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 |
| clamped-beam | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 |
| caputo | pinnfit 3/3 · pinnfit-xla 3/3 · jax-jvp 3/3 · jax-jet-ad 3/3 |

### metal

30/30 qualified pairs. Median total ratio 0.717. One-sided 95% upper ratio 0.717. Gate passed.

| Workload | Points | Qualified pairs | Fastest eligible control | Total ratio | Warm ratio | Paid seconds candidate / control | Peak host MiB candidate / control | Peak device MiB candidate / control | Max field error | Max coefficient error |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| poisson1d | 1024 | 3/3 | mlx-ad × 3 | 0.720 | 0.680 | 0.72 / 0.99 | 68.98 / 75.28 | 44.24 / 46.58 | 0.00012 | — |
| poisson2d | 1024 | 3/3 | mlx-jet-ad × 3 | 0.589 | 0.541 | 0.81 / 1.37 | 70.73 / 74.47 | 60.53 / 119.48 | 0.01768 | — |
| heat1d | 1024 | 3/3 | mlx-jet-ad × 1, mlx-ad × 2 | 0.656 | 0.620 | 0.75 / 1.17 | 70.66 / 77.22 | 49.48 / 43.45 | 0.01563 | — |
| burgers1d | 1024 | 3/3 | mlx-jet-ad × 3 | 0.642 | 0.598 | 0.76 / 1.19 | 70.88 / 75.03 | 48.71 / 91.39 | 0.02878 | — |
| poisson2d-large | 4096 | 3/3 | mlx-ad × 3 | 0.659 | 0.643 | 1.32 / 1.98 | 70.36 / 78.30 | 234.17 / 200.33 | 0.01892 | — |
| heat1d-large | 4096 | 3/3 | mlx-ad × 3 | 0.754 | 0.737 | 1.16 / 1.54 | 70.38 / 79.12 | 184.76 / 163.44 | 0.01577 | — |
| inverse-diffusion | 1024 | 3/3 | mlx-ad × 3 | 0.709 | 0.670 | 0.70 / 0.99 | 70.52 / 74.97 | 39.97 / 43.39 | 0.00178 | 0.00156 |
| damped-oscillator | 1024 | 3/3 | mlx-jet-ad × 3 | 0.775 | 0.739 | 0.69 / 0.88 | 71.28 / 73.86 | 28.23 / 46.26 | 0.00272 | — |
| clamped-beam | 1024 | 3/3 | mlx-jet-ad × 3 | 0.736 | 0.711 | 1.25 / 1.69 | 80.95 / 81.44 | 74.96 / 120.06 | 0.00127 | — |
| caputo | 256 | 3/3 | mlx-ad × 3 | 0.928 | 0.905 | 0.63 / 0.69 | 70.14 / 71.27 | 69.17 / 66.37 | 0.00256 | — |

| Workload | Method coverage and absolute accuracy |
|---|---|
| poisson1d | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| poisson2d | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| heat1d | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| burgers1d | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| poisson2d-large | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| heat1d-large | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 · deepxde 3/3 · neurodiffeq 3/3 |
| inverse-diffusion | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 |
| damped-oscillator | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 |
| clamped-beam | pinnfit 3/3 · mlx-jet-ad 3/3 · mlx-ad-eager 3/3 |
| caputo | pinnfit 3/3 · mlx-ad 3/3 · mlx-jet-ad 3/3 |

## Why the DeepXDE result is larger

Direct DeepXDE comparisons use its PyTorch FNN, cached Jacobians and Hessians, and matched collocation and Adam updates. All 18 pairs per device passed the held-out field and initial gradient checks. The total clock also includes each arm's imports, preparation, and validation. The GPU comparison uses pinnfit on MLX/Metal and DeepXDE on PyTorch MPS. [Primary comparison protocol](PROTOCOL.md#frozen-020-expanded-suite) · [DeepXDE derivative implementation](https://github.com/lululxvi/deepxde/blob/v1.15.1/deepxde/gradients/gradients_reverse.py)

| Device | pinnfit / DeepXDE total | pinnfit / DeepXDE warm | Direct PyTorch / DeepXDE warm in ablation | pinnfit / Direct PyTorch warm in ablation |
|---|---:|---:|---:|---:|
| CPU | 0.229 | 0.602 | 0.993 | 0.578 |
| Metal | 0.091 | 0.197 | 0.982 | 0.231 |

The ablation isolates the derivative wrapper in two workloads. Both PyTorch arms use the same DeepXDE FNN and optimizer. Direct autograd cut warm fitting by 0.7% on CPU and 1.8% on Metal. pinnfit kept most of the warm advantage against direct autograd, consistent with a solver and backend difference. The comparison varies both the derivative implementation and the array runtime, so it leaves the effect of each individual kernel open. Compiled JAX and MLX are closer competitors than eager PyTorch. [CPU ablation](data/pinnfit-040-deepxde-ablation-cpu.jsonl) · [Metal ablation](data/pinnfit-040-deepxde-ablation-metal.jsonl) · [Ablation protocol](PROTOCOL.md#deepxde-derivative-ablation)

## Inverse fractional order

| Device | Qualified pairs | Median total ratio | Median warm ratio | Max relative field error | Max relative order error |
|---|---:|---:|---:|---:|---:|
| CPU | 3/3 | 0.375 | 2.519 | 0.0000435 | 0.005956 |
| Metal | 2/3 | 0.959 for two pairs | 0.945 for two pairs | 0.0000403 | 0.005963 |

CPU passed the total-time gate. CPU-XLA essentially matched compiled JAX on the warm clock for this case. Metal met the final field and order limits on all three seeds, but seed 78823 had a 0.0000346 relative initial-loss difference against compiled MLX, above the frozen 0.00001 limit. The two qualified Metal pairs missed the 15% total-time target.  · [Frozen protocol](PROTOCOL.md#inverse-fractional-order-on-a-disk)

## CUDA

The 0.4.0 wheel’s GPU kernel and derivative-plan sources match the 0.3.0 wheel byte for byte. NVRTC previously compiled those kernels for five targets. The local preflight has no NVIDIA device and the authorized workstation times out before SSH can connect. Live correctness and timing depend on access to that workstation or another authorized NVIDIA Linux host.
