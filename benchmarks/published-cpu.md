# nexde 0.8.0 verification

The direct comparison uses nexde's installed native CPU route. The two cases pair independently with the seven releases shown in the feature matrix. The representative suite uses the preselected CPU, CPU-XLA, and Metal routes against the fastest eligible references for each time metric. A time ratio below 1 is faster. The 15% gate requires the one-sided 95% upper bound to be at most 0.85 and every planned pair to qualify. [README timing and loss table](../README.md#compare-libraries) · [Feature matrix](../docs/feature-matrix.md) · [Protocol](nexde-protocol.md)

## Representative suite

| Device | Clock | Qualified | Median ratio | One-sided 95% upper | 15% gate |
|---|---|---:|---:|---:|---|
| cpu | Fixed-budget total | 39/39 | 0.482 | 0.485 | Passed |
| cpu | Warm fit | 39/39 | 0.932 | 0.936 | Missed or incomplete |
| cpu | Time to target | 39/39 | 0.227 | 0.250 | Passed |
| metal | Fixed-budget total | 39/39 | 0.754 | 0.783 | Passed |
| metal | Warm fit | 39/39 | 0.701 | 0.708 | Passed |
| metal | Time to target | 39/39 | 0.835 | 0.987 | Missed or incomplete |

### cpu

| Workload | nexde route | Total ratio | Warm ratio | Target ratio | Peak host MiB | Peak accelerator MiB | Final loss | Held-out relative L2 |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.465 (3/3 · jax-jvp ×3) | 1.232 (3/3 · jax-jvp ×3) | 0.128 (3/3 · jax-jvp ×3) | 54.9 / 315.6 | — | 0.000657 / 0.000657 | 0.015% / 0.015% |
| poisson2d-4096 | nexde CPU-XLA | 0.828 (3/3 · jax-jvp ×3) | 0.746 (3/3 · jax-jvp ×3) | 0.889 (3/3 · jax-jvp ×3) | 337.8 / 336.2 | — | 0.0188 / 0.0188 | 1.259% / 1.262% |
| poisson2d-4096 | nexde | 1.068 (3/3 · jax-jvp ×3) | 1.705 (3/3 · jax-jvp ×3) | 0.632 (3/3 · jax-jvp ×3) | 78.5 / 336.2 | — | 0.0188 / 0.0188 | 1.261% / 1.262% |
| poisson2d-8192 | nexde CPU-XLA | 0.794 (3/3 · jax-jvp ×3) | 0.748 (3/3 · jax-jvp ×3) | 0.834 (3/3 · jax-jvp ×3) | 356.3 / 391.1 | — | 0.015 / 0.015 | 1.161% / 1.160% |
| poisson2d-8192 | nexde | 1.323 (3/3 · jax-jvp ×3) | 1.724 (3/3 · jax-jvp ×3) | 0.919 (3/3 · jax-jvp ×3) | 118.3 / 391.1 | — | 0.015 / 0.015 | 1.160% / 1.160% |
| heat1d-4096 | nexde CPU-XLA | 0.869 (3/3 · jax-jvp ×3) | 0.796 (3/3 · jax-jvp ×3) | 0.927 (3/3 · jax-jvp ×3) | 330.0 / 328.8 | — | 0.00423 / 0.00423 | 1.011% / 1.011% |
| heat1d-4096 | nexde | 0.989 (3/3 · jax-jvp ×3) | 1.695 (3/3 · jax-jvp ×3) | 0.394 (3/3 · jax-jvp ×3) | 72.0 / 328.8 | — | 0.00423 / 0.00423 | 1.011% / 1.011% |
| heat1d-8192 | nexde CPU-XLA | 0.866 (3/3 · jax-jvp ×3) | 0.822 (3/3 · jax-jvp ×3) | 0.920 (3/3 · jax-jvp ×3) | 347.6 / 370.9 | — | 0.00479 / 0.00479 | 1.164% / 1.164% |
| heat1d-8192 | nexde | 1.307 (3/3 · jax-jvp ×3) | 1.824 (3/3 · jax-jvp ×3) | 0.632 (3/3 · jax-jvp ×3) | 105.5 / 370.9 | — | 0.00479 / 0.00479 | 1.164% / 1.164% |
| inverse-diffusion | nexde | 0.482 (3/3 · jax-jvp ×3) | 1.377 (3/3 · jax-jvp ×3) | 0.239 (3/3 · jax-jvp ×3) | 54.7 / 317.6 | — | 0.00186 / 0.00186 | 0.095% / 0.095% |
| damped-oscillator | nexde | 0.350 (3/3 · jax-jet-ad ×3) | 0.900 (3/3 · jax-jet-ad ×3) | 0.133 (3/3 · jax-jet-ad ×3) | 49.5 / 317.2 | — | 0.000251 / 0.000251 | 0.273% / 0.273% |
| clamped-beam | nexde | 0.393 (3/3 · jax-jvp ×3) | 0.651 (3/3 · jax-jvp ×3) | 0.097 (3/3 · jax-jet-ad ×3) | 61.9 / 368.9 | — | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% |
| clamped-beam | nexde CPU-XLA | 0.582 (3/3 · jax-jvp ×3) | 0.412 (3/3 · jax-jvp ×3) | 0.817 (3/3 · jax-jet-ad ×3) | 325.2 / 368.9 | — | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% |
| caputo | nexde | 0.593 (3/3 · jax-jvp ×3) | 1.535 (3/3 · jax-jvp ×3) | 0.250 (3/3 · jax-jvp ×3) | 55.9 / 304.4 | — | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% |
| condition-bundle | nexde | 0.481 (3/3 · jax-jet-ad ×3) | 1.229 (3/3 · jax-jet-ad ×3) | 0.214 (3/3 · jax-jvp ×3) | 54.0 / 326.7 | — | 0.000611 / 0.000611 | 1.205% / 1.205% |
| spherical-shell | nexde | 0.697 (3/3 · jax-jvp ×3) | 1.502 (3/3 · jax-jvp ×3) | 0.250 (3/3 · jax-jvp ×3) | 71.9 / 350.0 | — | 0.00144 / 0.00144 | 0.732% / 0.732% |
| inverse-field | nexde | 0.395 (3/3 · jax-jet-ad ×3) | 1.145 (3/3 · jax-jet-ad ×3) | 0.218 (3/3 · jax-jet-ad ×3) | 50.1 / 328.4 | — | 0.0176 / 0.0176 | 1.604% / 1.604% |
| index1-dae | nexde | 0.348 (3/3 · jax-jet-ad ×3) | 0.932 (3/3 · jax-jet-ad ×3) | 0.132 (3/3 · jax-jet-ad ×3) | 49.7 / 310.2 | — | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% |

[Raw cpu trials](data/nexde-080-suite-cpu.jsonl)

### metal

| Workload | nexde route | Total ratio | Warm ratio | Target ratio | Peak host MiB | Peak accelerator MiB | Final loss | Held-out relative L2 |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.750 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.701 (3/3 · mlx-ad ×3) | 0.868 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 66.1 / 71.3 | 44.2 / 46.6 | 0.000244 / 0.000243 | 0.005% / 0.005% |
| poisson2d-4096 | nexde | 0.667 (3/3 · mlx-ad ×3) | 0.641 (3/3 · mlx-ad ×3) | 0.705 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 67.5 / 75.0 | 234.2 / 200.4 | 0.0246 / 0.0244 | 1.126% / 1.123% |
| poisson2d-8192 | nexde | 0.694 (3/3 · mlx-ad ×3) | 0.658 (3/3 · mlx-ad ×3) | 0.569 (3/3 · mlx-ad ×3) | 68.1 / 75.3 | 464.3 / 392.2 | 0.022 / 0.022 | 1.285% / 1.279% |
| heat1d-4096 | nexde | 0.746 (3/3 · mlx-ad ×3) | 0.745 (3/3 · mlx-ad ×3) | 0.816 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 67.5 / 75.3 | 184.8 / 163.5 | 0.00523 / 0.00528 | 1.145% / 1.146% |
| heat1d-8192 | nexde | 0.764 (3/3 · mlx-ad ×3) | 0.756 (3/3 · mlx-ad ×3) | 0.788 (3/3 · mlx-ad ×3) | 68.2 / 75.3 | 367.1 / 319.2 | 0.00494 / 0.00495 | 1.156% / 1.158% |
| inverse-diffusion | nexde | 0.741 (3/3 · mlx-ad ×3) | 0.686 (3/3 · mlx-ad ×3) | 0.782 (3/3 · mlx-ad ×3) | 67.7 / 72.3 | 40.0 / 43.4 | 0.00268 / 0.00266 | 0.123% / 0.122% |
| damped-oscillator | nexde | 0.783 (3/3 · mlx-jet-ad ×3) | 0.753 (3/3 · mlx-jet-ad ×3) | 0.862 (3/3 · mlx-jet-ad ×3) | 68.2 / 70.6 | 28.2 / 46.2 | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% |
| clamped-beam | nexde | 0.436 (3/3 · mlx-jet-ad ×3) | 0.379 (3/3 · mlx-jet-ad ×3) | 0.708 (3/3 · mlx-jet-ad ×3) | 70.1 / 79.4 | 60.2 / 120.3 | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% |
| caputo | nexde | 0.914 (3/3 · mlx-ad ×3) | 0.892 (3/3 · mlx-ad ×3) | 0.942 (3/3 · mlx-ad ×3) | 67.0 / 68.2 | 69.2 / 66.4 | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% |
| condition-bundle | nexde | 0.818 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.770 (3/3 · mlx-ad ×3) | 0.849 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 66.7 / 69.1 | 61.5 / 61.6 | 0.000714 / 0.000714 | 1.487% / 1.487% |
| spherical-shell | nexde | 0.583 (3/3 · mlx-jet-ad ×3) | 0.544 (3/3 · mlx-jet-ad ×3) | 0.667 (3/3 · mlx-jet-ad ×3) | 72.2 / 76.4 | 44.1 / 136.2 | 0.0012 / 0.0012 | 0.638% / 0.638% |
| inverse-field | nexde | 0.850 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 0.816 (3/3 · mlx-jet-ad ×3) | 0.870 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 69.7 / 72.1 | 20.3 / 36.0 | 0.00674 / 0.00674 | 0.862% / 0.862% |
| index1-dae | nexde | 0.750 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 0.686 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 0.853 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 67.8 / 69.7 | 30.3 / 43.0 | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% |

[Raw metal trials](data/nexde-080-suite-metal.jsonl)

Per-workload ratios include measured pairs that missed the accuracy gate. Parentheses show the count that qualified and the selected control. Peak memory, loss, and field error show medians for the candidate and the control used for the total-time result.

## Published-library measurements

| Library | Installed release | Records |
|---|---|---|
| DeepXDE | 1.15.1 | [Raw timing, final loss and accuracy](data/nexde-080-published-deepxde-cpu.jsonl) |
| NeuroDiffEq | 0.7.0 | [Raw timing, final loss and accuracy](data/nexde-080-published-neurodiffeq-cpu.jsonl) |
| PINA | 0.3.2.post2611 | [Raw timing, final loss and accuracy](data/nexde-080-published-pina-cpu.jsonl) |
| TorchPhysics | 1.1.2 | [Raw timing, final loss and accuracy](data/nexde-080-published-torchphysics-cpu.jsonl) |
| PhysicsNeMo | 2.3.0 | [Raw timing, final loss and accuracy](data/nexde-080-published-physicsnemo-cpu.jsonl) |
| PINNx | 0.0.4 | [Raw timing, final loss and accuracy](data/nexde-080-published-pinnx-cpu.jsonl) |
| NeuralPDE.jl | 7.5.0 | [Raw timing, final loss and accuracy](data/nexde-080-published-neuralpde-cpu.jsonl) |

The Python environments are recorded per adapter. The Julia run uses NeuralPDE's symbolic discretizer, exact Enzyme derivatives, and the locked environment. Each direct control runs in a fresh process for each seed. [Main Python environment](data/nexde-080-main-environment.txt) · [PINA environment](data/nexde-080-pina-environment.txt) · [TorchPhysics environment](data/nexde-080-torchphysics-environment.txt) · [PhysicsNeMo environment](data/nexde-080-physicsnemo-environment.txt) · [Julia environment](neuralpde-env/Manifest.toml)

All 42 direct pairs qualified. The 4,096-point TorchPhysics heat pair used NumPy 1.26 with OpenBLAS in both arms. nexde was faster on total time and slower on the warm clock in that environment. The other paired Python environments used NumPy 2.4 with Accelerate.

## Interpreting the comparisons

Independent held-out errors govern qualification. The normalized training loss identifies similar optimizer outcomes. The two measured clocks differ because they charge different amounts of setup and compilation. The earlier DeepXDE ablation retained the PyTorch network and optimizer while changing the derivative wrapper. It found a 0.7% CPU and 1.8% Metal warm improvement from direct PyTorch autograd. The remaining speed difference includes coordinate derivative propagation and the runtime. [Ablation](deepxde-ablation.md#why-the-deepxde-result-is-larger)

The previous release's default CPU and fractional Metal misses remain available with their raw evidence.

In the current CPU suite, CPU-XLA lowered fixed total time by 13.1–20.6% on the four 4,096- and 8,192-point tests. Default CPU lost three of those four comparisons. The CPU warm aggregate met its accuracy gates and saved 6.8%. On Metal, the time-to-target median saved 16.5% and the one-sided upper ratio reached 0.987, above the 0.85 gate.

The Metal inverse-diffusion pair at seed 80311 met the same held-out target at update 400 in both arms. The first 50-update block took 1.333 s for nexde and 0.037 s for the MLX control. For the other two seeds, the corresponding nexde blocks took 0.028 s. The Caputo pairs reached their targets at update 300 in both arms, and the median total-to-target ratio was 0.942. [Raw Metal trials](data/nexde-080-suite-metal.jsonl)

## Installed checks

MCP was verified through an installed stdio client. The legacy 0.1.6 checkpoint produced identical predictions on 33 queries. The 0.6.0 training checkpoint resumed to step 24 with identical predictions on 29 queries. [Migration data](data/nexde-080-migration.json)

The lowercase wheels retain 47 package entries byte for byte from the scored or verified wheels. The remaining two package files changed only the display name in the problem schema and MCP descriptions. The earlier benchmark source hashes are preserved in the frozen input archive.  · [Frozen inputs](data/nexde-080-frozen-inputs.tar.gz)

The workstation records cover native x86-64 CPU and both NVIDIA backends. The live runs use installed binaries and explicit devices.  · [NVIDIA launch commands](nexde-protocol.md#live-device-and-process-verification)

## NVIDIA workstation results

The CUDA runs use the NVIDIA RTX PRO 6000 Blackwell Max-Q, driver 580.95.05, and Linux x86-64. Both backends use the same frozen float32 workloads. MLX supplies the primary path. Compiled PyTorch CUDA appears as a diagnostic. The CPU, PyTorch CUDA and MLX CUDA routes also completed independent single-process and two-worker fits. [Raw CUDA timings](data/nexde-080-cuda-suite.jsonl)

| Clock | Qualified | Median ratio | One-sided 95% upper | 15% gate |
|---|---:|---:|---:|---|
| Fixed-budget total | 38/39 | 1.687 | — | Missed or incomplete |
| Warm fit | 38/39 | 3.134 | — | Missed or incomplete |
| Time to target | 39/39 | 2.617 | 2.621 | Missed or incomplete |

| Workload | nexde route | Total ratio | Warm ratio | Target ratio | Peak device MiB | Final loss | Held-out relative L2 |
|---|---|---|---|---|---:|---:|---:|
| poisson1d | nexde MLX CUDA | 1.748 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 3.989 (3/3 · pinnx ×3) | 2.787 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 58.3 / 127.0 | 0.000243 / 0.000244 | 0.005% / 0.005% |
| poisson1d | nexde PyTorch CUDA compiled | 4.017 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 4.587 (3/3 · pinnx ×3) | 7.141 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 139.2 / 127.0 | 0.000245 / 0.000244 | 0.005% / 0.005% |
| poisson2d-4096 | nexde MLX CUDA | 1.440 (3/3 · mlx-jet-ad ×3) | 1.135 (3/3 · pinnx ×3) | 2.061 (3/3 · mlx-jet-ad ×3) | 308.9 / 762.7 | 0.0245 / 0.0245 | 1.126% / 1.124% |
| poisson2d-4096 | nexde PyTorch CUDA compiled | 3.809 (3/3 · mlx-jet-ad ×3) | 1.977 (3/3 · pinnx ×3) | 5.623 (3/3 · mlx-jet-ad ×3) | 162.6 / 762.7 | 0.0246 / 0.0245 | 1.125% / 1.124% |
| poisson2d-8192 | nexde MLX CUDA | 1.233 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 1.709 (3/3 · pinnx ×3) | 1.831 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 540.9 / 1741.8 | 0.0217 / 0.022 | 1.279% / 1.288% |
| poisson2d-8192 | nexde PyTorch CUDA compiled | 3.453 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 3.220 (3/3 · pinnx ×3) | 5.507 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 187.8 / 1741.8 | 0.0217 / 0.022 | 1.275% / 1.288% |
| heat1d-4096 | nexde MLX CUDA | 1.499 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 1.401 (3/3 · pinnx ×3) | 2.308 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 240.0 / 567.2 | 0.00525 / 0.00528 | 1.146% / 1.144% |
| heat1d-4096 | nexde PyTorch CUDA compiled | 3.383 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 1.958 (3/3 · pinnx ×3) | 6.105 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 156.7 / 567.2 | 0.00523 / 0.00528 | 1.144% / 1.144% |
| heat1d-8192 | nexde MLX CUDA | 1.759 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 2.771 (3/3 · pinnx ×3) | 2.903 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 461.9 / 1296.9 | 0.00501 / 0.00497 | 1.161% / 1.158% |
| heat1d-8192 | nexde PyTorch CUDA compiled | 3.524 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 3.340 (3/3 · pinnx ×3) | 6.672 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 176.3 / 1296.9 | 0.00494 / 0.00497 | 1.156% / 1.158% |
| inverse-diffusion | nexde MLX CUDA | 1.822 (2/3 · mlx-jet-ad ×2, mlx-ad ×1) | 4.236 (3/3 · pinnx ×3) | 2.771 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 51.7 / 118.9 | 0.00267 / 0.00269 | 0.122% / 0.123% |
| inverse-diffusion | nexde PyTorch CUDA compiled | 4.044 (2/3 · mlx-jet-ad ×2, mlx-ad ×1) | 8.573 (2/3 · pinnx ×3) | 7.301 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 139.2 / 118.9 | 0.00266 / 0.00269 | 0.121% / 0.123% |
| damped-oscillator | nexde MLX CUDA | 1.811 (3/3 · mlx-jet-ad ×3) | 4.301 (3/3 · pinnx ×3) | 2.613 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 37.6 / 71.7 | 5.41e-05 / 5.42e-05 | 0.102% / 0.102% |
| damped-oscillator | nexde PyTorch CUDA compiled | 4.253 (3/3 · mlx-jet-ad ×3) | 5.702 (3/3 · pinnx ×3) | 6.773 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 138.0 / 71.7 | 5.41e-05 / 5.42e-05 | 0.102% / 0.102% |
| clamped-beam | nexde MLX CUDA | 1.157 (3/3 · mlx-jet-ad ×2, pinnx ×1) | 3.315 (3/3 · pinnx ×3) | 2.115 (3/3 · mlx-jet-ad ×2, pinnx ×1) | 71.7 / 195.8 | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% |
| clamped-beam | nexde PyTorch CUDA compiled | 3.019 (3/3 · mlx-jet-ad ×2, pinnx ×1) | 4.025 (3/3 · pinnx ×3) | 6.517 (3/3 · mlx-jet-ad ×2, pinnx ×1) | 142.6 / 195.8 | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% |
| caputo | nexde MLX CUDA | 2.003 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.258 (3/3 · pinnx ×3) | 2.742 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 73.0 / 67.9 | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% |
| caputo | nexde PyTorch CUDA compiled | 4.755 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 7.927 (3/3 · pinnx ×3) | 7.061 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 140.4 / 67.9 | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% |
| condition-bundle | nexde MLX CUDA | 1.985 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 2.831 (3/3 · pinnx ×3) | 2.718 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 66.7 / 151.0 | 0.000714 / 0.000714 | 1.487% / 1.487% |
| condition-bundle | nexde PyTorch CUDA compiled | 4.543 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 4.671 (3/3 · pinnx ×3) | 6.410 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 140.9 / 151.0 | 0.000714 / 0.000714 | 1.487% / 1.487% |
| spherical-shell | nexde MLX CUDA | 1.231 (3/3 · mlx-jet-ad ×3) | 2.286 (3/3 · pinnx ×3) | 2.005 (3/3 · mlx-jet-ad ×3) | 83.5 / 203.5 | 0.0012 / 0.0012 | 0.638% / 0.638% |
| spherical-shell | nexde PyTorch CUDA compiled | 3.390 (3/3 · mlx-jet-ad ×3) | 2.573 (3/3 · pinnx ×3) | 7.356 (3/3 · mlx-jet-ad ×3) | 145.7 / 203.5 | 0.0012 / 0.0012 | 0.638% / 0.638% |
| inverse-field | nexde MLX CUDA | 1.669 (3/3 · mlx-jet-ad ×3) | 4.486 (3/3 · pinnx ×3) | 2.259 (3/3 · mlx-jet-ad ×3) | 33.6 / 58.7 | 0.00674 / 0.00674 | 0.862% / 0.862% |
| inverse-field | nexde PyTorch CUDA compiled | 3.995 (3/3 · mlx-jet-ad ×3) | 5.749 (3/3 · pinnx ×3) | 6.140 (3/3 · mlx-jet-ad ×3) | 138.1 / 58.7 | 0.00674 / 0.00674 | 0.862% / 0.862% |
| index1-dae | nexde MLX CUDA | 1.703 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.781 (3/3 · pinnx ×3) | 2.623 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 38.3 / 40.9 | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% |
| index1-dae | nexde PyTorch CUDA compiled | 3.789 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 3.617 (3/3 · pinnx ×3) | 6.682 (3/3 · mlx-jet-ad ×2, mlx-ad ×1) | 138.0 / 40.9 | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% |

Ratios include measured pairs that missed the accuracy gate. The loss, field error, and peak device memory use the paired control for the total clock. [Resolved Python environment](data/nexde-080-x86-64-environment.txt)

### CUDA cache and activation diagnosis

The driver cache was disabled in the 13-workload suite. MLX still used its regular kernel cache. A separate run of the 4,096-point heat workload gave each process an empty MLX kernel cache. All six pairs qualified. Under those conditions nexde used 63.2% less total time than MLX autodiff and 44.7% less than MLX jet autodiff. The two warm-time ratios were 0.664 and 0.699.  · [Cold-cache runner](cold_cuda_nexde.py)

With the regular MLX cache, a development A/B replaced the custom CUDA activation kernels with general MLX array operations. Against the installed kernel route, the array variant's total and warm ratios were 0.619 and 1.290 for 4,096-point Poisson and 0.788 and 1.661 for the clamped beam. The custom kernels shortened warm fitting in both cases. Their setup cost erased that saving on the total clock.

An early XLA probe ran on an RTX PRO 5000. It is retained as development evidence.

## Installed workflow and device checks

| Route | Dtype | Compilation requested | Passed | Outcome |
|---|---|---|---:|---|
| `cpu` | float64 | False | 23/23 | passed |
| `cpu` | float32 | False | 23/23 | passed |
| `cpu-xla` | float64 | True | 23/23 | passed |
| `cpu-xla` | float32 | True | 23/23 | passed |
| `metal` | float32 | True | 23/23 | passed |
| `metal` | float32 | False | 23/23 | passed |
| `mps` | float32 | False | 23/23 | passed |
| `cuda` | float32 | False | 23/23 | passed |
| `cuda` | float64 | False | 23/23 | passed |
| `cuda` | float32 | True | 7/14 | interface, mesh, moving, advanced_workflows, nonlocal_equations, bundle_resume, adaptive_resume |
| `cuda-mlx` | float32 | True | 23/23 | passed |
| `cuda-mlx` | float32 | False | 23/23 | passed |
