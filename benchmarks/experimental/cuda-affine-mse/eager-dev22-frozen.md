# NVIDIA cold-cache replay at matched updates

The installed dev22 replay on the RTX PRO 5000 Blackwell completed 471 scheduled processes. 465 returned results. Generic MLX autodiff timed out on the clamped beam on all three seeds in both launch modes. The expanded control pool includes compiled JAX on CUDA, MLX direct and graph launch modes, PINNx, and released DeepXDE and NeuroDiffEq where their adapters cover the workload. The scoring uses the completed update count and final common loss for each seed. [Full trials](eager-dev22-frozen.jsonl.gz) · [Strict scores](eager-dev22-frozen-score.json)

Fresh measures process startup through final validation. Warm measures synchronized training after each phase's first block. The ratios divide NeXDE time by the fastest eligible recorded control for each clock. The missing beam controls leave the frozen roster incomplete for the one-sided confidence criterion.

| NeXDE route | Fresh ratio and pairs | Warm ratio and pairs | Target ratio and pairs |
|---|---:|---:|---:|
| dev22 CUDA MLX eager | 0.719 · 33/39 | 14.234 · 33/39 | 0.609 · 39/39 |
| dev22 CUDA MLX compiled | 1.697 · 33/39 | 4.022 · 33/39 | 2.494 · 39/39 |
| dev22 CUDA XLA | 1.019 · 39/39 | 1.357 · 39/39 | 1.014 · 39/39 |
| dev21 CUDA MLX compiled | 1.679 · 33/39 | 4.073 · 33/39 | 2.482 · 39/39 |

The eager MLX route used 28.1% less fresh time across its 33 equal-update pairs. Its warm fitting took 14.23 times the fastest qualified control time across those pairs. The six eager inverse fits used 200 Adam updates followed by 20 readout updates and enter the time-to-target column. The CUDA XLA route completed the common 1,500 Adam updates on all 39 pairs. It used 1.9% more fresh time and 35.7% more warm time in this replay.

## Per-workload results

The CUDA XLA loss column gives its result and the warm control's final common loss. The raw trials retain loss, held-out field and coefficient error, allocation, and exact run timings for every arm.

| Workload | Eager MLX fresh | Eager MLX warm | Eager MLX target | CUDA XLA warm | CUDA XLA and control loss |
|---|---:|---:|---:|---:|---:|
| poisson1d | 0.762 | 19.534 | 0.770 | 1.366 | 0.0002456832 / 0.0002472277 |
| poisson2d-4096 | 0.719 | 13.623 | 0.731 | 1.141 | 0.0247887 / 0.02444024 |
| poisson2d-8192 | 0.754 | 9.334 | 0.710 | 0.886 | 0.02190346 / 0.02178675 |
| heat1d-4096 | 0.751 | 13.487 | 0.752 | 1.248 | 0.005275432 / 0.005256767 |
| heat1d-8192 | 0.766 | 9.515 | 0.763 | 0.968 | 0.00496933 / 0.004980016 |
| inverse-diffusion | — | — | 0.638 | 1.411 | 0.002664384 / 0.00266306 |
| damped-oscillator | 0.631 | 17.080 | 0.420 | 1.440 | 5.413813e-05 / 5.42724e-05 |
| clamped-beam | 0.766 | 42.903 | 0.340 | 1.802 | 4.265786e-05 / 4.265775e-05 |
| caputo | 0.587 | 18.288 | 0.390 | 1.891 | 4.253086e-06 / 4.253077e-06 |
| condition-bundle | 0.491 | 14.234 | 0.373 | 1.718 | 0.0007138541 / 0.000713854 |
| spherical-shell | 0.474 | 18.188 | 0.256 | 1.107 | 0.001202278 / 0.001202277 |
| inverse-field | — | — | 0.609 | 1.355 | 0.006737996 / 0.006737983 |
| index1-dae | 0.608 | 13.359 | 0.426 | 1.335 | 2.677778e-05 / 2.677771e-05 |

## Reproduce the score

The raw SHA-256 of the uncompressed JSONL is `7e1e0e4ed501fd5d898dabb0fb92cc5baf542b48fa8f01048038428850fd08eb`. The metadata at the start of the log identifies the installed wheels and the frozen runner inputs. [Frozen replay driver](replay_public_eager.py) · [Timing protocol](../../nexde-protocol.md)

```sh
gzip -dc benchmarks/experimental/cuda-affine-mse/eager-dev22-frozen.jsonl.gz > eager-dev22-frozen.jsonl
python benchmarks/experimental/cuda-affine-mse/replay_public_eager.py --summary eager-dev22-frozen.jsonl
```
