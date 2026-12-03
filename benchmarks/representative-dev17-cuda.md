# CUDA replay with both MLX launch policies

The NeXDE 0.9.4.dev17 replay ran 318 fresh processes on an NVIDIA RTX PRO 5000 Blackwell with driver 580.95.05, MLX 0.32.5, and PINNx 0.0.4. It kept the 13 workloads, three seeds, validation cadence, and accuracy tolerances from the frozen CUDA suite. The staged NeXDE policy pairs 200 Adam updates and 20 readout updates on the two inverse problems. The other workloads retain the frozen Adam schedule. [Accuracy and timing protocol](nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite) · [Replay driver](experimental/cuda-launch-policy/replay_launch.py)

The replay measures standard graph launches and direct launches for the two compiled MLX controls and the staged NeXDE policy. PINNx stays in each comparator pool. The extended pool allows either launch policy for each MLX control and selects the fastest eligible control independently for every workload, seed, and clock. All 39 primary pairs in each score qualified. Entries give the median candidate-to-control time ratio and the one-sided 95% upper ratio. Bold entries clear the 15% gate, which requires an upper ratio of at most 0.85.

| NeXDE launch | Control pool | Fresh total | Warm fit | Time to common target |
|---|---|---:|---:|---:|
| Default | Original launch settings | **0.678 / 0.692** | 2.481 / 2.563 | 0.850 / 0.868 |
| Default | Both MLX launch policies | **0.705 / 0.718** | 2.481 / 2.563 | 0.897 / 0.907 |
| Direct | Both MLX launch policies | **0.683 / 0.694** | 2.394 / 2.397 | 0.887 / 0.905 |

Against the extended pool, the direct-launch policy used 31.7% less fresh time across the historical staged workload mix and reached the common target 11.3% sooner. PINNx led all 39 warm comparisons. Direct-launch medians reached the target 29.8% sooner for Poisson at 8,192 points and 28.7% sooner for the clamped beam. Caputo reached it 1.8% sooner and inverse diffusion 1.5% sooner. The default-launch inverse diffusion fit reached the target 5.3% later than its fastest eligible control. [Current equal-update comparison](../README.md#representative-equal-update-benchmarks)

## Per-workload results

These tables use the extended control pool. Loss, final held-out field L2 error, and peak memory give NeXDE / the selected fresh-time control. The timing columns show which controls qualified on each clock. Peak device memory is the runtime allocator's reported peak.

### Default launch

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.807 (3/3 · mlx-ad-direct ×2, mlx-jet-ad-direct ×1) | 4.083 (3/3 · pinnx ×3) | 0.897 (3/3 · mlx-jet-ad-direct ×3) | 0.000243 / 0.000244 | 0.005% / 0.005% | 920.6 / 972.7 | 18.4 / 18.4 |
| poisson2d-4096 | nexde | 0.654 (3/3 · mlx-jet-ad ×3) | 1.464 (3/3 · pinnx ×3) | 0.758 (3/3 · mlx-jet-ad ×2, mlx-jet-ad-direct ×1) | 0.0247 / 0.0248 | 1.128% / 1.129% | 938.1 / 965.3 | 90.9 / 194.9 |
| poisson2d-8192 | nexde | 0.610 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.129 (3/3 · pinnx ×3) | 0.695 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.0217 / 0.0217 | 1.279% / 1.277% | 931.8 / 984.1 | 164.9 / 989.7 |
| heat1d-4096 | nexde | 0.718 (3/3 · mlx-ad-direct ×3) | 1.958 (3/3 · pinnx ×3) | 0.858 (3/3 · mlx-jet-ad-direct ×3) | 0.00531 / 0.00527 | 1.145% / 1.144% | 958.2 / 1003.0 | 75.6 / 73.9 |
| heat1d-8192 | nexde | 0.692 (3/3 · mlx-ad-direct ×1, mlx-jet-ad ×2) | 2.454 (3/3 · pinnx ×3) | 0.824 (3/3 · mlx-jet-ad ×3) | 0.00497 / 0.00498 | 1.158% / 1.158% | 958.7 / 968.6 | 145.8 / 588.7 |
| inverse-diffusion | nexde-readout | 0.595 (3/3 · mlx-ad-direct ×3) | 2.217 (3/3 · pinnx ×3) | 1.053 (3/3 · mlx-ad ×1, mlx-ad-direct ×1, mlx-jet-ad-direct ×1) | 4.78e-09 / 0.00269 | 0.001% / 0.123% | 1229.9 / 982.6 | 13.0 / 14.4 |
| damped-oscillator | nexde | 0.887 (3/3 · mlx-jet-ad-direct ×3) | 4.460 (3/3 · pinnx ×3) | 0.970 (3/3 · mlx-jet-ad ×1, mlx-jet-ad-direct ×2) | 5.43e-05 / 5.42e-05 | 0.102% / 0.102% | 921.7 / 890.4 | 11.3 / 16.7 |
| clamped-beam | nexde | 0.502 (3/3 · mlx-jet-ad-direct ×3) | 2.831 (3/3 · pinnx ×3) | 0.753 (3/3 · mlx-jet-ad-direct ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 958.1 / 1011.0 | 22.9 / 54.0 |
| caputo | nexde | 0.928 (3/3 · mlx-ad-direct ×3) | 2.789 (3/3 · pinnx ×3) | 0.955 (3/3 · mlx-ad-direct ×2, mlx-jet-ad-direct ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 939.6 / 933.5 | 27.4 / 23.0 |
| condition-bundle | nexde | 0.826 (3/3 · mlx-jet-ad-direct ×3) | 2.563 (3/3 · pinnx ×3) | 0.895 (3/3 · mlx-jet-ad ×1, mlx-jet-ad-direct ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 916.4 / 904.3 | 28.1 / 34.4 |
| spherical-shell | nexde | 0.708 (3/3 · mlx-jet-ad-direct ×3) | 2.468 (3/3 · pinnx ×3) | 0.890 (3/3 · mlx-jet-ad-direct ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1035.2 / 1002.5 | 21.2 / 60.3 |
| inverse-field | nexde-readout | 0.592 (3/3 · mlx-jet-ad-direct ×3) | 1.717 (3/3 · pinnx ×3) | 1.001 (3/3 · mlx-jet-ad-direct ×3) | 2.75e-13 / 0.00674 | 0.000% / 0.862% | 1233.5 / 1087.6 | 19.7 / 13.0 |
| index1-dae | nexde | 0.843 (3/3 · mlx-ad-direct ×1, mlx-jet-ad-direct ×2) | 4.965 (3/3 · pinnx ×3) | 0.955 (3/3 · mlx-jet-ad ×1, mlx-jet-ad-direct ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1090.3 / 1068.4 | 11.5 / 15.9 |

### Direct launch

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde-direct | 0.757 (3/3 · mlx-ad-direct ×2, mlx-jet-ad-direct ×1) | 3.855 (3/3 · pinnx ×3) | 0.887 (3/3 · mlx-jet-ad-direct ×3) | 0.000243 / 0.000244 | 0.005% / 0.005% | 909.5 / 972.7 | 17.1 / 18.4 |
| poisson2d-4096 | nexde-direct | 0.632 (3/3 · mlx-jet-ad ×3) | 1.388 (3/3 · pinnx ×3) | 0.772 (3/3 · mlx-jet-ad ×2, mlx-jet-ad-direct ×1) | 0.0247 / 0.0248 | 1.128% / 1.129% | 921.9 / 965.3 | 90.5 / 194.9 |
| poisson2d-8192 | nexde-direct | 0.614 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 2.060 (3/3 · pinnx ×3) | 0.702 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.0217 / 0.0217 | 1.279% / 1.277% | 921.2 / 984.1 | 218.4 / 989.7 |
| heat1d-4096 | nexde-direct | 0.724 (3/3 · mlx-ad-direct ×3) | 1.862 (3/3 · pinnx ×3) | 0.905 (3/3 · mlx-jet-ad-direct ×3) | 0.00531 / 0.00527 | 1.145% / 1.144% | 944.8 / 1003.0 | 70.4 / 73.9 |
| heat1d-8192 | nexde-direct | 0.683 (3/3 · mlx-ad-direct ×1, mlx-jet-ad ×2) | 2.397 (3/3 · pinnx ×3) | 0.824 (3/3 · mlx-jet-ad ×3) | 0.00497 / 0.00498 | 1.158% / 1.158% | 943.8 / 968.6 | 180.2 / 588.7 |
| inverse-diffusion | nexde-readout-direct | 0.587 (3/3 · mlx-ad-direct ×3) | 1.960 (3/3 · pinnx ×3) | 0.985 (3/3 · mlx-ad ×1, mlx-ad-direct ×1, mlx-jet-ad-direct ×1) | 4.78e-09 / 0.00269 | 0.001% / 0.123% | 1191.0 / 982.6 | 12.1 / 14.4 |
| damped-oscillator | nexde-direct | 0.867 (3/3 · mlx-jet-ad-direct ×3) | 4.203 (3/3 · pinnx ×3) | 0.979 (3/3 · mlx-jet-ad ×1, mlx-jet-ad-direct ×2) | 5.43e-05 / 5.42e-05 | 0.102% / 0.102% | 910.5 / 890.4 | 10.9 / 16.7 |
| clamped-beam | nexde-direct | 0.478 (3/3 · mlx-jet-ad-direct ×3) | 2.583 (3/3 · pinnx ×3) | 0.713 (3/3 · mlx-jet-ad-direct ×3) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 943.4 / 1011.0 | 22.8 / 54.0 |
| caputo | nexde-direct | 0.924 (3/3 · mlx-ad-direct ×3) | 2.680 (3/3 · pinnx ×3) | 0.982 (3/3 · mlx-ad-direct ×2, mlx-jet-ad-direct ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 931.9 / 933.5 | 22.6 / 23.0 |
| condition-bundle | nexde-direct | 0.784 (3/3 · mlx-jet-ad-direct ×3) | 2.297 (3/3 · pinnx ×3) | 0.864 (3/3 · mlx-jet-ad ×1, mlx-jet-ad-direct ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 907.5 / 904.3 | 24.4 / 34.4 |
| spherical-shell | nexde-direct | 0.677 (3/3 · mlx-jet-ad-direct ×3) | 2.394 (3/3 · pinnx ×3) | 0.811 (3/3 · mlx-jet-ad-direct ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 1009.6 / 1002.5 | 21.3 / 60.3 |
| inverse-field | nexde-readout-direct | 0.573 (3/3 · mlx-jet-ad-direct ×3) | 1.592 (3/3 · pinnx ×3) | 0.968 (3/3 · mlx-jet-ad-direct ×3) | 2.75e-13 / 0.00674 | 0.000% / 0.862% | 1175.5 / 1087.6 | 22.5 / 13.0 |
| index1-dae | nexde-direct | 0.813 (3/3 · mlx-ad-direct ×1, mlx-jet-ad-direct ×2) | 4.596 (3/3 · pinnx ×3) | 0.935 (3/3 · mlx-jet-ad ×1, mlx-jet-ad-direct ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1078.5 / 1068.4 | 11.5 / 15.9 |

## Reproduce the replay

Use the installed dev17 Linux wheel with SHA-256 `65bf6923de4ebd806e804760867382fb7fbbe9ae494e96c5db598731ae6dc036`, one visible Blackwell GPU, and the runtime versions in the first record. The scorer regenerates the complete per-method tables from the raw JSON Lines. [Raw replay](data/representative-dev17-cuda/cuda.jsonl) · [Data checksum](data/representative-dev17-cuda/SHA256SUMS) · [Run and scoring commands](experimental/cuda-launch-policy/README.md#reproduce)
