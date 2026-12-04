# Apple CPU warm fitting with Accelerate

The installed dev44 wheel now uses the lower native fusion threshold on supported Apple silicon. Its separate three-seed representative replay cleared both fixed-budget CPU timing gates. [Installed dev44 loss, accuracy, timings and memory](../../representative-dev44-cpu.md) · [Confirmation plan](CONFIRMATION.md)

All 49 fresh processes completed exactly 1,500 float64 Adam updates at seed 146131. Every pairing matched the common final loss and the independent field and coefficient accuracy checks. The two compiled JAX implementations use coordinate JVP and analytic jets. The fastest eligible control was selected separately for each clock. [Frozen workloads and controls](PLAN.md) · [Raw timings, losses, errors, and memory](warm.jsonl)

The installed native dev42 route used 38.4% less fresh time and 14.2% more warm time than the fastest eligible compiled control at the paired median. Lowering the threshold for the existing fused native kernels reduced warm time versus installed dev42 by 23.5% on 1D Poisson, 24.1% on inverse diffusion, and 6.7% at the seven-case median. Native final losses were identical on all seven cases. The changed threshold still trailed the fastest warm control on five workloads.

| NeXDE configuration | Pairs | Fresh ratio | Warm ratio | Time-to-target ratio | Peak host RSS |
|---|---:|---:|---:|---:|---:|
| Installed native CPU | 7/7 | 0.616 | 1.142 | 0.233 | 55.6 MiB |
| Lower native fusion threshold | 7/7 | 0.509 | 1.030 | 0.220 | 55.5 MiB |
| Installed CPU-XLA | 7/7 | 0.874 | 0.896 | 0.844 | 314.0 MiB |
| CPU-XLA fixed block | 7/7 | 0.932 | 0.904 | 0.916 | 328.2 MiB |
| CPU-XLA fixed block, unroll two | 7/7 | 0.938 | 0.904 | 0.940 | 340.2 MiB |

The installed CPU-XLA route was 24.3% faster warm and 45.5% slower fresh than the installed native CPU route at the median. Its largest relative final-loss difference versus the native route was below 0.000001%. The block experiments increased fresh time. JAX JVP peaked at 336.7 MiB host RSS and JAX analytic jets at 366.3 MiB. All experimental changes are confined to the runner.

Fresh and warm times below give installed native, lower native threshold, and fastest eligible JAX. Target and common loss give the lower native threshold and the respective selected JAX control. Each row uses the same seed and optimizer budget.

| Workload | Fresh s | Warm s | Target s | Final common loss |
|---|---:|---:|---:|---:|
| 1D Poisson | 1.105 / 0.864 / 1.881 | 0.984 / 0.753 / 0.861 | 0.188 / 1.106 | 0.00084964828 / 0.00084964828 |
| Inverse diffusion | 1.182 / 0.915 / 1.796 | 1.057 / 0.802 / 0.780 | 0.250 / 1.149 | 0.0015286934 / 0.0015286934 |
| Caputo ODE | 1.326 / 1.340 / 1.898 | 1.198 / 1.199 / 0.921 | 0.264 / 1.069 | 6.5940849e-6 / 6.5940849e-6 |
| Condition bundle | 1.216 / 1.238 / 1.976 | 1.093 / 1.113 / 0.943 | 0.620 / 1.452 | 0.0010445354 / 0.0010445354 |
| Spherical shell | 2.154 / 2.157 / 3.352 | 1.995 / 1.999 / 1.904 | 0.361 / 1.640 | 0.0023109925 / 0.0023109925 |
| Inverse field | 1.023 / 0.964 / 1.915 | 0.906 / 0.845 / 0.820 | 0.381 / 1.346 | 0.012816457 / 0.012816457 |
| Index-one DAE | 0.784 / 0.729 / 1.883 | 0.674 / 0.622 / 0.853 | 0.258 / 1.231 | 3.25715e-5 / 3.25715e-5 |

Run in a fresh environment with the dev42 Apple wheel, Accelerate-linked NumPy 2.4.6 and JAX/JAXLIB 0.10.2. The pilot is a single-seed screen. [Replay](replay.py) · [Representative criteria](../../equal-updates.md)

```sh
python benchmarks/experimental/apple-cpu-warm/replay.py --wheel "$DEV42_WHEEL" > warm.jsonl
```
