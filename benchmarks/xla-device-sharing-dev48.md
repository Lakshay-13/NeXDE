# One fit on three logical XLA devices

The installed NeXDE 0.9.4.dev48 macOS wheel used the same initialization, full batch, float64 arithmetic, and Adam schedule on one and three logical XLA devices on an Apple M3 Max. All 18 fits completed 1,500 observed updates across three equations and three seeds. All nine pairs met the initial objective and gradient, final common loss, and independent held-out accuracy criteria. The largest absolute same-seed final loss difference was 0.0585%, on the heat equation. [Frozen protocol](PROTOCOL.md#single-model-xla-device-sharing) · [Raw runs and pair scores](data/collocation-dev48/apple-cpu-replicas.jsonl)

Each cell with two values shows the three-device median followed by the one-device median. Time changes use the median of the same-seed ratios. Fresh time includes process startup, setup, compilation, fitting, and validation. Warm time sums synchronized fitting blocks after the first block.

| Workload | Fresh s | Warm s | Fresh / warm time change | Time to target change | Final common loss | Held-out L2 | Peak host MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heat, 4,096 points | 2.719 / 2.767 | 1.477 / 1.611 | −1.7% / −8.4% | +3.6% | 0.00300867147 / 0.00300867151 | 0.8975% / 0.8975% | 345.2 / 329.7 |
| Coupled damped oscillator | 1.654 / 1.829 | 0.548 / 0.739 | −9.5% / −25.8% | −0.7% | 0.000326489570 / 0.000326489570 | 0.3138% / 0.3138% | 308.3 / 304.8 |
| Caputo fractional equation | 2.036 / 1.964 | 0.867 / 0.823 | +3.7% / +5.3% | +3.2% | 0.00000912475 / 0.00000912475 | 0.3060% / 0.3060% | 312.4 / 315.0 |

These timings describe one host CPU and its logical XLA mesh. The Linux wheel passed an analytic fit on the assigned NVIDIA GPU and rejected a request for a second device under the same visibility mask. Physical multi-GPU correctness and scaling need a run with two available NVIDIA devices. [Installed verification](data/collocation-dev48/verification.json) · [CUDA launch procedure](PROTOCOL.md#single-model-xla-device-sharing)
