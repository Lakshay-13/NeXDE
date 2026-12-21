# Development measurements

These runs preceded the release candidate. Each JSON file holds every recorded seed and route for that run. Quick probes omit Inductor. They use the shared host and are diagnostic measurements.

- [Initial Apple probe](probe.json), [after row normalization](probe2.json), [after the eager adjoint](probe3.json). At 4,096 rows the initial warm probability gradient ran at 0.66× the speed of eager PyTorch. This prompted the fused CPU kernels.
- The first installed build includes terminal softmax gradient fusion. See [Apple tensor timings](mac-first-tensors.json), [controls](mac-first-control.json), [startup](mac-first-startup.json), [devices](mac-first-apple.json) and [Xeon probe](linux-first-probe.json). The Xeon probe shared the host with device checks. The 4,096-row nonlinear and repeated-expression ratios were 0.45× and 0.15×. Profiling found large costs in float64 sine, cosine and general exponentiation.
- The second build reuses list slots, specializes powers and uses glibc vector math where available. [Apple tensor timings](mac-second-tensors.json) · [controls](mac-second-control.json) · [startup](mac-second-startup.json) · [devices](mac-second-apple.json) · [Xeon probe](linux-second-probe.json) · [Xeon matched run](linux-second-tensors.json) · [Linux startup](linux-second-startup.json) · [NVIDIA](linux-second-devices.json)
- The [release tables](../README.md) use a fresh build after correcting tensor equality in scalar Python branches. They use a new Inductor cache and all seeds.
