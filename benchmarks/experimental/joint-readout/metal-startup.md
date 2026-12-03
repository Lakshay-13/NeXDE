# Eager Metal on three small systems

The installed 0.9.4.dev11 wheel ran the oscillator, parameter bundle, and index-one DAE against its compiled Metal route and both independent MLX controls. Each arm used the same float32 equations, 1,500 Adam updates, and held-out tests. The development seeds were 98117, 98123, and 98129. All 36 fresh processes finished and all nine eager pairs qualified. [Driver](metal_startup.py) · [Raw timings, common losses, and accuracy](metal-startup.jsonl)

Eager execution brought oscillator time to target down from 1.276 to 0.858 times the fastest eligible reference. Its full fit took 1.637 times the reference's time. The bundle and DAE were slower to target with eager execution. The compiled route remains the default for general Metal fits.

Each cell gives the median time ratio against the fastest eligible control for that clock. Ratios below 1 favor NeXDE.

| Case | Eager fresh | Compiled fresh | Eager warm | Compiled warm | Eager target | Compiled target |
|---|---:|---:|---:|---:|---:|---:|
| Damped oscillator | 1.637 | 1.037 | 3.099 | 0.683 | 0.858 | 1.276 |
| Condition bundle | 2.244 | 0.804 | 3.905 | 0.658 | 1.153 | 0.915 |
| Index-one DAE | 2.107 | 0.724 | 2.871 | 0.612 | 1.551 | 0.860 |

```sh
python benchmarks/experimental/joint-readout/metal_startup.py --wheel "$WHEEL" > metal-startup.jsonl
python benchmarks/experimental/joint-readout/metal_startup.py --summary metal-startup.jsonl
```
