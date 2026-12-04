# Reusing a compiled Metal gradient

The 40-process screen used the installed dev43 Apple wheel and exactly 1,500 observed Adam updates per arm. Every fixed-budget comparison passed the initial gradient, final common loss, field and coefficient checks. Sharing the compiled analytic gradient between inspection and training produced bitwise identical final losses and held-out field errors to the installed solver across all ten seed and workload pairs. [Frozen plan](PLAN.md) · [Raw output](screen.jsonl)

Sharing the gradient shortened the first fitting block by 72.4% at the paired median and made setup 4.2 times as long. Relative to the installed solver, the median fresh ratio was 0.996 and the median warm ratio was 1.021. The oscillator used 26.9% less fresh time and the condition bundle used 25.1% less. The inverse field used 18.8% more and the index-one DAE used 17.0% more. Against the fastest eligible independent controls, the variant used 20.7% less fresh time and 30.7% less warm time at the five-case paired median. The gradient-sharing variant remains a benchmark experiment.

The table gives independent medians in seconds. The changes above use same-seed timing ratios. The entries list installed NeXDE, shared-gradient NeXDE, compiled MLX autodiff and compiled MLX analytic-jet autodiff in order. Peak host RSS for the first two arms was 72.9 and 71.2 MiB. Peak Metal allocation was 78.0 and 71.1 MiB.

| Workload | Fresh s | Warm s | Final common loss |
|---|---:|---:|---:|
| Damped oscillator | 2.131 / 1.532 / 2.964 / 1.524 | 0.426 / 0.438 / 0.867 / 0.615 | 1.1619272e-4 / 1.1619272e-4 / 1.1619258e-4 / 1.1619264e-4 |
| Inverse field | 1.734 / 2.086 / 2.923 / 2.136 | 0.644 / 0.637 / 1.140 / 0.870 | 9.1835307e-3 / 9.1835307e-3 / 9.1835135e-3 / 9.1835372e-3 |
| Index-one DAE | 1.060 / 1.060 / 1.739 / 1.475 | 0.404 / 0.409 / 0.657 / 0.647 | 4.9099854e-5 / 4.9099854e-5 / 4.9099698e-5 / 4.9099748e-5 |
| Caputo equation | 0.832 / 0.824 / 1.548 / 1.761 | 0.307 / 0.321 / 0.463 / 0.623 | 3.6072556e-6 / 3.6072556e-6 / 3.6072779e-6 / 3.6072772e-6 |
| Condition bundle | 1.281 / 0.919 / 1.442 / 1.412 | 0.333 / 0.341 / 0.511 / 0.581 | 5.6058679e-4 / 5.6058679e-4 / 5.6201458e-4 / 5.5933362e-4 |

Run with the verified dev43 Apple wheel and the dependencies recorded in the output metadata. [Replay](replay.py) · [Checksums](SHA256SUMS)

```sh
python benchmarks/experimental/metal-shared-gradient/replay.py --wheel "$DEV43_WHEEL" > screen.jsonl
```
