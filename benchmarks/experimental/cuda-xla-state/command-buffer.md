# CUDA XLA Adam loop and command buffers

The RTX PRO 5000 Blackwell screen compared six workloads on the installed NeXDE 0.9.4.dev30 wheel. It fixed seed 108301, float32, the data and initialization, and 1,500 observed Adam updates for every solver. Every pair met the initial loss and gradient checks, the final common-loss tolerance, and the independent field and coefficient checks. Fresh time includes process startup, compilation, fitting, and validation. Warm time covers synchronized updates after the first 50. Time to target ends at the first qualifying independent check.

## Shared gradient-inspection buffer

The first replay ran 24 processes. It compared the installed loop, the earlier dynamic loop, a dynamic loop that returns the inspection gradient in an existing optimizer buffer, and a compiled JAX control that differentiates the parameter objective through the same coordinate-derivative math. The shared-buffer version used 21.4% less warm time and 1.4% more fresh time than stock XLA at the paired median. Against compiled JAX it used 9.3% less fresh time and 1.7% more warm time. [Trial times, losses, accuracy, and memory](compact-development.jsonl)

## Command-buffer screen

The second replay ran 36 processes. It applied the same per-executable XLA command-buffer options to the dynamic and stock NeXDE loops and to the independent compiled JAX loop. The JAX route with default compilation remained in the roster. The dynamic loop with command buffers used 34.0% less warm time and 1.7% less fresh time than stock NeXDE. Relative to the faster qualified JAX control for each clock, the paired medians were 14.4% less fresh time, 7.7% less warm time, and 14.7% less time to target. These are single-seed development results. Warm training remained slower on the beam and Caputo. The fresh and target clocks also had slight misses on the DAE.

Each time column is the candidate divided by the fastest qualified JAX control for that clock. Loss values are the common objective at update 1,500. The largest same-seed loss difference between the candidate and either JAX control was 2.05%. The records include absolute times, both JAX configurations, stock NeXDE, peak memory, and independent field and coefficient errors. [All 36 trial records](capture-development.jsonl)

| Workload | Fresh ratio | Warm ratio | Target ratio | NeXDE loss | JAX loss, default / command buffers |
|---|---:|---:|---:|---:|---:|
| 2D Poisson, 8,192 points | 0.751 | 0.725 | 0.753 | 0.0068037 | 0.0069230 / 0.0069230 |
| Heat, 4,096 points | 0.801 | 0.974 | 0.799 | 0.0030586 | 0.0030887 / 0.0030909 |
| Inverse diffusion | 0.880 | 0.871 | 0.880 | 0.0012369 | 0.0012121 / 0.0012121 |
| Clamped beam | 0.833 | 1.070 | 0.826 | 0.000012554 | 0.000012554 / 0.000012554 |
| Caputo fractional ODE | 0.936 | 1.237 | 0.925 | 0.000017009 | 0.000017009 / 0.000017009 |
| Index-one DAE | 1.010 | 0.850 | 1.005 | 0.00012433 | 0.00012433 / 0.00012433 |

The 13-workload confirmation completed 156 trials and qualified all 39 equal-update comparisons against the fastest JAX arm. The median improvement was 13.3% on the full budget and 9.2% on warm fitting. Both clocks missed the 15% suite gate. [Frozen confirmation and per-case results](confirmation.md)

## Endpoint-loss experiment

A follow-up returned the reported objective from the last update of each batch. Earlier updates supplied gradients to Adam. The float32 and float64 CPU-XLA checks gave identical weights, loss, and optimizer state at zero, one, 58, and 62 updates. The NVIDIA screen used seed 108307 and completed 30 trials with 1,500 observed updates per arm. All six cases met the final loss and held-out accuracy checks against both the earlier dynamic loop and compiled JAX. The largest final loss difference from the earlier loop was 1.22%, on inverse diffusion.

The endpoint-loss loop used 1.9% less warm time and 2.4% more fresh time than the earlier command-buffer loop. It used 10.5% less fresh time and 11.3% less warm time than the fastest eligible JAX control at the paired median. Beam and Caputo still took longer warm than compiled JAX. [All 30 trial records](tail-loss-development.jsonl)

Time ratios below use the earlier command-buffer loop as the denominator.

| Workload | Fresh ratio | Warm ratio | Endpoint-loss objective | Earlier-loop objective |
|---|---:|---:|---:|---:|
| 2D Poisson, 8,192 points | 1.127 | 0.989 | 0.008622474 | 0.008622474 |
| Heat, 4,096 points | 1.032 | 0.972 | 0.0038168223 | 0.0038168223 |
| Inverse diffusion | 1.043 | 1.001 | 0.001443841 | 0.0014264255 |
| Clamped beam | 1.017 | 1.008 | 0.000011910903 | 0.000011910903 |
| Caputo fractional ODE | 1.010 | 0.953 | 0.0000097286238 | 0.0000097286238 |
| Index-one DAE | 0.984 | 0.974 | 0.00021615828 | 0.00021615828 |

## Reproduce

Install the pinned dev30 wheel and the dependency versions from the data metadata. Choose one idle NVIDIA GPU by UUID. The development source patches reconstruct the exact runner for each historical screen on a disposable checkout. The runner records input hashes and verifies every method's completed update count. The frozen confirmation uses all 13 cases, the three original seeds, and both compiled JAX configurations. [Source](compact_probe.py) · [Checksums](compact.SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export PYTHONPATH=benchmarks
probe=benchmarks/experimental/cuda-xla-state
(cd "$probe" && shasum -a 256 -c compact.SHA256SUMS)
python "$probe/compact_probe.py" --wheel "$WHEEL" --confirm --frozen > confirmation.jsonl
python "$probe/score_confirmation.py" confirmation.jsonl --markdown
```

For the shared-buffer screen apply `development-source.patch` with `git apply --unidiff-zero` and run without the flags. For the command-buffer screen apply `capture-source.patch` to a separate copy and pass `--capture`. The change remains an experiment.

For the endpoint-loss screen, apply `tail-loss-source.patch` to a disposable copy, rename the patched runner to `tail_probe.py`, and pass `--capture`.
