# Equal-update benchmark for an adaptive DeepONet

Each timed solver fits the same two-input Poisson operator for 1,500 observed full-batch Adam updates. Each seed supplies identical initial weights, activation scales, collocation points, precision, and rates. The tables report fresh time, warm fit time, time to the common held-out target, the final mean squared PDE loss, field error, and available peak memory. Qualification requires the same update count, a final loss that is lower or within 5% with a precision floor, and independent field checks over 19 unseen forcing profiles. [Frozen plan](PLAN.md) · [Cartesian contraction follow-up](CARTESIAN_PLAN.md)

The installed NeXDE dev50 wheel uses separate trunk and branch derivatives and expands their outputs to each collocation row during a multi-branch contraction. Dev51 combines the branch values once per sensor profile on a complete coordinate-by-sensor grid. Matrix multiplication forms the predicted derivatives, and its transpose reduces parameter adjoints back to each trunk or sensor sample. General point clouds use the existing rowwise calculation. [Implementation](../../../src/nexde/_operator.py) · [Derivative and adjoint tests](../../../tests/test_operator.py)

The released DeepXDE arm uses `MIONetCartesianProd` and PyTorch JVP. The compiled JAX and MLX controls also differentiate the trunk once per coordinate. Each backend uses the same nonlinearities and hard zero endpoints. The CPU panels use float64. Apple Metal and NVIDIA CUDA use float32. The CUDA fresh time includes compilation with empty per-process MLX PTX caches and the driver cache disabled. [DeepXDE's MIONet implementation](https://deepxde.readthedocs.io/en/v1.15.1/_modules/deepxde/nn/pytorch/mionet.html)

## Measured results

At 6,144 rows on Apple CPU, dev52's native route used 38.7% less total time than compiled JAX. NeXDE XLA cut warm fit time by 62.6% compared with dev50 and used 7.9% more warm time than compiled JAX. The largest same-seed loss change between dev50 and dev52 on CPU-XLA was 0.015%. On Apple Metal, dev52 used 86.5% less total time than DeepXDE. Compiled MLX used less time on both clocks. Every large Apple case passed the three-seed loss and held-out accuracy checks. [All timings and losses](RESULTS.md)

The 384-row problem missed the 2.5% independent target at seed 197. On Metal, the unguarded dev51 fit at seed 191 had a lower loss and increased the worst held-out profile error from 1.94% to 2.24%. That exceeded the paired error allowance. Dev52 uses the established float32 calculation below 1,024 rows and reproduced dev50's final loss and profile error at this seed. [Recovery criteria](PRECISION_PLAN.md) · [Dev51 Metal](dev51-apple-metal.jsonl) · [Dev52 Metal](dev52-apple-metal.jsonl)

The dev52 wheel passed 595 tests on Apple and 83 focused tests on Linux. The package loaded the old `pinnrun` weights and resumed `pinnfit` and unscaled dev49 DeepONet checkpoints with identical predictions. The documented Cartesian solver example also ran after installing the source distribution. [Installed verification, package hashes, and route precision](installed.json)

## Reproduce

Install the named `nexde` wheel along with the platform dependencies and DeepXDE 1.15.1 listed in the raw metadata. Run from a fresh environment with the installed wheel on the import path. For NVIDIA, select one CUDA device. The runner verifies the wheel files before timing.

```sh
bench=benchmarks/experimental/adaptive-operator
python "$bench/compare.py" --device cpu --wheel "$NEXDE_WHEEL" > cpu.jsonl
python "$bench/summarize.py" cpu.jsonl
python "$bench/summarize.py" cpu.jsonl --against "$OLD_CPU_JSONL"
python "$bench/verify_routes.py" --routes cpu cpu-xla --repeat-routes cpu
```

Use `--device metal` on Apple silicon or `--device cuda` on Linux with NVIDIA. The installed functional check accepts the Python device routes individually, including `metal`, `mps`, `cuda`, `cuda-mlx`, and `cuda-xla`. It fits the published Poisson example and checks seeded process-worker predictions and final losses against a serial fit.
