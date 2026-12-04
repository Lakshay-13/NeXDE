# Equal-update benchmark for an adaptive DeepONet

Each timed solver fits the same two-input Poisson operator for 1,500 observed full-batch Adam updates. Each seed supplies identical initial weights, activation scales, collocation points, precision, and rates. The tables report fresh time, warm fit time, time to the common held-out target, the final mean squared PDE loss, field error, and available peak memory. Qualification requires the same update count, a final loss that is lower or within 5% with a precision floor, and independent field checks over 19 unseen forcing profiles. [Frozen plan](PLAN.md) · [Cartesian contraction follow-up](CARTESIAN_PLAN.md)

The installed NeXDE dev50 wheel uses separate trunk and branch derivatives and expands their outputs to each collocation row during a multi-branch contraction. Dev51 combines the branch values once per sensor profile on a complete coordinate-by-sensor grid. Matrix multiplication forms the predicted derivatives, and its transpose reduces parameter adjoints back to each trunk or sensor sample. General point clouds use the existing rowwise calculation. [Implementation](../../../src/nexde/_operator.py) · [Derivative and adjoint tests](../../../tests/test_operator.py)

The released DeepXDE arm uses `MIONetCartesianProd` and PyTorch JVP. The compiled JAX and MLX controls also differentiate the trunk once per coordinate. Each backend uses the same nonlinearities and hard zero endpoints. The CPU panels use float64. Apple Metal and NVIDIA CUDA use float32. The CUDA fresh time includes compilation with empty per-process MLX PTX caches and the driver cache disabled. [DeepXDE's MIONet implementation](https://deepxde.readthedocs.io/en/v1.15.1/_modules/deepxde/nn/pytorch/mionet.html)

## Measured results

At 6,144 rows, all dev52 comparisons passed the three-seed loss and held-out checks. The best NeXDE route can differ between a fresh fit and a warm fit. The table uses paired changes against the fastest eligible independent control for each clock. Negative values indicate less time for NeXDE. [All timings and losses](RESULTS.md)

| Device | Fastest control | NeXDE fresh change | NeXDE warm change |
|---|---|---:|---:|
| Apple CPU | Compiled JAX | −38.7% native | +7.9% XLA |
| Linux CPU | Compiled JAX | −44.6% native | +9.0% XLA |
| Apple Metal | Compiled MLX | +11.1% | +5.8% |
| NVIDIA CUDA | Compiled JAX | +3.9% XLA | +18.0% XLA |

Against dev50, the new contraction cut warm CPU-XLA fit time by 62.6% on Apple and 66.2% on Linux. Warm CUDA-XLA time rose by 11.3%. Against DeepXDE on the large case, dev52 CUDA XLA used 72.2% less fresh time and 99.2% less warm time. The largest same-seed CUDA XLA loss difference against DeepXDE was 0.056%. [Per-solver losses and timing](RESULTS.md)

### Thin CUDA-XLA contraction screen

All 15 fresh processes completed 1,500 updates, and all 21 pairs passed the loss and field gates. At 6,144 rows, the rowwise arm used 15.5% less warm time and 8.6% less fresh time than the Cartesian arm. Against compiled JAX, its paired time was 4.2% lower fresh and 0.8% lower warm. The largest final-loss difference against JAX was 0.077%. The rowwise arm also used 32 MiB less median device memory than the Cartesian arm. [Frozen screen](CUDA_CONTRACTION_PLAN.md) · [Per-seed evidence](cuda-contraction.jsonl)

| CUDA-XLA arm | Fresh change vs Cartesian | Warm change vs Cartesian | Warm change vs JAX | Median final loss | Device MiB |
|---|---:|---:|---:|---:|---:|
| Cartesian | 0.0% | 0.0% | +17.6% | 0.000209577 | 160.5 |
| Rowwise | −8.6% | −15.5% | −0.8% | 0.000209577 | 128.6 |
| Forward reduction | −0.3% | −2.3% | +14.9% | 0.000209574 | 160.5 |
| Forward and transpose reduction | −5.3% | −13.0% | +2.4% | 0.000209574 | 160.5 |

### Installed dev53 confirmation

The dev53 wheel selects the rowwise contraction for float32 scalar multi-branch networks of rank four or below on CUDA XLA. At 6,144 rows it used 8.5% less fresh time and 12.8% less warm time than dev52, with a largest same-seed loss difference of 0.327%. Against compiled JAX it used 3.6% less fresh time and 2.1% more warm time. All six pairs passed the frozen loss and accuracy checks at 1,500 observed updates. [Confirmation plan](CUDA_CONFIRMATION_PLAN.md) · [Per-seed times and loss](cuda-confirmation.jsonl)

| CUDA-XLA solver | Fresh s | Warm s | Final loss | Held-out relative L2 | Device MiB |
|---|---:|---:|---:|---:|---:|
| NeXDE dev52 | 5.201 | 0.128 | 0.000209577 | 0.177% | 160.5 |
| NeXDE dev53 | 4.757 | 0.113 | 0.000209577 | 0.177% | 128.6 |
| Compiled JAX | 4.934 | 0.111 | 0.000209583 | 0.177% | 160.1 |

The 384-row problem missed the 2.5% independent target at seed 197. On Metal, the unguarded dev51 fit at seed 191 had a lower loss and increased the worst held-out profile error from 1.94% to 2.24%. That exceeded the paired error allowance. Dev52 uses the established float32 calculation below 1,024 rows and reproduced dev50's final loss and profile error at this seed. [Recovery criteria](PRECISION_PLAN.md) · [Dev51 Metal](dev51-apple-metal.jsonl) · [Dev52 Metal](dev52-apple-metal.jsonl)

The dev52 wheel passed 595 tests on Apple and 83 focused tests on Linux. The analytic example passed on all nine default device paths, with a worst held-out relative L2 below 0.447%. The NVIDIA PyTorch and XLA paths also passed in float64. Serial and two-worker runs matched predictions and losses on CPU, Apple Metal, CUDA MLX, and CUDA XLA. The package loaded the old `pinnrun` weights and resumed `pinnfit` and unscaled dev49 DeepONet checkpoints with identical predictions. The documented Cartesian solver example also ran after installing the source distribution. [Installed verification, package hashes, and route precision](installed.json)

The dev53 wheel passed the same nine-route analytic check. Its two-worker check had identical losses and a maximum prediction difference of `1.49e-8` on CUDA XLA. The other checked worker routes reproduced the serial predictions exactly. The installed `nexde-mcp` command served the shared fit schema and ran the packaged adaptive-operator example. [Dev53 wheel and source installation records](installed.json)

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

With the recorded dev52 wheel installed, run `python "$bench/screen_cuda.py" --wheel "$DEV52_WHEEL"` for the contraction screen. Run the confirmation from the dev53 environment with the two recorded wheels.

```sh
python "$bench/confirm_cuda.py" --wheel "$DEV53_WHEEL" \
    --previous-python "$DEV52_PYTHON" --previous-wheel "$DEV52_WHEEL"
(cd "$bench" && shasum -a 256 -c SHA256SUMS)
```
