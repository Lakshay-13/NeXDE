# Diagonal mass adaptation for an inverse ODE

The fixed workload fits `D(u,x) = k` with an affine network and noisy observations. The observations tightly constrain the slope and intercept. The physical residual and prior leave the coefficient on a wider scale. The entire joint posterior is Gaussian and is derived directly from the weighted observation equations and priors. [Runnable problem](../../examples/bayesian_diagonal.json) · [Benchmark protocol](protocol.json)

Each pair uses the same installed wheel, exact likelihood, initial fitted model, random seed, warmup, draw budget, and target acceptance. The two settings use unit and adaptive diagonal inverse mass. Both use the same slice-based NUTS transition. The diagonal arm learns a metric during warmup and freezes it for kept draws. [Sampling API](../../docs/python.md#sample-a-bayesian-posterior) · [NeuralPDE's diagonal adaptor](https://docs.sciml.ai/NeuralPDE/stable/manual/bpinns/)

The scoring protocol fixes three seeds and exact tolerances for standardized posterior mean error, relative standard deviation error, and scaled parameter covariance error. The mean and scale gates include independent field queries. The total clock starts before each fresh Python worker and includes model fitting, sampler warmup, kept draws, and analytical validation. The sampling clock includes warmup. Mean trajectory steps counts gradient evaluations per kept draw. Only pairs that both pass the analytic checks enter pooled ratios.

## Installed dev23 results

All six paired fits met the analytic checks. The adaptive diagonal used **56.1% less median paired total time on Apple CPU** and **54.9% less on Apple Metal**. It used 70.5% and 69.6% fewer NUTS steps per kept draw at the median, respectively. This is a fixed-draw, matched-accuracy comparison against the unit-metric sampler from the same NeXDE wheel. [Per-seed timings, moment estimates, losses, and memory](../data/bayesian-mass-dev23/cpu-metal.jsonl)

| Device | Metric | Total s | Sampling s | Steps per draw | Final fit loss | Peak host RSS MiB | Peak MLX KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU float64 | Unit | 2.860 | 2.767 | 15.770 | 0.0005400 | 41.83 | — |
| CPU float64 | Adaptive diagonal | 1.363 | 1.269 | 5.003 | 0.0005400 | 41.75 | — |
| Metal float32 | Unit | 22.840 | 22.644 | 15.180 | 0.0005400 | 70.58 | 7.77 |
| Metal float32 | Adaptive diagonal | 10.048 | 9.867 | 4.620 | 0.0005400 | 70.98 | 6.12 |

The timing and memory table gives medians of the per-run measurements. The paired time ratios use the per-seed totals, so they can differ from a ratio of column medians. The error table gives the largest errors across the three seeds in each arm.

| Device | Metric | Standardized mean error | Relative standard deviation error | Scaled covariance error |
|---|---|---:|---:|---:|
| CPU | Unit | 0.1834 | 0.0780 | 0.1492 |
| CPU | Adaptive diagonal | 0.0321 | 0.0786 | 0.1324 |
| Metal | Unit | 0.1579 | 0.0379 | 0.0780 |
| Metal | Adaptive diagonal | 0.0621 | 0.0568 | 0.1178 |

The default unit metric reproduced the preceding wheel's HMC and NUTS draw arrays and diagnostics exactly on CPU, CPU XLA, Metal, and MPS. The separate `BNNODE` report covers released-library comparisons. [Wheel and CLI checks](../data/bayesian-mass-dev23/verification.json) · [Compatibility record](../data/bayesian-mass-dev23/identity-compatibility.json) · [NeuralPDE comparison](../bayesian-bnnode/README.md)

## Reproduce

```sh
python benchmarks/bayesian-mass/replay.py --wheel "$ABSOLUTE_WHEEL" > diagonal-mass.jsonl
```

The raw artifacts record the wheel and source hashes. [Data checksums](../data/bayesian-mass-dev23/SHA256SUMS)

Run `verify_identity.py` once using each installed interpreter and different `.npz` output paths. Compare arrays by key with `numpy.array_equal`. [Unit-metric compatibility script](verify_identity.py)
