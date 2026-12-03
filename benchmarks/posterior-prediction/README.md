# Batched posterior field prediction

The 0.9.4.dev19 preview batches dense posterior draws on XLA and MLX. This replay compares it with the 0.9.4.dev17 wheel through the public `Posterior.predict` method. Both wheels receive the same predetermined draws and query points. The inverse ODE uses 1,440 draws at two points. The coupled field uses 520 draws at 128 points with two outputs. The benchmark checks chain, draw, point, and field order against an independent NumPy calculation. Every run matched the exact hard boundary value and the independent prediction within the frozen tolerance of `rtol=2e-5` and `atol=8e-7`. The largest observed absolute prediction error on any route was `4.17e-7`. [Replay driver](replay.py) · [Raw data and checksums](../data/posterior-prediction-dev19/SHA256SUMS)

Values are median paired dev19-to-dev17 ratios over three seeds. Fresh process time includes startup, model and sample preparation, four prediction calls, independent checks, and exit. Cold prediction is the first synchronized call. Warm prediction is the median of the next three synchronized calls in the same process. The replay measures prediction from existing samples. Each pair uses matching runtime versions and precision. [CPU-XLA](../data/posterior-prediction-dev19/cpu-xla.jsonl) · [Metal](../data/posterior-prediction-dev19/metal.jsonl) · [CUDA MLX](../data/posterior-prediction-dev19/cuda-mlx.jsonl) · [CUDA XLA](../data/posterior-prediction-dev19/cuda-xla.jsonl)

| Device | Workload | Qualified | Fresh process | Cold prediction | Warm prediction |
|---|---|---:|---:|---:|---:|
| Apple CPU-XLA | Inverse ODE | 3/3 | 0.820 | 0.453 | 0.452 |
| Apple CPU-XLA | Coupled field | 3/3 | 1.017 | 1.076 | 0.966 |
| Apple Metal | Inverse ODE | 3/3 | 0.183 | 0.281 | 0.013 |
| Apple Metal | Coupled field | 3/3 | 0.158 | 0.050 | 0.024 |
| NVIDIA CUDA MLX | Inverse ODE | 3/3 | 0.745 | 1.035 | 0.040 |
| NVIDIA CUDA MLX | Coupled field | 3/3 | 0.750 | 0.648 | 0.069 |
| NVIDIA CUDA XLA | Inverse ODE | 3/3 | 0.578 | 0.295 | 0.282 |
| NVIDIA CUDA XLA | Coupled field | 3/3 | 1.136 | 1.764 | 0.859 |

The raw records include per-run prediction error, host peak memory, allocator peaks where exposed, and wheel hashes. CUDA ran on an RTX PRO 5000 Blackwell with driver 580.95.05.

## Reusing the XLA prediction graph

The 0.9.4.dev20 replay compares installed dev20 and dev19 wheels on the same two workloads, three seeds, JAX 0.10.2, and precision. The compiled graph receives the query points and the bound hard-constraint coefficients as inputs. It evaluates the constraints with the network and handles the last partial draw batch using the same compiled shape. The regression test also changes the query points while preserving their shape. [Regression test](../../tests/test_posterior.py) · [Raw runs and wheel hashes](../data/posterior-prediction-dev20/)

All 12 pairs passed the same independent tolerance and exact boundary checks as dev19. The largest observed absolute error was `6.67e-16` on Apple CPU XLA in float64 and `3.32e-7` on NVIDIA CUDA XLA in float32. Fresh process, first call, and repeated-call columns give the paired median dev20-to-dev19 ratios. Peak host RSS gives dev19 / dev20 medians. The CUDA allocator reported 130.0 MiB for both wheels on the coupled field and 0.0 MiB for both on the inverse ODE.

| Device | Workload | Qualified | Fresh process | Cold prediction | Warm prediction | Peak host MiB |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU XLA | Inverse ODE | 3/3 | 0.873 | 0.916 | 0.029 | 179.3 / 179.7 |
| Apple CPU XLA | Coupled field | 3/3 | 0.659 | 0.745 | 0.057 | 258.5 / 257.3 |
| NVIDIA CUDA XLA | Inverse ODE | 3/3 | 0.793 | 0.588 | 0.045 | 722.5 / 716.1 |
| NVIDIA CUDA XLA | Coupled field | 3/3 | 0.584 | 0.514 | 0.019 | 1241.7 / 1154.6 |

The installed dev20 suites passed 419 tests on Apple silicon and 450 on Linux with a live CUDA device, with 93 and 62 skips respectively. The Linux test archive initially lacked a benchmark driver. Restoring it and rerunning the scorer tests passed all eight, including the three affected cases.

Fresh macOS and Linux environments installed their native wheels. Apple also installed from the source archive and passed four tool tests, including MCP stdio. The CLI verified its lowercase version and schemas and saved the coupled heat checkpoint. The coupled heat Python example also reached the independent error bound on both XLA routes, Metal, and CUDA MLX. Serial and two-worker predictions matched within `2.69e-7` on Apple and Linux CPU, Metal, and CUDA MLX. The `pinnrun` 0.1.6 weights and the `pinnfit` 0.6.0 optimizer checkpoint reproduced their original predictions exactly. [Tests, per-field errors, and distribution hashes](../data/posterior-prediction-dev20/verification.json)

## Reproduce

Install each wheel in an environment with matching Python and array runtime versions. On NVIDIA, select a single GPU via its UUID in `CUDA_VISIBLE_DEVICES` before running the replay.

```sh
PYTHONPATH=benchmarks python benchmarks/posterior-prediction/replay.py \
  --device "$ROUTE" --reference "$REF_PYTHON" "$REF_WHEEL" \
  --candidate "$NEW_PYTHON" "$NEW_WHEEL" > posterior-prediction.jsonl
```
