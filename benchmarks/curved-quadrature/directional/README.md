# Directional refinement on curved domains

NeXDE 0.9.4.dev26 reuses the fine Gauss rule to determine which coordinate contributes most to the mapped residual variation. It projects the volume-weighted residual integrand after subtracting the current global mean. The equation whose estimated error uses the largest fraction of its tolerance determines the split. [Implementation](../../../src/nexde/adaptive_quadrature.py) · [Python API](../../../docs/python.md#refine-quadrature-during-training)

The controlled replay completed 297 fresh trials on an Apple M3 Max. CPU and CPU-XLA used float64, and Metal used float32. Each timing below divides the dev26 time through independent validation by a qualified control time and takes the median across three seeds. Accuracy gates use a separate physical-volume integral and analytic field and loss references. [Protocol and gates](../DIRECTIONAL_PROTOCOL.md) · [All timing, loss, and memory results](TIMINGS.md) · [CPU records](cpu.jsonl) · [CPU-XLA records](cpu-xla.jsonl) · [Metal records](metal.jsonl)

| Device | Workload | Against dev25, fixed work / target | Against fastest accurate fixed rule, fixed work / target |
|---|---|---:|---:|
| CPU | Radial peak | 0.902 / 0.982 | 1.006 / 1.018 |
| CPU | Angular peak | 0.905 / 0.971 | 1.034 / 1.010 |
| CPU-XLA | Radial peak | 0.941 / 0.983 | 1.077 / 1.078 |
| CPU-XLA | Angular peak | 0.954 / 0.984 | 1.111 / 1.085 |
| Metal | Radial peak | 0.752 / 0.917 | 0.710 / 1.037 |
| Metal | Angular peak | 0.867 / 0.919 | 1.082 / 1.054 |

All 36 adaptive annulus pairs passed their independent field and loss gates across the two clocks and three devices. Dev26 met the integration estimator's tolerance with 400 radial nodes and 450–475 angular nodes. Dev25 reached its 1,800-node cap each time. Median held-out loss rounded to `0.0362188` for the radial peak and `0.0350349` for the angular peak in both releases. For the angular fixed-work Metal fits, held-out field error rose from at most `8.16e-5` to `3.92e-4`, with an allowed error of `0.008`. [Accuracy and estimator hits](TIMINGS.md)

The Metal radial fit cleared the 15% time threshold against the best fixed rule at equal work. The fixed rule reached the target sooner. The other annulus cases were also slower than their best fixed control at the target. One Poisson seed in each device stopped after five updates and passed the field check. Its common loss was about `1.33e-7` against a `1e-7` gate in both releases, before the first adaptive refresh. Those pairs are excluded from the target-time ratios and remain in the records. [Every arm and miss](TIMINGS.md)

The initial replay had unequal Python bytecode caches and is preserved as a diagnostic. The controlled replay used an empty cache prefix for every child process. Device compilation, numerical setup, fitting, and validation contribute to validated time. [Initial replay and source](import-cache-mismatch.tar.gz) · [Checksums](SHA256SUMS)

The rebuilt wheel passed the curved examples on Apple CPU, CPU-XLA, Metal, and MPS. Two-worker CPU and Metal runs produced the same predictions as serial fits. A dev25 annulus checkpoint produced 79 bit-identical predictions and the original 1,800 quadrature points and weights before the next refresh. Continuing with dev26 reached the integration tolerance with 400 nodes. A second save and resume reproduced those points, weights, and predictions. [Installed routes](installed-routes.json) · [Resume verification](checkpoint.json)

## Reproduce

Install each wheel in its own environment with the dependency versions in the raw metadata. Use the candidate environment to launch the following replay. For NVIDIA, select one physical GPU with `CUDA_VISIBLE_DEVICES` and use `--device cuda-mlx`. [Wheel and device verification](verification.json)

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MLX_ENABLE_TF32=0 JAX_ENABLE_COMPILATION_CACHE=false
for route in cpu cpu-xla metal; do
  "$NEXDE_DEV26_PYTHON" benchmarks/compare_curved_refinement.py --device "$route" \
    --wheel "$NEXDE_DEV26_WHEEL" --baseline-python "$NEXDE_DEV25_PYTHON" \
    --baseline-wheel "$NEXDE_DEV25_WHEEL" > "$route.jsonl"
done
python benchmarks/summarize_curved_refinement.py cpu.jsonl cpu-xla.jsonl metal.jsonl
```
