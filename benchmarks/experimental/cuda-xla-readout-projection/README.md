# Fixed affine residuals before the scalar readout

An affine residual in a scalar output can be evaluated by applying the fixed derivative weights and local quadrature to the hidden features before multiplying by the final network weights. The new order yields the same analytic gradient and can reduce work in the forward and reverse passes. CPU-XLA checks compared the beam, Caputo ODE and condition bundle with autodiff in float32 and float64. The largest relative gradient error was 9.94 × 10⁻⁷ in float32 and 1.63 × 10⁻¹⁵ in float64. The same checks verified the third- and fourth-order tanh pullback. [Math verification](verify-math.log) · [Prototype](projection.py)

## Apple Metal

The pilot ran 28 processes at 1,500 observed updates. All 35 comparisons passed the same-seed loss and independent accuracy gates. The six projected pairs used 19.9% less warm time at the paired median. In the first beam pair, the projected arm took 0.919 s in its first block and the installed arm took 0.033 s. Its fresh fit was slower despite using 28.7% less warm time. Metal can cache compiled shaders across processes. The confirmation used fresh processes with the host's existing system cache. [Pilot records](metal.jsonl) · [MLX Metal compilation and cache](https://ml-explore.github.io/mlx/build/html/install.html)

All 156 representative processes completed 1,500 updates. The installed and projected arms qualified against the fastest independent Metal controls on all 39 same-seed pairs. Both arms cleared the three 15% confidence gates on this run. The projection activated on nine pairs and used 15.4% less fresh time, 22.2% less warm time, and 6.6% less time to target than the installed arm at the active-pair medians. The maximum absolute relative final-loss difference from the installed fit on those nine pairs was 1.95%. [Frozen confirmation](METAL_CONFIRMATION.md) · [Representative scores and per-case losses](metal-scores.json) · [Raw runs and memory](metal-confirmation.jsonl) · [Earlier time-to-target miss](../../representative-dev44-metal.md)

| Projected workload | Less fresh time vs dev45 | Less warm time | Less time to target |
|---|---:|---:|---:|
| Fourth-order clamped beam | 20.0% | 27.7% | 6.6% |
| Caputo fractional ODE | 15.0% | 22.2% | 5.3% |
| Condition bundle | 15.1% | 21.7% | 9.8% |

| Full Metal suite vs fastest eligible control | Median fresh ratio / upper | Median warm ratio / upper | Median target ratio / upper |
|---|---:|---:|---:|
| Installed dev45 | 0.677 / 0.679 | 0.626 / 0.630 | 0.758 / 0.763 |
| Dev45 with projection | 0.654 / 0.668 | 0.604 / 0.607 | 0.755 / 0.758 |

The installed dev46 wheel subsequently passed all three confidence gates through the normal benchmark entry point. [Installed wheel replay](../../representative-dev46-metal.md)

## NVIDIA CUDA

All 56 processes completed exactly 1,500 updates and every one of the 96 candidate-control comparisons passed. Combining projection with the direct tanh pullback cut beam fresh and warm time by 9.7% and 13.5% against installed dev45 at the paired median. It used 23.9% less fresh and 7.0% less warm time than the fastest qualifying compiled JAX arms. Projected Caputo fresh time increased by 25.8% to 44.6% compared with the installed route. The combined condition-bundle arm took longer to fit on both clocks at both seeds. The CUDA preview retains its existing route. [Per-case scores, losses and memory](cuda.jsonl) · [CUDA screening plan](PLAN.md)

## Reproduce

Install the dev45 wheel and dependency versions recorded for the device. Keep the current GPU and comparison settings in the metadata. Select the CUDA device by UUID and set the CUDA installation path for the Linux runs.

```sh
export PYTHONPATH=benchmarks:benchmarks/experimental/cuda-xla-state
probe=benchmarks/experimental/cuda-xla-readout-projection
python "$probe/verify_math.py"
python "$probe/metal.py" --wheel "$APPLE_DEV45_WHEEL" > metal.jsonl
python "$probe/metal_confirmation.py" --wheel "$APPLE_DEV45_WHEEL" > metal-confirmation.jsonl
python "$probe/score_metal.py" metal-confirmation.jsonl --markdown
python "$probe/replay.py" --wheel "$LINUX_DEV45_WHEEL" > cuda.jsonl
(cd "$probe" && shasum -a 256 -c SHA256SUMS)
```
