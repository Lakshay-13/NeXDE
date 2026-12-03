# Tanh output-jet adjoint screen

The prototype takes the tanh adjoint from the computed activation derivatives. Its local linearization uses `1 - tanh(z)^2`, so the reverse sweep can evaluate the transpose from the output derivatives. This can reduce reads of preactivation arrays and changes the order of floating-point operations. [Prototype and stencil](probe.py)

The installed dev26 screen completed 90 fresh trials on an Apple M3 Max, with 1,500 Adam updates at float64 on CPU and float32 on Metal. Both development seeds on all ten case and device combinations passed the existing paired gradient and accuracy checks against the stock route. The largest initial relative gradient deviation was `1.16e-16` on CPU-XLA and `3.82e-8` on Metal. [Protocol](PROTOCOL.md) · [CPU raw trials](cpu.jsonl) · [Metal raw trials](metal.jsonl)

The first timing column divides the prototype clocks by those of the stock route. The second divides the stock route by its fastest eligible external control per seed and clock. Fresh, warm, and time-to-target ratios appear in that order. The final two columns show paired median independent losses and errors from stock and prototype.

| Device | Case | Prototype / stock, fresh · warm · target | Stock / best tested external, fresh · warm · target | Common loss, stock / prototype | Held-out L2, stock / prototype |
|---|---|---:|---:|---:|---:|
| CPU-XLA | Poisson 4,096 | 0.980 · 0.964 · 0.974 | 0.864 · 0.822 · 0.894 | 0.0309042 / 0.0308993 | 0.017325 / 0.017323 |
| CPU-XLA | Poisson 8,192 | 0.970 · 0.961 · 0.974 | 0.795 · 0.747 · 0.829 | 0.0308674 / 0.0308296 | 0.016239 / 0.016220 |
| CPU-XLA | Heat 8,192 | 1.015 · 1.023 · 1.007 | 0.854 · 0.826 · 0.886 | 0.00569164 / 0.00569164 | 0.013219 / 0.013219 |
| CPU-XLA | Clamped beam | 0.994 · 0.993 · 0.993 | 0.582 · 0.390 · 0.830 | 0.0000339487 / 0.0000339487 | 0.00088512 / 0.00088512 |
| CPU-XLA | Caputo | 0.997 · 0.987 · 1.000 | 1.020 · 0.905 · 1.063 | 0.0000132595 / 0.0000132595 | 0.0034502 / 0.0034502 |
| Metal | Caputo | 1.052 · 1.009 · 1.077 | 0.848 · 0.682 · 0.954 | 0.00000515651 / 0.00000515654 | 0.0021831 / 0.0021831 |
| Metal | Condition bundle | 1.006 · 0.998 · 1.009 | 0.790 · 0.626 · 0.877 | 0.000763285 / 0.000765187 | 0.014672 / 0.014688 |
| Metal | Clamped beam | 1.044 · 1.008 · 1.072 | 0.480 · 0.304 · 0.808 | 0.0000238671 / 0.0000238671 | 0.00066613 / 0.00066614 |
| Metal | Poisson 8,192 | 1.009 · 0.989 · 0.979 | 0.634 · 0.575 · 0.750 | 0.0175278 / 0.0173198 | 0.010362 / 0.010291 |
| Metal | Heat 8,192 | 1.017 · 0.993 · 1.046 | 0.719 · 0.660 · 0.818 | 0.00344584 / 0.00347349 | 0.0090545 / 0.0090894 |

The output-jet formulation had a small CPU-XLA warm gain on Poisson and no consistent Metal gain. Metal Caputo and the beam also took longer to reach their targets. The prototype remains a development experiment. In this screen, stock CPU-XLA passed the 15% warm threshold on both large Poisson workloads and large heat by the paired medians. On Metal, stock Caputo still missed the 15% time-to-target threshold. The two seeds provide a development comparison. [Complete pair records](cpu.jsonl) · [Metal controls and peak allocation](metal.jsonl)

## Reproduce

Use a clean environment with the recorded dev26 wheel and dependency versions. Set `NEXDE_WHEEL` to that wheel. The benchmark inputs in the raw records come from the dev26 source revision. [Source revision](https://github.com/Lakshay-13/NeXDE/tree/364f775324e3b8da12f5fa1ff0e598bd7eefaa11/benchmarks) · [Run and record checksums](SHA256SUMS)

```sh
export PYTHONPATH="$PWD/benchmarks"
export JAX_ENABLE_COMPILATION_CACHE=false
for route in cpu metal; do
  python benchmarks/experimental/tanh-output-adjoint/probe.py --device "$route" \
    --wheel "$NEXDE_WHEEL" > "tanh-output-$route.jsonl"
done
```
