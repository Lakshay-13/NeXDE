# NeXDE 0.9.3.dev24 CPU mesh replay

The native C++ stencil traverses each output's scheduled neighbors and accumulates the required derivatives and their transpose. The frozen discrete operator and its stencil weights stay the same. The separate development run reproduced the previous wheel's initial gradient signatures and final field errors for both mesh sizes on Apple and Linux CPU.

The score reran the two frozen screened-diffusion cases in 60 installed fits. Compiled JAX was the fastest eligible control by fresh time in all six Apple CPU pairs. The per-size median fresh ratios were 0.359 and 0.740, with six of six accuracy qualifications. The larger case reached the common field target in 0.981 s versus 2.184 s for JAX and used 109 MiB versus 362 MiB peak RSS. JAX took 1.064 s of warm fit time versus 1.718 s for NeXDE.

On Linux CPU the three small fits met their field-error targets and missed the paired common-loss gate against PINA. All three larger fits met the paired accuracy checks. Their median fresh ratio against PINA was 1.133. [All times, losses, memory and errors](SCORES.md) · [Frozen follow-up protocol](PROTOCOL.md)

- [Apple CPU development pairs](apple-development.jsonl) · [Linux CPU development pairs](linux-development.jsonl)
- [Earlier benchmark with Metal and CUDA](../SCORES.md) · [Exact original graph driver inputs](../frozen-inputs.tar.gz)

The same summary script scores this follow-up using its two CPU data files.

```sh
python benchmarks/graph/summarize_graph.py benchmarks/graph/cpu-stencils \
  --device 'Apple CPU' --device 'Linux CPU'
```
