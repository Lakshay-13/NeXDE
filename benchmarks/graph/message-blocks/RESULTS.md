# NeXDE 0.9.3.dev25 mesh replay

The installed replay ran 84 fits across two graph sizes on Apple CPU, Linux CPU, Apple Metal, and NVIDIA CUDA. CPU runs use all methods in the frozen graph roster. The accelerator runs compare with compiled MLX, the fastest eligible fresh-time control in the preceding full accelerator replay. [Protocol](PROTOCOL.md) · [Full previous accelerator results](../SCORES.md)

- **Linux CPU.** On 4,981 vertices the paired median fresh ratio was 0.654, with accuracy met on all three seeds. The installed wheel used 3.478 s fresh, 3.101 s warm, and 81.2 MiB peak RSS. Across seeds the strongest fresh-time controls were JAX and PINA. On the smaller mesh all three fits passed the independent field target, and all three missed the common-loss comparison with PINA.
- **Apple CPU.** Both sizes cleared the 15% fresh-time gate with accuracy met on all six pairs. On 4,981 vertices NeXDE reached the independent field target in 0.854 s versus 1.913 s for compiled JAX. JAX used 1.037 s of warm fit time versus 1.693 s for NeXDE.
- **Apple Metal.** All six pairs qualified for accuracy. The overall paired fresh ratio was 1.004 against compiled MLX. The larger fit took 0.865 s fresh, with a final held-out relative error of 9.576%.
- **NVIDIA CUDA.** All six pairs qualified for accuracy. The overall paired fresh ratio was 1.099 against compiled MLX. On the large mesh NeXDE took 1.417 s fresh versus 1.360 s for MLX.

Equal-size local Taylor solves are prepared in bounded batches. An interleaved development check against dev24 used identical neighbor lists and stencil weights on both CPU platforms. The scored fits use global residual weighting regardless of how the Linux CPU message passing is divided. [Per-seed scores, losses, memory, and raw files](SCORES.md)

```sh
python benchmarks/graph/summarize_graph.py benchmarks/graph/message-blocks
```
