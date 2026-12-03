# GPU scalar readout pullback

A scalar final layer forms an outer product between the output adjoint and its readout weights during backpropagation. Two wheel experiments tested removing the wide intermediate from the tanh pullback or computing it by broadcasting. The released path was retained after the paired fresh-time replays. [Readout source](../../../src/nexde/jets.py)

## Custom-shader development screen

An alternative Metal and CUDA prototype loads the two outer-product factors directly into the tanh pullback kernel. This removes a full-width intermediate and a kernel launch. Its CUDA programs cover the common first-, second-, third- and fourth-order stencils. [Guarded shader patch](guarded.patch) · [Metal launch API](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)

The screen compared an unrestricted prototype with the installed 0.9.4.dev7 wheel over three development seeds and five workloads. All 30 pairs matched the final accuracy checks. The table shows the median paired warm-time change and the median peak device allocation of each arm. Negative percentages indicate less time with the fused path. [Metal runs](screen-metal.jsonl) · [CUDA runs](screen-cuda.jsonl) · [Unrestricted prototype patch](unrestricted.patch)

| Workload | Metal warm change | Metal MiB fused / dev7 | CUDA warm change | CUDA MiB fused / dev7 |
|---|---:|---:|---:|---:|
| Poisson, 8,192 points | −7.2% | 369.6 / 419.2 | −2.3% | 163.4 / 170.4 |
| Heat, 8,192 points | −4.6% | 327.2 / 370.1 | −0.6% | 133.3 / 146.0 |
| Clamped beam | −1.6% | 62.1 / 69.7 | −12.2% | 20.9 / 22.8 |
| Caputo | −5.5% | 57.6 / 58.3 | −6.2% | 25.1 / 27.4 |
| Inverse diffusion | −1.2% | 36.1 / 40.0 | +4.9% | 14.2 / 14.8 |

The CUDA inverse case motivated a cutoff of 196,608 float32 elements for the intermediate array, equivalent to 768 KiB. The frozen shader replay used that cutoff, the original scored seeds and the external controls for each workload. All 30 pairs matched accuracy against dev7. Metal fresh time increased on all five workloads, including 39.6% on Poisson and 110.8% on the beam. CUDA Caputo warm time increased by 9.9%. These results ruled out the custom shader as a default performance improvement. [Metal frozen shader replay](shader-metal-frozen.jsonl) · [CUDA frozen shader replay](shader-cuda-frozen.jsonl)

On CUDA inverse seed 80329, dev7 and the shader both finished 34.87 ppm from the physical coefficient. Compiled MLX autodiff reached 12.46 ppm and the pair missed the stricter accuracy gate. PINNx led warm time on all 15 frozen CUDA pairs. [Frozen CUDA records](shader-cuda-frozen.jsonl)

## Metal broadcast replays

The broadcast multiply matched dev7's initial gradient and final objective on all 15 frozen pairs in each replay. The first prototype showed fresh-time gains on heat and Caputo. A replay of the Metal-only wheel with the compiled controls reversed those gains. Two more runs alternated which candidate ran first, and a same-wheel run measured background timing variation. The table gives the median paired percentage change in fresh time. [Prototype patch](broadcast-prototype.patch) · [Metal-only patch](metal-broadcast.patch)

| Workload | Prototype | Metal-only with controls | First trial order | Reversed trial order | Same-wheel control |
|---|---:|---:|---:|---:|---:|
| Poisson, 8,192 points | −7.70% | +36.20% | +6.87% | +0.85% | +0.25% |
| Heat, 8,192 points | −16.01% | +30.36% | −0.08% | −1.51% | +0.06% |
| Clamped beam | +0.16% | +92.61% | +14.96% | +11.51% | +4.76% |
| Caputo | −17.78% | +25.42% | −0.65% | +3.22% | −0.01% |
| Inverse diffusion | −59.87% | +36.40% | −0.24% | +1.09% | +2.14% |

In the two order-controlled runs, median warm changes across workloads ranged from −2.79% to +0.70%. Most of the variation in fresh time came from the first measured block. MLX compiles on initial use, and Metal can reuse cached kernels across processes. These are fresh-process timings with the host's existing cache state. [MLX compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) · [MLX Metal cache](https://ml-explore.github.io/mlx/build/html/install.html)

Raw records include warm and fresh timing, matched loss, held-out validation, and memory. [Prototype](broadcast-prototype-metal.jsonl) · [Metal-only with controls](broadcast-metal-frozen.jsonl) · [First trial order](broadcast-order-forward.jsonl) · [Reversed trial order](broadcast-order-reverse.jsonl) · [Same-wheel control](metal-same-wheel.jsonl)

## Reproduce

Install the candidate and 0.9.4.dev7 wheels in separate environments with the pinned benchmark dependencies. The driver checks the installed wheel contents, launches arms in separate processes and uses the frozen float32 objective, 1,500-update Adam schedule and independent validation checks. [Benchmark protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

```sh
python benchmarks/experimental/gpu-readout/replay.py \
  --driver benchmarks/compare_nexde.py --device metal --frozen --controls \
  --release "$BASE_PYTHON" "$BASE_WHEEL" --candidate "$CANDIDATE_PYTHON" "$CANDIDATE_WHEEL"
```

For the shader experiment, apply `guarded.patch` to commit `ee2716d` and regenerate its additional PTX with `python benchmarks/build_cuda_activations.py /path/to/libnvrtc.so.12 src/nexde/data/cuda_jets --readout-only`. Build that candidate wheel and run the same replay. An NVIDIA run uses `--device cuda` and `CUDA_VISIBLE_DEVICES` set to one physical GPU UUID. Apply `unrestricted.patch` after `guarded.patch` to reproduce the development dispatch. Omit `--frozen` to run the development seeds.

For the broadcast runs, apply either broadcast patch to `ee2716d` and build its wheel. Repeat with and without `--reverse-order` and omit `--controls` for the order check. To run the same-wheel control, install the same release wheel in both environments. Earlier raw files use `fused` as the candidate label. [File checksums](SHA256SUMS)
