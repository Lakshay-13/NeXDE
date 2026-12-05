# Equal-update speed and loss audit

The primary score pairs the same seed, data, model, precision, and optimizer budget. Fresh runs record `observed_updates` for each solver. Both observed counts must equal the budget and both fits must meet the independent field and coefficient checks. For each pair, NeXDE's final common loss may exceed the reference loss by at most the greater of 5% or the numerical floor of `1e-12` in float64 and `1e-8` in float32. The scorer applies these rules per pair before aggregating the times. Archived runs from before the count requirement remain reproducible from their recorded budget and final validation checkpoints. [Protocol](nexde-protocol.md) · [Scoring code](summarize_nexde.py)

The dev64 direct CPU replay qualified all 42 pairs against seven released libraries at exactly 1,500 observed Adam updates. NeXDE used less fresh and warm time in every pair. The largest absolute final-loss difference was 0.198%. [Per-library times, losses, and held-out errors](published-cpu-dev64-three-seed.md)

The dev64 representative Apple panels each qualified all 39 same-seed pairs at 1,500 updates. Apple CPU saved 39.0% fresh time and 18.0% warm time. Metal saved 34.6% fresh time and 37.9% warm time. Both panels cleared the 15% confidence gate on time to an independent target. [Per-workload results and slower cases](representative-dev64-apple.md)

The dev64 Linux CPU-XLA replay qualified all 39 same-seed pairs at 1,500 observed updates. It saved 24.2% fresh time, 24.0% warm fit time, and 23.8% time to target. All three 15% confidence gates passed. The original mixed Linux roster missed both fixed-update gates. [CPU-XLA timings and raw records](representative-dev64-linux-cpu-xla.md) · [Original Linux timings and misses](representative-dev64-linux-cpu.md)

The dev64 CUDA XLA replay completed 1,500 observed updates in all 273 processes. All 234 pair checks qualified, and the strongest-control panel saved 17.9% fresh time, 19.3% warm time, and 17.4% time to target. [Latest CUDA results and raw records](representative-dev64-cuda-xla.md)

The dev63 CUDA XLA replay passed all 312 fixed-budget loss and accuracy comparisons at 1,500 counted updates. The fastest-control panel saved 18.1% fresh time, 20.3% warm time, and 16.5% time to target, across 39 qualified pairs per clock. [Full CUDA roster and slower cases](representative-dev63-cuda-xla.md)

The dev61 shared-mesh replay qualified all 54 pairs at 1,500 observed Adam updates. The largest absolute relative final-loss difference was 0.321%. The moving 3D fit used 23.0–23.5% less total time than NeXDE on one logical CPU-XLA device. The 7,290-row 2D case trimmed total time on Linux by 18.3% against the fastest compiled JAX controls. Its target clock remained slower. [All timing clocks, losses, and memory](graph/temporal/DEVICE_SHARING_RESULTS.md)

The dev60 spectral mesh replay qualified all 60 same-seed pairs at 1,500 observed Adam updates. The largest absolute relative final-loss difference was 0.768%. The 3D fit cleared 15% on both CPU panels. Its accelerator gains stayed below 15%, and the 2D total-time comparison favored compiled controls on Metal and CUDA. [Every timing control, loss, and held-out error](graph/temporal/SPECTRAL_RESULTS.md)

The dev59 moving mesh replay ran 66 fits and qualified all 42 same-seed pairs at 1,500 observed Adam updates. The largest absolute relative final-loss difference was 0.000511%. Both CPU panels cleared 15% on the fixed-update clocks with CPU XLA. Metal and total CUDA time stayed below 15%, and compiled JAX won the 3D CUDA warm comparison. [Every timing control, loss, and held-out error](graph/temporal/MOVING_RESULTS.md)

The dev58 temporal CUDA replay qualified all 24 pairs at 1,500 observed Adam updates, including two compiled JAX controls and six public Python fit pairs. The public fit used 28.0–30.8% less fresh time than dev57. The largest absolute relative final-loss difference was 0.000472%. [CUDA timings, losses, and misses](graph/temporal/LOSS_RESULTS.md)

The dev57 temporal mesh comparison completed 48 fits at exactly 1,500 observed Adam updates. All 24 same-seed pairs passed held-out accuracy and final loss, with a maximum relative final-loss difference of 0.000371%. The 3D warm fit used at least 15% less median time on both CPUs and on Metal. The CUDA fits and 2D warm fits stayed below 15%. [Temporal mesh results](graph/temporal/RESULTS.md)

The dev56 equivariant mesh comparison ran 48 fits at exactly 1,500 observed Adam updates. All 24 same-seed pairs passed the final-loss and independent accuracy gates. The largest absolute relative final-loss difference was 0.000546%. The 3D CPU fits used at least 15% less median time on both fixed-update clocks. The results show the 2D, Metal, and CUDA timings and a supplemental Metal rerun. [Rotation-equivariant mesh results](graph/equivariance/RESULTS.md)

On the dev55 multiscale mesh replay, all 27 runs completed 600 observed Adam updates and all 18 pairs met the loss and accuracy gates. The largest same-seed final-loss difference was 0.000035%. The fresh-time savings exceeded 15% against compiled JAX on both CPU systems and NVIDIA CUDA. [XLA replay, including the warm CUDA miss](graph/multiscale/XLA_REPLAY_RESULTS.md)

On the dev54 multiscale mesh workload, every arm first reached the held-out target at update 120 and completed all 600 planned Adam updates. The largest same-seed final-loss difference across the 27 qualifying comparisons was 0.000050%. The warm clock measures the remaining work after the first 30-update block. [All four hardware panels](graph/multiscale/RESULTS.md)

The installed dev48 direct CPU replay qualified all 18 pairs against DeepXDE, NeuroDiffEq, and PINNx at 1,500 updates. Its one-versus-three logical CPU-XLA device check qualified all nine pairs with a largest final-loss difference of 0.0585%. The device timing table shows the gains on heat and the coupled oscillator and the slowdown on Caputo. [Released-library comparison](published-cpu-dev48-three-seed.md) · [Device sharing](xla-device-sharing-dev48.md)

The installed dev44 wheel compared seven released libraries on Poisson and heat at three matched seeds and 1,500 observed Adam updates. With the same initialization in each pair, it used less fresh and warm time in all 42 comparisons. Independent accuracy qualified in every pair, and the largest absolute final-loss difference was 0.198%. [Seven-library speed and loss tables by seed](published-cpu-dev44-three-seed.md) · [Original single-seed replay](published-cpu-dev44-counted.md)

The dev44 representative Apple CPU replay qualified all 39 same-seed pairs at 1,500 observed updates. Both fixed-budget timing gates passed at paired medians of 40.4% less fresh time and 17.5% less warm time. Field and coefficient checks passed and the largest absolute final-loss difference was 0.31%. [Dev44 CPU route, losses and per-workload results](representative-dev44-cpu.md)

The dev44 Metal replay also qualified all 39 same-seed pairs at 1,500 observed updates. It used 27.6% less fresh time and 36.4% less warm time. Its fixed-budget confidence gates passed, and its 0.85164 upper time-to-target ratio missed the 0.85 cutoff. [Dev44 Metal timings, losses and memory](representative-dev44-metal.md)

The installed dev46 Metal replay qualified all 39 pairs again. The one-sided 95% upper fresh and warm timing ratios were 0.72109 and 0.62976 at 1,500 observed updates. Its separate time-to-target bound was 0.82207. [Dev46 Metal timings, losses and memory](representative-dev46-metal.md)

The dev43 CUDA XLA replay qualified all 39 selected same-seed pairs at 1,500 updates. The measured median reductions were 17.6% fresh, 12.5% warm and 16.8% to the independent target. The supplemental beam replay completed the comparator roster. Fresh time and time to target passed the 15% confidence gate, while warm fitting missed. [Recovered CUDA controls and confidence scores](experimental/cuda-beam-control/README.md) · [Original loss values and timed-out runs](representative-dev43-cuda-xla.md)

The installed dev47 representative panels passed the fresh, warm and time-to-target 15% confidence gates on Apple CPU, Apple Metal, and NVIDIA CUDA XLA. Each panel qualified all 39 same-seed pairs at 1,500 observed updates. The dev47 direct CPU replay also qualified all 42 pairs against seven released libraries and retained the per-seed final losses. [Apple panels](representative-dev47-apple.md) · [Complete CUDA panel](representative-dev47-cuda-xla.md) · [All seven released-library comparisons](published-cpu-dev47-three-seed.md)

The dev42 representative Apple panels qualified all 39 same-seed pairs per device. Apple CPU used 36.9% less fresh time and 16.8% less warm time. Metal used 19.4% less fresh time and 36.5% less warm time. CPU fresh and Metal warm cleared the 15% confidence gate. The CPU warm and Metal fresh upper ratios were 0.85002749 and 0.85930580. [Full timings, losses, accuracy and memory](representative-dev42-counted.md)

At exactly 1,500 observed Adam updates and the published seed, the dev42 Apple CPU heat fit used 3.063 s warm versus 6.799 s for TorchPhysics in the shared NumPy 1.26 environment. The common final losses were 0.00451860830 and 0.00451861032. Both qualifying workloads are recorded alongside the eight comparisons with the prior NeXDE wheel. [Dev42 TorchPhysics replay](experimental/apple-cpu-blas/README.md#torchphysics-on-the-shared-numpy-126-environment)

The dev41 CUDA wheel used 11.9% less time through final validation and 10.8% less warm time against the fastest eligible external implementations in an eight-workload replay. Both sides completed 1,500 Adam updates and every selected pair passed the final-loss and held-out accuracy checks. The multi-seed suite gate remains open. [Installed CUDA measurements](experimental/cuda-xla-startup/README.md#installed-dev41-replay)

The dev40 Apple CPU replay compared seven released libraries on Poisson and heat at 1,500 observed Adam updates. Every pair met the loss and independent accuracy criteria and the greatest absolute final loss difference was 0.198%. [Fresh and warm speed against each library](published-cpu-dev40-counted.md)

The installed dev39 CUDA XLA replay completed 1,500 updates in all 32 trials. Against the fastest JAX control per clock, warm time fell 23.6% and total time through final validation rose 85.5% at the eight-case median. All eight same-seed pairs met the final-loss and independent accuracy checks. This diagnostic leaves the full CUDA gate open. [Times, losses, memory, and compiler diagnostics](experimental/cuda-xla-affine/README.md#installed-dev39-with-the-size-cutoff)

All 42 historical published-library pairs passed the loss and accuracy gates under the scheduled 1,500-update budget. The largest absolute relative difference in final common loss was 0.198%, in a Poisson pair. NeXDE used less fresh time against all seven tested libraries on both equations. TorchPhysics led one of the 14 warm comparisons, on the 4,096-point heat equation, by 0.2%. [Every library's times, losses, and errors](published-cpu-dev8.md)

The dev33 follow-up verified each optimizer's count on one seed against all seven libraries. All 14 pairs passed at 1,500 updates and the largest absolute final loss difference was 0.198%. The dev29 moving-domain replay counted each optimizer invocation and recorded accepted line-search steps separately. [Verified Adam counts and per-library losses](published-cpu-dev33-counted.md) · [Counted L-BFGS runs](moving-quadrature/README.md)

The dev33 representative replay recorded 1,500 completed Adam updates in all 483 trials. Apple CPU and Metal passed all 39 fixed-budget pairs and the 15% fresh-time gate. Metal also cleared the warm gate. CUDA qualified 38 of 39 fresh pairs. The remaining pair matched the loss and missed the paired coefficient check. [Counted results, per-case loss, and raw records](representative-dev33-counted.md)

The historical 13-workload dev12 replay has 39 loss- and accuracy-qualified pairs per platform at the same recorded optimizer budget. Each timing ratio is the median NeXDE time divided by the fastest eligible comparator time for that seed and clock. The 15% gate needs the one-sided 95% upper ratio to be at most 0.85.

| Device | Fresh ratio / upper | Warm ratio / upper | Target ratio / upper |
|---|---:|---:|---:|
| Apple CPU | **0.644 / 0.659** | 0.927 / 0.935 | **0.316 / 0.340** |
| Apple Metal | **0.659 / 0.706** | **0.613 / 0.627** | **0.787 / 0.789** |
| NVIDIA CUDA | **0.757 / 0.769** | 2.744 / 2.755 | 0.859 / 0.861 |

The current scorer gives the two staged inverse fits in dev12 a target-time result. Their 220-update budgets leave six of the 39 staged-policy pairs without an equal-update score on each device. CPU and CUDA warm fitting remain above the 15% goal in the original 1,500-update suite. [Representative raw data](data/representative-dev12/) · [Earlier staged experiment](representative-dev12.md)

The dev22 CUDA follow-up replayed both inverse problems using 1,500 Adam iterations and three paired seeds per problem. Eager NeXDE used 34.0% less fresh time than compiled JAX jet AD and took 22.32 times the warm fit time. Final common loss was within 0.34% for every eager pair. [CUDA inverse times and losses](experimental/cuda-affine-mse/eager-dev22-inverse-adam.md)

On the dev28 CUDA heat and inverse replay, both NeXDE routes and PINNx reported 1,500 completed updates. NeXDE MLX took 1.81 and 4.66 times PINNx’s warm fit time on heat and inverse diffusion respectively. The per-seed paired loss and independent field and coefficient gates passed on both cases against PINNx. [Installed wheel results](cuda-dev28/README.md)

The installed dev30 CUDA stencil replay records 1,500 optimizer updates on every arm. Across 12 same-seed pairs, the packaged stencils reduced warm time by 38.7% against the eager array route at identical loss. Compiled JAX led the warm clock, and its final losses were within 1.88% of the ordered CUDA route. [Installed stencil comparisons](experimental/eager-derivatives/cuda-installed.md)

The CUDA command-buffer experiment ran six workloads at the same 1,500 observed Adam updates and completed every loss and accuracy check. Warm time against the fastest compiled JAX control was 7.7% lower at the median, with misses on the beam and Caputo. [Times, final losses, and raw pairs](experimental/cuda-xla-state/command-buffer.md)

The frozen follow-up qualified all 39 equal-update pairs over 13 CUDA workloads. Relative to the fastest compiled JAX control, the experimental loop used 13.3% less total time and 9.2% less warm fit time. The beam, Caputo, and condition bundle lost the warm comparison. Its largest absolute same-seed final loss difference was 3.01%. [Full matrix, loss, and memory](experimental/cuda-xla-state/confirmation.md)

The four-workload autotuning replay also recorded 1,500 updates across all 56 runs. The fastest fresh NeXDE policy used 14.0% less total time than compiled JAX and 12.2% more warm time. The largest same-seed final loss difference was 1.36% across all 96 NeXDE–JAX pairs. [Autotuning trade-offs and final losses](experimental/cuda-xla-state/bounded-autotuning.md)

A CUDA Graph follow-up completed all 18 corrected first-layer trials at 1,500 updates. Fused coordinate processing used 11.0% less warm time at the paired median across three workloads and took 76.9% more fresh time than the quickest JAX configuration for that clock. Its final loss was within 1.74% of both JAX implementations on all three cases. [Per-case times, loss, accuracy, and first-attempt errors](experimental/cuda-graph-adam/README.md)

The installed exact-count CUDA XLA loop qualified on all eight dev34–dev35 pairs and used 19.5% less warm time. Its final losses were within 1.91% of the previous wheel. Compiled JAX led the median warm comparison, and untuned JAX led fresh time on all cases. [Installed timings, losses, and misses](experimental/cuda-counted-loop/README.md)

## Reproduce

```sh
python benchmarks/summarize_nexde.py --markdown benchmarks/data/published-dev33-counted/*.jsonl \
  benchmarks/data/representative-dev33-counted/*-counted.jsonl
python benchmarks/summarize_nexde.py --markdown benchmarks/data/published-dev8/*.jsonl \
  benchmarks/data/representative-dev12/cpu.jsonl benchmarks/data/representative-dev12/metal.jsonl \
  benchmarks/data/representative-dev12/cuda.jsonl
python benchmarks/compare_representative_schedules.py \
  --summary benchmarks/data/representative-dev12/cuda.jsonl --markdown
```
