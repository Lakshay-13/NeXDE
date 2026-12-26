# NeXDE benchmarks

[0.15.0 native training study](native-015/README.md) · [Full time, memory and accuracy tables](native-015/RESULTS.md) · [Isolated execution comparison](native-015/ABLATION_RESULTS.md)

## Earlier benchmark records

The installed dev64 Apple CPU and Metal panels cleared all three 15% timing gates, with 39 qualified same-seed pairs per device at 1,500 observed updates. The report includes the native CPU losses against compiled JAX and the slower Metal oscillator and target-time cases. [Both devices, fixed-update clocks, losses, and memory](representative-dev64-apple.md)

The dev64 Linux CPU replay qualified all 39 comparisons at 1,500 updates. It took 41.0% less time to the held-out target, 2.4% more fresh time, and 2.21 times as long in warm fitting against the selected controls. CPU-XLA used 23.3–29.4% less warm time than compiled JAX on the four large PDEs. [Linux CPU timings, losses, and raw runs](representative-dev64-linux-cpu.md)

The independent Linux CPU-XLA replay used the compiled route for all 13 workloads and qualified 39/39 fresh comparisons at the same 1,500 updates. It cleared all three 15% timing gates. [Linux CPU-XLA results and reproducible inputs](representative-dev64-linux-cpu-xla.md)

The installed dev64 NVIDIA CUDA XLA replay completed 273 processes, and all 234 fixed-update pairs met the loss and accuracy rules at 1,500 updates. The fastest-control panel cleared all three gates with 17.9% less fresh time, 19.3% less warm time, and 17.4% less time to target. [Latest timings, final losses, and slower cases](representative-dev64-cuda-xla.md)

The dev63 NVIDIA CUDA XLA replay ran 351 fresh processes. All 312 same-seed pairs passed the loss and independent accuracy checks at 1,500 updates. Against the fastest eligible independent controls, the representative suite saved 18.1% fresh time, 20.3% warm time, and 16.5% time to target. All three confidence gates passed. [Complete CUDA roster, losses, and per-case misses](representative-dev63-cuda-xla.md)

The installed dev64 Metal Fourier replay qualified all 24 pairs at 1,500 observed updates. Compared with compiled MLX, warm time fell 22.9% at 4,096 rows and 14.3% at 9,216 rows. At 16,384 rows dev64 used 10.1% more warm time and 7.1% less total time. The same wheel cut median process time for a bare import from 84.3 ms to 18.5 ms. [Fourier losses, hardware, and import timings](fourier-decoder/AFFINE_BASIS_RESULTS.md)

The dev64 build-only workflow verified the source distribution and native wheels on Linux x86-64 and ARM64, macOS Apple silicon and Intel, and Windows x86-64. The separate Windows Ray workflow passed two-worker fits and callback imports. [Distribution checks](https://github.com/Lakshay-13/NeXDE/actions/runs/47467934740) · [Windows Ray checks](https://github.com/Lakshay-13/NeXDE/actions/runs/47463909821)

The installed dev63 Fourier replay qualified 180 same-seed pairs at 1,500 observed updates. At 9,216 rows, shared CPU warm fitting used 28.6% less time on Apple and 34.0% less on Linux than compiled JAX. CUDA XLA used 56.4–57.7% less warm time. The large Metal warm fit took 25.6% longer than compiled MLX. [Timings, final losses, and verification](fourier-decoder/LINEAR_TRUNK_RESULTS.md)

The dev63 representative Apple CPU replay cleared all three 15% confidence gates across 39 qualified pairs. It used 39.3% less total time, 17.6% less warm time, and 69.6% less time to the independent target. The Metal replay cleared both fixed-budget gates with 30.9% less total time and 38.1% less warm time. Metal's time-to-target upper ratio was 0.859 against the 0.85 gate. [Apple CPU timings and losses](representative-dev63-cpu.md) · [Apple Metal timings and losses](representative-dev63-metal.md)

The dev64 direct replay measured DeepXDE, NeuroDiffEq, PINA, TorchPhysics, PhysicsNeMo, PINNx, and NeuralPDE.jl on two CPU PDEs. NeXDE used less total and warm time in all 42 same-seed pairs at 1,500 observed Adam updates. The largest absolute final-loss difference was 0.198%. [Every library's times, losses, and held-out errors](published-cpu-dev64-three-seed.md) · [Earlier dev62 replay](published-cpu-dev62-three-seed.md)

The installed 0.9.4 CPU L-BFGS comparison includes all seven released libraries and compiled JAX references. At 150 accepted steps, the heat runs reached the common loss and held-out targets, and the Poisson runs missed the loss cap. At 600 accepted steps, all 39 Python Poisson runs reached the original targets. The report includes optimizer evaluation counts, per-seed quality gates and the native warm-time miss against compiled JAX on heat. [L-BFGS benchmark and reproduction](cpu-lbfgs-workshop.md)

The dev62 representative Apple replay qualified all 39 selected pairs on each device. Apple CPU cleared all three 15% gates. Apple Metal used 38.0% less warm time and missed the total-time and time-to-target gates. [Thirteen workloads, all timing clocks, final loss, and memory](representative-dev62-apple.md)

The dev62 Fourier replay completed 141 fits and qualified 147 paired comparisons at 1,500 observed Adam updates. On the 9,216-row case, warm fitting across two logical CPU devices used 19.5% less time on Apple and 45.5% less on Linux than one native device. The report includes the larger CPU and Metal warm-fit misses and every CUDA comparison. [Device timings, final losses, and memory](fourier-decoder/DEVICE_SHARING_RESULTS.md)

The dev61 shared-mesh replay completed 72 fits and qualified all 54 pairs at 1,500 observed Adam updates. Across two logical CPU-XLA devices, moving 3D total time fell 23.0–23.5% from the single-device NeXDE fit. The reports retain the smaller 2D gains and the longer 2D times to target. [Compiled controls, final losses, and all timing clocks](graph/temporal/DEVICE_SHARING_RESULTS.md)

The installed dev60 spectral mesh replay completed 78 fits and qualified all 60 same-seed pairs at exactly 1,500 Adam updates. The 3D moving case used 60.5% less total time on Apple CPU and 33.3% less on Linux CPU. The 2D case took longer end to end on Metal and CUDA. [Every method's timing, loss, held-out error, and memory](graph/temporal/SPECTRAL_RESULTS.md)

The installed dev59 moving mesh replay qualified 42 same-seed pairs at exactly 1,500 Adam updates. CPU total time fell 21.1–62.0% against compiled JAX. CUDA saved 26.7% warm time in 2D and used 6.7% more in 3D. The tables retain the Metal and NumPy timings, all final losses, and every field check. [Moving mesh results](graph/temporal/MOVING_RESULTS.md)

The installed dev58 temporal CUDA replay completed 36 fits at exactly 1,500 Adam updates. All 24 pairs passed the final-loss and independent accuracy checks. Reusing compiled Adam to read the objective cut total public Python fit time by 28.0–30.8% from dev57. The timing reductions against the fastest JAX controls remained below 15%. [Both controls, warm and total timing, loss, and memory](graph/temporal/LOSS_RESULTS.md)

The installed dev57 temporal mesh comparison qualified all 24 same-seed pairs at exactly 1,500 Adam updates. The 3D fit used 46.7% less total time on Apple CPU and 24.0% less on Linux CPU. Its Metal warm fit used 16.1% less time against compiled autodiff. [Timings, loss, memory, and misses](graph/temporal/RESULTS.md)

The installed dev56 rotation-equivariant mesh comparison qualified all 24 pairs at exactly 1,500 Adam updates. The 3D CPU fits used 22.5–25.8% less fresh time and 30.4–34.4% less warm time than compiled JAX. Metal and CUDA gains stayed below 15% on these cases. [Per-seed timings and losses, memory, and installed checks](graph/equivariance/RESULTS.md)

The dev55 multiscale replay qualified all 18 XLA pairs at 600 observed updates. Fresh time fell 26.7% on Apple CPU, 25.2% on Linux CPU, and 20.2% on NVIDIA CUDA against compiled JAX. Warm CUDA fitting improved by 6.5%. [Timings, losses, memory, and installed checks](graph/multiscale/XLA_REPLAY_RESULTS.md)

The installed dev54 multiscale mesh replay completed 36 runs at exactly 600 observed Adam updates. All 27 pairs passed final loss and held-out accuracy. The per-platform results show Metal's fresh-time improvement and warm-fit misses on CPU and CUDA. [Timings, same-seed losses, and memory](graph/multiscale/RESULTS.md)

The dev52 direct replay compared seven released libraries across two PDE cases at 1,500 observed updates. All 42 pairs met the loss and held-out gates, with a largest same-seed final-loss difference of 0.198%. The paired median warm-time reductions ranged from 40.3% to 90.2%. [Every library's timings, final losses, and memory](published-cpu-dev52-three-seed.md)

The adaptive DeepONet benchmark measures final PDE loss and independent field error at 1,500 observed updates. It compares DeepXDE and compiled JAX and MLX controls on Apple CPU, Apple Metal, Linux CPU, and NVIDIA CUDA. The Apple CPU-XLA warm time at 6,144 rows fell 62.6% after reusing Cartesian derivatives. [Results, misses, and raw records](experimental/adaptive-operator/README.md)

The dev49 CUDA scalar and optimizer screens completed 96 fresh processes at 1,500 updates. All initial and final numerical checks passed, and both screens missed the advance gate for the beam and condition bundle. [Timing, loss, and raw records](experimental/cuda-xla-scalar-reductions/README.md)

On the assigned NVIDIA GPU, dev49 reduced memory after a CPU-first XLA device check and a small CUDA prediction from 24,186 to 370 MiB. Both wheels returned identical predictions. [Probe and installed checks](cuda-allocation-dev49.md)

At 1,500 observed updates, the installed dev48 wheel qualified all nine pairs between one and three logical XLA devices on Apple CPU. Warm time fell on heat and the coupled oscillator and rose on Caputo. [Fixed-update times, losses, and device limits](xla-device-sharing-dev48.md)

The dev48 wheel also qualified and led both timing clocks in 18 CPU pairs against released DeepXDE, NeuroDiffEq, and PINNx at 1,500 updates. [Direct comparison and final losses](published-cpu-dev48-three-seed.md)

The installed dev47 wheel passed the representative fresh, warm and time-to-target gates on Apple CPU, Apple Metal, and NVIDIA CUDA XLA. Every device qualified all 39 same-seed pairs at exactly 1,500 observed updates. The direct CPU replay measured both final losses and both fixed-budget clocks against seven released libraries in 42 pairs. [Apple results](representative-dev47-apple.md) · [CUDA results](representative-dev47-cuda-xla.md) · [Released-library results](published-cpu-dev47-three-seed.md)

The installed dev46 Metal wheel qualified all 39 same-seed pairs at 1,500 updates. Against the fastest eligible independent controls, it used 31.3% less fresh time, 37.6% less warm time, and 20.9% less time to target. All three confidence gates passed. [Installed Metal runtimes, losses and per-workload misses](representative-dev46-metal.md)

The dev45 CUDA XLA wheel passed serial and two-worker Python and CLI checks with default on-demand GPU memory allocation on the RTX PRO 5000 Blackwell. Serial and two-worker Python fits returned identical final losses and predictions at 153 updates per seed. The dev44 Linux wheel also passed 573 tests with the JAX allocator configured for sharing. [Default allocator verification](data/nexde-094dev45-cuda-repeats.json) · [Dev44 Linux build and device checks](data/nexde-094dev44-linux.json)

The installed dev44 wheel beat all seven released libraries on both Apple CPU examples at three matched seeds and 1,500 observed Adam updates. All 42 final-loss and independent accuracy pairs qualified. Median warm-time reductions ranged from 13.1% to 91.2%. [Both clocks and final losses against every library](published-cpu-dev44-three-seed.md) · [Original single-seed replay](published-cpu-dev44-counted.md)

The dev44 Apple CPU replay qualified all 39 pairs at exactly 1,500 observed Adam updates. It used 40.4% less fresh time and 17.5% less warm time against the fastest eligible controls. Both clocks cleared the 15% confidence gate. The largest absolute final-loss difference against the selected controls was 0.31%. [Full timings, losses, memory and remaining workload misses](representative-dev44-cpu.md)

The dev44 Apple Metal replay qualified all 39 pairs at 1,500 observed Adam updates. It used 27.6% less fresh time and 36.4% less warm time, and both cleared the 15% confidence gate. The time-to-target bound missed by 0.16 percentage points. [Metal results, losses and raw measurements](representative-dev44-metal.md)

The dev43 CUDA XLA replay qualified all 39 pairs at 1,500 observed Adam updates. A supplemental replay recovered three compiled MLX beam controls after their original 140-second timeouts. The selected comparisons stayed the same. Fresh time fell 17.6%, warm fitting fell 12.5%, and time to target fell 16.8%. Fresh time and time to target passed the 15% confidence gate. [Recovered CUDA controls and scores](experimental/cuda-beam-control/README.md) · [Original per-case times, losses, memory and timeouts](representative-dev43-cuda-xla.md)

The dev44 and dev45 CUDA compiler screens added 116 counted trials. On the four inverse and coupled cases, changing the fixed-size optimizer loop to vendor GEMM cut median fresh time by 57.9% against installed dev45 and increased warm time by 18.0%. Changing only loss inspection shifted compilation to the first block. All final-loss and independent accuracy checks passed. [Compiler policy timings and raw records](experimental/cuda-xla-autotuning/README.md)

The fixed affine readout projection used 22.2% less median warm time on nine matched Metal pairs at 1,500 observed updates. It qualified on all 39 representative pairs. On CUDA the projected beam improved, and the Caputo and condition-bundle fits had slower clocks. The first-use Metal beam compile and all accelerator misses remain recorded. [Losses, memory and per-device comparisons](experimental/cuda-xla-readout-projection/README.md)

Sharing one derivative plan across the interior and boundary batches saved 4.3% median fresh time and added 3.1% median warm time on eight large CUDA pairs. All 60 candidate-control comparisons qualified at 1,500 updates. [Large CUDA workloads and remaining warm-time misses](experimental/cuda-xla-shared-jets/README.md)

On Apple CPU with NumPy 1.26.4, the installed dev42 wheel used 44.2% less warm fit time than dev41 across eight counted cases. It also used 55.0% less warm time than released TorchPhysics on the 4,096-point heat fit at 1,500 observed Adam updates. The final common losses were 0.00451860830 and 0.00451861032. The Apple CPU and CUDA screens retain the remaining warm-time trade-offs. [Installed wheel comparison](experimental/apple-cpu-blas/README.md) · [Apple CPU warm-path screen](experimental/apple-cpu-warm/README.md) · [CUDA inverse and coupled screen](experimental/cuda-xla-coupled/README.md)

The dev42 representative Apple replay measured 171 CPU trials and 117 Metal trials at the same 1,500 observed Adam updates. All 39 same-seed pairs per device passed final loss and independent accuracy. Apple CPU cleared the 15% fresh-time and time-to-target gates. Apple Metal cleared the warm gate. [Representative Apple results with all misses](representative-dev42-counted.md)

The Metal shared-gradient screen retained identical final losses on all ten pairs against installed dev43. It shortened the first training block and moved compilation work to setup. Fresh time was lower on the oscillator and condition bundle, with crossovers visible on inverse and DAE fits. [Metal timings, final losses and memory](experimental/metal-shared-gradient/README.md)

The dev41 CUDA wheel completed 64 counted runs on eight workloads. Versus the fastest eligible external controls, it used 11.9% less time through final validation and 10.8% less warm fit time at the paired median. All selected losses and held-out accuracy checks qualified. [CUDA timings by case and comparator](experimental/cuda-xla-startup/README.md#installed-dev41-replay)

The installed dev40 CPU wheel ran the same 1,500 updates as seven released libraries on Poisson and heat. All 14 final losses and independent accuracy checks qualified. NeXDE finished sooner in every fresh comparison and in 13 warm comparisons. [Per-library times and losses](published-cpu-dev40-counted.md)

The dev40 CUDA trace uses one compiled prediction program for the constrained beam and Caputo fits. The counted compiler pilot compares it with a JAX control that also compiles validation. [Phase timings, compiler comparisons, and final losses](experimental/cuda-xla-startup/README.md)

The guarded dev39 CUDA XLA wheel completed 1,500 observed updates on eight same-seed workloads. It used 23.6% less median warm time and 85.5% more time through final validation than the fastest tested JAX controls. Every selected pair met the loss and held-out accuracy checks. [Per-case times, losses, and traces](experimental/cuda-xla-affine/README.md)

The dev37 preview verifies automatic index reduction on 17 installed Apple and Linux configurations. Its unit-circle replay times the same seven residuals and 1,500 updates with independently written constraints in the control implementations. [Installed coverage and timing](dae-index-reduction/README.md)

The CUDA compiler replay measured six same-update workloads against a JAX control that reuses its training executable for loss inspection. The low-autotuning configuration with loop capture took 30.3% less fresh time and 14.6% more warm time. All 12 paired losses and independent accuracy checks passed. [Per-case clocks, losses and missed workloads](experimental/cuda-xla-effort/README.md)

Fresh equal-update scores require completed-update counts and check final common loss for each seed. In the dev33 replay, all 483 trials completed 1,500 Adam updates. Apple CPU used 38.3% less fresh time and Apple Metal used 24.2% less fresh time and 36.9% less warm time. CUDA qualified 38 of 39 fresh pairs and took 2.13 times the warm fit time. [Representative timings, loss, and accuracy](representative-dev33-counted.md) · [Equal-update evidence](equal-updates.md)

The dev33 Apple CPU replay compared seven released libraries on Poisson and heat. All 14 counted pairs passed the common-loss and independent accuracy gates. NeXDE used less fresh time in all 14 pairs and less warm time in 13. [Every library's timings and both final losses](published-cpu-dev33-counted.md)

The installed dev30 ordered CUDA stencils used 38.7% less median warm time than the eager array route across 12 pairs at 1,500 Adam updates. All final losses and Adam states matched exactly. Compiled JAX still led the warm fits. [Four workloads, matched losses, and remaining misses](experimental/eager-derivatives/cuda-installed.md)

The dev29 moving-domain replay counted 40 L-BFGS iterations per fixed-work run. Adaptive quadrature resolved the narrow forcing missed by the compact rule. A finer fixed rule used less fresh time on all three Apple routes. [Timing, final loss, independent error, and verification](moving-quadrature/README.md)

The installed dev28 CPU affine replay completed 120 trials at 1,500 Adam updates. Native CPU used 4.2% less median warm time than dev27 across 24 pairs. CPU-XLA used 28.0% less warm time than the fastest tested JAX control on 8,192-point Poisson. Native CPU used 2.3% more warm time than dev27 on that case. [Per-case timing, loss, and memory](cpu-affine-mse/README.md)

The dev27 adaptive readout comparison completed 216 runs across four workflows. Fixed rules were faster at four equal updates on both CPU and Metal. Adaptive readout used fewer nodes on the localized cases and reached the Metal elliptic Poisson target earlier than adaptive L-BFGS. [Timings, losses, and independent errors](adaptive-readout/README.md)

The tanh output-jet replay tested 90 fits with a reverse stencil that reads computed activation planes. The small CPU-XLA Poisson gains did not extend to Metal Caputo or the beam. [Measurements and prototype](experimental/tanh-output-adjoint/README.md)

The dev26 directional replay reached the integration tolerance on both annulus problems with 400–475 nodes. The previous adaptive rule reached its 1,800-node cap. The tables include faster fixed rules and an independent loss miss at the Poisson stopping point. [Paired results](curved-quadrature/directional/README.md)

The dev25 curved quadrature replay ran 162 installed-wheel trials on Apple CPU, CPU-XLA, and Metal. Adaptive quadrature met every independent accuracy target. The best tested fixed rule reached the narrow-annulus target sooner on all three routes. [Timings, losses, memory, and device verification](curved-quadrature/README.md)

The dev24 eager Metal replay ran 105 fresh processes. All 21 pairs matched the previous eager wheel bit for bit. Median warm time fell 20.1% and median paired peak GPU allocation fell 54.1%. The fresh and target clocks missed the 15% confidence gate. [Workloads, external controls, losses, and CUDA preflight](experimental/eager-derivatives/README.md)

The dev23 warm-fit experiments tested fixed affine residuals, readout layout, and optimizer loop changes on Apple CPU and Metal. A custom Metal kernel reduced warm fit time by 32.1% on the clamped beam and increased time to the same held-out target by 28.7%. [Results, misses, and reproducible runs](experimental/apple-warm-fit/README.md)

The installed dev23 diagonal NUTS replay matched the exact posterior on all six CPU and Metal pairs. It used 56.1% less median paired fresh time on Apple CPU and 54.9% less on Apple Metal than the same wheel's unit-metric sampler. [Posterior errors, losses, timings, and memory](bayesian-mass/README.md)

The dev22 public eager CUDA path passed all 28 paired final and target accuracy checks. It used 70.3% less median cold-cache time to target than the dev21 graph route and 17.2% less warm fit time than the previous eager route. [Seven workloads, inverse readout pilot, losses, and memory](experimental/cuda-affine-mse/eager-dev22.md)

The expanded dev22 CUDA replay completed 471 scheduled processes with six control timeouts. CUDA XLA completed all 39 equal-update pairs and used 35.7% more warm time than the fastest tested controls. Eager MLX used less fresh time on its matched-budget group and took longer in warm fitting. [Full cold-cache replay and loss records](experimental/cuda-affine-mse/eager-dev22-frozen.md)

The dev22 CUDA inverse replay ran both inverse problems at 1,500 Adam iterations for three seeds each. Eager MLX used 34.0% less fresh time than compiled JAX jet AD and took 22.32 times its warm fit time. Its final common loss was within 0.34% for each seed. [All competing times and losses](experimental/cuda-affine-mse/eager-dev22-inverse-adam.md)

The dev28 CUDA replay verified 1,500 completed updates on both NeXDE routes and PINNx. NeXDE MLX used less fresh time than the included controls. PINNx led warm fitting on heat and inverse diffusion. [All times, losses, and the inverse accuracy miss](cuda-dev28/README.md)

The dev21 cold-cache CUDA replay ran 50 fresh processes against released and compiled controls. The eager experiment reached the same held-out target sooner on three of four development cases. Inverse diffusion and the warm fits remained slower than compiled JAX. [All timings, losses, and memory](experimental/cuda-affine-mse/strict-cold-dev21.md)

The CUDA affine-residual prototype passed all 39 matched development pairs with empty per-process MLX caches. Compared with the dev20 solver, it used 46.2% less fresh time and 47.2% less time to the same held-out target at the median. [Workloads, losses, memory, and fallback cases](experimental/cuda-affine-mse/README.md)

The dev20 posterior replay timed the reusable XLA prediction graph on Apple CPU and NVIDIA CUDA. All 12 pairs matched the independent NumPy result and exact boundary values. [First-call and repeated prediction results](posterior-prediction/README.md#reusing-the-xla-prediction-graph)

The dev19 posterior replay checks batched field prediction against NumPy on CPU-XLA, Metal, CUDA MLX, and CUDA XLA. The results record first-call costs and steady prediction time. [Posterior timing and accuracy](posterior-prediction/README.md)

The dev17 CUDA replay tested both MLX launch policies in 318 fresh processes. The direct-launch policy cleared the fixed-work fresh-time gate using the expanded control pool. The warm-fit and time-to-target gates remained open. [All workloads, losses, and memory](representative-dev17-cuda.md)

The dev17 Bayesian inverse ODE replay matched released NeuralPDE's posterior against an analytic reference. CPU-XLA took 92.7% less fresh time across the three pairs. NeuralPDE was 1.88× as fast warm. Both results include common loss and posterior accuracy. [Native Bayesian solver comparison](bayesian-bnnode/README.md)

The dev16 matrix-residual benchmark compares a complex isometry fit with scalar expansion, compiled JAX, and compiled MLX on Apple CPU, Metal, and NVIDIA CUDA. It records both fresh and warm results, final common loss, and held-out field error. [Matched matrix results](structured-matrix-dev16.md)

The dev15 wheel verifies checkpointed step-size schedules on all nine installed routes. In 18 matched Apple CPU, Metal, and NVIDIA CUDA pairs, the Python schedule and manual rates produced identical held-out errors, initial gradients, and final common losses. [Protocol, timings, and artifact hashes](development.md#installed-dev15-scheduled-optimizer-steps)

The dev14 first-order wave example verified all seven learned fields and the original second-order equations on nine installed device routes. Two-worker fits matched serial predictions exactly on four routes. The installed CLI and MCP checks exercised the packaged problem. [Independent errors and wheel verification](data/nexde-094dev14-first-order-wave.json)

A CUDA startup study profiled the installed dev13 wheel and tested 360 process-fresh fits. The raw records include gradient compilation, readout initialization, batched objective preparation, preassembled Blackwell activation kernels, and a native Adam update. [CUDA experiments and accuracy checks](experimental/cuda-target/README.md)

A follow-up ran 117 CUDA fits with two alternative early Adam schedules. Both reached the target in every paired run. Neither passed the combined final-accuracy and time criteria. [Schedule results, all 13 workloads, and raw records](experimental/cuda-target/README.md#early-adam-schedules)

The CUDA L-BFGS screen ran 117 fresh fits. Pure L-BFGS used 6.3% less median time among the 35 pairs that reached the common target and passed the final accuracy gate on 25 of 39 pairs. A two-case follow-up recovered the final accuracy with joint inverse readout. Measured time-to-target gains against the fastest compiled controls were 3.9% and 0.8%. [Per-workload accuracy, times, and losses](experimental/cuda-target/README.md#quasi-newton-schedules)

The 0.9.4.dev13 target-stopping example reached the independent field target in 2 of 20 allowed updates on nine installed device routes. Two-worker fits agreed exactly with serial predictions on five CPU, Metal, and CUDA configurations. [Installed tests, errors, and artifact hashes](data/nexde-094dev13-target-stopping.json)

The 0.9.4.dev12 representative replay completed 501 fresh processes. The staged schedule cleared the 15% fresh-time gate on Apple CPU, Apple Metal, and NVIDIA CUDA, and the warm and time-to-target gates on Apple CPU and Metal. CUDA reached the common target 13.1% sooner and PINNx led the warm comparisons. [All workloads, timings, losses, and memory](representative-dev12.md)

The 0.9.4.dev12 preview reuses affine readout Jacobians. Installed wheel comparisons include five matched workloads on Apple CPU, Linux CPU, Metal, and CUDA. Each pair reports final loss, independent field and coefficient checks, and fresh and warm timings. [Paired readout results](experimental/joint-readout/affine-cache.md)

The 0.9.4.dev11 preview fits weak, integral, and fractional problems through the readout optimizer. The Caputo replay records both the eight-update fit and the direct two-update follow-up. It includes matched CPU, Metal, and NVIDIA records and the CUDA time-to-target miss. [Caputo timing, loss, and installed verification](experimental/joint-readout/caputo.md)

The 0.9.4.dev10 representative replay measures 13 workflows and adds joint readout refinement on the inverse diffusion and coupled inverse field problems. The replay retains the original Adam controls, reports all final losses and independent errors, and charges the staged fit's preparation and refinement. [CPU, Metal, and CUDA representative replay](representative-dev10.md) · [Inverse-only development replay](experimental/joint-readout/README.md)

Each comparison fixes workloads, devices, precision, seeds, accuracy gates, and timing rules before scoring. Fresh time includes process startup, preparation, compilation, fitting, and final validation. Warm fit starts after the first synchronized training block. The staged replay also records readout setup separately. Time to target charges the work through the first passing check on a held-out field. Final common loss measures the same weighted residual objective. The independent field and coefficient errors qualify the comparison.

## Newer workflows and compiled controls

- **Sparse CUDA XLA grouping.** Six matched development fits took 19.5% less median fresh time than the installed CUDA XLA wheel and 33.7% less warm time than PINNx. The final 0.9.4.dev5 preview reproduced the gain on large Poisson and passed the deterministic two-worker check. Compiled MLX led the fresh clocks. [Time, loss, and memory records](experimental/grouped-xla/README.md)
- **Fused CPU scalar readout, 0.9.3.** Large Poisson and heat fits used 8.2% less median warm time on Apple CPU and 18.4% less on Linux CPU than the previous wheel at identical field error and loss. Compiled JAX still led the fixed-budget clocks. [Case timings and raw runs](experimental/scalar-readout/README.md)
- **Grouped CUDA matrix products.** A prototype reduced XLA fresh time by 17.5% across six matched development pairs. Two variants on CUDA MLX both increased fresh time compared with the installed MLX route. [Case timings, loss, and memory](experimental/packed-derivatives/README.md)
- **CUDA inverse coefficient precision.** Compensated reduction passed an exact cancellation probe and preserved paired accuracy. It yielded effectively the same fitted coefficients and increased fresh time against released NeXDE. [Inverse experiment](inverse-compensation/RESULTS.md)
- **Accelerator mesh experiments.** Fixed input binding, native CUDA segmented reductions, fused Metal transpose sums, and padded low-degree gathers were checked against released NeXDE and compiled MLX. The data include slow first runs and an identical-wheel control. [Installed experiments](graph/accelerator-probes/RESULTS.md)
- **Host-side L-BFGS experiment, 0.9.3.dev26.** The full accelerator roster produced 72 completed trials. Metal and CUDA missed the paired fresh-time gate, and the CUDA replay had one accuracy miss. [Scores, experimental patch, and raw runs](graph/optimizer-host/RESULTS.md)
- **Batched stencil preparation and Linux CPU mesh blocks, 0.9.3.dev25.** The 4,981-vertex Linux fit used 34.6% less paired fresh time than its fastest eligible controls and met accuracy on all three pairs. The small Linux case still missed the common-loss gate. Metal was within 1% of compiled MLX. [Fresh, warm, accuracy, and memory results](graph/message-blocks/RESULTS.md)
- **Sparse CPU mesh stencils, 0.9.3.dev24.** Apple CPU cleared the 15% fresh-time gate at both sizes. The 4,981-vertex fit used 26.0% less paired fresh time than compiled JAX at matched accuracy. Linux CPU still missed the two-size gate. [Full CPU replay](graph/cpu-stencils/RESULTS.md)
- **Stationary L-BFGS, 0.9.3.dev23.** Paired beam and inverse-field fits on Apple CPU, Linux CPU, Metal, and NVIDIA CUDA MLX. Every pair reached identical final losses and held-out errors. The Metal inverse fit used 0.251 s in the first replay and 0.231 s in the second. [Release replay and raw runs](graph/STATIONARY_RESULTS.md)
- **Unstructured mesh, 0.9.3.dev22.** Two screened-diffusion graph sizes, three paired seeds, released PINA and PhysicsNeMo, and compiled JAX and MLX. The full table includes fixed-budget time, time to target, final objective, independent field error, and memory on four device configurations. The larger Apple CPU case took 14.1% less paired fresh time than compiled JAX. Metal and CUDA remained slower than compiled MLX, and the larger Linux CPU case was slower than its best eligible controls. [Scores and raw runs](graph/SCORES.md) · [Frozen protocol](graph/PROTOCOL.md) · [Replay against 0.9.3.dev21](graph/RELEASE_COMPARISON.md)
- **Representative PINN suite.** ODEs, large Poisson and heat problems, the fourth-order beam, coupled and inverse fits, bundles, spherical coordinates, a DAE, and Caputo fractional derivatives. Results list the fastest eligible reference per case, along with missed targets. [Representative 0.9.1 suite](representative.md) · [Fractional and high-order 0.9.2 suite](fractional.md) · [0.9.3 development replays](development.md)
- **Neural operators.** The forced-rod operator uses held-out functions and compares with DeepXDE and compiled implementations. Separate replays use periodic Poisson and Darcy with Fourier operators and released PINA and PhysicsNeMo. [Forced-rod results](operator.md) · [Fourier operator results](development.md#installed-dev18-physics-informed-fourier-operators)
- **Analytic Fourier decoder.** The installed Darcy example verifies pressure and derivatives on unseen input functions. A 1,500-update screened Poisson replay includes compiled JAX, compiled MLX, and the released PhysicsNeMo derivative helper. [Device checks, per-seed losses, and timings](fourier-decoder/README.md)
- **Mixed activations, 0.9.4.dev6.** A 4,096-point periodic two-field system with sine and GELU layers, paired across three seeds against released DeepXDE and compiled JAX or MLX. Fresh time, warm fit, time to target, common loss, and memory are recorded on Apple CPU, Linux CPU, Metal, and CUDA. [Timing and installed correctness](experimental/activations/README.md)
- **Native CPU activation stencil, 0.9.4.dev8.** Paired Apple and Linux CPU wheels measure lower time and host memory on the same coupled PDE. [Wheel comparison](experimental/cpu-activation-stencil/README.md)
- **Trainable activation scales, 0.9.4.dev9.** The same two-field PDE learns a separate scale per hidden layer. The matched replay tracks loss and per-field accuracy against DeepXDE and compiled Hessian controls. [CPU, Metal, and CUDA results](experimental/adaptive-activations/README.md)
- **CUDA XLA compile and Adam state.** The dynamic loop shortened warm fitting by 22–33% against stock CUDA XLA across four workloads. In a six-case command-buffer screen with 1,500 counted updates, beam and Caputo warm fitting still trailed compiled JAX. [Original profile and inverse miss](experimental/cuda-xla-state/README.md) · [Command-buffer timing, loss, and accuracy](experimental/cuda-xla-state/command-buffer.md)
- **Installed CUDA XLA Adam loop.** Dev35 used 19.5% less warm time than dev34 across eight workloads at 1,500 updates. The independent compiled JAX control led the median warm comparison and its untuned configuration led every fresh comparison. [Times, final losses, and retained misses](experimental/cuda-counted-loop/README.md)
- **CUDA XLA first-layer pullback.** A warm CUDA trace identified extra kernels in the Caputo and condition-bundle fits. A shared coordinate-affine gradient reduction shortened warm fitting on those two problems in a six-case development screen with counted updates. [Kernel counts, loss, and speed](experimental/cuda-xla-state/coordinate.md)
- **CUDA XLA autotuning.** The strongest fresh and warm configurations used different tuning policies. The measured candidates include a bounded search and tuning restricted to the fit loop. [Two-seed search budget](experimental/cuda-xla-state/bounded-autotuning.md) · [Fit-loop scope](experimental/cuda-xla-state/fit-autotuning.md)
- **CUDA Graph Adam updates.** Capturing 50 compiled PyTorch updates shortened warm fitting by 79.5% against the installed PyTorch route across six tests. A three-workload follow-up fused the first coordinate layer and used 11.0% less warm time at the median against compiled JAX, with slower warm inverse diffusion and slower fresh time on all three. [Matched losses, coefficient checks, timeout, and traces](experimental/cuda-graph-adam/README.md)
- **Correlated Gaussian likelihoods.** Installed HMC and NUTS runs recovered the closed-form coefficient and field uncertainty of an inverse ODE with correlated observations. [CPU, Metal, and CUDA checks](bayesian-covariance/README.md)
- **Dense Bayesian mass adaptation.** The dev33 wheels recovered correlated coefficients and latent field uncertainty in 19 installed HMC and NUTS checks. [Analytic reference, device precision, and raw results](bayesian-dense-mass/README.md)
- **Inferred measurement noise.** The dev34 wheels recovered an observation scale, physical coefficient and latent field against an independent inverse-ODE posterior on 19 checks covering CPU, Metal and CUDA. [Device precision and reference results](bayesian-inferred-noise/README.md)
- **Analytic scalar activations.** A 4,096-point periodic two-field PDE compares a custom activation after 1,500 counted Adam updates. The report shows final common loss, independent field error, speed, and memory for NeXDE, DeepXDE, and compiled Hessian controls. [Installed preview and matched replay](experimental/activations/expression.md)
- **GPU scalar readout experiments.** Custom shaders and broadcast products were tested on five workloads. The installed replays expose first-block regressions, alongside warm timings, common final losses, and memory. [Matched timings and raw records](experimental/gpu-readout/README.md)
- **CUDA graph encoding.** An inverse-fit profile compares NeXDE with PINNx. The five-workload screen records the timing and memory effects of three MLX graph configurations. [Profile and matched accuracy checks](experimental/cuda-encoder/README.md)
- **CUDA readout prefixes.** A six-workflow screen compares shorter Adam prefixes with the same installed wheel under independent development seeds. It shows where reaching the common target still takes longer. [All schedules and raw records](experimental/joint-readout/prefix-screen.md)
- **Small Metal systems.** Eager execution reached the oscillator's validation target sooner. The 1,500-step eager fits took longer on all three cases. [Timing and accuracy](experimental/joint-readout/metal-startup.md)
- **DeepXDE ablation.** A matched direct-PyTorch control measures the effect of the derivative interface in isolation while keeping the network, points, and optimizer. [Numerical results and source data](deepxde-ablation.md#why-the-deepxde-result-is-larger)

## Published-library comparison

The direct 0.9.4.dev8 replay on Apple M3 Max compares DeepXDE 1.15.1, NeuroDiffEq 0.7.0, PINA 0.3.2.post2611, TorchPhysics 1.1.2, NVIDIA PhysicsNeMo 2.3.0, PINNx 0.0.4, and NeuralPDE.jl 7.5.0 on both Poisson and heat. All 42 pairs passed the frozen accuracy gates. [README timings and losses](../README.md#published-library-benchmarks) · [Full measurements](published-cpu-dev8.md) · [Historical 0.8.0 comparison](published-cpu.md) · [Frozen protocol](nexde-protocol.md#frozen-direct-comparison)

The dev28 follow-up reruns both equations on seed 80317 and verifies each optimizer's completed update count. [Fresh and warm time and final losses against all seven libraries](published-cpu-dev28.md)

The 0.9.4.dev10 representative suite ran 501 fresh processes. The staged policy cleared the 15% fresh-time gate on Apple CPU, Apple Metal, and NVIDIA CUDA. CPU cleared the time-to-target gate. Metal and CUDA missed that gate, and PINNx led the CUDA warm clock. The original CUDA Adam accuracy miss remains visible against compiled MLX AD. [Dev10 representative replay](representative-dev10.md) · [Previous replay](representative-dev35.md)

The installed 0.9.3.dev27 replay rechecked DeepXDE and NeuroDiffEq on both CPU workloads. All 12 pairs qualified. The same release reran the strict CUDA inverse case and reproduced the fixed-budget coefficient miss against compiled MLX AD. [New timings, losses, and raw results](published-cpu-dev27.md)

## Installed device checks

The installed 0.9.4.dev64 Linux x86-64 wheel passed 696 tests on the NVIDIA RTX PRO 5000 Blackwell workstation. Independent Fourier examples passed on CPU, CPU-XLA, CUDA-XLA, CUDA MLX, and PyTorch CUDA. One-worker and two-worker fits returned identical predictions and losses at 1,500 updates per seed on both Linux CPU-XLA and CUDA-XLA. The workstation exposed one CUDA device to this run. [Device results, clean install, and wheel hash](data/nexde-094dev64-linux-installed.json)

The stable 0.9.3 tag passed the distribution workflow for 30 wheels and a source archive. The installed suites passed 291 tests on Apple silicon and 310 on Linux x86-64. The coupled heat example checked independent errors on both CPUs, CPU XLA on Linux, Apple Metal, and four NVIDIA runtime configurations. Two-worker mesh predictions agreed with serial fits on Linux CPU, Apple Metal, and CUDA MLX. The stored models from pinnrun 0.1.6 and pinnfit 0.6.0 reproduced their previous predictions exactly. [Verification and artifact hashes](data/nexde-093-stable-verification.json) · [Build and install workflow](https://github.com/Lakshay-13/NeXDE/actions/runs/47077527884)

The full installed 0.9.3.dev35 suite passed 288 tests on macOS and 307 on Linux with live NVIDIA CUDA. A separate CUDA 13 installation passed the precision regression, four native derivative-kernel checks, and the coupled heat example on the workstation's existing CUDA 13 runtime. Two-worker mesh repeats met their accuracy target on Apple and Linux CPU, Metal, CUDA MLX, and Windows Ray. The Windows replay also passed the inverse ODE check with automatic Ray selection. [Installed device records](data/nexde-093dev35-devices.json) · [MLX precision replay](mlx-precision/RESULTS.md) · [Windows Ray](https://github.com/Lakshay-13/NeXDE/actions/runs/47068115751)

The 0.9.3.dev34 Windows run passed all ten native mesh checks and exercised both automatic and explicit Ray selection on Windows x86-64 with CPython 3.12 and Ray 2.60.1. All four inverse ODE seeds reached the field target. The two-seed mesh produced the same predictions in 0.056 s serially and 2.93 s with two Ray workers, including worker setup. [Losses and errors](data/nexde-093dev34-windows-ray.json) · [Windows verification](https://github.com/Lakshay-13/NeXDE/actions/runs/47064606185)

The 0.9.3.dev31 Poisson example ran both Hammersley and Sobol collocation with Chebyshev validation on nine installed machine and device configurations. All 18 fits passed the independent field check, with a maximum absolute error of `3.17e-9`. The installed suites passed 283 tests on macOS and 302 on Linux. Sobol also passed clean CPython 3.10 and 3.15 installs using the `qmc` extra. [Per-route losses and errors](data/nexde-093dev31-collocation.json)

The 0.9.3.dev27 coupled heat example passed on nine installed machine and device configurations. Each independently sampled field reached its accuracy bound, with a maximum relative L2 error of 0.642%. This is a correctness check. [Installed errors and losses](data/nexde-093dev27-coupled-heat.json)

The build-only workflow verified the 0.9.3.dev27 source distribution and 30 wheels for CPython 3.10–3.15 across Windows x86-64, macOS arm64 and x86-64, and Linux arm64 and x86-64. Its installed checks covered JSON Schema, the coupled heat CLI, and a two-worker fit and checkpoint resume. [Workflow and distribution artifacts](https://github.com/Lakshay-13/NeXDE/actions/runs/47057060974)

The 0.9.3.dev25 wheels passed 269 tests on Mac and 287 on Linux. They also passed 18 installed mesh device configurations, clean-install JSON CLI checks, and two-worker checks on Apple Metal, Linux CPU, CUDA MLX, and Linux Ray. [Dev25 mesh replay](graph/message-blocks/RESULTS.md) · [Device verifier](graph/verify_mesh.sh)

The 0.9.3.dev24 wheels passed 267 tests on Mac and 285 on Linux. They passed the installed mesh example in seven Apple and eleven Linux device configurations, clean CPU installs, legacy checkpoint replay, JSON CLI validation, and two-worker fits on Linux CPU, CUDA MLX, Apple Metal, and Linux Ray. [CPU stencil replay](graph/cpu-stencils/RESULTS.md) · [Device checks](graph/verify_mesh.sh) · [Repeat verifier](graph/verify_mesh_repeats.py)

The 0.9.3.dev23 wheels passed 265 tests on Apple M3 Max with Python 3.13 and 283 on an Intel Xeon w7-2475X workstation with Python 3.12 and an NVIDIA RTX PRO 5000 Blackwell. Independent mesh checks passed across seven Apple and eleven Linux device configurations. They covered CPU and CPU-XLA in float32 and float64, eager and compiled Metal in float32, eager PyTorch MPS in float32, PyTorch CUDA eager float32/float64 and compiled float32, CUDA MLX eager and compiled float32, and CUDA-XLA float32/float64. Clean installations verified metadata, JSON CLI and checkpoint prediction. The Linux clean install used NumPy 1.26.4. Legacy weights from 0.1.6 and resumed training from 0.6.0 reproduced their original predictions. [Audit and wheel hashes](installed-dev23.json) · [Device checks](graph/verify_mesh.sh)

Two independent workers matched serial predictions for identical seeds on Linux CPU, Apple Metal, and CUDA MLX. Linux Ray also passed the independent two-worker check. Windows passed the two-worker process test in the distribution workflow. [Repeat verifier](graph/verify_mesh_repeats.py) · [Windows process checks](https://github.com/Lakshay-13/NeXDE/actions/runs/47057060974)

## Reproduce a mesh comparison

Install a wheel on the route being compared along with the compiler and reference libraries for that route. The driver verifies the installed package against the supplied wheel. It starts each trial in a fresh process and fails explicitly if a selected accelerator route falls back or the wheel differs. The [frozen graph inputs](graph/frozen-inputs.tar.gz) include the exact original protocol and source hashes.

```sh
python benchmarks/graph/compare_graph.py --help
python benchmarks/graph/summarize_graph.py benchmarks/graph
```

The public measurement records include numerical outcomes, environment versions, and wheel hashes. Local machine identifiers and process diagnostics were removed for publication. [Frozen driver and selection criteria](graph/PROTOCOL.md)
