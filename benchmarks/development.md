# nexde 0.9.3 development results

The representative development replays keep the same 13 cases, seeds, final accuracy checks, and optimizer budget. The tables identify the exact installed wheel used for each measurement. [0.9.2 representative suites](fractional.md) · [Published-library times and losses](../README.md#compare-libraries)

## Installed dev20 graph operators and dev21 unsigned connectivity

The graph operator pools messages over triangle or tetrahedron edges, differentiates nodal fields with local polynomial stencils, and reuses a sparse field and residual transpose. The installed test fits unseen meshes and covers checkpointing and the shared Python, JSON CLI, and MCP request. Both devices and precisions are listed in the records. [API](../docs/python.md#fit-a-physics-informed-mesh-operator) · [Graph benchmark](development.md#installed-dev20-graph-operators-and-dev21-unsigned-connectivity) · [NumPy floor verification](development.md#installed-dev20-graph-operators-and-dev21-unsigned-connectivity)

## Installed dev19 mixed-periodic derivatives

The corrected wheel passed the mixed periodic partials and residual check on all 15 Apple and Linux configurations. Its 36 pairs against compiled JAX and MLX also passed the matched-accuracy gates. The CPU results met the 15% fresh-time criterion. Compiled MLX remained faster on Metal and CUDA. [Corrected wheel, loss and speed results](development.md#installed-dev19-mixed-periodic-derivatives)

## Installed dev18 physics-informed Fourier operators

The dev18 wheels add `fourier_operator_solver`, `FourierOperator`, and a shared Python, CLI and local MCP grid tool. Each Fourier block evaluates learned real FFT modes and pointwise weights. One derivative plan and its native transpose cover all residual and observation terms on a common grid. The independent Darcy example predicts pressure for unseen coefficients on a new resolution. [Public API](../docs/python.md#fit-a-physics-informed-fourier-operator) · [Python example](../examples/fourier_operator.py) · [JSON request](../examples/fourier_request.json)

On Apple CPU the median paired fresh ratio was 0.504, with a one-sided 95% upper bound of 0.507. On Linux CPU it was 0.529, with an upper bound of 0.539. On Metal it was 1.211, with an upper bound of 1.242. All nine paired final accuracy checks passed on each of those devices. CUDA MLX passed the absolute field target on all nine original trials. Eight passed the relative gate against the fastest eligible controls. The first pair for each shape paid much higher initialization or first-fit cost than its later pairs. The recovered compiled MLX replay closed the reference runtime failure and measured native fresh ratios of 1.089, 1.083 and 1.203 at matched accuracy.  · [Timing rules](PROTOCOL.md)

The installed Mac and Linux wheels passed 246 and 265 tests. Two-worker fits reproduced serial predictions exactly after resuming on Metal, Linux CPU, CUDA MLX, and Linux Ray. An independent 3D inverse check recovered `alpha=0.7` with L-BFGS and held-out relative field error `4.61e-16` in float64. The compiled MLX performance gap remained after three development screens.

The 42-fit CUDA inverse diagnostic retained a mathematically accurate saturation-safe tanh slope in its probe. It did not improve both physical coefficient fits under the frozen gates, and the generic array path used more warm time. The strict original inverse-diffusion coefficient miss remains open.

## Gated Deep Galerkin fitting

The dev17 wheels add a native Deep Galerkin network through `dgm_solver`, the JSON CLI and local MCP. On all nine tested configurations the installed example reached at most 1.172% field error against an independent Cole–Hopf solution, with spatial boundary error below `2.25e-8`. CPU and CPU-XLA used float64 on Apple and Linux. Metal, MPS, PyTorch CUDA, CUDA MLX and CUDA XLA used float32. An independent PyTorch check covers fourth-order mixed coordinate derivatives and parameter gradients through third-order residuals on a two-field, two-stage network. [Runnable example](../examples/deep_galerkin.py) · [Analytic and gradient tests](../tests/test_dgm.py)

All 72 frozen fits on the 558- and 4,536-point workloads reached the held-out field and condition targets. Released NeuralPDE 7.5.0 matched the initial parameter gradient within `9.2e-9` across the six CPU pairs. On the larger problem, nexde CPU-XLA and NeuralPDE took 5.355 and 146.0 s fresh and 2.584 and 52.51 s warm, respectively. Both reached a median training loss of `6.873e-5`. The strongest compiled JAX control took 5.527 s fresh and 3.417 s warm.

Against the fastest compiled controls, native Apple CPU achieved a 0.479 median paired fresh ratio on the small case. On the large case, CPU-XLA reached 0.965 fresh and 0.775 warm. Metal reached 0.928 fresh on the small case and 0.748 on the large case, where one seed used 1.031 times the reference's fresh time. CUDA MLX beat the 0.85 fresh ratio on every benchmark pair and used more warm time than the fastest compiled CUDA reference. The full reports show per-seed normalized losses, independent field and boundary errors, and memory.

The installed Mac and Linux wheels passed 239 and 258 tests respectively. Core-only environments passed dependency and JSON CLI checks. Legacy predictions and resumed optimizer predictions reproduced exactly on the new wheel. Two-worker Python multiprocessing passed on Metal, Linux CPU and CUDA MLX. Linux Ray 2.60.1 passed the same independent checks in a clean environment. Its two-worker run took 4.72 s on the small bundle versus 0.017 s serially.

## Installed multi-fidelity batching

MLX shares coarse-stage computation across terms using the same derivatives, with fine stages evaluated on the rows that need them. Linux float64 CPU processes large pointwise observation grids in blocks and combines their normalized gradients before updating the optimizer. On the large Linux CPU case, dev17 took 2.727 s fresh versus 3.820 s for dev15 and 3.111 s for compiled JAX. The median training loss remained `2.738e-5`. Median paired warm time fell 18.8–19.2% on Metal and 23.9–24.6% on CUDA MLX compared with dev15. Metal and the large Linux CPU case fell short of a 15% fresh-time gain against the strongest compiled controls. The 8,192-row Linux CPU probe retained a larger miss.

## Stacked multi-fidelity fitting

The dev15 wheels add `multifidelity_solver` and `MultiFidelity` with learned coarse-to-fine corrections, independent observation grids, mixed coordinate derivatives, and stage freezing. The Python example fits a fine-scale ODE and observations from two fidelities. Its maximum independent absolute error was below `9.5e-8` on all nine Apple and Linux configurations. Apple and Linux CPU and CPU-XLA used float64. Metal, MPS, PyTorch CUDA, CUDA MLX, and CUDA XLA used float32. [Example](../examples/multifidelity.py)

The installed Mac and Linux wheels passed 230 and 248 tests, including the CLI, local MCP connector, third-order mixed-derivative and gradient checks, warm start, and exact same-device resume. Clean core installations passed dependency checks and ran the example. Checkpoints from `pinnrun 0.1.6` and `pinnfit 0.6.0` reproduced old field predictions exactly. Two-process fits with the same seed pair passed independent target checks on Metal, Linux CPU, and CUDA MLX.

All 84 fresh fits across the two frozen multi-fidelity cases met both field targets. On the large case, median fresh seconds were 1.304 for nexde and 5.799 for released DeepXDE on Apple CPU, and 1.672 and 11.293 respectively on NVIDIA CUDA. Both models reached a training loss of about `2.738e-5`. Compiled JAX ran the large Linux CPU workload in 2.986 s versus nexde's 3.748 s and was faster warm on every CUDA pair. Compiled MLX ran the large Metal workload in 0.508 s versus nexde's 0.673 s. The full table keeps every loss, timing, memory figure, and paired miss.

A separate Metal prototype evaluated the coarse stage once for observations with matching derivative requirements, then evaluated finer stages only where needed. It reduced warm times by 18.1% and 21.1% across the two workloads and passed the accuracy checks on all ten development pairs. Its fresh medians remained about 17% slower than compiled MLX, and the prototype remains separate from dev15.

## Installed dev15 scheduled optimizer steps

The scheduled ODE used 80 Adam updates, saved its state, then resumed for 370 updates across two rate changes. The maximum relative L2 error on separate analytic points was 1.39 parts per million across the nine installed device routes. Two-worker fits on Apple CPU, Metal, Linux CPU, and CUDA MLX agreed exactly with serial predictions for both seeds. The installed Apple test suite passed 406 tests and skipped 85. The Linux suite passed 434 tests and skipped 57. The CLI schemas matched the Python contracts, and an MCP session fit and predicted with a scheduled step size. [Runnable ODE](../examples/learning_rate_schedule.py) · [Device coverage, migration, and artifact hashes](data/schedule-dev15/verification.json)

In 36 fresh processes, the installed wheel ran the frozen 1,500-update Adam schedule through either `Trainer.lr_schedule` or the original manual rate changes. Both arms used the same collocation, initialization, precision, and validation cadence. All 18 pairs had identical initial gradients, final losses, and held-out errors at each recorded check. The times below give the median ratio of the public schedule to manual updates. Fresh time charges startup, preparation, compilation, fitting, and validation. Warm fit excludes the first synchronized block.

| Device and workloads | Exact pairs | Fresh ratio | Warm ratio | Target ratio |
|---|---:|---:|---:|---:|
| Apple CPU, Poisson ODE and clamped beam | 6/6 | 1.0001 | 0.9994 | 1.0005 |
| Apple Metal, 4,096-point heat and Caputo | 6/6 | 0.9964 | 0.9975 | 0.9959 |
| NVIDIA CUDA MLX, 4,096-point heat and Caputo | 6/6 | 0.9866 | 0.9960 | 0.9938 |

Run `python benchmarks/verify_schedule_replay.py --wheel "$WHEEL" --device cpu --device metal` against the installed macOS wheel, or use `--device cuda` with the installed Linux wheel and one explicitly visible NVIDIA GPU. Apply the original full-precision and cache settings before launching. The raw records preserve individual clocks, final losses, and allocator peaks. [Frozen protocol](nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite) · [Replay driver](verify_schedule_replay.py) · [Apple raw runs](data/schedule-dev15/apple.jsonl) · [CUDA raw runs](data/schedule-dev15/cuda.jsonl) · [Checksums](data/schedule-dev15/SHA256SUMS)

## Installed dev14 no-U-turn posterior sampling

The dev14 wheel adds `sample_posterior(..., method="nuts")` through Python, JSON, and MCP. Slice-based trajectories use the native posterior gradient and stop at a U-turn, divergence, or the requested tree depth. The sampler adapts the step size during warmup and reports per-draw path lengths, divergences and depth-limit hits. [Sampling API](../docs/python.md#sample-a-bayesian-posterior) · [Runnable JSON request](../examples/bayesian_nuts.json) · [Original algorithm](https://jmlr.org/papers/v15/hoffman14a.html)

The inverse-ODE example passed its analytic coefficient and field moment checks on all nine configurations. Apple and Linux CPU and CPU-XLA used float64. Metal, MPS, PyTorch CUDA, CUDA MLX and CUDA XLA used float32. Against coefficient mean 1.80710 and standard deviation 0.30851, the largest absolute deviations were 0.03373 and 0.02654. The 18 retained chains recorded zero divergences in this example. The released `BNNODE` comparison is still open.  · [Python example](../examples/bayesian_inverse.py) · [Analytic and diagnostic tests](../tests/test_posterior.py)

The Apple and Linux wheels passed 222 and 239 tests, respectively, including real MCP requests, the JSON CLI, seeded replay, depth caps, and divergence handling. Each wheel passed a separate core-only installation. Legacy checkpoint replay reproduced predictions exactly.

The matched HMC and NUTS cost study used 480 retained draws per chain after 160 warmup iterations, with the same fitted objective and target acceptance. All 18 trials qualified against independent coefficient and field moments. Median fresh NUTS and HMC time was 0.944 and 0.921 s on Apple CPU, 6.993 and 6.514 s on Metal, and 4.176 and 4.672 s on CUDA MLX. This comparison measures the two native samplers on the same problem.

## Direct reflecting-density comparison

The dev13 Apple wheel and released NeuralPDE 7.5.0 `SDEPINN` used the same float64 problem, network, weights, 3,968 interior points, 130 flux rows, 12-node mass quadrature at 65 times, and 800 Adam updates. A compiled JAX control used the same objective and a forward coordinate derivative. Both nexde routes qualified all three pairs against each control. The largest relative initial objective and gradient differences were 1.38e−8 and 1.04e−8.  · [Released SDEPINN source](https://github.com/SciML/NeuralPDE.jl/blob/v7.5.0/src/NN_SDE_weaksolve.jl)

| Method | Fresh s | Warm fit s | Target s | Final loss | Held-out L2 | Peak host MiB |
|---|---:|---:|---:|---:|---:|---:|
| nexde CPU | 1.623 | 1.398 | 0.462 | 5.2698231e−5 | 0.1925% | 62.4 |
| nexde CPU-XLA | 4.916 | 0.770 | 2.885 | 5.2698231e−5 | 0.1925% | 584.2 |
| Compiled JAX | 3.494 | 1.282 | 2.430 | 5.2698231e−5 | 0.1925% | 384.3 |
| NeuralPDE SDEPINN | 111.753 | 64.525 | 60.312 | 5.2698226e−5 | 0.1925% | 2,449.9 |

The Apple CPU route used 53.8% less fresh time than the strongest fresh control, compiled JAX, by the median paired ratio. CPU-XLA led the warm clock and took longer end to end than compiled JAX. The target combines independent field error, mass and reflecting flux. The per-seed tables retain each clock, memory, mass and flux measurements.

## Installed dev13 density solver

The dev13 wheel derives the Fokker–Planck conservation residual and reflecting boundary flux from the drift and Wiener noise amplitudes. The builder forms the covariance, preserves mixed spatial derivatives and applies the Stratonovich drift correction when requested. The initial density is exact. Python, JSON, and MCP requests use the same fit and prediction implementation. [Python API](../docs/python.md#fit-a-probability-density) · [JSON example](../src/nexde/data/fokker-planck.json) · [Regression tests](../tests/test_fokker_planck.py)

The reflecting-diffusion example passed in float64 on Apple and Linux CPU and CPU-XLA and in float32 on Metal, MPS, PyTorch CUDA, CUDA MLX and CUDA XLA. Independent relative L2 error stayed below 0.000441%, mass error below 1.02e−6, and held-out flux RMS below 3.44e−9. Separate tests check the analytic mixed term, signed disk boundary flux, exact same-device resume, and both stochastic calculi. The Linux CUDA runs used the verified RTX PRO 5000 Blackwell. [Python example](../examples/density_from_dynamics.py) · [Matched SDEPINN and JAX timings](#direct-reflecting-density-comparison)

The isolated Apple and Linux wheels passed 216 and 232 tests. Both passed a second core-only installation, including the lowercase package and CLI entry points, schema, and packaged density demo. The migrated legacy weight and optimizer checkpoints produced zero prediction differences. The Apple CPU and Metal two-process repeats agreed with their serial fits.

## Installed dev12 representative replay

The installed dev12 wheels completed 171 Apple CPU, 117 Apple Metal, and 234 NVIDIA CUDA runs with zero worker failures. Apple CPU used float64 and the predeclared CPU-XLA route on the four larger PDEs. Metal and CUDA used float32. The CUDA driver reported the selected RTX PRO 5000 Blackwell UUID and its PCI address. TF32 was disabled. Device monitoring found zero sampled SM activity from the two pre-existing CUDA processes. [Frozen protocol](nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

| Route | Clock | Qualified | Paired median ratio | 95% upper ratio | 15% gate |
|---|---|---:|---:|---:|---|
| Apple CPU | Fresh fixed-budget | 39/39 | 0.489 | 0.490 | Passed |
| Apple CPU | Warm fit | 39/39 | 0.888 | 0.933 | Missed |
| Apple CPU | Time to target | 39/39 | 0.224 | 0.231 | Passed |
| Apple Metal | Fresh fixed-budget | 39/39 | 0.686 | 0.759 | Passed |
| Apple Metal | Warm fit | 39/39 | 0.630 | 0.630 | Passed |
| Apple Metal | Time to target | 39/39 | 0.771 | 0.989 | Missed |
| NVIDIA CUDA MLX | Fresh fixed-budget | 38/39 | 0.719 | — | Incomplete |
| NVIDIA CUDA MLX | Warm fit | 39/39 | 2.710 | 2.720 | Missed |
| NVIDIA CUDA MLX | Time to target | 39/39 | 0.854 | 0.877 | Missed |
| NVIDIA CUDA XLA | Fresh fixed-budget | 38/39 | 3.463 | — | Incomplete |
| NVIDIA CUDA XLA | Warm fit | 39/39 | 0.744 | 0.749 | Passed |
| NVIDIA CUDA XLA | Time to target | 39/39 | 6.541 | 6.655 | Missed |

CPU-XLA used 17.5–21.9% less fresh time than compiled JAX on the four 4,096- and 8,192-point PDE cases. Plain NumPy took 31.1% longer on 8,192-point Poisson and 26.1% longer on 8,192-point heat. It used 117 and 105 MiB peak RSS on those cases, versus 391 and 344 MiB for the respective JAX controls. The Metal beam and Caputo arms used 63.5% and 24.5% less fresh time. Metal Caputo used 78.0 MiB peak device allocation, versus 56.8 MiB for its fresh control.

CUDA XLA used 42.2% less warm fit time on 4,096-point heat, 35.6% less on the beam, and 12.8% less on Caputo against PINNx. Its median setup time across the 39 runs was 5.37 s. CUDA MLX used 52.6% less fresh time on the beam and 11.1% less on Caputo. Its median setup was 0.57 s. Both routes missed the strict fresh coefficient comparison on inverse-diffusion seed 80329. The CUDA MLX and CUDA XLA coefficient errors were 34.87 and 56.39 ppm at update 1,500, after reaching 15.97 ppm at update 1,300 and 18.95 ppm at update 1,200, respectively. The fastest fresh control reached 12.46 ppm at update 1,500, giving a 23.70 ppm paired limit. Both nexde routes reached the workload's held-out target during training. The compiled PyTorch arm reached 13.47 ppm and took 8.49 s fresh on that seed, compared with 1.97 s for the control.

Each arm in the linked tables has fresh time, warmed fit, time to the common target, final loss, held-out field error, host RSS, and device allocation where available. Fresh measurements include startup, setup, compilation, training and validation under the documented cache settings.

## Installed dev12 inverse fits from ensemble moments

The Python `sde_solver` API and the JSON and MCP tools accept unlabeled mean and variance observations with independent loss weights. They use deterministic Gaussian quadrature or an explicit weighted population. The same residual graph supports the resulting integral loss, parameter gradients, optimizers, and checkpoints. [Python API](../docs/python.md#fit-an-sde-from-observed-moments) · [Worked example](../examples/stochastic_moments.py) · [JSON input](../src/nexde/data/stochastic-moments.json)

The standalone measurement-only example recovered drift 0.2700055 and diffusion 0.1799974 on all nine tested configurations, against exact values of 0.27 and 0.18. At 19 independent times with a separate Gaussian quadrature order, its largest relative L2 error was 0.01275% for variance and 0.0000023% for the mean. Apple and Linux CPU and CPU-XLA used float64. Metal, MPS, PyTorch CUDA, CUDA MLX, and CUDA XLA used float32.  · [Regression tests](../tests/test_stochastic_moments.py)

The Mac and Linux wheels passed 203 and 218 tests, respectively. Separate core-only installs verified the lowercase import and entry points, the schema, and the JSON demo. Legacy weights from `pinnrun 0.1.6` and training state from `pinnfit 0.6.0` resumed with zero prediction differences. Linux CPU and CUDA MLX each agreed across a single fit, serial repeats, and two process workers. Ray with two workers on macOS agreed with the serial results and incurred 6.98 s of elapsed time on the small fixture versus 0.009 s serial. Windows execution remains pending.

The initial Linux all-route run had CUDA allocation failures in a process using JAX's default GPU memory preallocation alongside the MLX and PyTorch runtimes. The identical installed wheel passed the targeted and full suites with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## Direct comparison with NeuralPDE's stochastic solver

The installed dev12 Mac wheel was paired with the released NeuralPDE.jl 7.5.0 `NNSDE` solver on 4,096 identical Gaussian collocation rows, three seeds, and 1,500 Adam steps in float64 on Apple CPU. All arms used the same network shape, parameter arrays, unit mean-squared residual, and geometric path reference with 503 independent held-out points. NeuralPDE's public grid solver reproduced the frozen rows from its supplied seed and verified them before each timed fit. The largest initial relative loss and gradient differences across the arms were 9.5e−9 and 3.7e−8, respectively.  · [NeuralPDE release](https://github.com/SciML/NeuralPDE.jl/releases/tag/v7.5.0)

| Method | Fresh s | Warm 100-step refit s | Final loss | Held-out relative L2 | Peak RSS MiB | Paired accuracy |
|---|---:|---:|---:|---:|---:|---:|
| nexde CPU | 1.442 | 0.091 | 0.00018296 | 0.286% | 57.2 | 2/3 |
| nexde CPU-XLA | 2.981 | 0.170 | 0.00015779 | 0.262% | 395.5 | 3/3 |
| NeuralPDE.jl | 445.967 | 27.421 | 0.00015738 | 0.262% | 2,235.7 | Reference |

The table reports medians across all three seeds. Both CPU routes met the absolute 2% field target on every seed. On seed 98911, NumPy's 0.286% relative error exceeded the paired limit of about 0.222%, based on NeuralPDE's 0.201% error. CPU-XLA reached 0.202% on that seed. These are fixed-budget fits. The fresh clock charges process startup, model setup, compilation, fitting, and validation after a shared fixture is generated. A separate 100-step warm refit starts from the same weights and includes its own setup and validation in the already initialized process.

## Installed dev11 representative replay

The installed Mac dev11 wheel completed 171 Apple CPU and 117 Metal runs with zero worker failures. Apple CPU used float64 and the predeclared CPU-XLA route for the four larger PDEs. Metal used float32. Each clock uses its fastest eligible reference and the original paired accuracy checks. The fresh clock includes Python startup, device and equation setup, compilation, fit, and independent validation. [Frozen protocol](nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

| Route | Clock | Qualified | Paired median ratio | 95% upper ratio | 15% gate |
|---|---|---:|---:|---:|---|
| Apple CPU | Fresh fixed-budget | 39/39 | 0.488 | 0.493 | Passed |
| Apple CPU | Warm fit | 39/39 | 0.940 | 0.963 | Missed |
| Apple CPU | Time to target | 39/39 | 0.229 | 0.233 | Passed |
| Apple Metal | Fresh fixed-budget | 39/39 | 0.676 | 0.753 | Passed |
| Apple Metal | Warm fit | 39/39 | 0.623 | 0.628 | Passed |
| Apple Metal | Time to target | 39/39 | 0.769 | 0.991 | Missed |

CPU-XLA used 16.3–22.0% less fresh time than compiled JAX across the four larger PDEs. Plain NumPy used 32.1% more fresh time on 8,192-point Poisson and 25.0% more on 8,192-point heat. Its median peak host RSS for those cases was 117 and 105 MiB, versus 390 and 372 MiB for the respective JAX controls. The Metal beam and Caputo case used 62.8% and 25.4% less fresh time. Metal Caputo used 78.0 MiB peak device allocation, compared with 56.8 MiB for the fastest fresh control.

The dev11 CUDA comparison completed 234 trials. A subsequent process check showed that CUDA's numeric selector could resolve to the busy RTX PRO 6000 while the preflight selected index 0 in `nvidia-smi`. The dev11 timing tables are diagnostic. Both nexde routes missed the fresh paired inverse-diffusion coefficient check on seed 80329. Their relative coefficient errors were 34.87 ppm and 28.31 ppm, compared with 12.46 ppm for the fastest fresh control and a 23.70 ppm paired limit. All three reached the workload target during training.

Every arm has separate fixed-budget and warm seconds, time to target, final loss, held-out error, host RSS and device allocation where available.

## Installed dev11 transfer learning

Use `warm_start` with a fitted solution, compatible model or weights checkpoint, or use `nexde solve --warm-start` with a checkpoint. The new problem sets its own optimizer, coefficients, equations, conditions and samples. The test compares predictions and coefficients after the same explicit optimizer updates, verifies exact resume on the new objective and checks the two-worker path. [Python API](../docs/python.md#reuse-weights-on-a-related-problem) · [Example](../examples/transfer_learning.py) · [Tests](../tests/test_warm_start.py)

The standalone ODE example changes the forcing and initial value. After 20 target updates, warm starts had 0.052% independent relative L2 error and final loss 0.0000614 on all nine installed routes to the shown precision. The randomly initialized fits had 14.57% error and final loss 0.565. These checks assess fixed-step accuracy.

The Mac and Linux wheels passed 187 and 201 tests, with 46 and 32 skips. Each passed a separate core-only clean install. The original weight and optimizer checkpoint migration had zero prediction differences. Single and serial repeated fits agreed with two-worker execution on Apple CPU, Metal, Linux CPU, and CUDA MLX. The Windows Ray path still awaits a live Windows run.

## Installed dev10 Apple CPU replay

The installed Mac dev10 wheel ran 171 fits in float64. It used the NumPy CPU route and selected CPU-XLA for the four large PDE cases as specified by the frozen roster. All 39 accuracy pairs qualified on all three clocks.

| Clock | Qualified | Paired median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh fixed-budget | 39/39 | 0.508 | 0.508 | Passed |
| Warm fit | 39/39 | 0.873 | 0.884 | Missed |
| Time to target | 39/39 | 0.230 | 0.239 | Passed |

CPU-XLA reduced fresh time 17.3% and 22.6% on the two larger Poisson problems, and 18.2% and 15.6% on the heat problems. The 8,192-point plain NumPy fits remained 32.8% and 27.0% slower end to end than compiled JAX. Their peak host RSS was 117 and 105 MiB, compared with 355 and 374 MiB for the corresponding JAX fits.

## Installed dev9 large CPU and Metal replays

The CPU-XLA replay applies the original seeds, 1,500 Adam updates, float64 precision, and independent accuracy criteria to four 4,096- and 8,192-point cases. It compares installed nexde with JAX forward coordinate derivatives, JAX differentiation of analytic jets, and PINNx. The prior nexde wheel is recorded separately. The full Metal replay uses the 13 representative cases and both compiled MLX controls in float32.

| Route | Clock | Qualified | Paired median ratio | 95% upper ratio | 15% gate |
|---|---|---:|---:|---:|---|
| Apple CPU-XLA | Fresh fixed-budget | 12/12 | 0.818 | 0.827 | Passed |
| Apple CPU-XLA | Warm fit | 12/12 | 0.783 | 0.785 | Passed |
| Apple CPU-XLA | Time to target | 12/12 | 0.841 | 0.853 | Missed |
| Apple Metal | Fresh fixed-budget | 39/39 | 0.676 | 0.684 | Passed |
| Apple Metal | Warm fit | 39/39 | 0.621 | 0.625 | Passed |
| Apple Metal | Time to target | 39/39 | 0.754 | 0.763 | Passed |

The four CPU-XLA fresh ratios were 0.807 and 0.781 for Poisson and 0.830 and 0.826 for heat, from smaller to larger batch. JAX forward coordinate derivatives was the fastest control in every pair. Its independent field errors remained within 0.003 percentage points of the installed candidate's case medians. The plain NumPy CPU path retained its larger-batch crossover in the earlier representative replay.

The initial dev8 diagnostic used NumPy 2.5.5. A separate dev8 and dev9 replay shared NumPy 2.4.6, JAX 0.10.2, the other dependency versions and the same Python build. All 12 final losses and independent field errors were identical. The paired median fresh ratios of dev9 to dev8 ranged from 0.956 to 0.984. Validation and final inspection took about 0.061 s on the newer wheel compared with 0.169 s on the previous wheel. Warm training remained within 1.6% in the case medians.

Metal used 62.4% less fresh time on the fourth-order beam and 27.9% less on Caputo. Time to the common target fell 36.6% and 19.6%, respectively. Caputo used 78.0 MiB of peak device allocation and its fastest fresh control used 61.9 MiB.

## Installed dev9 NVIDIA CUDA replay

The Linux wheel completed 195 runs on an NVIDIA RTX PRO 5000 Blackwell in float32 with TF32 disabled. CUDA MLX was the predeclared primary nexde route. Each clock chose its fastest eligible compiled MLX or PINNx control. The replay also records the compiled PyTorch CUDA route. All 39 pairs qualified on all three clocks. Its initial and final coefficient and field checks use the original thresholds.

| Clock | Qualified | Paired median ratio | 95% upper ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh fixed-budget | 39/39 | 0.715 | 0.737 | Passed |
| Warm fit | 39/39 | 1.901 | 1.970 | Missed |
| Time to target | 39/39 | 0.833 | 0.843 | Passed |

The 4,096-point heat arm used 32.4% less fresh time and 23.7% more warm time. The fourth-order beam used 52.4% less fresh time and 90.1% more warm time. The 8,192-point Poisson arm used 42.3% less fresh time and 27.8% more warm time. PINNx was the fastest warm comparator for these three cases. The damped oscillator took 4.7% more time to reach the target. Inverse-field fresh time fell by 10.6%.

On inverse-diffusion seed 80329, the final coefficient error was 34.87 ppm on nexde and 55.49 ppm on the fastest fresh control, compiled MLX analytic jets. The slower MLX autodiff run reached 12.46 ppm. The pair against that tighter control still missed the strict paired coefficient criterion.

## Adaptive quadrature training

The dev9 installed projection and ODE examples qualified on Apple CPU and CPU-XLA in float64 and Metal and MPS in float32. The Linux wheel qualified on CPU and CPU-XLA in float64 and on PyTorch CUDA, CUDA MLX, and CUDA XLA in float32. The largest independent field error for the projection was 0.0415%. The largest independent ODE error was below 0.00003%. The weighted sampling test verifies the reported integral against an independent Gauss rule and checks exact same-device checkpoint continuation, including a resume between quadrature refreshes.  · [Runnable example](../examples/adaptive_quadrature.py)

The comparison used affine projections of two localized Gaussian fields with independent analytic moments. It held initialization, dtype, the 50-step L-BFGS budget and a 0.8% held-out target fixed. The fresh clock charges process startup, fit and validation. Each arm also reports its solved loss, a common independently integrated loss, and memory.

On the two-dimensional problem, adaptive and fixed order 25 passed on all three seeds on Apple CPU, Metal and CUDA MLX. Fixed orders 7 and 13 missed on every tested seed. Adaptive quadrature took longer than order 25 in the medians on all three devices. On the narrower one-dimensional problem, the dev9 adaptive estimate passed its own tolerance with a single cell while missing the independent field target on every seed. Its residual peak lay between the initial Gauss nodes. The fixed orders 7, 13 and 25 also missed the target.

The dev10 repair starts the error estimator on up to four cells within the point budget. With the same three seeds, field target, and optimizer budget, all 18 adaptive runs qualified on Apple CPU, Metal and CUDA MLX. The follow-up measured fixed orders 49 and 97 so the narrow case had eligible fixed controls. Adaptive used 40 training nodes in that case and achieved median relative L2 of 0.00004%, 0.0074% and 0.0097%, respectively. Fixed order 49 or 97 was faster on each route. The two-dimensional adaptive arm also took longer than the fastest eligible fixed rule. Each arm's training loss uses its own quadrature weights. The common loss column evaluates all solutions with a separate 64-node-per-axis rule.

The dev10 Mac wheel passed 183 tests with 46 skips. The Linux wheel passed 197 tests with 32 skips. The standalone narrow-peak example passed on all nine available routes with a maximum independent error of 0.00942%. Both core-only clean installations ran the lowercase CLI. The installed suite verified the JSON schemas and MCP interface. The dev10 wheel recovered both historical checkpoint formats and the dev9 adaptive checkpoint with zero prediction differences. The dev9 installed process check compared one fit, serial repeats and two-worker repeats on Apple CPU, Metal, Linux CPU and CUDA MLX.

## CPU and CUDA performance diagnostics

The large NumPy CPU profiles attributed about half the measured optimizer time to the analytic pullback and its native kernels. Tiling into 2,048-row blocks reduced fresh time 0.6% to 2.6% in four two-seed diagnostic medians. Tiles of 256 and 512 rows were slower on every case. The NumPy route retains the original batching.

An Nsight Systems capture covered 50 synchronized heat updates at 4,096 points after 150 warmup updates on the RTX PRO 5000 Blackwell. MLX spent a summed 14.2 ms in 50 host calls to update CUDA graphs and 8.2 ms in 50 host launch calls. Its GPU kernels summed to 14.1 ms. CUDA XLA and PINNx host graph launch calls summed to 1.7 and 2.4 ms. The captured optimizer block elapsed 65.7 ms for CUDA MLX, 16.7 ms for CUDA XLA and 19.7 ms for PINNx. Individual API and kernel durations can overlap.  · [Nsight Systems documentation](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

Changing MLX graph submission improved warmed Caputo by up to 7.7% in the two-seed screen. It increased warm time on 4,096-point heat and 8,192-point Poisson. Compact CUDA derivative arrays reduced warm Poisson time 9.3% and increased its fresh time to 2.86 times baseline. Packed Adam and both experimental PyTorch CUDA Graph block sizes were slower on the large heat and Poisson cases. The variants left the production defaults unchanged.

The CUDA Graph probe omitted six CUDA-XLA arms when its fixture import failed. The exact dev8 wheel and six inputs ran successfully after restoring the fixture. The recovered timings use a separate session. Both files retain their original status and timing.

## Installed dev6 representative replay

The installed 0.9.3.dev6 wheels completed 171 Apple CPU, 117 Metal and 195 NVIDIA CUDA runs. The full suite uses the synchronized fit, fresh fixed-budget and first-target clocks defined by the frozen protocol. Each clock selects its fastest eligible compiled control. All three platforms met the 15% fresh fixed-budget gate with 39 qualified pairs each.

| Hardware | Clock | Qualified | Paired median ratio | 95% upper ratio | 15% gate |
|---|---|---:|---:|---:|---|
| Apple CPU | Fresh fixed-budget | 39/39 | 0.533 | 0.554 | Passed |
| Apple CPU | Warm fit | 39/39 | 0.950 | 0.955 | Missed |
| Apple CPU | Time to common target | 39/39 | 0.247 | 0.254 | Passed |
| Metal | Fresh fixed-budget | 39/39 | 0.654 | 0.690 | Passed |
| Metal | Warm fit | 39/39 | 0.596 | 0.613 | Passed |
| Metal | Time to common target | 39/39 | 0.786 | 0.827 | Passed |
| NVIDIA CUDA MLX | Fresh fixed-budget | 39/39 | 0.730 | 0.743 | Passed |
| NVIDIA CUDA MLX | Warm fit | 39/39 | 2.424 | 2.522 | Missed |
| NVIDIA CUDA MLX | Time to common target | 39/39 | 0.839 | 0.852 | Missed |

The Metal beam used 76.9% less fresh time and Caputo used 22.8% less. Caputo used 12.0% less time to the common target. The 8,192-point Poisson and heat cases used 36.9% and 31.2% less fresh time.

The plain CPU route used 44.8% more fresh time on the 8,192-point Poisson problem and 31.5% more on the 8,192-point heat problem. CPU-XLA paired fresh ratios for 4,096- and 8,192-point Poisson were 0.859 and 0.857. Its heat ratios were 0.853 and 0.844. Its warm ratios were 0.812, 0.835, 0.781 and 0.810, respectively.

The CUDA MLX beam used 53.9% less fresh time and 34.2% less time to the target. The 4,096-point heat and Caputo cases used 27.0% and 19.3% less fresh time. PINNx remained the fastest warm control in these cases. Caputo used 86.7 MiB peak device allocation on the candidate and 67.9 MiB on the fastest fresh control. The time-to-target median was 16.1% lower across the suite and its upper ratio exceeded the 0.85 threshold by 0.002.

The frozen CUDA scoring selected MLX analytic jets as the fastest fresh control for inverse-diffusion seed 80329. Its 2.114 s run finished close to the 2.133 s compiled autodiff run. Their final coefficient errors were 55.49 and 12.46 ppm. The candidate reached 34.87 ppm in 1.388 s. It passed the paired error check against the selected control and exceeded the tighter error limit against compiled autodiff. The raw records retain both comparisons.

Three focused repeat measurements kept the coefficient outcomes and changed which control ran fastest. One repeat selected compiled MLX autodiff and failed the paired final coefficient check. Two selected MLX analytic jets and passed. All 15 runs completed. The focused repeats quantify sensitivity in this seed separately from the frozen 39-pair suite.

| Repeat | nexde fresh s | Compiled MLX autodiff s | MLX analytic jets s | Paired check against the fastest control |
|---|---:|---:|---:|---|
| 1 | 1.556 | 1.990 | 2.129 | Missed |
| 2 | 1.611 | 2.161 | 2.078 | Passed |
| 3 | 1.308 | 2.147 | 2.050 | Passed |



The dev6 Mac test suite passed 164 checks with 39 skips. The Linux wheel passed 175 checks with 28 skips. The bounded MLX path passed training-state and checkpoint equality tests on both devices.

The build snapshot, test inputs, platform wheels and benchmark records have published local checksums.

Single fits, serial seeded repeats and two-worker repeats agreed on Apple CPU, Metal, Linux CPU and CUDA MLX. The dev6 wheel also restored the legacy weight and optimizer checkpoints with zero prediction differences in the migration replay. Live Windows and Ray coverage remains open.

## Earlier NVIDIA replay by CUDA route

The RTX PRO 5000 Blackwell ran all 234 fresh processes successfully with the installed Linux 0.9.3.dev2 wheel. The shared float32 comparison used full float32 matrix products, driver 580.95.05, MLX 0.32.5, JAX and jaxlib 0.10.2, PINNx 0.0.4, and PyTorch 2.10.0+cu130. Clock ratios use the fastest eligible control per paired seed and workload. The controls were compiled MLX coordinate autodifferentiation, compiled MLX analytic coordinate derivatives with autodifferentiation for the parameter pullback, and installed PINNx. Reported fresh time includes startup, setup, compilation, synchronization, held-out validations and final objective evaluation.

| nexde route | Clock | Qualified | Median ratio | 95% upper ratio |
|---|---|---:|---:|---:|
| CUDA MLX | Fresh fixed-budget | 39/39 | 0.854 | 0.873 |
| CUDA MLX | Warm fit | 38/39 | 2.323 | — |
| CUDA MLX | Time to target | 39/39 | 0.919 | 0.922 |
| CUDA XLA | Fresh fixed-budget | 38/39 | 3.466 | — |
| CUDA XLA | Warm fit | 38/39 | 0.668 | — |
| CUDA XLA | Time to target | 39/39 | 6.546 | 6.752 |

For CUDA XLA, the guarded scan shares a compiled executable for initial inspection, full fit blocks, and shorter blocks. Median setup was 5.805 s across its 39 trials. Its median warm fit was 0.257 s, and its median fresh time was 7.530 s. The engine passes the requested updates and rate corrections as data while keeping the graph size fixed.

The fourth-order clamped beam had paired median ratios of 0.592 fresh with CUDA MLX and 0.625 warm with CUDA XLA. In the 4,096-point heat fit these ratios were 0.857 and 0.633. Caputo had corresponding ratios of 0.891 and 0.916. The slowest routes and all peak-memory and loss values are in the saved tables.

Both CUDA routes missed the paired inverse-diffusion coefficient gate against the fastest warm control, PINNx, on seed 80329. The final relative coefficient errors were 34.87 ppm with CUDA MLX, 72.18 ppm with CUDA XLA, and 14.07 ppm with PINNx. For fresh time the fastest eligible control on that seed was MLX analytic jets at 55.49 ppm. CUDA MLX passed that pair. CUDA XLA's 72.18 ppm exceeded the paired 71.04 ppm limit. All routes reached the common time-to-target criterion on this case.



## Adaptive loss weighting with fixed points

The 0.9.3.dev3 change passes weights to the same compiled residual graph and caches the per-term gradient-scale measurement. The paired controls use the installed 0.9.3.dev2 wheel with the same points, equation normalization, and exactly 700 Adam updates. Both workloads use three seeds and update the weights every 35 updates. The affine boundary case uses 256 interior rows and the mixed-partial case uses 2,048. Each run measures an independent NumPy analytic reference. CPU and CPU-XLA use float64. The GPU routes use float32.

Fresh seconds, loss and field error show the medians for dev3 / dev2. The paired ratio is the median of the three individual fresh ratios. The post-first-block clock records all synchronized fit blocks after the first. That clock includes any recompilation prompted by changing weights on the reference release.

| Route | Workload | Qualified | Fresh seconds | Paired fresh ratio | Post-first-block ratio | Final loss | Independent relative L2 |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Affine boundary | 3/3 | 0.139 / 0.141 | 0.948 | 0.982 | 1.07e-24 / 1.07e-24 | 5.73e-14 / 5.73e-14 |
| CPU | Mixed partial | 3/3 | 0.175 / 0.185 | 0.931 | 1.001 | 1.29e-18 / 1.29e-18 | 3.02e-11 / 3.02e-11 |
| CPU-XLA | Affine boundary | 3/3 | 1.720 / 2.845 | 0.605 | 0.004 | 1.07e-24 / 1.07e-24 | 5.73e-14 / 5.73e-14 |
| CPU-XLA | Mixed partial | 3/3 | 2.320 / 4.278 | 0.540 | 0.006 | 1.29e-18 / 1.29e-18 | 3.02e-11 / 3.02e-11 |
| Metal | Affine boundary | 3/3 | 0.375 / 5.301 | 0.107 | 0.034 | 6.96e-11 / 6.96e-11 | 4.63e-07 / 4.63e-07 |
| Metal | Mixed partial | 3/3 | 0.493 / 9.128 | 0.054 | 0.030 | 1.68e-12 / 1.68e-12 | 3.04e-08 / 3.04e-08 |
| CUDA MLX | Affine boundary | 3/3 | 0.993 / 28.653 | 0.039 | 0.009 | 6.96e-11 / 6.96e-11 | 4.63e-07 / 4.63e-07 |
| CUDA MLX | Mixed partial | 3/3 | 1.078 / 69.073 | 0.016 | 0.004 | 2.84e-12 / 2.84e-12 | 3.53e-08 / 3.53e-08 |
| CUDA XLA | Affine boundary | 3/3 | 2.966 / 7.128 | 0.416 | 0.019 | 6.96e-11 / 6.96e-11 | 4.63e-07 / 4.63e-07 |
| CUDA XLA | Mixed partial | 3/3 | 4.493 / 10.595 | 0.425 | 0.016 | 1.14e-12 / 2.31e-12 | 2.96e-08 / 2.96e-08 |

Each record includes the peak host RSS and the GPU peak allocation when available, the time charged to training and weighting, both wheel hashes, and the exact matching check. This is an internal before-and-after comparison of adaptive fits. The strongest-library comparison for this workflow remains open.



The installed dev3 Apple wheel passed 157 tests with 35 skips. On Linux, the wheel passed 164 checks in the full run, 25 were skipped, and three scorer tests could not find their fixtures. Those three checks passed after the workspace fixture path was supplied.

## Optimizer diagnostics

An installed 0.9.3.dev3 Metal replay compared two experimental Adam changes using three additional seeds over six cases. Both variants preserved all 18 baseline training losses and held-out trajectories exactly. Staging the Adam corrections reduced median fresh time by 11.3% on Poisson and 5.5% on the clamped beam. The mixed effect included fresh regressions of 2.7% on 4,096-point heat, 2.4% on Caputo and 3.1% on the condition bundle. The shared inspection graph also showed mixed results.

A separate conditional least-squares diagnostic held the trained network fixed and analytically minimized its residual loss in the unknown scalar. On Apple CPU it improved the final coefficient error for all five development seeds in each inverse case. At 100 updates it increased coefficient error for all five inverse-diffusion development seeds, when the field had larger error. On the original inverse-diffusion seeds, it improved two of three final CPU results and one of three CUDA MLX results. For the CUDA seed with the strict warm miss, projection increased coefficient error from 34.87 to 49.89 ppm despite decreasing the training objective. The separate CUDA Adam experiment preserved the three inverse trajectories and added 5.3–6.9% to paired median fresh time.



The asynchronous submission probe used the installed dev4 Metal solver and queued intermediate training blocks while retaining synchronization at each loss report. It preserved all 12 baseline loss and held-out trajectories. Across individual cases, fresh time fell 6.5–13.5% and warm time fell 7.1–19.4%. Peak device allocation rose 6.7–7.3% on three cases and 51.0% on Caputo.

The installed dev6 wheel queues one intermediate MLX block while the preceding block finishes. It waits for that preceding block before scheduling more work. Loss reports and the public fit boundary synchronize the model. This keeps the queue bounded for long reporting intervals. The comparison also measured dev5, which queues intermediate work up to the next loss report.

Each row below is a paired median for dev6 / dev4 over three seeds. All 24 bounded-queue comparisons preserved the full observed validation trajectory and final loss. The two-device pilot also retained every dev5 result. The ratio above one for device memory on Caputo corresponds to additional working arrays during the overlap.

| Hardware | Workload | Fresh ratio | Warm ratio | Time-to-target ratio | Peak device memory ratio |
|---|---|---:|---:|---:|---:|
| Metal | Poisson 1D | 0.889 | 0.866 | 0.853 | 1.067 |
| Metal | Poisson 2D, 8,192 points | 0.973 | 0.986 | 0.967 | 1.073 |
| Metal | Inverse diffusion | 0.911 | 0.893 | 0.922 | 1.072 |
| Metal | Caputo | 0.804 | 0.765 | 0.897 | 1.414 |
| CUDA MLX | Poisson 1D | 0.865 | 0.807 | 0.926 | 1.066 |
| CUDA MLX | Poisson 2D, 8,192 points | 0.878 | 0.830 | 0.878 | 1.083 |
| CUDA MLX | Inverse diffusion | 0.879 | 0.763 | 0.810 | 0.987 |
| CUDA MLX | Caputo | 0.902 | 0.822 | 0.967 | 1.294 |

 · [Queue checkpoint test](../tests/test_mlx_submission.py)

## Bayesian inverse ODE

The 0.9.3.dev4 wheel uses the bound nexde residual gradients for Hamiltonian sampling. One analytic example tests the mean and standard deviation of a fitted slope and the latent field on two independent points. Its closed-form slope mean and standard deviation are 1.80710 and 0.30851. The installed Mac tests cover the posterior API, exact hard values, immutable optimization state, seeded draws, CLI schema and MCP. The expected target is a probability distribution. Final point-fit loss remains available in the JSON report. [Python example](../examples/bayesian_inverse.py) · [JSON request](../examples/bayesian_inverse.json) · [NeuralPDE 7.5.0 Bayesian manual](https://github.com/SciML/NeuralPDE.jl/blob/v7.5.0/docs/src/manual/bpinns.md)

The Apple CPU, CPU-XLA, Metal and MPS example runs each estimated the slope mean at 1.80773 and its standard deviation at 0.30036. Mean and scale also matched the analytic latent field tolerance on both held-out points. The installed Apple test suite passed 163 checks with 38 route skips. The pinned migration replay restored a `pinnrun` 0.1.6 weight file and resumed a `pinnfit` 0.6.0 optimizer checkpoint.

The installed Linux wheel passed 174 tests with 27 route skips. Linux CPU and CPU-XLA matched the reference in float64. PyTorch CUDA, CUDA MLX and CUDA XLA matched it in float32. The single, serial-repeat and two-process results also matched on Linux CPU and CUDA MLX.

The comparison with NeuralPDE's Bayesian sampler and a larger nonlinear posterior remain open. [Feature matrix](../docs/feature-matrix.md)

## Stochastic ODE and density

The installed 0.9.3.dev8 wheels fit Itô and Stratonovich path families with exact initial values and a finite Wiener expansion. In the coupled example, the largest held-out path error across nine Apple and Linux routes was 0.4751%. The Fokker–Planck example's largest held-out density error was 0.9162%. The unlabeled-moment example recovered drift 0.27 within 0.000006 and diffusion 0.18 within 0.000003 on all nine routes. Its largest independent variance error was 0.0128%. CPU and CPU-XLA used float64. Metal, MPS, PyTorch CUDA, CUDA MLX, and CUDA XLA used float32. [Path example](../examples/stochastic_process.py) · [Density example](../examples/fokker_planck.py) · [Moment example](../examples/stochastic_moments.py)

The installed wheels passed 174 Apple tests and 186 Linux tests, with 42 and 30 skips. A core-only clean install passed dependency checks and ran the lowercase stochastic JSON CLI on both hosts. The Apple and Linux suites covered the problem and tool schemas, local MCP, checkpoint resume, and adaptive Bayesian warmup. The legacy `pinnrun` 0.1.6 weight and `pinnfit` 0.6.0 optimizer replay had zero prediction differences. Seeded serial and two-worker process runs agreed on Apple CPU, Metal, Linux CPU, and CUDA MLX. The macOS CPU Ray 2.60.1 check also agreed with the serial predictions. Its small bundle took 9.14 s with Ray and 0.008 s serially. Live Windows verification remains open.

The stochastic comparison froze three workloads and three paired seeds before scoring. The geometric path family uses 4,096 collocation rows and two Wiener modes. The coupled family uses 2,048 rows, two Wiener drivers, and a variable initial condition. The inverse problem uses 1,024 collocation rows and 80 labeled path observations. Independent equations give the analytic reference paths. The fixed budget is 1,500 Adam updates. Every paired arm uses the same float precision, loss weights, model shape, initialization, learning-rate schedule, and held-out checks. The fixed clock checks aggregate and per-field relative L2 against 2%, inverse drift error against 5%, and the stricter paired error rule. Time to target measures the first shared accuracy check reached in blocks of 100 updates.

The CPU controls are compiled JAX forward differentiation, JAX analytic coordinate derivatives with an autodiff pullback, and installed PINNx. Metal uses compiled MLX controls with autodiff and analytic coordinate derivatives. NVIDIA CUDA includes both compiled MLX controls and PINNx. Fresh runs charge process startup, preparation, compilation, training, validation, and the final objective inspection. Warm fit excludes the first synchronized training block. Each clock selects its own fastest eligible per-seed control. The runs disable the NVIDIA driver and JAX persistent compilation caches. The operating system's filesystem cache and MLX's kernel cache may persist between trials.

| Hardware | Clock | Qualified | Median ratio | 95% upper ratio | 15% gate |
|---|---|---:|---:|---:|---|
| Apple CPU | Fresh fixed-budget | 9/9 | 0.521 | 0.531 | Passed |
| Apple CPU | Warm fit | 9/9 | 1.129 | 1.134 | Missed |
| Apple CPU | Time to common target | 9/9 | 0.281 | 0.321 | Passed |
| Metal | Fresh fixed-budget | 9/9 | 0.716 | 0.721 | Passed |
| Metal | Warm fit | 9/9 | 0.650 | 0.656 | Passed |
| Metal | Time to common target | 9/9 | 0.824 | 0.856 | Missed |
| NVIDIA CUDA MLX | Fresh fixed-budget | 9/9 | 0.817 | 0.923 | Missed |
| NVIDIA CUDA MLX | Warm fit | 9/9 | 2.161 | 2.453 | Missed |
| NVIDIA CUDA MLX | Time to common target | 9/9 | 0.929 | 1.020 | Missed |

On the 4,096-point geometric case, CPU-XLA used 0.8% more fresh time and 1.6% more warm fit time than the fastest compiled JAX control. The NumPy CPU diagnostic used 18.6% less fresh time and 49.0% more warm time. Metal fresh ratios were 0.716 geometric, 0.683 coupled, and 0.834 inverse. CUDA MLX fresh ratios were 0.923, 0.800, and 0.817. CUDA XLA warm ratios were 0.831, 0.525, and 0.675, while its higher setup cost kept fresh ratios above 3.6. The tables include all methods, all final losses, held-out errors, and peak memory.

The first NeuralPDE 7.5.0 `solve` probe encountered a verbosity type error in the locked Julia environment. A follow-up used the public `solve` method with explicit `verbose=false` and Float64 initial weights. At 200 updates on 136 rows, it took 36.12 s of process wall time, with 3.08% held-out error and training loss 0.00464. At 1,500 updates on the same rows, it took 47.52 s, reached 1.93% held-out error, and had loss 0.000202. The later dev12 run directly paired the two public solvers on 4,096 shared rows.  · [Matched 4,096-row results](#direct-comparison-with-neuralpdes-stochastic-solver)

## CUDA compiler and inverse refinement diagnostics

The installed dev17 wheel reproduced the strict CUDA inverse-diffusion miss on the same physical GPU. On seed 80329, CUDA MLX took 1.345 s fresh versus 1.740 s for the fastest control. It reached 34.87 ppm coefficient error versus the 23.70 ppm paired limit. The field and absolute time-to-target checks passed.

Solving an affine coefficient during each Adam update reduced median coefficient error on independent CUDA seeds but missed the required consistency, field accuracy, and speed gates. For inverse diffusion it won four of seven coefficient pairs, passed six paired field checks, and increased warm time by 17.3%. Starting projection after 500 updates also missed the gates. All 42 measurements are retained with the reserve unopened.

Two dev13 screens tested late-iterate averaging and compensated float32 Adam updates on the verified RTX PRO 5000. For inverse diffusion, the paired median coefficient error ratio was 1.007 for averaging and 1.000 for coefficient-only compensation. A separate compiled probe confirmed that compensation accumulated sub-ULP increments. All variants missed the frozen development gate across the two cases, and the reserve seeds remained unopened.

The dev13 screen completed 28 fits on the UUID-verified RTX PRO 5000 Blackwell. On 4,096-point heat, using XLA optimization level O1 with Triton GEMM disabled reduced median setup from 6.62 to 1.74 s and fresh time from 7.89 to 3.08 s. On Caputo, it reduced setup from 4.48 to 1.79 s and fresh time from 5.94 to 3.25 s. The corresponding warm times were 0.217 and 0.138 s, against 0.211 and 0.147 s on stock XLA. CUDA MLX retained the lowest fresh medians, at 1.49 and 1.13 s. Its multistep graph variants lost warm time on both workloads. Each fit met the paired accuracy checks. The production compiler settings remain portable.

On the installed dev6 wheel, the XLA probe disabled GPU autotuning on the training block and reduced setup for 4,096-point heat from 6.77 s to 2.20 s across three development seeds. Warm fitting grew by 46.0%. A second probe measured two new seeds per case. Bounding the checked kernel search had no consistent benefit. Disabling Triton GEMM reduced median setup from 6.70 s to 1.72 s on 4,096-point heat and from 6.72 s to 1.93 s on 8,192-point Poisson. The bounded BLAS variant's warm fit was 1.159× PINNx on Poisson and 1.184× on Caputo. The bounded search reached both strict inverse pairs against PINNx, while the other XLA variants reached one each. The wheel keeps the default portable compilation policy.

On the dev8 wheel, an exploratory inverse schedule used 900 Adam steps followed by 60 joint L-BFGS steps. For the inverse-field example on CPU, median field error fell from 1.48% to 0.09% and median relative coefficient error fell from 3,719 to 1,654 ppm. Inverse-diffusion coefficient error grew from 605 to 1,006 ppm on Apple CPU and from 513 to 3,545 ppm on CUDA MLX. Both training loss and held-out field error improved on CPU. The default Adam schedule used for the frozen comparisons is recorded in the manifest.

The 4,096-point stochastic geometric case reused one XLA training executable across independent seeds when JAX 0.10.2 hoisted closed-over arrays and enabled a temporary disk cache. The first cache-enabled CUDA fit took 6.792 s. The next two took 1.818 and 1.865 s, compared with 6.789 and 6.744 s with the cache disabled. CUDA XLA had identical final losses within each seed. PINNx also benefited from the same cache settings and all initial and final accuracy pairs qualified. CUDA MLX finished the two subsequent seeds in 1.367 and 1.332 s in the same block. On Apple CPU, the two reused CPU-XLA fits took 1.751 and 1.832 s with the cache and 2.119 and 2.092 s without it. These times are for repeated shapes with a populated cache.  · [JAX persistent cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html) · [JAX closed-over constants](https://docs.jax.dev/en/latest/internals/constants.html)

## Direct CPU replay against DeepXDE and NeuroDiffEq

The installed 0.9.3.dev8 wheel replayed the original Poisson and heat comparison on the Apple M3 Max CPU in float64. All 12 pairs met the initial loss, gradient and final accuracy checks. Median fresh seconds for Poisson were 1.652 for nexde and 9.131 for DeepXDE 1.15.1. On 4,096-point heat they were 3.731 and 13.250. The corresponding NeuroDiffEq 0.7.0 pairs took 1.645 and 8.640 s for Poisson and 3.730 and 13.364 s for heat. The table gives the warm times, weighted final loss and independent error for each arm.  · [Comparison across all seven libraries](../README.md#compare-libraries)

## Reproduce

Run the paired experiments from the library root. Use installed wheels in isolated Python environments and run one timing process at a time. The references and candidates are the exact versions embedded in each record. Use the same device and runtime versions for a replay.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=false \
  "$DEV9_PYTHON" benchmarks/compare_xla_validation.py \
  --candidate "$DEV9_PYTHON" "$DEV9_WHEEL" --reference "$DEV8_PYTHON" "$DEV8_WHEEL" > large-cpu.jsonl
"$DEV9_PYTHON" benchmarks/compare_xla_validation.py --summarize large-cpu.jsonl --markdown

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$DEV10_PYTHON" benchmarks/compare_adaptive_quadrature.py --device metal \
  --wheel "$DEV10_WHEEL" --orders 7 13 25 49 97 > quadrature-metal.jsonl
"$DEV10_PYTHON" benchmarks/summarize_quadrature.py quadrature-metal.jsonl

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$DEV6_PYTHON" benchmarks/compare_nexde.py --device metal --wheel "$DEV6_WHEEL" > newest-metal.jsonl
"$DEV6_PYTHON" benchmarks/summarize_nexde.py newest-metal.jsonl --markdown
"$DEV6_PYTHON" benchmarks/summarize_replay.py newest-metal.jsonl

CUDA_VISIBLE_DEVICES="$GPU_UUID" CUDA_CACHE_DISABLE=1 MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2 \
  TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 \
  "$DEV6_PYTHON" benchmarks/compare_nexde.py --device cuda --wheel "$DEV6_WHEEL" > newest-cuda.jsonl

CUDA_VISIBLE_DEVICES="$GPU_UUID" CUDA_CACHE_DISABLE=1 MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 \
  "$DEV2_PYTHON" benchmarks/compare_cuda_routes.py --wheel "$DEV2_WHEEL" > cuda-routes.jsonl
"$DEV2_PYTHON" benchmarks/compare_cuda_routes.py --summarize cuda-routes.jsonl --primary-route mlx --markdown
"$DEV2_PYTHON" benchmarks/compare_cuda_routes.py --summarize cuda-routes.jsonl --primary-route xla --markdown
"$DEV2_PYTHON" benchmarks/summarize_replay.py cuda-routes.jsonl

"$DEV3_PYTHON" benchmarks/compare_adaptive_weights.py --device metal \
  --reference-python "$DEV2_PYTHON" --reference-wheel "$DEV2_WHEEL" \
  --candidate-python "$DEV3_PYTHON" --candidate-wheel "$DEV3_WHEEL" > adaptive-metal.jsonl

"$DEV4_PYTHON" examples/bayesian_inverse.py --device cpu
nexde sample-predict examples/bayesian_inverse.json

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=false \
  "$DEV8_PYTHON" benchmarks/compare_stochastic.py --device metal --wheel "$DEV8_WHEEL" > stochastic-metal.jsonl
"$DEV8_PYTHON" benchmarks/summarize_stochastic.py stochastic-metal.jsonl --markdown
"$DEV8_PYTHON" benchmarks/summarize_replay.py stochastic-metal.jsonl

CUDA_VISIBLE_DEVICES="$GPU_UUID" CUDA_CACHE_DISABLE=1 MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=false \
  TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCHINDUCTOR_COMPILE_THREADS=2 \
  "$DEV8_PYTHON" benchmarks/compare_stochastic.py --device cuda --wheel "$DEV8_WHEEL" > stochastic-cuda.jsonl

"$DEV6_PYTHON" benchmarks/experimental_mlx_queue.py --device metal \
  --synchronous "$DEV4_PYTHON" "$DEV4_WHEEL" \
  --queued "$DEV5_PYTHON" "$DEV5_WHEEL" \
  --bounded "$DEV6_PYTHON" "$DEV6_WHEEL" > mlx-queue-metal.jsonl
```
