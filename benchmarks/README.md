# NeXDE benchmarks

Each comparison fixes workloads, devices, precision, seeds, accuracy gates, and timing rules before scoring. Fresh time includes process startup, preparation, compilation, fitting, and final validation. Warm fitting excludes those setup costs. Time to target charges the work through the first passing check on a held-out field. Final common loss measures the same weighted residual objective. The independent field and coefficient errors qualify the comparison.

## Newer workflows and compiled controls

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
- **DeepXDE ablation.** A matched direct-PyTorch control measures the effect of the derivative interface in isolation while keeping the network, points, and optimizer. [Numerical results and source data](deepxde-ablation.md#why-the-deepxde-result-is-larger)

## Published-library comparison

The direct 0.8.0 comparison used an Apple M3 Max CPU and three seeds on each Poisson and heat problem. It paired the installed NeXDE wheel with released DeepXDE 1.15.1, NeuroDiffEq 0.7.0, PINA 0.3.2.post2611, TorchPhysics 1.1.2, NVIDIA PhysicsNeMo 2.3.0, PINNx 0.0.4, and NeuralPDE.jl 7.5.0. All 42 direct pairs met the frozen accuracy checks. The full report includes per-run measurements and the slower warm TorchPhysics case. [README time and loss table](../README.md#compare-libraries) · [Versions and data](published-cpu.md#published-library-measurements) · [Frozen reproduction protocol](nexde-protocol.md)

The 0.9.3.dev35 representative suite ran 483 fresh processes against the strongest eligible compiled controls. The fixed-budget total qualified and cleared the 15% gate on Apple CPU and Metal. Metal also cleared the warm and time-to-target gates. The CUDA inverse accuracy miss and PINNx warm lead are visible in the per-case results. [Latest representative replay](representative-dev35.md)

The installed 0.9.3.dev27 replay rechecked DeepXDE and NeuroDiffEq on both CPU workloads. All 12 pairs qualified. The same release reran the strict CUDA inverse case and reproduced the fixed-budget coefficient miss against compiled MLX AD. [New timings, losses, and raw results](published-cpu-dev27.md)

## Installed device checks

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
