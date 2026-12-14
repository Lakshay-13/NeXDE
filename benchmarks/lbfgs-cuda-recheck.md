# Matched L-BFGS on Apple CPU and NVIDIA CUDA

The replay benchmarks an installed development build reporting `0.9.4` on an Apple M3 Max CPU and an NVIDIA RTX PRO 5000 Blackwell on Linux. It measures 2D Poisson with 1,024 interior points and transient heat with 4,096 interior points at 150 accepted updates. The separate Python follow-up raises Poisson to 600. The plans share seeds `80311`, `80317`, and `80329`, float64 2–32–32–1 tanh networks, initial weights, and interior and boundary samples. Held-out relative L2 uses an independent 48 × 48 analytic reference grid. [Frozen 150-update plan](data/cpu-lbfgs-workshop/plan.json) · [Frozen 600-update plan](data/cpu-lbfgs-workshop/poisson-600-plan.json) · [Candidate wheel and source digests](data/lbfgs-cuda-recheck/candidate-builds.json)

The common loss sums the mean squared PDE residual and each mean squared condition residual, with weight 1 for the PDE and 10 for each condition. The absolute Poisson target is loss ≤ 0.03 and held-out L2 ≤ 5%. Heat requires loss ≤ 0.006 and L2 ≤ 4%. To compare speed at a fixed budget, each same-seed pair must also finish the full accepted-update count, agree on the initial loss and full gradient, and pass the frozen endpoint quality tolerances. The loss tolerance is 5% and the relative field error tolerance is 10%, with numerical floors. Time to target ends at the first scheduled check meeting both absolute limits.

The main Python arms use the same unbounded SciPy 1.17.1 L-BFGS-B outer loop with history 20. They exercise the installed libraries' residual or differentiation implementations with identical weighting. SciPy runs on the host and supplies trial parameters to each CUDA objective. The frozen PyTorch adapters construct an unused Adam optimizer during initialization, which the cold clock charges to those arms. The native NeXDE, DeepXDE/PyTorch and NeuralPDE.jl/Optim.jl rows use different line searches. The raw traces count accepted updates, optimizer evaluations, and evaluations for independent validation. [Published-library adapters](adapters.py) · [Compiled JAX controls](matched_adapters.py) · [PINNx adapter](pinnx_control.py)

Cold wall time includes fresh process launch, imports, data preparation, compilation, fitting, scheduled validation, and process exit. Warm fit includes synchronized optimizer blocks after the first block and excludes validation. Peak RAM measures the process high-water resident set, including each runtime. The backend GPU allocation high-water marks use framework-specific counters and exclude some driver and library allocations. Fresh processes use ordinary OS and driver caches. The CUDA harness disables JAX's persistent compilation cache, uses deterministic XLA operations with autotuning disabled, and verifies CUDA float64 placement. Measurements are serial within each panel. The NVIDIA workstation was shared during this run, so the clocks describe this workstation and run. [CUDA runner](compare_cuda_lbfgs.py)

This replay corrects a historical precision issue in the shared SciPy CPU-XLA arm and two compiled JAX controls. With JAX x64 unset, their adapter narrowed loaded trial parameters to float32 after a float64 initial audit. A diagnostic run reproduced 12 archived loss and error pairs exactly with x64 unset. The corrected Apple replay explicitly enables x64 through parameter loading. The CUDA runner also checks dtype and placement at each JAX parameter load. [Precision reproduction](data/lbfgs-cuda-recheck/historical-precision-check.json) · [Historical report](cpu-lbfgs-workshop.md)

NeXDE's residual engine propagates the coordinate partials used by the equations and their prerequisites through the network, then computes the parameter gradient through that plan. CUDA-XLA compiles this objective and gradient. In the native strong-Wolfe route, XLA can also compile the two-loop recursion over stored curvature pairs, and the optimizer reuses the accepted trial's value and gradient. The shared-SciPy measurements isolate the residual engine under the common line search. The native results include the optimizer and its device dispatches. [Derivative and training architecture](../README.md#what-makes-it-fast)

Installed-wheel checks covered both line searches, a coupled inverse problem with an analytic solution, and checkpoint resume on all three CUDA routes. They used float64 on CUDA-XLA and PyTorch and float32 on MLX. The installed CLI also reached its Poisson accuracy target at 150 iterations using CUDA-XLA and strong Wolfe. [CUDA tests](../tests/test_cuda_lbfgs.py) · [Installed-wheel evidence](data/lbfgs-cuda-recheck/cuda-installed-checks.json)

## Results

The 72 primary and 36 extended CUDA Python trials completed without worker errors. The 78 primary Apple Python trials, 39 extended trials, and 12 native Julia/NeXDE trials also completed. Every completed trial in those runs reached its full accepted-update budget. Maximum relative differences from the initial NeXDE objective and full gradient were 4.45 × 10⁻¹⁶ and 4.64 × 10⁻¹⁶ on CUDA and 4.45 × 10⁻¹⁶ and 1.45 × 10⁻¹⁵ in the Apple Python primary panel. No trial passed the 150-update Poisson loss target. All Python arms passed the joint Poisson target in the 600-update replay, and every heat arm passed the joint target at 150 updates. [Apple Python 150](data/lbfgs-cuda-recheck/apple-150.jsonl) · [Apple Python 600](data/lbfgs-cuda-recheck/apple-poisson-600.jsonl) · [Apple native Julia](data/lbfgs-cuda-recheck/apple-neuralpde.jsonl) · [CUDA Python 150](data/lbfgs-cuda-recheck/cuda-150.jsonl) · [CUDA Python 600](data/lbfgs-cuda-recheck/cuda-poisson-600.jsonl)

With shared SciPy, NeXDE passed the fixed-budget quality gate in 17 of 18 heat seed pairs on each device and in 13 of 18 Apple and 11 of 18 CUDA Poisson seed pairs at 600 updates, against the six released Python libraries. It used less cold time, warm time, and peak RAM in every qualifying pair. Across both workloads, it reached the absolute loss and error targets sooner in all 36 pairs on each device. The compiled JAX controls show several crossovers. On Apple heat, native NeXDE spent 23.1% more warm time than JAX JVP in the two qualifying pairs. On CUDA heat, NeXDE spent 5.3% more warm time than compiled JAX jet AD in the two qualified pairs. In the extended Poisson CUDA runs, NeXDE spent 30.2% and 28.7% less warm time in the qualifying JAX JVP and JAX jet AD pairs, respectively.

The native CUDA strong-Wolfe route recorded a 0.468 s median warm fit on heat, down from 1.223 s for native Armijo. One of three native heat pairs against DeepXDE met the fixed-budget endpoint tolerances, and one of three met them on Poisson at 600 updates. Strong Wolfe reached the common target sooner than the native DeepXDE route in all three seeds on each of those workloads. On Apple heat, two of three native NeXDE/NeuralPDE pairs qualified for fixed-budget speed comparisons.

### NeuralPDE.jl CUDA coverage

NeuralPDE.jl 7.5.0 completed all six Apple problem-seed runs at 150 accepted updates. CUDA.jl 6.4.2 detected the NVIDIA GPU and scalar fallback was disabled for the exact-derivative heat probe. Passing CUDA float64 collocation arrays to symbolically construct the problem hit host scalar indexing. Moving the arrays after symbolic lowering reached Enzyme compilation, which aborted with an LLVM assertion while handling a BLAS derivative on both Enzyme 0.13.221 and 0.13.222. The CUDA table leaves this fixture unscored. NeuralPDE.jl documents a separate GPU training workflow. [Probe outcomes](data/lbfgs-cuda-recheck/neuralpde-cuda-probe.json) · [NeuralPDE GPU tutorial](https://docs.sciml.ai/NeuralPDE/stable/tutorials/gpu/)

### Paired timing and RAM changes

The changes below express NeXDE relative to the named control. Negative values indicate lower time or RAM and use the median of the same-seed ratios. Apple uses NeXDE native CPU and CUDA uses NeXDE CUDA-XLA. The raw logs and auditors retain every miss and the separate time-to-target checks.

#### Apple M3 Max CPU

| Shared SciPy control | Heat matched | Heat cold | Heat warm | Heat RAM | Poisson matched | Poisson cold | Poisson warm | Poisson RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | -84.3% | -52.7% | -80.7% | 2/3 | -84.1% | -57.9% | -80.2% |
| NeuroDiffEq 0.7.0 | 3/3 | -83.9% | -56.8% | -79.9% | 3/3 | -82.3% | -61.2% | -79.7% |
| PINA 0.3.2.post2611 | 3/3 | -85.0% | -57.8% | -80.6% | 3/3 | -84.2% | -63.7% | -80.0% |
| TorchPhysics 1.1.2 | 2/3 | -82.8% | -51.9% | -75.9% | 1/3 | -82.0% | -57.9% | -78.6% |
| PhysicsNeMo 2.3.0 | 3/3 | -83.1% | -61.5% | -75.9% | 2/3 | -81.2% | -57.4% | -76.8% |
| PINNx 0.0.4 | 3/3 | -84.8% | -15.8% | -83.6% | 2/3 | -84.4% | -47.6% | -85.3% |
| Compiled JAX JVP | 2/3 | -41.4% | +23.1% | -64.1% | 1/3 | -44.4% | -21.1% | -66.6% |
| Compiled JAX jet AD | 1/3 | -48.6% | -24.0% | -69.6% | 2/3 | -55.7% | -50.8% | -71.7% |

#### NVIDIA RTX PRO 5000 Blackwell

| Shared SciPy control | Heat matched | Heat cold | Heat warm | Heat RAM | Poisson matched | Poisson cold | Poisson warm | Poisson RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | -33.2% | -40.4% | -33.9% | 2/3 | -46.5% | -64.5% | -33.5% |
| NeuroDiffEq 0.7.0 | 2/3 | -31.9% | -47.7% | -32.9% | 2/3 | -44.6% | -64.3% | -32.4% |
| PINA 0.3.2.post2611 | 3/3 | -53.5% | -53.9% | -46.1% | 2/3 | -59.1% | -69.5% | -45.9% |
| TorchPhysics 1.1.2 | 3/3 | -56.0% | -42.2% | -36.4% | 2/3 | -58.5% | -62.6% | -35.8% |
| PhysicsNeMo 2.3.0 | 3/3 | -29.0% | -20.7% | -32.3% | 2/3 | -32.8% | -41.6% | -32.3% |
| PINNx 0.0.4 | 3/3 | -68.8% | -56.3% | -40.0% | 1/3 | -66.0% | -42.7% | -40.6% |
| Compiled JAX JVP | 3/3 | -18.3% | -52.3% | -0.8% | 1/3 | -18.7% | -30.2% | -2.2% |
| Compiled JAX jet AD | 2/3 | -12.5% | +5.3% | -2.2% | 2/3 | -28.5% | -28.7% | -2.0% |

### Timings, memory, loss, and held-out error

Each cell is a median over three seeds. Time-to-target medians use seeds that met both absolute criteria. Rows labeled native use the library optimizer and the specified line search. NeuralPDE.jl uses native Optim.jl. Other rows use SciPy.

#### Heat, 150 accepted updates on Apple CPU

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 | Accepted | Target hits | Target time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | 1.047 | 0.352 | 110.8 | 0.00171947 | 0.511% | 150 | 3/3 | 0.827 |
| NeXDE CPU-XLA | 1.720 | 0.245 | 319.8 | 0.00169867 | 0.622% | 150 | 3/3 | 1.502 |
| DeepXDE 1.15.1 | 6.706 | 0.746 | 574.8 | 0.0016683 | 0.544% | 150 | 3/3 | 6.011 |
| NeuroDiffEq 0.7.0 | 6.271 | 0.816 | 551.3 | 0.00165202 | 0.571% | 150 | 3/3 | 5.618 |
| PINA 0.3.2.post2611 | 6.755 | 0.834 | 569.6 | 0.00165202 | 0.571% | 150 | 3/3 | 6.061 |
| TorchPhysics 1.1.2 | 6.104 | 0.749 | 467.5 | 0.00176725 | 0.562% | 150 | 3/3 | 5.434 |
| PhysicsNeMo 2.3.0 | 6.228 | 0.929 | 473.8 | 0.00169627 | 0.555% | 150 | 3/3 | 5.232 |
| PINNx 0.0.4 | 7.301 | 0.419 | 675.4 | 0.00167899 | 0.560% | 150 | 3/3 | 6.595 |
| Compiled JAX JVP | 1.848 | 0.294 | 314.4 | 0.00145141 | 0.609% | 150 | 3/3 | 1.599 |
| Compiled JAX jet AD | 2.039 | 0.468 | 363.6 | 0.00166341 | 0.468% | 150 | 3/3 | 1.780 |
| NeXDE native CPU, Armijo | 0.596 | 0.346 | 75.6 | 0.00245727 | 0.867% | 150 | 3/3 | 0.451 |
| NeXDE CPU-XLA, native Armijo | 1.649 | 0.386 | 302.8 | 0.00196836 | 0.633% | 150 | 3/3 | 1.452 |
| DeepXDE / PyTorch, native strong Wolfe | 7.338 | 0.859 | 603.9 | 0.0016738 | 0.684% | 150 | 3/3 | 6.417 |
| NeuralPDE.jl 7.5.0 / Optim.jl 2.3.2 | 75.441 | 3.415 | 2501.9 | 0.00178077 | 0.725% | 150 | 3/3 | 72.861 |

#### Heat, 150 accepted updates on NVIDIA CUDA

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 | Accepted | Target hits | Target time (s) | Peak backend GPU allocation (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE CUDA-XLA | 3.441 | 0.342 | 955.4 | 0.0012864 | 0.557% | 150 | 3/3 | 2.947 | 32.2 |
| DeepXDE 1.15.1 | 5.161 | 0.571 | 1447.5 | 0.00173354 | 0.634% | 150 | 3/3 | 3.920 | 122.3 |
| NeuroDiffEq 0.7.0 | 5.035 | 0.646 | 1425.7 | 0.00166307 | 0.517% | 150 | 3/3 | 3.781 | 124.3 |
| PINA 0.3.2.post2611 | 7.499 | 0.741 | 1773.4 | 0.00164035 | 0.572% | 150 | 3/3 | 5.861 | 189.5 |
| TorchPhysics 1.1.2 | 7.824 | 0.589 | 1501.8 | 0.00173354 | 0.634% | 150 | 3/3 | 6.416 | 121.1 |
| PhysicsNeMo 2.3.0 | 4.792 | 0.436 | 1411.4 | 0.00166633 | 0.663% | 150 | 3/3 | 3.626 | 97.6 |
| PINNx 0.0.4 | 11.035 | 0.753 | 1593.6 | 0.00166255 | 0.544% | 150 | 3/3 | 9.481 | 32.1 |
| Compiled JAX JVP | 4.265 | 0.694 | 961.8 | 0.00170973 | 0.586% | 150 | 3/3 | 3.551 | 32.1 |
| Compiled JAX jet AD | 3.924 | 0.319 | 975.7 | 0.00171547 | 0.608% | 150 | 3/3 | 3.387 | 32.4 |
| NeXDE CUDA-XLA, native Armijo | 5.066 | 1.223 | 955.5 | 0.00211473 | 0.751% | 150 | 3/3 | 4.285 | 32.7 |
| NeXDE CUDA-XLA, native strong Wolfe | 4.097 | 0.468 | 950.1 | 0.00181416 | 0.719% | 150 | 3/3 | 3.589 | 32.7 |
| DeepXDE / PyTorch, native strong Wolfe | 5.778 | 1.096 | 1539.2 | 0.00127493 | 0.517% | 150 | 3/3 | 4.271 | 129.7 |
| NeuralPDE.jl 7.5.0 / Optim.jl 2.3.2 | — | — | — | — | — | — | — | — | — |

#### Poisson, 150 accepted updates on Apple CPU

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 | Accepted | Target hits | Target time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | 0.777 | 0.137 | 94.2 | 0.11186 | 3.634% | 150 | 0/3 | — |
| NeXDE CPU-XLA | 1.572 | 0.135 | 310.1 | 0.102123 | 3.273% | 150 | 0/3 | — |
| DeepXDE 1.15.1 | 6.505 | 0.318 | 485.5 | 0.105989 | 3.303% | 150 | 0/3 | — |
| NeuroDiffEq 0.7.0 | 5.929 | 0.341 | 459.3 | 0.107342 | 3.347% | 150 | 0/3 | — |
| PINA 0.3.2.post2611 | 6.737 | 0.376 | 477.2 | 0.107342 | 3.347% | 150 | 0/3 | — |
| TorchPhysics 1.1.2 | 6.155 | 0.325 | 446.8 | 0.103795 | 3.391% | 150 | 0/3 | — |
| PhysicsNeMo 2.3.0 | 5.650 | 0.315 | 422.4 | 0.109551 | 3.607% | 150 | 0/3 | — |
| PINNx 0.0.4 | 7.007 | 0.262 | 662.2 | 0.102554 | 3.062% | 150 | 0/3 | — |
| Compiled JAX JVP | 1.704 | 0.175 | 310.2 | 0.108349 | 3.642% | 150 | 0/3 | — |
| Compiled JAX jet AD | 1.909 | 0.275 | 346.5 | 0.104049 | 3.497% | 150 | 0/3 | — |
| NeXDE native CPU, Armijo | 0.355 | 0.138 | 58.8 | 0.1157 | 3.695% | 150 | 0/3 | — |
| NeXDE CPU-XLA, native Armijo | 1.600 | 0.289 | 292.0 | 0.110951 | 3.657% | 150 | 0/3 | — |
| DeepXDE / PyTorch, native strong Wolfe | 6.910 | 0.361 | 490.3 | 0.0913456 | 3.219% | 150 | 0/3 | — |
| NeuralPDE.jl 7.5.0 / Optim.jl 2.3.2 | 82.425 | 1.118 | 2305.6 | 0.106194 | 3.418% | 150 | 0/3 | — |

#### Poisson, 150 accepted updates on NVIDIA CUDA

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 | Accepted | Target hits | Target time (s) | Peak backend GPU allocation (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE CUDA-XLA | 3.402 | 0.263 | 946.7 | 0.108467 | 3.837% | 150 | 0/3 | — | 8.1 |
| DeepXDE 1.15.1 | 5.244 | 0.688 | 1422.3 | 0.105786 | 3.324% | 150 | 0/3 | — | 81.9 |
| NeuroDiffEq 0.7.0 | 5.171 | 0.745 | 1399.2 | 0.111905 | 3.292% | 150 | 0/3 | — | 81.2 |
| PINA 0.3.2.post2611 | 8.270 | 0.973 | 1748.3 | 0.111905 | 3.292% | 150 | 0/3 | — | 111.2 |
| TorchPhysics 1.1.2 | 8.120 | 0.795 | 1473.7 | 0.105786 | 3.324% | 150 | 0/3 | — | 101.7 |
| PhysicsNeMo 2.3.0 | 5.162 | 0.425 | 1405.0 | 0.105786 | 3.324% | 150 | 0/3 | — | 71.9 |
| PINNx 0.0.4 | 11.637 | 0.487 | 1595.2 | 0.108297 | 3.552% | 150 | 0/3 | — | 8.1 |
| Compiled JAX JVP | 4.171 | 0.405 | 963.6 | 0.106688 | 3.448% | 150 | 0/3 | — | 8.1 |
| Compiled JAX jet AD | 4.021 | 0.329 | 963.4 | 0.104228 | 3.164% | 150 | 0/3 | — | 8.2 |
| NeXDE CUDA-XLA, native Armijo | 4.760 | 1.167 | 951.5 | 0.113584 | 3.459% | 150 | 0/3 | — | 8.6 |
| NeXDE CUDA-XLA, native strong Wolfe | 4.095 | 0.397 | 948.3 | 0.116811 | 4.034% | 150 | 0/3 | — | 8.6 |
| DeepXDE / PyTorch, native strong Wolfe | 5.858 | 1.157 | 1533.6 | 0.0913621 | 3.338% | 150 | 0/3 | — | 83.4 |
| NeuralPDE.jl 7.5.0 / Optim.jl 2.3.2 | — | — | — | — | — | — | — | — | — |

#### Poisson, 600 accepted updates on Apple CPU

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 | Accepted | Target hits | Target time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | 1.293 | 0.581 | 101.7 | 0.000845157 | 0.192% | 600 | 3/3 | 0.830 |
| NeXDE CPU-XLA | 2.308 | 0.594 | 310.4 | 0.000855538 | 0.242% | 600 | 3/3 | 1.746 |
| DeepXDE 1.15.1 | 8.094 | 1.396 | 518.5 | 0.000953645 | 0.230% | 600 | 3/3 | 6.605 |
| NeuroDiffEq 0.7.0 | 7.380 | 1.510 | 491.8 | 0.00112073 | 0.229% | 600 | 3/3 | 5.827 |
| PINA 0.3.2.post2611 | 8.196 | 1.600 | 495.8 | 0.00112073 | 0.229% | 600 | 3/3 | 6.591 |
| TorchPhysics 1.1.2 | 7.190 | 1.390 | 474.4 | 0.000845122 | 0.222% | 600 | 3/3 | 5.753 |
| PhysicsNeMo 2.3.0 | 6.555 | 1.337 | 422.2 | 0.000809823 | 0.230% | 600 | 3/3 | 5.173 |
| PINNx 0.0.4 | 8.071 | 1.104 | 663.1 | 0.000890487 | 0.238% | 600 | 3/3 | 6.844 |
| Compiled JAX JVP | 2.325 | 0.742 | 304.1 | 0.000927088 | 0.194% | 600 | 3/3 | 1.710 |
| Compiled JAX jet AD | 2.921 | 1.175 | 344.5 | 0.00117181 | 0.251% | 600 | 3/3 | 1.981 |
| NeXDE native CPU, Armijo | 0.868 | 0.604 | 66.8 | 0.00100143 | 0.212% | 600 | 3/3 | 0.419 |
| NeXDE CPU-XLA, native Armijo | 2.608 | 1.254 | 294.2 | 0.00103177 | 0.278% | 600 | 3/3 | 1.609 |
| DeepXDE / PyTorch, native strong Wolfe | 8.170 | 1.579 | 512.7 | 0.00107267 | 0.237% | 600 | 3/3 | 6.610 |

#### Poisson, 600 accepted updates on NVIDIA CUDA

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 | Accepted | Target hits | Target time (s) | Peak backend GPU allocation (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE CUDA-XLA | 4.236 | 1.099 | 949.4 | 0.00102807 | 0.214% | 600 | 3/3 | 3.126 | 8.1 |
| DeepXDE 1.15.1 | 7.606 | 3.000 | 1424.8 | 0.00109587 | 0.242% | 600 | 3/3 | 4.738 | 85.3 |
| NeuroDiffEq 0.7.0 | 7.455 | 3.055 | 1400.7 | 0.00097595 | 0.181% | 600 | 3/3 | 4.443 | 87.6 |
| PINA 0.3.2.post2611 | 10.365 | 3.844 | 1749.5 | 0.00097595 | 0.181% | 600 | 3/3 | 6.502 | 120.4 |
| TorchPhysics 1.1.2 | 10.050 | 2.881 | 1475.5 | 0.00109587 | 0.242% | 600 | 3/3 | 6.891 | 114.6 |
| PhysicsNeMo 2.3.0 | 6.148 | 1.944 | 1403.9 | 0.00109587 | 0.242% | 600 | 3/3 | 3.845 | 71.9 |
| PINNx 0.0.4 | 12.821 | 1.983 | 1597.6 | 0.000851739 | 0.220% | 600 | 3/3 | 10.407 | 8.1 |
| Compiled JAX JVP | 5.209 | 1.676 | 960.2 | 0.00100224 | 0.233% | 600 | 3/3 | 3.663 | 8.1 |
| Compiled JAX jet AD | 5.316 | 1.408 | 964.1 | 0.000986767 | 0.243% | 600 | 3/3 | 3.931 | 8.2 |
| NeXDE CUDA-XLA, native Armijo | 8.903 | 4.991 | 953.3 | 0.0012723 | 0.252% | 600 | 3/3 | 5.090 | 8.7 |
| NeXDE CUDA-XLA, native strong Wolfe | 5.268 | 1.653 | 953.9 | 0.00204068 | 0.260% | 600 | 3/3 | 3.835 | 8.7 |
| DeepXDE / PyTorch, native strong Wolfe | 9.510 | 4.805 | 1535.3 | 0.00102989 | 0.238% | 600 | 3/3 | 5.224 | 88.1 |

## Reproduce and audit

Recreate the Apple Python environments using the [original CPU locks](data/cpu-lbfgs-workshop/environments/), replacing the NeXDE wheel with a build from the listed package inputs. Keep the CPython ABI for each environment. Copy `benchmarks/` to a scratch directory and place [the replay plan](data/lbfgs-cuda-recheck/apple-150-plan.json) at `benchmarks/data/cpu-lbfgs-workshop/plan.json` inside the copy. For the 600-update replay use [the follow-up replay plan](data/lbfgs-cuda-recheck/apple-poisson-600-plan.json) at that same scratch location. Both plans record the measured wheel hashes for auditing the archived runs. To score a fresh build, put its wheel hashes in the scratch plan. Preserve the archived replay plans for audits. Set `JAX_ENABLE_X64=true` before running the original installed-wheel comparison. [Apple replay commands](cpu-lbfgs-workshop.md#reproduce-and-audit)

On Linux, install a CPython 3.12 build in the four benchmark environments. The CUDA raw metadata lists each environment's library versions. The common GPU stack was JAX CUDA 12 and PyTorch 2.10.0+cu130, with PyTorch 2.13.0+cu130 in the PhysicsNeMo environment to satisfy its released requirement. Select the physical GPU by UUID and pass the installed wheel.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -B benchmarks/compare_cuda_lbfgs.py \
  --env-root "$NEXDE_BENCH_ENVS" --wheel "$NEXDE_LINUX_WHEEL" --panel primary > cuda-150.jsonl
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -B benchmarks/compare_cuda_lbfgs.py \
  --env-root "$NEXDE_BENCH_ENVS" --wheel "$NEXDE_LINUX_WHEEL" --panel poisson-600 > cuda-poisson-600.jsonl

python -B benchmarks/audit_cuda_lbfgs.py cuda-150.jsonl --wheel-sha256 "$NEXDE_LINUX_WHEEL_SHA256"
python -B benchmarks/audit_cuda_lbfgs.py cuda-poisson-600.jsonl --wheel-sha256 "$NEXDE_LINUX_WHEEL_SHA256"
```

The [CPU auditor](audit_cpu_lbfgs.py) checks the Apple data against the corresponding replay plan. The CUDA auditor checks trial coverage, input and wheel digests, objective and gradient agreement, accepted counts, per-check losses and errors, memory, and both timing gates. The Julia CPU panel uses the [locked Julia project](data/cpu-lbfgs-workshop/julia-env/) with the 150-update Apple replay plan. [Julia runner](compare_neuralpde_lbfgs.py) · [Raw artifact checksums](data/lbfgs-cuda-recheck/SHA256SUMS)

To reproduce the NeuralPDE CUDA probe, copy the Julia project and benchmark sources to a scratch tree, add CUDA.jl 6.4.2, and apply one probe patch with `git apply --unidiff-zero` to the scratch copy. Run the Julia benchmark worker with the heat case, seed `80317`, and a smoke cap of 10. The patches keep the exact Enzyme derivative and frozen Optim configuration. [Symbolic placement probe](data/lbfgs-cuda-recheck/neuralpde-cuda-symbolic.patch) · [Post-lowering placement probe](data/lbfgs-cuda-recheck/neuralpde-cuda-remake.patch)
