# NeXDE

![NeXDE Triangle Mesh logo with two coupled heat fields](https://raw.githubusercontent.com/Lakshay-13/NeXDE/main/assets/brand/banner.png)

**Physics-informed neural solvers with native differentiation for CPU, Apple Metal, and NVIDIA CUDA.**

Fit differential equations directly from their residuals, initial and boundary conditions, and available observations. NeXDE can approximate a field without labeled solution data, estimate unknown parameters from measurements, or learn one model for a family of problems. Define the problem in Python or JSON, then evaluate the callable field and check its error on independent points. [Seven-library speed and accuracy comparison](#published-library-benchmarks)

## Install

Install the stable release from PyPI.

```sh
python -m pip install nexde
python -c "import nexde; print(nexde.__version__)"
```

The distribution, import, and CLI are named `nexde`. Install the development version from a source checkout with `python -m pip install .`. [PyPI package](https://pypi.org/project/nexde/) · [Release workflow](https://github.com/Lakshay-13/NeXDE/blob/main/docs/releasing.md)

## Define and fit a problem

### Coupled PDEs

Fit two temperature fields that diffuse along a rod and exchange heat. Pass one residual per equation and name the output fields. The initial condition applies both residuals at `t=0`. The hard factors impose zero temperature at both ends for all times.

```python
from nexde import Condition, solver_2d

system = solver_2d(
    (0, 1), (0, 1), axes=("x", "t"), fields=("u", "v"),
    equations=[
        "D(u,t) - D(u,x,x)/pi**2 - 0.5*(v-u)",
        "D(v,t) - D(v,x,x)/pi**2 - 0.5*(u-v)",
    ],
    conditions=[Condition.initial({"t": "low"}, ["u - sin(pi*x)", "v"])],
    hard_constraints={name: {"factor": "x*(1-x)"} for name in ("u", "v")},
    train_generator="halton",
    training={"hidden": [20, 20], "interior": 256, "optimizer": "lbfgs"},
)

fit = system.fit(200, seed=21)
print(fit([[0.5, 0.5]]))  # approximately [[0.4872, 0.1193]]
```

The full example uses separate generators for training and validation and checks each field at independent points. Use `nexde example coupled-heat` for the equivalent JSON problem. [Runnable coupled PDE](https://github.com/Lakshay-13/NeXDE/blob/main/examples/coupled_heat.py) · [JSON problem](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/data/coupled-heat.json)

### ODEs and repeated fits

This ODE imposes `u(0) = 1` and checks the fitted field against the analytic solution `1 + 2*x`. Wrap calls that launch multiple workers in the usual Python main guard when running from a script.

```python
from nexde import Condition, solver_1d


def main():
    problem = solver_1d(
        (0, 1),
        equations="D(u,x) - 2",
        conditions=[Condition.initial({"x": "low"}, "u - 1")],
        train_generator={"type": "gauss_legendre", "shape": 12},
        validation_generator={"type": "grid", "shape": 64},
        reference="1 + 2*x",
        training={"hidden": [], "optimizer": "lbfgs", "accuracy_target": 1e-5},
    )
    fits = problem.fit(35, repeats=3, workers=2, seed=19)
    print(fits[0]([[0.25], [0.50]]))  # approximately [[1.5], [2.0]]
    print(fits[0].report["validation"])
    fits[0].save("solution.npz")


if __name__ == "__main__":
    main()
```

Use `solver_2d` or `solver_nd` for space–time and higher-dimensional systems, `bundle_solver` to bind inputs over ranges, or `solve(example("inverse"))` to get started with a packaged inverse ODE. Terms can use mixed and higher derivatives, custom callbacks, hard constraints, and independent generators. Repeats also accept explicit `seeds` and choose multiprocessing or optional Ray through `executor`. [Runnable Python examples](https://github.com/Lakshay-13/NeXDE/blob/main/examples/public_solvers.py) · [Repeat settings](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#repeat-a-fit) · [Python API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md)

| Workflow | Public entry point or example |
|---|---|
| Forward and inverse ODEs/PDEs, coupled fields, unknown coefficients | [Dimension-specific solvers](https://github.com/Lakshay-13/NeXDE/blob/main/examples/public_solvers.py) · [Coupled heat](https://github.com/Lakshay-13/NeXDE/blob/main/examples/coupled_heat.py) · [Inverse coefficient field](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/data/inverse-field.json) |
| Differential-algebraic systems with hidden constraints | [DAE builder and consistent initial values](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#fit-a-differential-algebraic-equation) · [Index-three example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/index_reduced_dae.py) |
| Bundle solutions, parameterized forcing, spherical coordinates | [Bundle API](https://github.com/Lakshay-13/NeXDE/blob/main/examples/public_solvers.py) · [Function inputs](https://github.com/Lakshay-13/NeXDE/blob/main/examples/sensor_bundle.py) · [Spherical shell](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/data/spherical.json) |
| Complex domains, interfaces, conditions, adaptive and nonlocal residuals | [Interface](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/data/interface.json) · [Collocation generators](https://github.com/Lakshay-13/NeXDE/blob/main/examples/collocation_generators.py) · [Nonlocal equations](https://github.com/Lakshay-13/NeXDE/blob/main/examples/nonlocal_equations.py) · [Adaptive quadrature](https://github.com/Lakshay-13/NeXDE/blob/main/examples/adaptive_quadrature.py) |
| DeepONet, Fourier and unstructured mesh operators | [DeepONet](https://github.com/Lakshay-13/NeXDE/blob/main/examples/neural_operator.py) · [Fourier](https://github.com/Lakshay-13/NeXDE/blob/main/examples/fourier_operator.py) · [Mesh](https://github.com/Lakshay-13/NeXDE/blob/main/examples/mesh_operator.py) |
| Rotation-equivariant scalar and vector mesh fields | [Rotated triangle and tetrahedron examples](https://github.com/Lakshay-13/NeXDE/blob/main/examples/equivariant_mesh.py) · [Mesh equivariance API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#rotate-scalar-and-vector-mesh-fields) |
| Time-dependent mesh systems and trajectory prediction | [Fixed meshes](https://github.com/Lakshay-13/NeXDE/blob/main/examples/temporal_mesh.py) · [Prescribed moving meshes](https://github.com/Lakshay-13/NeXDE/blob/main/examples/moving_mesh.py) · [Spectral time mixing](https://github.com/Lakshay-13/NeXDE/blob/main/examples/spectral_mesh.py) · [Space-time mesh API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#fit-a-time-dependent-mesh-system) |
| Multi-fidelity, stochastic paths and posterior uncertainty | [Multi-fidelity](https://github.com/Lakshay-13/NeXDE/blob/main/examples/multifidelity.py) · [Stochastic paths](https://github.com/Lakshay-13/NeXDE/blob/main/examples/stochastic_process.py) · [Bayesian inverse problem](https://github.com/Lakshay-13/NeXDE/blob/main/examples/bayesian_inverse.py) |

The feature matrix compares public workflows and known gaps against DeepXDE, NeuroDiffEq, PINA, TorchPhysics, NVIDIA PhysicsNeMo, PINNx, and NeuralPDE.jl. It links to tests and worked examples. [Feature matrix](https://github.com/Lakshay-13/NeXDE/blob/main/docs/feature-matrix.md)

## Choose a device

| `device=` | Runtime | Precision |
|---|---|---|
| `"cpu"` | NumPy and an optional C++ derivative extension | float64 default, float32 |
| `"cpu-xla"` | JAX/XLA via `nexde[xla]` | float64 default, float32 |
| `"metal"` | MLX and native Metal kernels via `nexde[metal]` on Apple silicon | float32 |
| `"mps"` | MPS-enabled PyTorch via `nexde[torch]` | float32 |
| `"cuda"` | CUDA-enabled PyTorch; `compile=True` enables compilation | float32 default, float64 |
| `"cuda-mlx"` | MLX and native CUDA kernels via `nexde[cuda12]` or `nexde[cuda13]` on Linux | float32 |
| `"cuda-xla"` | JAX/XLA via `nexde[xla-cuda12]` or a compatible CUDA build | float32 default, float64 |

For example, install the Metal extra with `python -m pip install "nexde[metal]"`. From a source checkout, use `python -m pip install ".[metal]"`.

Install the compiled CPU route with `python -m pip install "nexde[xla]"`. Pass `device="cpu-xla"` in Python or try `nexde demo coupled-heat --device cpu-xla`. [Linux fixed-update comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu-xla.md)

Run `nexde device-info --device metal` to check a route. An explicit GPU request produces a device error if its runtime is unavailable. [Device verification and precision](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/README.md#installed-device-checks)

With MLX 0.32.5 and later, NeXDE uses full float32 matrix multiplication within each fit and prediction. For older MLX versions on Metal, launch Python with `MLX_ENABLE_TF32=0` to request the same precision. [MLX numerical precision](https://ml-explore.github.io/mlx/build/html/usage/precision.html)

On `cuda-mlx`, pass `compile=False` in Python or `--no-compile` on the CLI to skip graph compilation. NeXDE ships CUDA kernels for common tanh derivative patterns and fixed affine residuals on this route. The derivative kernels preserve the eager solver's float32 operation order. [Python example](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#choose-cuda-compilation)

Pass `devices=[0, 1]` with `device="cuda-xla"` to share one compiled Adam or L-BFGS fit across local GPUs. PINNs split collocation rows, Fourier operators assign complete grids, and mesh operators assign whole graphs or trajectories. The same collective operations run on logical CPU-XLA devices. [Python, CLI, and JSON examples](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#share-one-fit-across-xla-devices)

## What makes it fast

For built-in equations, the solver identifies the coordinate derivatives each residual needs. It propagates those partials and their prerequisites through the network, then backpropagates through the same plan to compute gradients with respect to the weights. This avoids building a general-purpose autodiff graph for repeated coordinate differentiation. Common derivative operations can use fused C++, Metal, and CUDA kernels. CPU Adam binds eligible fixed affine residual weights once. Compiled JAX/XLA routes can run multiple Adam updates per dispatch, and L-BFGS can reuse the accepted value and gradient between steps. MLX powers the Apple Metal route.

Fourier fits on XLA and MLX cache the retained modes of eligible fixed grids. For a periodic linear trunk, NeXDE differentiates the inputs once. CPU XLA can apply a small bank of retained modes by matrix multiplication. On Apple Metal, a bounded fixed basis represents the affine trunk and its derivatives as one matrix product, with a matching transpose for training. DeepONet reuses coordinate and sensor derivatives across eligible Cartesian grids. Mesh operators batch local stencil solves during preparation and process blocks of complete meshes on Linux CPU to limit intermediate allocations. [Fourier and startup results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)

The native CPU route loads NumPy and the optional C++ extension. Python loads solver and tool modules as their public names are requested. On eligible scalar-output problems, a C++ kernel computes the propagated derivative where the hidden-layer backward pass consumes it, avoiding a separate hidden-width array. The lighter process helps cold time and peak RAM. XLA carries compilation and runtime costs that can pay off in warm fitting on larger batches. [CPU derivative implementation](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/jets.py) · [Scalar-output kernel replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/scalar-readout/README.md)

A matched DeepXDE ablation replaced its derivative interface with direct PyTorch. That saved 0.7% of warm fit time on CPU and 1.8% on Metal. Under the same model, points, initialization, and optimizer, NeXDE’s earlier native solver took 42.2% and 76.9% less warm fit time than the direct PyTorch control, respectively. The Metal comparison used MLX for NeXDE and PyTorch MPS for both controls. The ablation changes the solver and runtime together when it compares NeXDE with direct PyTorch. Its wrapper-only arm measures the cost of DeepXDE's derivative interface. [Ablation](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/deepxde-ablation.md#why-the-deepxde-result-is-larger)

## Compare libraries

The primary comparison runs every solver to the same optimizer budget with the same seed, starting weights, data, and precision. On the full-batch Adam suite, each update is one epoch, and both solvers must report all 1,500 updates even if they reach the held-out target sooner. The loss comparison evaluates the same weighted objective at each solver's final parameters. NeXDE qualifies with a lower loss or one within 5% of the comparator, with a numerical floor for very small losses. Both solvers must also pass independent held-out accuracy checks. Fresh time includes startup, setup, compilation, fitting, and validation. Warm fit time and time to the independent error target have separate clocks. The tables retain slower runs and missed gates. [Benchmark index](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/README.md) · [Equal-update scoring](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/equal-updates.md)

### Published-library benchmarks

The installed NeXDE 0.9.4.dev64 preview ran two PDEs against seven released libraries on an Apple M3 Max CPU. Each pair shares float64 starting weights, model, seed, samples, and learning rates. Every measured arm reports the observed count for 1,500 full-batch Adam updates. Timing, peak process RAM, loss, and error show the NeXDE median followed by the comparator median. Cold total includes process launch through final validation. Warm fit sums synchronized training blocks after the first block. Time changes are medians of same-seed ratios. [Every seed and method](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev64-three-seed.md)

#### 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Cold total s | Warm fit s | Peak RAM MiB | Cold / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 1.185 / 6.201 | 1.059 / 2.923 | 50.2 / 487.6 | −80.9% / −63.7% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.182 / 6.103 | 1.056 / 3.096 | 50.1 / 471.8 | −80.6% / −65.9% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| PINA 0.3.2.post2611 | 3/3 | 1.207 / 4.780 | 1.061 / 3.336 | 49.3 / 413.0 | −74.7% / −68.2% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.286 / 7.253 | 1.135 / 2.922 | 51.6 / 457.7 | −82.3% / −61.1% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.203 / 4.192 | 1.058 / 2.861 | 49.3 / 355.9 | −71.3% / −63.0% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.184 / 5.241 | 1.057 / 1.931 | 49.9 / 669.6 | −77.5% / −45.3% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.186 / 90.269 | 1.057 / 10.878 | 50.0 / 2643.0 | −98.7% / −90.3% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

#### 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Cold total s | Warm fit s | Peak RAM MiB | Cold / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 3.100 / 10.157 | 2.906 / 6.723 | 66.0 / 606.4 | −69.5% / −56.7% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.110 / 10.466 | 2.912 / 7.302 | 66.0 / 606.3 | −70.3% / −60.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| PINA 0.3.2.post2611 | 3/3 | 3.137 / 9.055 | 2.919 / 7.497 | 66.2 / 556.1 | −65.3% / −61.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.200 / 11.197 | 2.981 / 6.721 | 68.5 / 512.4 | −71.4% / −55.6% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.133 / 9.505 | 2.913 / 7.995 | 66.3 / 414.5 | −67.1% / −63.6% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.094 / 6.766 | 2.901 / 3.519 | 66.1 / 686.3 | −54.2% / −17.6% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 3.114 / 102.288 | 2.912 / 30.864 | 66.5 / 2672.2 | −96.9% / −90.5% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |

42 of 42 same-seed pairs passed the final-loss and held-out accuracy checks. NeXDE used less cold time, warm time, and peak process RAM in all 42 pairs. The median paired RAM reduction was 89.1%. All 42 cold-time wins also hold on the common process-to-exit clock. The largest absolute same-seed final-loss difference was 0.198%. Paired median warm time saved ranged from 17.6% to 90.5%. NeuralPDE.jl's fresh clock includes Julia startup, symbolic lowering, and Enzyme compilation. [Frozen comparison rules](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/nexde-protocol.md#frozen-direct-comparison) · [Independent audit](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev64-three-seed.md#verify-the-reported-values) · [Earlier dev62 replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev62-three-seed.md)

A fresh replay of the middle seed against all seven libraries reproduced the cold, warm, and peak-RAM wins in all 14 pairs at 1,500 observed updates and comparable held-out accuracy. [Fresh replay and checksums](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev64-three-seed.md#fresh-middle-seed-replay)

### Linux CPU route comparison

This panel uses 8,192-point 2D Poisson on the Xeon w7-2475X. Values are medians across the same three seeds at 1,500 observed Adam updates. The native route has the smallest process footprint. CPU-XLA compiles blocks of updates and has the shortest warm time in this case. The seven-library Apple CPU panel uses different workloads and a different host. [Linux timings, losses, and per-case results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu.md)

| Method | Cold total s | Warm fit s | Peak RAM MiB |
|---|---:|---:|---:|
| NeXDE native CPU | 40.933 | 39.415 | 99.8 |
| NeXDE CPU-XLA | 5.942 | 4.298 | 730.0 |
| PINNx 0.0.4 | 18.834 | 13.068 | 1397.4 |
| Compiled JAX, JVP | 8.445 | 6.154 | 752.2 |
| Compiled JAX, jet derivatives | 24.715 | 21.740 | 874.0 |

### L-BFGS on Apple CPU and NVIDIA CUDA

The development build reran seeds `80311`, `80317`, and `80329` with identical float64 inputs, networks, and training objectives on both devices. The main Python comparison uses shared SciPy L-BFGS-B. Each row reports median cold wall time through process exit, warm optimizer time after the first block, peak process RAM, final common loss, and held-out relative L2 error. NeuralPDE.jl completed the native Optim.jl comparison on Apple CPU. Its matched CUDA fixture failed during symbolic setup or derivative compilation across three attempts. [Full L-BFGS report, paired speed changes, and raw data](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/lbfgs-cuda-recheck.md)

**Heat with 4,096 interior points and 150 accepted updates**

Apple M3 Max CPU

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| NeXDE native CPU | 1.047 | 0.352 | 110.8 | 0.00171947 | 0.511% |
| NeXDE CPU-XLA | 1.720 | 0.245 | 319.8 | 0.00169867 | 0.622% |
| DeepXDE 1.15.1 | 6.706 | 0.746 | 574.8 | 0.0016683 | 0.544% |
| NeuroDiffEq 0.7.0 | 6.271 | 0.816 | 551.3 | 0.00165202 | 0.571% |
| PINA 0.3.2.post2611 | 6.755 | 0.834 | 569.6 | 0.00165202 | 0.571% |
| TorchPhysics 1.1.2 | 6.104 | 0.749 | 467.5 | 0.00176725 | 0.562% |
| PhysicsNeMo 2.3.0 | 6.228 | 0.929 | 473.8 | 0.00169627 | 0.555% |
| PINNx 0.0.4 | 7.301 | 0.419 | 675.4 | 0.00167899 | 0.560% |
| Compiled JAX JVP | 1.848 | 0.294 | 314.4 | 0.00145141 | 0.609% |
| Compiled JAX jet AD | 2.039 | 0.468 | 363.6 | 0.00166341 | 0.468% |
| NeuralPDE.jl 7.5.0 / Optim.jl 2.3.2 | 75.441 | 3.415 | 2501.9 | 0.00178077 | 0.725% |

NVIDIA RTX PRO 5000 Blackwell

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| NeXDE CUDA-XLA | 3.441 | 0.342 | 955.4 | 0.0012864 | 0.557% |
| DeepXDE 1.15.1 | 5.161 | 0.571 | 1447.5 | 0.00173354 | 0.634% |
| NeuroDiffEq 0.7.0 | 5.035 | 0.646 | 1425.7 | 0.00166307 | 0.517% |
| PINA 0.3.2.post2611 | 7.499 | 0.741 | 1773.4 | 0.00164035 | 0.572% |
| TorchPhysics 1.1.2 | 7.824 | 0.589 | 1501.8 | 0.00173354 | 0.634% |
| PhysicsNeMo 2.3.0 | 4.792 | 0.436 | 1411.4 | 0.00166633 | 0.663% |
| PINNx 0.0.4 | 11.035 | 0.753 | 1593.6 | 0.00166255 | 0.544% |
| Compiled JAX JVP | 4.265 | 0.694 | 961.8 | 0.00170973 | 0.586% |
| Compiled JAX jet AD | 3.924 | 0.319 | 975.7 | 0.00171547 | 0.608% |
| NeuralPDE.jl 7.5.0 / Optim.jl 2.3.2 | — | — | — | — | — |

On CUDA heat, NeXDE used 33.2% less cold time, 40.4% less warm time, and 33.9% less peak RAM than DeepXDE across the three matched seeds. Its median held-out error was 0.557% versus 0.634%, and median loss was 0.001286 versus 0.001734. On each device, 17 of 18 heat pairs against the six released Python libraries passed the quality gate. NeXDE used less time and RAM in all 17. Compiled JAX jet AD used less warm time than NeXDE in the two qualifying CUDA heat pairs. [Quality gates and elapsed time to target](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/lbfgs-cuda-recheck.md#paired-timing-and-ram-changes)

**2D Poisson with 1,024 interior points and 600 accepted updates**

Every completed run missed the Poisson loss target at 150 updates. All Python runs passed the joint loss and held-out error target in the 600-update follow-up. NeXDE used less cold time, warm time, and peak RAM in all 13 qualifying Apple pairs and all 11 qualifying CUDA pairs against the six released Python libraries.

<details>
<summary>Poisson timings, RAM, and accuracy on both devices</summary>

Apple M3 Max CPU

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| NeXDE native CPU | 1.293 | 0.581 | 101.7 | 0.000845157 | 0.192% |
| NeXDE CPU-XLA | 2.308 | 0.594 | 310.4 | 0.000855538 | 0.242% |
| DeepXDE 1.15.1 | 8.094 | 1.396 | 518.5 | 0.000953645 | 0.230% |
| NeuroDiffEq 0.7.0 | 7.380 | 1.510 | 491.8 | 0.00112073 | 0.229% |
| PINA 0.3.2.post2611 | 8.196 | 1.600 | 495.8 | 0.00112073 | 0.229% |
| TorchPhysics 1.1.2 | 7.190 | 1.390 | 474.4 | 0.000845122 | 0.222% |
| PhysicsNeMo 2.3.0 | 6.555 | 1.337 | 422.2 | 0.000809823 | 0.230% |
| PINNx 0.0.4 | 8.071 | 1.104 | 663.1 | 0.000890487 | 0.238% |
| Compiled JAX JVP | 2.325 | 0.742 | 304.1 | 0.000927088 | 0.194% |
| Compiled JAX jet AD | 2.921 | 1.175 | 344.5 | 0.00117181 | 0.251% |

NVIDIA RTX PRO 5000 Blackwell

| Method | Cold (s) | Warm (s) | Peak RAM (MiB) | Final loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| NeXDE CUDA-XLA | 4.236 | 1.099 | 949.4 | 0.00102807 | 0.214% |
| DeepXDE 1.15.1 | 7.606 | 3.000 | 1424.8 | 0.00109587 | 0.242% |
| NeuroDiffEq 0.7.0 | 7.455 | 3.055 | 1400.7 | 0.00097595 | 0.181% |
| PINA 0.3.2.post2611 | 10.365 | 3.844 | 1749.5 | 0.00097595 | 0.181% |
| TorchPhysics 1.1.2 | 10.050 | 2.881 | 1475.5 | 0.00109587 | 0.242% |
| PhysicsNeMo 2.3.0 | 6.148 | 1.944 | 1403.9 | 0.00109587 | 0.242% |
| PINNx 0.0.4 | 12.821 | 1.983 | 1597.6 | 0.000851739 | 0.220% |
| Compiled JAX JVP | 5.209 | 1.676 | 960.2 | 0.00100224 | 0.233% |
| Compiled JAX jet AD | 5.316 | 1.408 | 964.1 | 0.000986767 | 0.243% |

</details>

Native CUDA strong Wolfe reduced NeXDE's median warm heat fit from 1.223 s to 0.468 s compared with its Armijo line search. One of three heat pairs against DeepXDE's native strong-Wolfe route met the stricter final-loss and held-out error tolerances. The updated Apple replay also corrects a historical float32 parameter reload in three JAX-based shared-SciPy controls. [Native optimizer and precision evidence](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/lbfgs-cuda-recheck.md)

### Representative equal-update benchmarks

Each panel uses the same 13 ODE, PDE and DAE workloads, three seeds and 1,500 observed Adam updates. Bold values cleared the 15% confidence gate against the fastest eligible independent control for each clock.

| Device and preview | Fresh pairs qualified | Fresh time change | Warm fit change | Time to common target change |
|---|---:|---:|---:|---:|
| Apple CPU dev64 | 39/39 | **−39.0%** | **−18.0%** | **−69.7%** |
| Linux CPU dev64, mixed | 39/39 | +2.4% | +121.3% | **−41.0%** |
| Linux CPU-XLA dev64 | 39/39 | **−24.2%** | **−24.0%** | **−23.8%** |
| Apple Metal dev64 | 39/39 | **−34.6%** | **−37.9%** | **−22.5%** |
| NVIDIA CUDA XLA dev64 | 39/39 | **−17.9%** | **−19.3%** | **−17.4%** |

The largest absolute final-loss difference against the selected controls was 0.31% on Apple CPU, 3.16% on Metal, and 2.73% on CUDA XLA. Across four 4,096- to 8,192-point PDEs, dev64 used 17.5–24.4% less warm time on Apple CPU-XLA and 21.3–36.1% less on CUDA XLA against compiled JAX. Compiled JAX led warm fitting on the native Apple CPU route for those four PDEs. CUDA XLA used 5.1% more warm time on the beam and 4.3% more on the condition bundle. The Metal oscillator used 4.1% more fresh time, and an earlier Metal replay missed the time-to-target confidence gate. [Apple timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-apple.md) · [Latest CUDA timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-cuda-xla.md) · [Earlier full CUDA roster](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev63-cuda-xla.md) · [Earlier Metal replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev63-metal.md)

On the Linux Xeon workstation, the frozen roster used native CPU for nine workloads and CPU-XLA for four. The latter four used 23.3–29.4% less warm time than compiled JAX. The largest same-seed final-loss difference across the Linux roster was 0.29%. [Linux CPU results, routes, and slower cases](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu.md)

The separate Linux CPU-XLA run used the compiled route for all 13 workloads. The largest absolute final-loss difference against the selected fresh-time controls was 0.29%. [CPU-XLA timings, losses, memory, and per-case results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu-xla.md)

### Adaptive DeepONet at 1,500 updates

With 6,144 collocation rows, dev52 used 91.6% less total time than DeepXDE on Apple CPU and 86.5% less on Metal. All three seeds met the final-loss and held-out accuracy checks. On Apple CPU, the native route took 38.7% less total time than compiled JAX. NeXDE XLA's warm fit took 7.9% longer than compiled JAX. Compiled MLX led both clocks on Metal. The comparison includes the smaller case, the final loss of each solver, and the held-out misses. [Adaptive operator timing, loss, and device checks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/adaptive-operator/README.md)

On NVIDIA, dev53's thin CUDA-XLA path used 12.8% less warm time than dev52 at the same 1,500 updates. It used 3.6% less total time and 2.1% more warm time than compiled JAX. All six pairs met the loss and held-out checks. [Installed CUDA times and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/adaptive-operator/README.md#installed-dev53-confirmation)

### Fourier fits across local devices

On Metal, dev64 used 24.8% less total and 22.9% less warm time than compiled MLX at 4,096 rows. At 9,216 rows it used 25.4% less total and 14.3% less warm time. At 16,384 rows it used 7.1% less total time and 10.1% more warm time. All 24 pairs passed the final-loss and held-out checks at exactly 1,500 Adam updates. [Times, losses, and memory at all four sizes](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)

Dev63 reuses fixed input derivatives and Fourier modes during training. At 1,500 updates, all 180 comparisons passed the final-loss and held-out accuracy checks. The maximum final-loss difference was 0.0578%. At 9,216 rows, warm fitting used 28.6% less time on Apple CPU and 34.0% less on Linux CPU than compiled JAX. On CUDA XLA, warm time fell 56.4–57.7% and total time fell 4.3–9.5% against compiled JAX across the three sizes. Metal used 23.9% less total time than compiled MLX at 4,096 rows and 25.6% more warm time at 9,216 rows. [Per-seed comparisons, final losses, held-out errors, and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/LINEAR_TRUNK_RESULTS.md)

At 9,216 rows and 1,500 updates, dev62 cut NeXDE's warm fit time by 19.5% on Apple CPU and 45.5% on Linux CPU when sharing across two logical XLA devices. Compiled JAX led the large CPU cases, and compiled MLX led Metal warm fitting. CUDA XLA was within 1.1% of the fastest compiled control on both fixed-update clocks at 9,216 rows. All 147 same-seed comparisons qualified. The largest absolute final-loss difference was 0.0684%. [Every device, timing, final loss, and held-out error](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/DEVICE_SHARING_RESULTS.md)

The dev17 CUDA follow-up tested both MLX launch policies and staged readout on the two inverse problems. It reached common held-out targets 11.3% sooner with direct launches, below the 15% target-time gate. PINNx led each warm comparison. [318-run CUDA replay with losses and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev17-cuda.md)

An experimental CUDA XLA loop used 13.3% less total time and 9.2% less warm fit time than the fastest of two compiled JAX configurations across 39 qualified pairs at 1,500 counted updates. Both suite scores fell short of the 15% gate. Beam, Caputo, and the condition bundle were slower in warm fitting. [156-run confirmation with per-case losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-state/confirmation.md)

The CUDA compiler study measures fresh and warm time at exactly 1,500 updates, with matched seeds, final objective, and held-out accuracy. The loop follow-up and differential-operator study retain the per-seed losses and show where faster Poisson fitting coincided with slower heat fits. [CUDA compiler comparisons](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-effort/README.md) · [CUDA loop scheduling](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-loop-schedule/README.md) · [Differential operator measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-contracted-operator/README.md)

A follow-up on the installed dev45 CUDA wheel found that vendor GEMM cut fresh time on four inverse and coupled fits. The current default kept the faster warm fit. All same-seed final-loss and accuracy checks passed. [Both clocks, controls, and final losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-autotuning/README.md)

With empty compiler caches, the dev21 eager CUDA experiment reached the common target sooner on three of four development cases. Compiled JAX led warm training and reached the inverse diffusion target sooner. The full replay reports the competing solvers' final losses and held-out errors. [50-run development comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-affine-mse/strict-cold-dev21.md)

In the 0.9.4.dev6 replay of a 4,096-point coupled PDE with sine and GELU layers, NeXDE took 39.5% less paired fresh time than compiled JAX on Apple CPU, 39.8% less on Linux CPU, and 39.7% less than compiled MLX on NVIDIA CUDA. On Metal the fresh advantage over compiled MLX was 10.3%, below the 15% target. Each comparison matched the held-out accuracy across three seeds. [DeepXDE and compiled controls, with loss, error, and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/activations/README.md)

### Released and compiled controls on a 4,981-vertex mesh

Medians across three paired seeds using NeXDE 0.9.3.dev25. Each pair of numbers gives NeXDE / control. The CPU replay uses the full frozen roster. Metal and CUDA rerun compiled MLX, the fastest fresh-time control in the previous full accelerator comparison.

| Device | Comparator | Fresh s | Warm fit s | Common loss | Held-out relative L2 |
|---|---|---:|---:|---:|---:|
| Apple CPU | Compiled JAX | 2.000 / 2.616 | 1.693 / 1.037 | 0.00165 / 0.00166 | 9.637% / 9.627% |
| Linux CPU | Released PINA | 3.478 / 5.372 | 3.101 / 2.513 | 0.00166 / 0.00147 | 9.728% / 9.898% |
| Apple Metal | Compiled MLX | 0.865 / 0.859 | 0.551 / 0.542 | 0.00166 / 0.00166 | 9.576% / 9.466% |
| NVIDIA CUDA | Compiled MLX | 1.417 / 1.360 | 0.441 / 0.390 | 0.00166 / 0.00166 | 9.636% / 9.692% |

Apple CPU cleared the 15% fresh-time gate at both mesh sizes. On Linux CPU, the larger mesh used 34.6% less fresh time than the fastest eligible controls at matched accuracy. The smaller Linux mesh missed the common-loss gate. Metal was within 1% of compiled MLX across the paired cases. CUDA remained slower than compiled MLX. [Per-seed results, memory, and time to target](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/message-blocks/RESULTS.md) · [Earlier full accelerator roster](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/SCORES.md)

### Multiscale mesh at 600 updates

The dev55 preview prepares fixed mesh data on the host, keeps complete meshes together in CPU XLA batches, and uses narrower edge projections and bounded gathers on eligible CUDA graphs. At exactly 600 full-batch Adam updates, all 18 pairs passed the final-loss and held-out gates. The largest final-loss difference was 0.000035%. These are median paired time savings against compiled JAX.

| Device | Total time saved | Warm fit time saved |
|---|---:|---:|
| Apple CPU XLA | 26.7% | 26.5% |
| Linux CPU XLA | 25.2% | 24.4% |
| NVIDIA CUDA XLA | 20.2% | 6.5% |

CUDA warm fitting remains below the 15% target. [Dev55 timings, per-seed losses, and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/multiscale/XLA_REPLAY_RESULTS.md)

The original dev54 comparison ran the same 4,981-vertex case on the four hardware panels below. All 27 pairs passed the final-loss and held-out gates at 600 updates. The largest final-loss difference was 0.000050%. These are median paired time changes for the fastest dev54 route on each device against the fastest tested compiled control.

| Device | Comparator | Fresh time change | Warm fit change |
|---|---|---:|---:|
| Apple CPU XLA | Compiled JAX | +4.7% | +8.6% |
| Linux CPU XLA | Compiled JAX | −1.0% | +2.9% |
| Apple Metal | Compiled MLX | −29.7% | −8.4% |
| NVIDIA CUDA XLA | Compiled JAX | −13.9% | +4.4% |

The common validation target was first reached at update 120 in every arm. The report includes the separate target clock and every starting seed, loss, error, and memory measurement. [Multiscale fixed-update results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/multiscale/RESULTS.md)

### Rotation-equivariant mesh at 1,500 updates

Dev56 fits coupled scalar and vector PDEs on triangular and tetrahedral meshes. At the same 1,500 updates, all 24 pairs met the final-loss and independent field-error checks. The largest same-seed final-loss difference was 0.000546%. The comparison uses the same forward model and optimizer with compiled JAX or MLX autodiff as the reference.

| Device | 3D total time saved | 3D warm fit time saved |
|---|---:|---:|
| Apple CPU XLA | 25.8% | 34.4% |
| Linux CPU XLA | 22.5% | 30.4% |
| Apple Metal | 3.4% | 8.6% |
| NVIDIA CUDA XLA | 1.4% | 9.3% |

In the main replay, the 2D runs and both accelerator cases stayed below the 15% target on both fixed-update clocks. The report includes each arm's loss and held-out error, all timing and memory measurements, and a supplemental Metal replay with a slower 3D fresh result. [Rotation-equivariant mesh results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/equivariance/RESULTS.md)

### Time-dependent meshes at 1,500 updates

Dev57 fits trajectories of coupled diffusion equations on irregular time grids. All 24 same-seed pairs passed the common final-loss and independent accuracy checks at exactly 1,500 Adam updates. The largest relative final-loss difference was 0.000371%. The control uses compiled autodiff on the same forward graph and objective.

| Device | 3D total time saved | 3D warm fit time saved |
|---|---:|---:|
| Apple CPU XLA | 46.7% | 57.6% |
| Linux CPU XLA | 24.0% | 33.7% |
| Apple Metal | 6.6% | 16.1% |
| NVIDIA CUDA XLA | 5.1% | 5.3% |

The 3D Metal rerun saved 15.8% warm time. The 2D Metal total-time reduction was 19.9% in the main run and 1.7% in the rerun. Both CUDA cases stayed below 15% on both fixed-update clocks. [Full timings, losses, memory, and device checks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/RESULTS.md)

Dev58 reuses the compiled CUDA Adam executable to read the mesh objective. The public 2D and 3D fits used 30.8% and 28.0% less total time than dev57. All seeds completed the same 1,500 updates, and the maximum absolute relative loss difference across all controls was 0.000472%. Against the fastest compiled JAX control, dev58 saved 3.1% and 6.6% total time and 8.4% and 7.4% warm time. [Both JAX controls, final losses, and per-seed results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/LOSS_RESULTS.md)

### Moving meshes at 1,500 updates

Dev59 fits coupled diffusion and Robin conditions on prescribed moving triangles and tetrahedra. All 42 same-seed pairs met the common loss and independent accuracy checks at exactly 1,500 updates. The largest relative final-loss difference was 0.000511%. Negative values indicate longer time for NeXDE.

| Device | 2D total / warm time saved | 3D total / warm time saved |
|---|---:|---:|
| Apple CPU | 27.5% / 33.7% | 62.0% / 67.3% |
| Linux CPU | 21.1% / 27.9% | 38.3% / 45.7% |
| Apple Metal | 3.0% / 8.7% | 3.0% / 6.5% |
| NVIDIA CUDA XLA | 8.5% / 26.7% | 2.4% / −6.7% |

The report includes both NeXDE CPU routes, both compiled CUDA controls, and each method's final loss, held-out error, and memory. [Moving mesh results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/MOVING_RESULTS.md)

### Spectral meshes at 1,500 updates

Dev60 learns Fourier modes across supplied time samples on fixed 2D and moving 3D meshes. All 60 same-seed pairs passed the final-loss and independent accuracy checks. The largest relative final-loss difference was 0.768%. Negative values indicate longer time for NeXDE.

| Device | 2D total / warm time saved | 3D total / warm time saved |
|---|---:|---:|
| Apple CPU | 7.2% / 9.1% | 60.5% / 65.4% |
| Linux CPU | 10.4% / 16.2% | 33.3% / 39.2% |
| Apple Metal | −47.3% / 13.8% | 6.1% / 7.0% |
| NVIDIA CUDA XLA | −11.8% / 4.8% | 0.4% / −2.6% |

The report includes the final losses, held-out errors, memory, and a Metal rerun that confirmed the 2D startup gap. [Spectral mesh results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/SPECTRAL_RESULTS.md)

### Shared mesh fits at 1,500 updates

Dev61 qualified all 54 same-seed pairs on Apple and Linux with one or two logical CPU-XLA devices. For the moving 3D case, the shared NeXDE fit used 23.0–23.5% less end-to-end time than NeXDE on one device and 46.1–71.4% less than the fastest compiled JAX controls. The 2D cases gained less, and both 2D target clocks favored the single-device NeXDE fit. [Per-case time, loss, held-out error, and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/DEVICE_SHARING_RESULTS.md)

## Use from an LLM or another program

The local MCP server exposes capability discovery, schemas, validation, fitting, and prediction. JSON requests and result fields are shared by Python, CLI, and MCP.

```sh
python -m pip install "nexde[mcp]"
nexde example inverse > inverse.json
nexde validate inverse.json
nexde solve inverse.json --steps 800 --checkpoint inverse.npz
nexde fit-predict-schema
```

Use this configuration in a local stdio MCP client, with the executable path from the environment where NeXDE was installed.

```json
{
  "mcpServers": {
    "nexde": { "command": "/absolute/path/to/venv/bin/nexde-mcp" }
  }
}
```

Start with `nexde capabilities` or the installed tools `fit_and_predict`, `fit_grid_and_predict`, and `fit_mesh_and_predict`. The command-line entry point emits JSON. [Agent tool contract](https://github.com/Lakshay-13/NeXDE/blob/main/llms.txt) · [Runnable Python tool](https://github.com/Lakshay-13/NeXDE/blob/main/examples/tool.py) · [MCP integration tests](https://github.com/Lakshay-13/NeXDE/blob/main/tests/test_public_tools.py)

## What's new

**0.9.4**

- Fit physics-informed Fourier operators on Cartesian grids and multiscale, rotation-equivariant mesh operators on fixed or prescribed moving meshes. The Fourier and mesh builders use the same Python, JSON CLI, and MCP interfaces. [Fourier example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/periodic_fourier.py) · [Moving mesh example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/moving_mesh.py) · [Python API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md)
- Fit tensor-valued fields with differentiable residual callbacks, solve semi-explicit differential-algebraic systems, and refine quadrature on curved or moving domains. Bayesian inverse fits can infer measurement noise and learn a dense sampling metric. [Verified workflow matrix](https://github.com/Lakshay-13/NeXDE/blob/main/docs/feature-matrix.md)
- Share one fit across local XLA devices, resume a stored learning-rate schedule, and run seeded repeats with `repeats` and `workers`. Existing `pinnrun` and `pinnfit` checkpoints remain usable. [Data parallelism](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#share-one-fit-across-xla-devices) · [Migration](https://github.com/Lakshay-13/NeXDE/blob/main/docs/migration.md)
- Reuse fixed Fourier input derivatives, fuse common native derivatives, and load the public Python API on demand. Benchmarks report loss, held-out error, and fresh and warm time at the same optimizer budget. [Seven-library comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev64-three-seed.md) · [Apple CPU and Metal](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-apple.md) · [Linux CPU-XLA](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu-xla.md) · [Original Linux CPU profile](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu.md) · [NVIDIA CUDA](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-cuda-xla.md) · [Fourier and import benchmarks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)

[Full changelog](https://github.com/Lakshay-13/NeXDE/blob/main/CHANGELOG.md)

## What's next

- Speed up large collocation fits on the native CPU route and large Fourier fits on Metal. Close the CUDA XLA warm-fit gap to the 15% mesh target.
- Shorten warm CUDA fits on the beam and condition bundle, and reduce fresh setup time on inverse and coupled systems.
- Partition individual Fourier grids, learn mesh motion, and extend trainable activation modules. Measure single-fit scaling across physical GPUs.

## License and artwork

NeXDE is open source under the MIT License. Download the vector logo or the 1584 × 396 social banner. [MIT License](https://github.com/Lakshay-13/NeXDE/blob/main/LICENSE) · [Logo](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/logo.svg) · [Banner](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/banner.png) · [Palette and vector artwork](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/README.md)
