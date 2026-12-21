# NeXDE

![NeXDE Triangle Mesh logo with two coupled heat fields](https://raw.githubusercontent.com/Lakshay-13/NeXDE/main/assets/brand/banner.png)

**Physics-informed neural solvers with native differentiation for CPU, Apple Metal, and NVIDIA CUDA.**

Fit differential equations directly from their residuals, initial and boundary conditions, and available observations. NeXDE can approximate a field without labeled solution data, estimate unknown parameters from measurements, or learn one model for a family of problems. Define the problem in Python or JSON, then evaluate the callable field and check its error on independent points. [How NeXDE saves time and memory](#what-makes-it-fast) · [Adam comparison](#published-library-benchmarks) · [L-BFGS comparison](#l-bfgs-on-apple-cpu-and-nvidia-cuda)

## Install

Install the stable release from PyPI.

```sh
python -m pip install nexde
python -c "import nexde; print(nexde.__version__)"
```

The distribution, import, and CLI are named `nexde`. Install the development version from a source checkout with `python -m pip install .`. [PyPI package](https://pypi.org/project/nexde/) · [Release workflow](https://github.com/Lakshay-13/NeXDE/blob/main/docs/releasing.md)

If you know the first XLA problem in advance, you can prepare its executable cache when setting up the environment. The example below uses a trusted directory private to your account. Keep the same environment variable for later runs. Ordinary CPU wheels already include compiled C++ kernels.

```sh
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/nexde/xla"
python -m pip install "nexde[xla]" && nexde precompile poisson --device cpu-xla --seed 7
```

For an 80-step CPU-XLA Poisson run, median fresh-process time fell from 1.219 s to 0.482 s on an Apple M3 Max and from 3.383 s to 1.900 s on an Intel Xeon. The separate setup step took 1.382 s and 3.675 s respectively. A one-off fit is cheaper with an empty cache. Each pair reached the same loss and held-out error.

[Prepare a custom problem](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#prepare-the-xla-cache-after-installation) · [Measured startup cost](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/tensor-014/README.md)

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

## Add data and custom losses

Combine the equation loss with measured data and a scalar Python objective. NeXDE differentiates the penalty with respect to the network and fitted coefficients.

```python
import nexde as nx

solver = nx.solver_1d(
    (0, 1), "D(u,x)+u",
    conditions=[nx.Condition.initial({"x": 0}, "u-1", weight=10)],
    observations=[nx.Observation(points=[[.25], [.75]], values={"u": [.78, .47]}, weight=5)],
    additional_loss=lambda c: .1*((c.derivative("u", "x", "x") - c.fields["u"])**2).mean(),
)
fit = solver.fit(100)
```

Choose `model=` for a shared custom network or `models=` for independent fields. [Build your own network](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#build-your-own-network)

Use `nx.Tensor` and `nx.grad` for standalone automatic differentiation. [Python API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#differentiate-a-python-function) · [Runnable example with an analytic check](https://github.com/Lakshay-13/NeXDE/blob/main/examples/additional_loss.py)

### Native or PyTorch

Use `backend="auto"` to select native differentiation for NeXDE modules or PyTorch autograd for a supplied `torch.nn.Module`. Install `nexde[torch]` for the latter. You can require `backend="native"` or `backend="torch"` explicitly. [Backend guide](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#choose-the-differentiation-backend)

You can also keep a native model and use [PyTorch for a single loss](https://github.com/Lakshay-13/NeXDE/blob/main/examples/torch_penalty.py). For standalone functions, `nx.value_and_grad` and `nx.compile_value_and_grad` can retry a missing tensor method in PyTorch. Pass `backend="torch"` directly for operations such as `torch.linalg.svdvals`.

Device choice and differentiation are separate. With a native model, `device="cuda"` uses PyTorch arrays and NeXDE derivatives. Use `cuda-mlx` or `cuda-xla` to train on NVIDIA without PyTorch. The default CPU installation already supports the packaged problems.

### Reuse a tensor graph

```python
import numpy as np
import nexde as nx

def loss(x):
    return -x.log_softmax(axis=1)[:, 0].mean()

batch = np.array([[3., 1., 2.], [1., 2., 3.]])
run = nx.compile_value_and_grad(loss, batch, dynamic=True, max_graphs=4)
value, (gradient,) = run(batch)
single, (gradient_one,) = run(batch[:1])
print(run.backend, run.cache_info())
```

NeXDE traces a pure function once per shape and dtype, shares repeated expressions and reuses temporary slots. `dynamic=True` also handles scalar Python branches by executing them eagerly. [Operations and limitations](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#tensor-operations-and-graph-reuse) · [Analytic example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/tensor_graph.py)

### Tensor gradients in 0.14.0

These are warm speed ratios for the reusable CPU graph. Each pair shows `baseline time / NeXDE time` at **128 / 4,096 rows**. Higher than 1× favors NeXDE. We used eight columns, float64, one thread and three paired seeds. The largest absolute difference in values or gradients across these comparisons was below `3e-15`.

| Host | Objective | vs PyTorch eager | vs PyTorch Inductor |
|---|---|---:|---:|
| Apple M3 Max | Nonlinear functions | 2.42× / 2.45× | 1.32× / 2.07× |
| Apple M3 Max | Softmax | 2.01× / 1.65× | 1.58× / 1.22× |
| Apple M3 Max | Repeated expressions | 2.92× / 3.62× | 1.21× / 1.67× |
| Intel Xeon w7-2475X | Nonlinear functions | 3.36× / 1.59× | 0.91× / 0.74× |
| Intel Xeon w7-2475X | Softmax | 3.05× / 2.87× | 2.23× / 2.78× |
| Intel Xeon w7-2475X | Repeated expressions | 2.63× / 1.36× | 0.54× / 0.58× |

The reused graph beat eager PyTorch in all 12 cases. Inductor was faster in four Xeon cases. Native row reductions and a fused softmax gradient save intermediate array operations. General expressions still dispatch multiple array operations, which gives Inductor room to combine more work. Tracing can cost more than a single eager call. [First and warm times, solver loss, accuracy and cache costs](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/tensor-014/README.md) · [Frozen protocol](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/tensor-protocol.md)

On the Apple CPU we also repeated the 80-step PINN test below with 0.14.0. Median paired warm speedups over eager PyTorch were **1.91×, 1.98× and 1.59×** at 128, 1,024 and 4,096 points. The first 4,096-point call took 158.63 ms against 82.58 ms for eager PyTorch. Median loss (0.1203323) and held-out RMSE (0.0915252) agreed at that size.

### Direct PyTorch comparison in 0.13.0

We fit the same custom network with a skip connection, a second derivative and an extra data loss. Each pair uses the same weights, points, precision and 80 Adam steps. NeXDE evaluates both losses on a shared derivative graph. On CPU it recognizes the dense layers, precomputes the fixed skip branch and uses native derivative kernels. On GPU, MLX compiles the repeated array operations. The reference uses PyTorch directly, outside NeXDE.

**Each time pair is NeXDE / eager PyTorch in milliseconds.** First use includes observed setup and compilation on seed 7. The next column is the median setup and fit across seeds 7, 19 and 41. Warm is another 80 steps on each fitted trainer. Speedup is the median of paired warm ratios. Loss and grid RMSE after 80 steps agree for both implementations to the displayed precision. The historical 257-point evaluation grid includes all 128 training sites in the smallest case. It is disjoint at 1,024 and 4,096 points. We kept the original numbers here and [repeated the CPU comparison on 258 disjoint sites](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/tensor-014/README.md#disjoint-evaluation).

| Device | Points | First use | Median setup + fit | Warm | Speedup | Loss | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apple M3 Max CPU | 128 | 43.68 / 25.59 | 13.27 / 24.11 | 12.04 / 21.43 | 1.82× | 0.120331 | 0.091527 |
| Apple M3 Max CPU | 1,024 | 21.20 / 40.33 | 21.06 / 40.33 | 19.12 / 38.23 | 2.01× | 0.120332 | 0.091525 |
| Apple M3 Max CPU | 4,096 | 169.24 / 89.04 | 77.18 / 93.55 | 60.60 / 92.88 | 1.53× | 0.120332 | 0.091525 |
| Apple M3 Max Metal | 128 | 2632.42 / 665.13 | 21.95 / 42.07 | 16.14 / 37.74 | 2.34× | 0.120331 | 0.091527 |
| Apple M3 Max Metal | 1,024 | 505.38 / 43.70 | 22.95 / 41.46 | 15.51 / 37.00 | 2.35× | 0.120332 | 0.091525 |
| Apple M3 Max Metal | 4,096 | 526.03 / 69.90 | 24.87 / 42.30 | 15.66 / 36.35 | 2.31× | 0.120332 | 0.091525 |
| NVIDIA RTX PRO 5000 | 128 | 515.87 / 789.70 | 40.85 / 76.75 | 27.29 / 76.69 | 2.70× | 0.120331 | 0.091527 |
| NVIDIA RTX PRO 5000 | 1,024 | 95.09 / 78.48 | 52.05 / 78.48 | 39.79 / 79.50 | 1.99× | 0.120332 | 0.091525 |
| NVIDIA RTX PRO 5000 | 4,096 | 66.75 / 95.45 | 50.97 / 80.38 | 28.33 / 73.24 | 2.60× | 0.120332 | 0.091525 |

**First-use costs matter.** Apple Metal was slower on the first fit at every size. The first CPU fit also lost at 128 and 4,096 points, as did CUDA at 1,024. Warm speedups apply to the native path, and the optional PyTorch adapter adds overhead. These are fixed-budget fits with visible residual error. [All measurements, individual losses, eager and compiled CPU controls, device checks and limitations](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/autodiff-013/README.md)

## Fit a family once and check individual solutions

This example fits `du/dt = rate` for a range of initial values and rates. A single call evaluates two solutions. The initial condition holds by construction, including before training.

```python
import numpy as np
from nexde import bundle_solver, checkpoint_info

family = bundle_solver(
    {"t": (0, 1)}, {"a": (0, 1), "rate": (1, 2)}, "D(u,t) - rate",
    initial={"u": "a"}, features=["rate"],
    training={"hidden": [], "optimizer": "lbfgs", "seed": 29},
)
fit = family.fit(20)
t = np.linspace(0, 1, 101)
values = fit.predict_bundle(t[:, None], a=0.3, rate=[1.2, 1.8])
print(values.shape)  # (2, 101, 1)
check = fit.error_bound(t, initial=0.3, bind={"a": 0.3, "rate": 1.2})
print(check.bound.max())

fit.save("family.npz")  # choose an unused filename
saved = checkpoint_info("family.npz")
continued = family.fit(5, resume="family.npz")
assert continued.report["resumed_from_iteration"] == saved["trainer"]["iteration"]
```

A small residual at sampled points can miss a large error between them. For supported first-order systems and scalar Dirichlet Poisson problems, `error_bound` accounts for the initial or boundary mismatch and variation between samples. Bounds depend on the equation, data and stability assumptions. Sample-only estimates have `bound=None`. Use `fit.residual_map(points)` for signed residuals.

For a related equation, `target.transfer(fit)` freezes a compatible dense network's features and solves for new output weights in one CPU least-squares step. For a different architecture, use `Observation.from_solution` to teach it from a fitted solution. [Runnable example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/solution_families.py) · [Transfer options](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#transfer-a-solution) · [Error assumptions](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#map-residuals-and-bound-errors)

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

NeXDE specializes differentiation to the equation. A heat residual needs the first time derivative and the second spatial derivative. The solver propagates those partials and their prerequisites through the network together, then uses the same intermediate values to compute the weight gradient. This avoids repeated differentiation through a general-purpose autodiff graph for supported equations. Eligible C++, Metal, and CUDA kernels fuse derivative operations that would otherwise run separately. [Coordinate derivative plan and weight-gradient code](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/jets.py)

- **Warm fit.** CPU-XLA and CUDA-XLA can compile the objective and gradient together and run eligible Adam updates in blocks. This reduces Python calls and, on CUDA, can reduce synchronization and kernel-launch overhead. The native CPU Adam route can prepare fixed affine residual weights once per fit. [Training code](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/solver.py) · [CUDA compiler and loop measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-loop-schedule/README.md)
- **Cold start and RAM.** Native CPU uses NumPy and an optional C++ extension. It loads solver modules when the API needs them. On eligible scalar-output problems, a fused C++ kernel combines the readout with the hidden-layer backward pass and avoids allocating a separate hidden-width array. The [Linux CPU comparison](#linux-cpu-route-comparison) shows the trade-off directly. Native CPU uses the least RAM, and CPU-XLA has the shortest warm fit on the larger Poisson case. [Scalar-output kernel measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/scalar-readout/README.md)
- **L-BFGS.** NeXDE can carry an accepted line-search trial's loss and gradient into the next update. On compatible XLA fits, strong Wolfe also compiles the two-loop recursion over stored curvature pairs, replacing a sequence of separately dispatched operations. The native Armijo and strong-Wolfe measurements include the work of their respective line searches. [L-BFGS code](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/_lbfgs.py) · [Native and shared-optimizer measurements](#l-bfgs-on-apple-cpu-and-nvidia-cuda)

Fixed grids and geometry offer more reuse. Fourier fits on XLA and MLX can cache retained modes and input derivatives. On Apple Metal, an eligible affine trunk and its derivatives use one matrix product and its transpose. DeepONet reuses coordinate and sensor derivatives on eligible Cartesian grids. Mesh operators batch local stencil solves during preparation and process blocks of complete meshes on Linux CPU to limit intermediate allocations. [Fourier and startup measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)

In a matched ablation, replacing DeepXDE's derivative interface with direct PyTorch reduced warm time by 0.7% on CPU and 1.8% on Metal. An earlier NeXDE build used 42.2% and 76.9% less warm time than that direct PyTorch control on CPU and Metal, respectively. Both PyTorch arms used the same model and optimizer. The larger comparison measures the derivative engine and runtime together. On Metal that includes MLX for NeXDE and PyTorch MPS for the controls. [DeepXDE ablation and raw data](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/deepxde-ablation.md#why-the-deepxde-result-is-larger)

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

<details>
<summary>Apple CPU Adam replay by library at seed 80317</summary>

Each ratio divides NeXDE by the comparator. Values below 1 show lower time or RAM for NeXDE.

| Library | Poisson cold / warm / RAM | Heat cold / warm / RAM |
|---|---:|---:|
| DeepXDE | 0.026 / 0.372 / 0.128 | 0.261 / 0.435 / 0.122 |
| NeuroDiffEq | 0.153 / 0.340 / 0.120 | 0.258 / 0.398 / 0.117 |
| PINA | 0.088 / 0.316 / 0.134 | 0.282 / 0.391 / 0.129 |
| TorchPhysics | 0.057 / 0.389 / 0.135 | 0.290 / 0.435 / 0.159 |
| PhysicsNeMo | 0.096 / 0.369 / 0.163 | 0.275 / 0.365 / 0.174 |
| PINNx | 0.071 / 0.547 / 0.085 | 0.307 / 0.828 / 0.111 |
| NeuralPDE.jl | 0.015 / 0.097 / 0.022 | 0.032 / 0.092 / 0.028 |

</details>

### Linux CPU route comparison

This panel uses 8,192-point 2D Poisson on the Xeon w7-2475X. Values are medians across the same three seeds at 1,500 observed Adam updates. The native route has the smallest process footprint. CPU-XLA compiles blocks of updates and has the shortest warm time in this case. The seven-library Apple CPU panel uses different workloads and a different host. [Linux timings, losses, and per-case results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu.md)

| Method | Cold total (s) | Warm fit (s) | Peak RAM (MiB) | Final loss | Held-out L2 | Target time (s) |
|---|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | 40.933 | 39.415 | 99.8 | 0.01497318 | 1.160% | 13.742 |
| NeXDE CPU-XLA | 5.942 | 4.298 | 730.0 | 0.01499091 | 1.161% | 3.116 |
| PINNx 0.0.4 | 18.834 | 13.068 | 1397.4 | 0.01500928 | 1.162% | 9.890 |
| Compiled JAX, JVP | 8.445 | 6.154 | 752.2 | 0.01500054 | 1.162% | 4.247 |
| Compiled JAX, jet derivatives | 24.715 | 21.740 | 874.0 | 0.01497336 | 1.160% | 9.676 |

### L-BFGS on Apple CPU and NVIDIA CUDA

An installed development build reporting `0.9.4` used seeds `80311`, `80317`, and `80329`, identical float64 networks and starting weights, the same collocation rows, and the same weighted training objective. The main Python rows use shared SciPy L-BFGS-B. Rows labeled with a line search, along with NeuralPDE.jl, use native optimizers.

Each timing, memory, loss, and error cell is a median over three runs. Held-out relative L2 measures field error on an independent 48 × 48 grid against the analytic solution. **Cold time** covers process launch through exit. **Warm time** covers optimizer blocks after the first block and excludes validation. Peak RAM is peak process resident memory. GPU peaks come from each backend's allocator and cover different allocation pools. The frozen PyTorch adapters' cold time includes initialization of an unused Adam optimizer.

**Time to target** includes startup and ends at the first scheduled check that meets both limits. Heat requires loss ≤ 0.006 and held-out relative L2 error ≤ 4%. Poisson requires loss ≤ 0.03 and error ≤ 5%. A fixed-budget speed match also requires equal accepted updates and the paired final-loss and field-error tolerances. [Frozen gates, raw results, and audit commands](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/lbfgs-cuda-recheck.md)

#### Transient heat with 4,096 interior points and 150 accepted updates

Against DeepXDE on CUDA, NeXDE used 33.2% less cold time, 40.4% less warm time, and 33.9% less peak RAM at matched accuracy. Against all six released Python libraries, 17 of 18 heat pairs on each device met the fixed-budget quality gate. NeXDE used less cold time, warm time, and RAM in all 17. In the qualifying pairs against compiled JAX, NeXDE native CPU spent 23.1% more warm time than JAX JVP, and NeXDE CUDA-XLA spent 5.3% more than JAX jet AD.

**Apple M3 Max CPU**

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

**NVIDIA RTX PRO 5000 Blackwell**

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

NeuralPDE.jl completed the Apple CPU comparison. Its matched CUDA fixture hit host scalar indexing during symbolic setup and then failed in Enzyme derivative compilation. The CUDA fixture remains unscored. [NeuralPDE CUDA probe](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/lbfgs-cuda-recheck.md#neuralpdejl-cuda-coverage)

#### 2D Poisson with 1,024 interior points

Every completed 150-update run missed the loss target. All Python runs passed both targets at 600 updates. Against the six released Python libraries, 13 of 18 Apple CPU pairs and 11 of 18 CUDA pairs also met the stricter fixed-budget accuracy checks. NeXDE used less cold time, warm time, and peak RAM in every qualifying pair.

<details>
<summary>Poisson timings, RAM, loss, and accuracy at 150 accepted updates</summary>

**Apple M3 Max CPU**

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

**NVIDIA RTX PRO 5000 Blackwell**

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

</details>

<details>
<summary>Poisson timings, RAM, loss, and accuracy at 600 accepted updates</summary>

**Apple M3 Max CPU**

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

**NVIDIA RTX PRO 5000 Blackwell**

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

</details>

#### Same-seed L-BFGS timing and RAM changes

Negative percentages show lower time or RAM for NeXDE. Fixed-budget changes use the median of same-seed ratios for pairs that met the quality gate. Target-time changes use pairs that reached the common target.

<details>
<summary>Shared SciPy comparisons by library at heat 150 and Poisson 600</summary>

**NeXDE native CPU on Apple M3 Max**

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

**NeXDE CPU-XLA on Apple M3 Max**

| Shared SciPy control | Heat matched | Heat cold | Heat warm | Heat RAM | Poisson matched | Poisson cold | Poisson warm | Poisson RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 2/3 | -75.8% | -67.9% | -44.9% | 3/3 | -71.0% | -58.5% | -40.1% |
| NeuroDiffEq 0.7.0 | 2/3 | -75.5% | -70.5% | -41.4% | 3/3 | -71.1% | -60.6% | -36.9% |
| PINA 0.3.2.post2611 | 2/3 | -76.6% | -71.6% | -45.7% | 3/3 | -71.8% | -62.7% | -37.4% |
| TorchPhysics 1.1.2 | 1/3 | -75.0% | -68.0% | -30.4% | 1/3 | -67.9% | -55.5% | -34.6% |
| PhysicsNeMo 2.3.0 | 2/3 | -72.8% | -74.1% | -29.4% | 2/3 | -67.5% | -56.9% | -26.5% |
| PINNx 0.0.4 | 2/3 | -75.9% | -42.1% | -52.5% | 3/3 | -72.7% | -46.9% | -53.2% |
| Compiled JAX JVP | 1/3 | -6.9% | -17.8% | +2.7% | 2/3 | -4.5% | -21.1% | +2.1% |
| Compiled JAX jet AD | 0/3 | — | — | — | 3/3 | -21.0% | -49.8% | -9.8% |

**NeXDE CUDA-XLA on NVIDIA RTX PRO 5000 Blackwell**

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

</details>

<details>
<summary>Native L-BFGS comparisons with DeepXDE and NeuralPDE.jl</summary>

| Device and workload | NeXDE route | Control | Matched at budget | Cold change | Warm change | RAM change | Both hit target | Target-time change |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Apple CPU, heat 150 | Native CPU, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | -92.2% | -63.8% | -87.7% | 3/3 | -92.5% |
| Apple CPU, heat 150 | CPU-XLA, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | -78.4% | -59.8% | -50.4% | 3/3 | -76.9% |
| Apple CPU, heat 150 | Native CPU, Armijo | NeuralPDE.jl / Optim.jl | 2/3 | -99.2% | -90.1% | -97.0% | 3/3 | -99.3% |
| Apple CPU, Poisson 600 | Native CPU, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | -89.4% | -63.1% | -87.0% | 3/3 | -93.6% |
| Apple CPU, Poisson 600 | CPU-XLA, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | -68.9% | -25.1% | -42.6% | 3/3 | -74.2% |
| NVIDIA CUDA, heat 150 | CUDA-XLA, Armijo | DeepXDE / PyTorch, strong Wolfe | 0/3 | — | — | — | 3/3 | +3.2% |
| NVIDIA CUDA, heat 150 | CUDA-XLA, strong Wolfe | DeepXDE / PyTorch, strong Wolfe | 1/3 | -29.3% | -56.5% | -38.2% | 3/3 | -16.0% |
| NVIDIA CUDA, Poisson 600 | CUDA-XLA, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | -3.0% | +7.2% | -38.0% | 3/3 | -5.7% |
| NVIDIA CUDA, Poisson 600 | CUDA-XLA, strong Wolfe | DeepXDE / PyTorch, strong Wolfe | 1/3 | -46.2% | -66.4% | -37.8% | 3/3 | -29.7% |

</details>

On CUDA heat, NeXDE strong Wolfe used 0.468 s of median warm time, compared with 1.223 s for its Armijo route. One of three heat pairs against DeepXDE's native strong-Wolfe route met the fixed-budget endpoint tolerances. The Apple rerun corrects a historical float32 parameter reload in three shared-SciPy JAX arms. [Precision check and native optimizer results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/lbfgs-cuda-recheck.md)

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

For each workload, a time ratio divides NeXDE by the fastest eligible control for that clock on the same seed. Values above 1 show more time for NeXDE. The final loss, held-out error, and memory cells show NeXDE first and its selected cold-time control second.

<details>
<summary>Apple CPU per-workload Adam results</summary>

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.443 (3/3 · jax-jvp ×3) | 0.820 (3/3 · jax-jvp ×3) | 0.168 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 46.9 / 288.4 | — / — |
| poisson2d-4096 | nexde-xla | 0.796 (3/3 · jax-jvp ×3) | 0.787 (3/3 · jax-jvp ×3) | 0.801 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.259% / 1.262% | 305.6 / 307.3 | — / — |
| poisson2d-4096 | nexde | 1.121 (3/3 · jax-jvp ×3) | 1.544 (3/3 · jax-jvp ×3) | 0.742 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.261% / 1.262% | 71.6 / 307.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.768 (3/3 · jax-jvp ×3) | 0.756 (3/3 · jax-jvp ×3) | 0.779 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.160% | 327.7 / 329.8 | — / — |
| poisson2d-8192 | nexde | 1.367 (3/3 · jax-jvp ×3) | 1.643 (3/3 · jax-jvp ×3) | 1.042 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.160% | 109.1 / 329.8 | — / — |
| heat1d-4096 | nexde-xla | 0.799 (3/3 · jax-jvp ×3) | 0.782 (3/3 · jax-jvp ×3) | 0.818 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 301.7 / 315.8 | — / — |
| heat1d-4096 | nexde | 0.999 (3/3 · jax-jvp ×3) | 1.413 (3/3 · jax-jvp ×3) | 0.488 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 69.3 / 315.8 | — / — |
| heat1d-8192 | nexde-xla | 0.827 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.825 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 319.5 / 346.8 | — / — |
| heat1d-8192 | nexde | 1.264 (3/3 · jax-jvp ×3) | 1.571 (3/3 · jax-jvp ×3) | 0.734 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 97.0 / 346.8 | — / — |
| inverse-diffusion | nexde | 0.493 (3/3 · jax-jvp ×3) | 0.987 (3/3 · jax-jvp ×3) | 0.280 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 46.8 / 291.4 | — / — |
| damped-oscillator | nexde | 0.417 (3/3 · jax-jet-ad ×3) | 0.755 (3/3 · jax-jet-ad ×3) | 0.197 (3/3 · jax-jet-ad ×3) | 0.000251 / 0.000251 | 0.273% / 0.273% | 45.8 / 290.1 | — / — |
| clamped-beam | nexde | 0.488 (3/3 · jax-jvp ×3) | 0.737 (3/3 · jax-jvp ×3) | 0.134 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 52.6 / 318.2 | — / — |
| clamped-beam | nexde-xla | 0.541 (3/3 · jax-jvp ×3) | 0.496 (3/3 · jax-jvp ×3) | 0.611 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 291.6 / 318.2 | — / — |
| caputo | nexde | 0.698 (3/3 · jax-jvp ×3) | 1.301 (3/3 · jax-jvp ×3) | 0.346 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 49.7 / 275.6 | — / — |
| condition-bundle | nexde | 0.610 (3/3 · jax-jet-ad ×3) | 1.153 (3/3 · jax-jet-ad ×3) | 0.303 (3/3 · jax-jet-ad ×3) | 0.000611 / 0.000611 | 1.205% / 1.205% | 49.5 / 299.4 | — / — |
| spherical-shell | nexde | 0.627 (3/3 · jax-jvp ×3) | 1.010 (3/3 · jax-jvp ×3) | 0.280 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 56.2 / 334.1 | — / — |
| inverse-field | nexde | 0.497 (3/3 · jax-jet-ad ×3) | 1.044 (3/3 · jax-jet-ad ×3) | 0.304 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 46.2 / 301.5 | — / — |
| index1-dae | nexde | 0.393 (3/3 · jax-jet-ad ×3) | 0.741 (3/3 · jax-jet-ad ×3) | 0.183 (3/3 · jax-jet-ad ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 45.9 / 283.3 | — / — |

</details>

<details>
<summary>Apple Metal per-workload Adam results</summary>

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 0.759 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.630 (3/3 · mlx-ad ×3) | 0.903 (3/3 · mlx-jet-ad ×3) | 0.000244 / 0.000243 | 0.005% / 0.005% | 71.1 / 73.3 | 47.2 / 66.5 |
| poisson2d-4096 | nexde | 0.535 (3/3 · mlx-ad ×3) | 0.535 (3/3 · mlx-ad ×3) | 0.669 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.0246 / 0.0244 | 1.126% / 1.123% | 72.7 / 79.3 | 211.6 / 195.1 |
| poisson2d-8192 | nexde | 0.623 (3/3 · mlx-ad ×3) | 0.561 (3/3 · mlx-ad ×3) | 0.619 (3/3 · mlx-ad ×3) | 0.022 / 0.022 | 1.285% / 1.279% | 73.7 / 79.4 | 419.2 / 392.2 |
| heat1d-4096 | nexde | 0.712 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.627 (3/3 · mlx-ad ×3) | 0.969 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.00523 / 0.00528 | 1.145% / 1.146% | 73.0 / 79.0 | 186.5 / 163.5 |
| heat1d-8192 | nexde | 0.654 (3/3 · mlx-ad ×3) | 0.645 (3/3 · mlx-ad ×3) | 0.667 (3/3 · mlx-ad ×3) | 0.00494 / 0.00495 | 1.156% / 1.158% | 73.8 / 79.7 | 370.1 / 319.2 |
| inverse-diffusion | nexde | 0.787 (3/3 · mlx-ad ×3) | 0.633 (3/3 · mlx-ad ×3) | 0.856 (3/3 · mlx-ad ×3) | 0.00268 / 0.00266 | 0.123% / 0.122% | 71.3 / 74.9 | 39.6 / 30.7 |
| damped-oscillator | nexde | 1.041 (3/3 · mlx-jet-ad ×3) | 0.694 (3/3 · mlx-jet-ad ×3) | 1.350 (3/3 · mlx-jet-ad ×3) | 5.41e-05 / 5.41e-05 | 0.102% / 0.102% | 73.1 / 74.2 | 31.7 / 42.0 |
| clamped-beam | nexde | 0.297 (3/3 · mlx-jet-ad ×3) | 0.218 (3/3 · mlx-jet-ad ×3) | 0.538 (3/3 · mlx-ad-eager ×1, mlx-jet-ad ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 71.0 / 83.0 | 126.0 / 118.7 |
| caputo | nexde | 0.418 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 0.548 (3/3 · mlx-ad ×3) | 0.320 (3/3 · mlx-ad ×2, mlx-jet-ad ×1) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 70.4 / 72.0 | 92.8 / 61.2 |
| condition-bundle | nexde | 0.399 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.520 (3/3 · mlx-ad ×3) | 0.328 (3/3 · mlx-ad ×1, mlx-jet-ad ×2) | 0.000714 / 0.000714 | 1.487% / 1.487% | 70.6 / 72.2 | 98.0 / 85.0 |
| spherical-shell | nexde | 0.702 (3/3 · mlx-jet-ad ×3) | 0.529 (3/3 · mlx-jet-ad ×3) | 0.829 (3/3 · mlx-jet-ad ×3) | 0.0012 / 0.0012 | 0.638% / 0.638% | 76.8 / 80.4 | 46.9 / 133.8 |
| inverse-field | nexde | 0.937 (3/3 · mlx-jet-ad ×3) | 0.717 (3/3 · mlx-jet-ad ×3) | 1.052 (3/3 · mlx-jet-ad ×3) | 0.00674 / 0.00674 | 0.862% / 0.862% | 73.7 / 74.4 | 22.7 / 29.4 |
| index1-dae | nexde | 0.880 (3/3 · mlx-jet-ad ×3) | 0.623 (3/3 · mlx-jet-ad ×3) | 1.226 (3/3 · mlx-jet-ad ×3) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 72.6 / 72.4 | 33.6 / 36.3 |

</details>

<details>
<summary>Linux CPU with native and XLA routes per-workload Adam results</summary>

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde | 1.486 (3/3 · jax-jvp ×3) | 3.304 (3/3 · jax-jvp ×3) | 0.384 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 49.5 / 698.9 | — / — |
| poisson2d-4096 | nexde-xla | 0.717 (3/3 · jax-jvp ×3) | 0.712 (3/3 · jax-jvp ×3) | 0.715 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.262% / 1.260% | 721.4 / 760.3 | — / — |
| poisson2d-4096 | nexde | 3.333 (3/3 · jax-jvp ×3) | 4.941 (3/3 · jax-jvp ×3) | 2.036 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.260% / 1.260% | 71.0 / 760.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.722 (3/3 · jax-jvp ×3) | 0.706 (3/3 · jax-jvp ×3) | 0.735 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.162% | 730.0 / 752.2 | — / — |
| poisson2d-8192 | nexde | 4.847 (3/3 · jax-jvp ×3) | 6.405 (3/3 · jax-jvp ×3) | 3.240 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.160% / 1.162% | 99.8 / 752.2 | — / — |
| heat1d-4096 | nexde-xla | 0.747 (3/3 · jax-jvp ×3) | 0.722 (3/3 · jax-jvp ×3) | 0.771 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 709.8 / 746.5 | — / — |
| heat1d-4096 | nexde | 2.459 (3/3 · jax-jvp ×3) | 3.706 (3/3 · jax-jvp ×3) | 1.064 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 66.2 / 746.5 | — / — |
| heat1d-8192 | nexde-xla | 0.764 (3/3 · jax-jvp ×3) | 0.767 (3/3 · jax-jvp ×3) | 0.749 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 753.2 / 808.1 | — / — |
| heat1d-8192 | nexde | 4.303 (3/3 · jax-jvp ×3) | 5.863 (3/3 · jax-jvp ×3) | 2.142 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 89.7 / 808.1 | — / — |
| inverse-diffusion | nexde | 1.554 (3/3 · jax-jvp ×3) | 3.541 (3/3 · jax-jvp ×3) | 0.754 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 49.4 / 697.7 | — / — |
| damped-oscillator | nexde | 1.012 (3/3 · jax-jet-ad ×3) | 2.213 (3/3 · jax-jet-ad ×3) | 0.357 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000251 / 0.000251 | 0.273% / 0.273% | 47.4 / 683.2 | — / — |
| clamped-beam | nexde | 1.216 (3/3 · jax-jvp ×3) | 2.109 (3/3 · jax-jvp ×3) | 0.238 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 53.0 / 723.7 | — / — |
| clamped-beam | nexde-xla | 0.673 (3/3 · jax-jvp ×3) | 0.713 (3/3 · jax-jvp ×3) | 0.684 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 669.9 / 723.7 | — / — |
| caputo | nexde | 1.571 (3/3 · jax-jvp ×3) | 3.234 (3/3 · jax-jvp ×3) | 0.679 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 49.3 / 680.1 | — / — |
| condition-bundle | nexde | 1.268 (3/3 · jax-jet-ad ×3) | 2.528 (3/3 · jax-jet-ad ×3) | 0.590 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.000611 / 0.000611 | 1.205% / 1.205% | 49.0 / 704.2 | — / — |
| spherical-shell | nexde | 1.747 (3/3 · jax-jvp ×3) | 3.118 (3/3 · jax-jvp ×3) | 0.670 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 57.7 / 760.8 | — / — |
| inverse-field | nexde | 1.024 (3/3 · jax-jet-ad ×3) | 2.506 (3/3 · jax-jet-ad ×3) | 0.556 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.0176 / 0.0176 | 1.604% / 1.604% | 47.1 / 708.4 | — / — |
| index1-dae | nexde | 0.920 (3/3 · jax-jvp ×3) | 2.009 (3/3 · jax-jet-ad ×3) | 0.351 (3/3 · jax-jvp ×3) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 47.4 / 676.8 | — / — |

</details>

<details>
<summary>Linux CPU-XLA per-workload Adam results</summary>

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | nexde-xla | 0.830 (3/3 · jax-jvp ×3) | 0.835 (3/3 · jax-jvp ×3) | 0.819 (3/3 · jax-jvp ×3) | 0.000657 / 0.000657 | 0.015% / 0.015% | 661.9 / 700.2 | — / — |
| poisson2d-4096 | nexde-xla | 0.737 (3/3 · jax-jvp ×3) | 0.718 (3/3 · jax-jvp ×3) | 0.753 (3/3 · jax-jvp ×3) | 0.0188 / 0.0188 | 1.262% / 1.260% | 720.8 / 760.3 | — / — |
| poisson2d-8192 | nexde-xla | 0.718 (3/3 · jax-jvp ×3) | 0.709 (3/3 · jax-jvp ×3) | 0.721 (3/3 · jax-jvp ×3) | 0.015 / 0.015 | 1.161% / 1.162% | 726.6 / 753.1 | — / — |
| heat1d-4096 | nexde-xla | 0.735 (3/3 · jax-jvp ×3) | 0.710 (3/3 · jax-jvp ×3) | 0.765 (3/3 · jax-jvp ×3) | 0.00423 / 0.00423 | 1.011% / 1.011% | 702.1 / 741.0 | — / — |
| heat1d-8192 | nexde-xla | 0.748 (3/3 · jax-jvp ×3) | 0.733 (3/3 · jax-jvp ×3) | 0.768 (3/3 · jax-jvp ×3) | 0.00479 / 0.00479 | 1.164% / 1.164% | 751.5 / 841.1 | — / — |
| inverse-diffusion | nexde-xla | 0.843 (3/3 · jax-jvp ×3) | 0.861 (3/3 · jax-jvp ×3) | 0.835 (3/3 · jax-jvp ×3) | 0.00186 / 0.00186 | 0.095% / 0.095% | 671.2 / 701.6 | — / — |
| damped-oscillator | nexde-xla | 0.758 (3/3 · jax-jet-ad ×3) | 0.793 (3/3 · jax-jet-ad ×3) | 0.769 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000251 / 0.000251 | 0.273% / 0.273% | 648.5 / 689.1 | — / — |
| clamped-beam | nexde-xla | 0.676 (3/3 · jax-jvp ×3) | 0.717 (3/3 · jax-jvp ×3) | 0.669 (3/3 · jax-jet-ad ×3) | 1.21e-05 / 1.21e-05 | 0.034% / 0.034% | 669.3 / 724.0 | — / — |
| caputo | nexde-xla | 0.942 (3/3 · jax-jvp ×3) | 0.976 (3/3 · jax-jvp ×3) | 0.935 (3/3 · jax-jvp ×3) | 1.54e-05 / 1.54e-05 | 0.386% / 0.386% | 660.1 / 680.9 | — / — |
| condition-bundle | nexde-xla | 0.806 (3/3 · jax-jet-ad ×3) | 0.914 (3/3 · jax-jet-ad ×3) | 0.761 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.000611 / 0.000611 | 1.205% / 1.205% | 655.7 / 707.1 | — / — |
| spherical-shell | nexde-xla | 0.702 (3/3 · jax-jvp ×3) | 0.712 (3/3 · jax-jvp ×3) | 0.690 (3/3 · jax-jvp ×3) | 0.00144 / 0.00144 | 0.732% / 0.732% | 721.9 / 748.5 | — / — |
| inverse-field | nexde-xla | 0.798 (3/3 · jax-jet-ad ×3) | 0.887 (3/3 · jax-jet-ad ×3) | 0.756 (3/3 · jax-jet-ad ×3) | 0.0176 / 0.0176 | 1.604% / 1.604% | 671.1 / 708.2 | — / — |
| index1-dae | nexde-xla | 0.770 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 0.760 (3/3 · jax-jet-ad ×2, jax-jvp ×1) | 0.769 (3/3 · jax-jet-ad ×1, jax-jvp ×2) | 1.89e-05 / 1.89e-05 | 0.409% / 0.409% | 635.2 / 680.6 | — / — |

</details>

<details>
<summary>NVIDIA CUDA XLA against compiled controls per-workload Adam results</summary>

| Workload | Method | Total ratio | Warm ratio | Target ratio | Final losses | Held-out L2 | Peak host MiB | Peak device MiB |
|---|---|---|---|---|---:|---:|---:|---:|
| poisson1d | xla-default | 0.873 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.897 (3/3 · jax-fused-default ×3) | 0.933 (3/3 · jax-shared-fused-vendor-untuned ×3) | 0.000246 / 0.000244 | 0.005% / 0.005% | 982.4 / 979.1 | 129.2 / 129.2 |
| poisson2d-4096 | xla-default | 0.681 (3/3 · jax-shared-fused-vendor ×3) | 0.777 (3/3 · jax-fused-default ×3) | 0.702 (3/3 · jax-shared-fused-vendor ×3) | 0.0245 / 0.025 | 1.124% / 1.131% | 976.0 / 1001.1 | 128.1 / 129.1 |
| poisson2d-8192 | xla-default | 0.682 (3/3 · jax-shared-fused-vendor ×3) | 0.639 (3/3 · jax-fused-default ×3) | 0.721 (3/3 · jax-shared-fused-vendor ×3) | 0.0219 / 0.0218 | 1.287% / 1.281% | 967.2 / 1010.1 | 128.2 / 129.7 |
| heat1d-4096 | xla-default | 0.755 (3/3 · jax-shared-fused-vendor ×3) | 0.787 (3/3 · jax-fused-default ×3) | 0.784 (3/3 · jax-shared-fused-vendor ×3) | 0.0053 / 0.00528 | 1.144% / 1.147% | 978.9 / 997.7 | 128.1 / 129.1 |
| heat1d-8192 | xla-default | 0.696 (3/3 · jax-shared-fused-vendor ×3) | 0.710 (3/3 · jax-fused-default ×3) | 0.737 (3/3 · jax-shared-fused-vendor ×3) | 0.00503 / 0.00494 | 1.158% / 1.157% | 974.2 / 1007.8 | 128.1 / 129.3 |
| inverse-diffusion | xla-default | 2.647 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.715 (3/3 · jax-fused-default ×3) | 2.785 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.00268 / 0.00266 | 0.123% / 0.121% | 1457.4 / 933.4 | 129.2 / 64.1 |
| damped-oscillator | xla-default | 2.155 (3/3 · jax-shared-fused-vendor ×3) | 0.862 (3/3 · jax-fused-default ×3) | 2.247 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 5.42e-05 / 5.43e-05 | 0.102% / 0.102% | 1428.6 / 967.1 | 128.8 / 128.8 |
| clamped-beam | xla-default | 0.810 (3/3 · jax-shared-fused-vendor ×3) | 1.051 (3/3 · jax-fused-default ×3) | 0.809 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 4.27e-05 / 4.27e-05 | 0.081% / 0.081% | 956.0 / 970.1 | 129.8 / 129.9 |
| caputo | xla-default | 0.955 (3/3 · jax-shared-fused-vendor ×3) | 0.881 (3/3 · jax-fused-default ×2, jax-fused-vendor ×1) | 1.005 (3/3 · jax-shared-fused-vendor-untuned ×3) | 4.25e-06 / 4.25e-06 | 0.198% / 0.198% | 964.5 / 971.3 | 130.0 / 130.0 |
| condition-bundle | xla-default | 0.791 (3/3 · jax-shared-fused-vendor ×3) | 1.043 (3/3 · jax-fused-default ×3) | 0.793 (3/3 · jax-shared-fused-vendor ×3) | 0.000714 / 0.000714 | 1.487% / 1.487% | 941.9 / 961.2 | 130.0 / 129.9 |
| spherical-shell | xla-default | 0.761 (3/3 · jax-shared-fused-vendor ×3) | 0.850 (3/3 · jax-fused-default ×3) | 0.778 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.0012 / 0.0012 | 0.638% / 0.638% | 991.9 / 1001.4 | 130.0 / 129.9 |
| inverse-field | xla-default | 2.480 (3/3 · jax-shared-fused-vendor ×2, jax-shared-fused-vendor-untuned ×1) | 0.807 (3/3 · jax-fused-default ×3) | 2.657 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 0.00674 / 0.00674 | 0.862% / 0.862% | 1488.2 / 977.8 | 128.8 / 128.8 |
| index1-dae | xla-default | 2.114 (3/3 · jax-shared-fused-vendor ×3) | 0.748 (3/3 · jax-fused-default ×3) | 2.242 (3/3 · jax-shared-fused-vendor ×1, jax-shared-fused-vendor-untuned ×2) | 2.68e-05 / 2.68e-05 | 0.546% / 0.546% | 1408.0 / 951.1 | 128.8 / 128.8 |

</details>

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

**0.14.2**

- Tensor methods `pow`, `matmul` and vector `dot` now use NeXDE directly. After a data-dependent branch, `run.backend` reports which engine evaluated that call. [Fallback guide](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#use-pytorch-for-an-unsupported-function)

**0.14.1**

- Corrected the grid RMSE label for the 128-point custom network benchmark. A [fresh CPU comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/tensor-014/README.md#disjoint-evaluation) checks all three sizes on sites excluded from training. Solver behavior is unchanged.

**0.14.0**

- Differentiate stable probability functions, array contractions, reductions and new activation layers. Compute Hessian-vector products with `nx.hvp`.
- Reuse graphs across batch sizes, fall back to PyTorch for a standalone function, or attach one PyTorch objective with `nx.torch_loss`.
- Prepare an XLA workload after installation. See the [new measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/tensor-014/README.md) for setup cost, first execution, warm timings and accuracy.

**0.13.1**

- Seed PyTorch factories consistently in spawned workers, including factories that import PyTorch inside the function. Two-worker checkpoint continuation is tested against uninterrupted serial training.

**0.13.0**

- Pass a PyTorch module directly to a NeXDE solver. The default `backend="auto"` selects the derivative engine. [Runnable example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/torch_network.py)
- Custom networks can share the derivative calculation for physics and data losses. [Performance, accuracy and first-use costs](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/autodiff-013/README.md)

**0.12.0**

- Define a custom `nx.Module.forward` or supply one network per field with `models=`. Save the graph and resume Adam or L-BFGS. [Two-network oscillator](https://github.com/Lakshay-13/NeXDE/blob/main/examples/custom_network.py)

**0.11.0**

- Differentiate real tensor functions, including higher derivatives, using NeXDE's own autodiff engine. Add named Python objectives through `additional_loss` alongside observations, equations and conditions.

**0.10.0**

- Set initial values, slopes, starting times or endpoint values across a bundle. Query a grid of parameters without retraining. [Example](#fit-a-family-once-and-check-individual-solutions)
- Transfer a learned basis to another equation, inspect residuals and compute conditional error bounds. SoftAdapt and ReLoBRaLo can balance losses during training.
- Inspect `nexde checkpoint-info fit.npz` and resume with the saved fit settings and optimizer history. The [resume tests](https://github.com/Lakshay-13/NeXDE/blob/main/tests/test_resume_matrix.py) compare live state before the first resumed update with the saved arrays.

**0.9.7**

- Save checkpoints on exFAT drives and other filesystems without hard links. The fix covers model weights, optimizer state, and repeated fits in Python and the CLI. Use a new path for each save to preserve earlier checkpoints. [Save and resume a fit](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#save-and-resume-a-fit)

**0.9.5**

- Select `line_search="strong-wolfe"` with `optimizer="lbfgs"` in Python or JSON, or pass `--line-search strong-wolfe` to the CLI. Checkpoints preserve the line search for resumed fits. [Optimization options](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#inverse-fitting-and-optimization)
- Eligible XLA fits compile the strong-Wolfe curvature-history recursion. The matched Apple CPU and NVIDIA CUDA tables show timing, peak RAM, loss, and held-out error for native and shared-optimizer runs. [L-BFGS benchmarks](#l-bfgs-on-apple-cpu-and-nvidia-cuda)

**0.9.4**

- Fit physics-informed Fourier operators on Cartesian grids and multiscale, rotation-equivariant mesh operators on fixed or prescribed moving meshes. The Fourier and mesh builders use the same Python, JSON CLI, and MCP interfaces. [Fourier example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/periodic_fourier.py) · [Moving mesh example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/moving_mesh.py) · [Python API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md)
- Fit tensor-valued fields with differentiable residual callbacks, solve semi-explicit differential-algebraic systems, and refine quadrature on curved or moving domains. Bayesian inverse fits can infer measurement noise and learn a dense sampling metric. [Verified workflow matrix](https://github.com/Lakshay-13/NeXDE/blob/main/docs/feature-matrix.md)
- Share one fit across local XLA devices, resume a stored learning-rate schedule, and run seeded repeats with `repeats` and `workers`. Existing `pinnrun` and `pinnfit` checkpoints remain usable. [Data parallelism](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#share-one-fit-across-xla-devices) · [Migration](https://github.com/Lakshay-13/NeXDE/blob/main/docs/migration.md)
- Reuse fixed Fourier input derivatives, fuse common native derivatives, and load the public Python API on demand. Benchmarks report loss, held-out error, and fresh and warm time at the same optimizer budget. [Seven-library comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev64-three-seed.md) · [Apple CPU and Metal](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-apple.md) · [Linux CPU-XLA](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu-xla.md) · [Original Linux CPU profile](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu.md) · [NVIDIA CUDA](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-cuda-xla.md) · [Fourier and import benchmarks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)

[Full changelog](https://github.com/Lakshay-13/NeXDE/blob/main/CHANGELOG.md)

## What's next

- Reduce the cost of nonlinear and repeated expressions on x86 CPUs where Inductor still leads. Reduce single-call graph preparation time.
- Speed up large collocation fits on the native CPU route and large Fourier fits on Metal. Close the CUDA XLA warm-fit gap to the 15% mesh target.
- Shorten warm CUDA fits on the beam and condition bundle, and reduce fresh setup time on inverse and coupled systems.
- Partition individual Fourier grids, learn mesh motion, and extend trainable activation modules. Measure single-fit scaling across physical GPUs.

## License and artwork

NeXDE is open source under the MIT License. Download the vector logo or the 1584 × 396 social banner. [MIT License](https://github.com/Lakshay-13/NeXDE/blob/main/LICENSE) · [Logo](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/logo.svg) · [Banner](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/banner.png) · [Palette and vector artwork](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/README.md)
