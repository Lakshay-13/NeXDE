# NeXDE

![NeXDE banner with a wireframe solution field](assets/brand/banner.png)

<img align="right" width="72" height="72" src="assets/brand/logo.svg" alt="NeXDE logo">

**Physics-informed neural solvers with native differentiation for CPU, Apple Metal, and NVIDIA CUDA.**

Fit differential equations directly from their residuals, initial and boundary conditions, and available observations. NeXDE can approximate a field without labeled solution data, estimate unknown parameters from measurements, or learn one model for a family of problems. Define the problem in Python or JSON, then evaluate the callable field and check its error on independent points.

## Install

```sh
git clone https://github.com/Lakshay-13/NeXDE.git
cd NeXDE
python -m pip install .
```

The Python distribution, import, and command are `nexde`. Install `'.[test]'` to run the test suite, or add a device extra from the table below.

## Define and fit a problem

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

Use `solver_2d` or `solver_nd` for space–time and higher-dimensional systems, `bundle_solver` to bind inputs over ranges, or `solve(example("inverse"))` to get started with a packaged inverse ODE. Terms can use mixed and higher derivatives, custom callbacks, hard constraints, and independent generators. Repeats also accept explicit `seeds` and choose multiprocessing or optional Ray through `executor`. [Runnable Python examples](examples/public_solvers.py) · [Repeat settings](docs/python.md#repeat-a-fit) · [Python API](docs/python.md)

| Workflow | Public entry point or example |
|---|---|
| Forward and inverse ODEs/PDEs, coupled fields, unknown coefficients | [Dimension-specific solvers](examples/public_solvers.py) · [Inverse coefficient field](src/nexde/data/inverse-field.json) |
| Bundle solutions, parameterized forcing, spherical coordinates | [Bundle API](examples/public_solvers.py) · [Function inputs](examples/sensor_bundle.py) · [Spherical shell](src/nexde/data/spherical.json) |
| Complex domains, interfaces, conditions, adaptive and nonlocal residuals | [Interface](src/nexde/data/interface.json) · [Nonlocal equations](examples/nonlocal_equations.py) · [Adaptive quadrature](examples/adaptive_quadrature.py) |
| DeepONet, Fourier and unstructured mesh operators | [DeepONet](examples/neural_operator.py) · [Fourier](examples/fourier_operator.py) · [Mesh](examples/mesh_operator.py) |
| Multi-fidelity, stochastic paths and posterior uncertainty | [Multi-fidelity](examples/multifidelity.py) · [Stochastic paths](examples/stochastic_process.py) · [Bayesian inverse problem](examples/bayesian_inverse.py) |

The feature matrix compares public workflows and known gaps against DeepXDE, NeuroDiffEq, PINA, TorchPhysics, NVIDIA PhysicsNeMo, PINNx, and NeuralPDE.jl. It links to tests and worked examples. [Feature matrix](docs/feature-matrix.md)

## Choose a device

| `device=` | Runtime | Precision |
|---|---|---|
| `"cpu"` | NumPy and an optional C++ derivative extension | float64 default, float32 |
| `"cpu-xla"` | JAX/XLA via `'.[xla]'` | float64 default, float32 |
| `"metal"` | MLX and native Metal kernels via `'.[metal]'` on Apple silicon | float32 |
| `"mps"` | MPS-enabled PyTorch via `'.[torch]'` | float32 |
| `"cuda"` | CUDA-enabled PyTorch; `compile=True` enables compilation | float32 default, float64 |
| `"cuda-mlx"` | MLX and native CUDA kernels via `'.[cuda12]'` or `'.[cuda13]'` on Linux | float32 |
| `"cuda-xla"` | JAX/XLA via `'.[xla-cuda12]'` or a compatible CUDA build | float32 default, float64 |

Run `nexde device-info --device metal` to check a route. An explicit GPU request produces a device error if its runtime is unavailable. [Device verification and precision](benchmarks/README.md#installed-device-checks)

## What makes it fast

The solver builds a derivative plan from the equations and propagates the required partials through the network. One native reverse pass accumulates the parameter gradients for the weighted residuals. The plan can fuse common derivatives into C++, Metal, and CUDA kernels and batch optimizer updates on compiled routes. Mesh operators batch the local stencil solves during preparation. On Linux CPU, message passing works on blocks of complete meshes to keep the intermediate arrays smaller. L-BFGS reuses the accepted value and gradient in a deterministic fit. JAX/XLA is available for CPU and CUDA, and MLX powers the Apple Metal route.

A matched DeepXDE ablation replaced its derivative interface with direct PyTorch. That saved 0.7% of warm fit time on CPU and 1.8% on Metal. Under the same model, points, initialization, and optimizer, NeXDE’s earlier native solver took 42.2% and 76.9% less warm fit time than the direct PyTorch control, respectively. The result supports derivative and training execution as the main source of the measured gap in that experiment. [Ablation](benchmarks/deepxde-ablation.md)

## Compare libraries

The comparison charges startup, setup, compilation, fitting, and validation to fresh time. Warm fit and time to a common independent error target are reported separately. The fitting tables show final common loss and held-out error, including slower runs and missed accuracy gates. [Benchmark index](benchmarks/README.md)

### Released and compiled controls on a 4,981-vertex mesh

Medians across three paired seeds using NeXDE 0.9.3.dev25. Each pair of numbers gives NeXDE / control. The CPU replay uses the full frozen roster. Metal and CUDA rerun compiled MLX, the fastest fresh-time control in the previous full accelerator comparison.

| Device | Comparator | Fresh s | Warm fit s | Common loss | Held-out relative L2 |
|---|---|---:|---:|---:|---:|
| Apple CPU | Compiled JAX | 2.000 / 2.616 | 1.693 / 1.037 | 0.00165 / 0.00166 | 9.637% / 9.627% |
| Linux CPU | Released PINA | 3.478 / 5.372 | 3.101 / 2.513 | 0.00166 / 0.00147 | 9.728% / 9.898% |
| Apple Metal | Compiled MLX | 0.865 / 0.859 | 0.551 / 0.542 | 0.00166 / 0.00166 | 9.576% / 9.466% |
| NVIDIA CUDA | Compiled MLX | 1.417 / 1.360 | 0.441 / 0.390 | 0.00166 / 0.00166 | 9.636% / 9.692% |

Apple CPU cleared the 15% fresh-time gate at both mesh sizes. On Linux CPU, the larger mesh used 34.6% less fresh time than the fastest eligible controls at matched accuracy. The smaller Linux mesh missed the common-loss gate. Metal was within 1% of compiled MLX across the paired cases. CUDA remained slower than compiled MLX. [Per-seed results, memory, and time to target](benchmarks/graph/message-blocks/RESULTS.md) · [Earlier full accelerator roster](benchmarks/graph/SCORES.md)

<details>
<summary>Published-library timing and final loss on Poisson and heat</summary>

Historical NeXDE 0.8.0 results on Apple M3 Max CPU, across three matched seeds. Each value gives NeXDE / comparator. Fits used identical float64 points, network, initialization, and 1,500 Adam updates. Held-out relative L2 uses a separate analytic grid. [Versions and protocol](benchmarks/README.md#published-library-comparison)

| Example | Library | Total s | Warm fit s | Final loss | Held-out relative L2 | Qualified |
|---|---|---:|---:|---:|---:|---:|
| 2D Poisson (1,024) | DeepXDE | 1.688 / 9.565 | 1.542 / 3.176 | 0.0218 / 0.0218 | 1.540% / 1.541% | 3/3 |
| 2D Poisson (1,024) | NeuroDiffEq | 1.690 / 8.880 | 1.544 / 3.367 | 0.0218 / 0.0217 | 1.540% / 1.540% | 3/3 |
| 2D Poisson (1,024) | PINA | 1.704 / 7.864 | 1.535 / 3.583 | 0.0218 / 0.0217 | 1.540% / 1.540% | 3/3 |
| 2D Poisson (1,024) | TorchPhysics | 3.044 / 8.012 | 2.828 / 3.164 | 0.0218 / 0.0217 | 1.540% / 1.540% | 3/3 |
| 2D Poisson (1,024) | PhysicsNeMo | 1.751 / 7.058 | 1.582 / 3.064 | 0.0218 / 0.0218 | 1.540% / 1.540% | 3/3 |
| 2D Poisson (1,024) | PINNx | 1.687 / 9.462 | 1.540 / 1.946 | 0.0218 / 0.0218 | 1.540% / 1.540% | 3/3 |
| 2D Poisson (1,024) | NeuralPDE.jl | 1.670 / 98.343 | 1.526 / 11.680 | 0.0218 / 0.0218 | 1.540% / 1.541% | 3/3 |
| 1D heat (4,096) | DeepXDE | 3.862 / 13.648 | 3.641 / 7.460 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |
| 1D heat (4,096) | NeuroDiffEq | 3.756 / 13.395 | 3.541 / 7.889 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |
| 1D heat (4,096) | PINA | 3.798 / 12.448 | 3.560 / 8.084 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |
| 1D heat (4,096) | TorchPhysics | 8.198 / 12.469 | 7.798 / 7.395 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |
| 1D heat (4,096) | PhysicsNeMo | 3.910 / 13.009 | 3.660 / 8.848 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |
| 1D heat (4,096) | PINNx | 3.745 / 10.580 | 3.524 / 3.553 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |
| 1D heat (4,096) | NeuralPDE.jl | 3.767 / 110.654 | 3.547 / 32.996 | 0.00423 / 0.00423 | 1.011% / 1.011% | 3/3 |

</details>

## Use from an LLM or another program

The local MCP server exposes capability discovery, schemas, validation, fitting, and prediction. JSON requests and result fields are shared by Python, CLI, and MCP.

```sh
python -m pip install '.[mcp]'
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

Start with `nexde capabilities` or the installed tools `fit_and_predict`, `fit_grid_and_predict`, and `fit_mesh_and_predict`. The command-line entry point emits JSON. [Agent tool contract](llms.txt) · [Runnable Python tool](examples/tool.py) · [MCP integration tests](tests/test_public_tools.py)

## What's new

- **0.9.3.dev25** batches stencil preparation and groups complete meshes during Linux CPU training. The 4,981-vertex Linux fit used 34.6% less paired fresh time at matched accuracy. [Matched replay](benchmarks/graph/message-blocks/RESULTS.md)
- **0.9.3.dev24** fuses sparse mesh differentiation and its reverse pass on CPU. The 4,981-vertex Apple CPU fit took 2.14 s fresh and 0.98 s to a common field-error target. [Matched CPU replay](benchmarks/graph/cpu-stencils/RESULTS.md)
- **0.9.3.dev23** reuses stationary L-BFGS checks within a fit. A coupled inverse problem went from 1.50 s to 0.25 s on Metal and from 1.77 s to 0.78 s on CUDA MLX. Final losses and held-out errors were identical to dev22. [Paired replay](benchmarks/graph/STATIONARY_RESULTS.md)
- **0.9.3.dev22** reuses accepted line search evaluations and accelerates the unstructured mesh operator on CPU and Metal. The installed replays report both wins and misses by device. [Paired replay](benchmarks/graph/RELEASE_COMPARISON.md)
- Read stored checkpoints through the legacy `pinnrun` and `pinnfit` import paths. Resume training with the original problem definition. [Migration guide](docs/migration.md) · [Changelog](CHANGELOG.md)

## What's next

- Improve steady-state throughput on 4,096-plus collocation points and large graphs, especially against compiled Linux CPU and GPU controls.
- Qualify the strict inverse and fractional workloads at matched accuracy on GPU, including total cost and peak memory.
- Verify native Windows installs and parallel repeats, then publish stable installation artifacts.
- Extend mesh operators to multiscale and rotation-equivariant models and investigate distributed fitting of a single field.

## License and artwork

NeXDE is open source under the MIT License. The repository includes the logo and a 1584 × 396 banner for social profiles. [MIT License](LICENSE) · [Logo](assets/brand/logo.svg) · [Banner](assets/brand/banner.png)
