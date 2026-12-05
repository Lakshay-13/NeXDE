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

Run `nexde device-info --device metal` to check a route. An explicit GPU request produces a device error if its runtime is unavailable. [Device verification and precision](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/README.md#installed-device-checks)

With MLX 0.32.5 and later, NeXDE uses full float32 matrix multiplication within each fit and prediction. For older MLX versions on Metal, launch Python with `MLX_ENABLE_TF32=0` to request the same precision. [MLX numerical precision](https://ml-explore.github.io/mlx/build/html/usage/precision.html)

On `cuda-mlx`, pass `compile=False` in Python or `--no-compile` on the CLI to skip graph compilation. The preview wheel packages CUDA kernels for common tanh derivative patterns and fixed affine residuals on this route. The derivative kernels preserve the eager solver's float32 operation order. [Python example](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#choose-cuda-compilation)

Pass `devices=[0, 1]` with `device="cuda-xla"` to share one compiled Adam or L-BFGS fit across local GPUs. PINNs split collocation rows, Fourier operators assign complete grids, and mesh operators assign whole graphs or trajectories. The same collective operations run on logical CPU-XLA devices. [Python, CLI, and JSON examples](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#share-one-fit-across-xla-devices)

## What makes it fast

The solver builds a derivative plan from the equations and propagates the required partials through the network. One native reverse pass accumulates the parameter gradients for the weighted residuals. The plan can fuse common derivatives into C++, Metal, and CUDA kernels and batch optimizer updates on compiled routes. CPU Adam binds eligible fixed affine residual weights once and reuses them across updates. DeepONet reuses coordinate and sensor derivatives across eligible Cartesian grids. Mesh operators batch the local stencil solves during preparation. On Linux CPU, message passing works on blocks of complete meshes to keep the intermediate arrays smaller. L-BFGS reuses the accepted value and gradient in a deterministic fit. JAX/XLA is available for CPU and CUDA, and MLX powers the Apple Metal route.

Fourier fits on XLA and MLX cache the retained modes of eligible fixed grids. For a periodic linear trunk, NeXDE differentiates the inputs once. CPU XLA can apply a small bank of retained modes by matrix multiplication. On Apple Metal, a bounded fixed basis represents the affine trunk and its derivatives as one matrix product, with a matching transpose for training. Python loads solver and tool modules as their public names are requested. [Fourier and startup results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)

A matched DeepXDE ablation replaced its derivative interface with direct PyTorch. That saved 0.7% of warm fit time on CPU and 1.8% on Metal. Under the same model, points, initialization, and optimizer, NeXDE’s earlier native solver took 42.2% and 76.9% less warm fit time than the direct PyTorch control, respectively. The Metal comparison used MLX for NeXDE and PyTorch MPS for both controls. The measured gap reflects derivative and training execution on these runtimes. [Ablation](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/deepxde-ablation.md#why-the-deepxde-result-is-larger)

## Compare libraries

The primary comparison runs every solver to the same optimizer budget with the same seed, starting weights, data, and precision. On the full-batch Adam suite, each update is one epoch, and both solvers must report all 1,500 updates even if they reach the held-out target sooner. The loss comparison evaluates the same weighted objective at each solver's final parameters. NeXDE qualifies with a lower loss or one within 5% of the comparator, with a numerical floor for very small losses. Both solvers must also pass independent held-out accuracy checks. Fresh time includes startup, setup, compilation, fitting, and validation. Warm fit time and time to the independent error target have separate clocks. The tables retain slower runs and missed gates. [Benchmark index](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/README.md) · [Equal-update scoring](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/equal-updates.md)

The L-BFGS replay counts optimizer iterations and records accepted line-search steps separately. [Counted L-BFGS results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/moving-quadrature/README.md)

### Published-library benchmarks

The installed NeXDE 0.9.4.dev64 preview ran two PDEs against seven released libraries on an Apple M3 Max CPU. Each pair shares float64 starting weights, model, seed, samples, and learning rates. Every measured arm reports the observed count for 1,500 full-batch Adam updates. The timing, loss, and error cells show the NeXDE median followed by the comparator median. Time changes are medians of same-seed ratios. [Every seed and method](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev64-three-seed.md)

#### 2D Poisson with 1,024 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 1.185 / 6.201 | 1.059 / 2.923 | −80.9% / −63.7% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| NeuroDiffEq 0.7.0 | 3/3 | 1.182 / 6.103 | 1.056 / 3.096 | −80.6% / −65.9% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| PINA 0.3.2.post2611 | 3/3 | 1.207 / 4.780 | 1.061 / 3.336 | −74.7% / −68.2% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| TorchPhysics 1.1.2 | 3/3 | 1.286 / 7.253 | 1.135 / 2.922 | −82.3% / −61.1% | 0.0217538204 / 0.0217478199 | 1.540% / 1.540% |
| PhysicsNeMo 2.3.0 | 3/3 | 1.203 / 4.192 | 1.058 / 2.861 | −71.3% / −63.0% | 0.0217545941 / 0.0217536494 | 1.540% / 1.540% |
| PINNx 0.0.4 | 3/3 | 1.184 / 5.241 | 1.057 / 1.931 | −77.5% / −45.3% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| NeuralPDE.jl 7.5.0 | 3/3 | 1.186 / 90.269 | 1.057 / 10.878 | −98.7% / −90.3% | 0.0217545941 / 0.0217578913 | 1.540% / 1.541% |

#### 1D transient heat with 4,096 interior points

| Library | Qualified pairs | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3/3 | 3.100 / 10.157 | 2.906 / 6.723 | −69.5% / −56.7% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| NeuroDiffEq 0.7.0 | 3/3 | 3.110 / 10.466 | 2.912 / 7.302 | −70.3% / −60.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| PINA 0.3.2.post2611 | 3/3 | 3.137 / 9.055 | 2.919 / 7.497 | −65.3% / −61.0% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| TorchPhysics 1.1.2 | 3/3 | 3.200 / 11.197 | 2.981 / 6.721 | −71.4% / −55.6% | 0.00423311834 / 0.00423311837 | 1.011% / 1.011% |
| PhysicsNeMo 2.3.0 | 3/3 | 3.133 / 9.505 | 2.913 / 7.995 | −67.1% / −63.6% | 0.00423311619 / 0.00423311617 | 1.011% / 1.011% |
| PINNx 0.0.4 | 3/3 | 3.094 / 6.766 | 2.901 / 3.519 | −54.2% / −17.6% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |
| NeuralPDE.jl 7.5.0 | 3/3 | 3.114 / 102.288 | 2.912 / 30.864 | −96.9% / −90.5% | 0.00423311619 / 0.00423311916 | 1.011% / 1.011% |

42 of 42 same-seed pairs passed the final-loss and held-out accuracy checks. NeXDE used less total and warm time in all 42 pairs. The largest absolute same-seed final-loss difference was 0.198%. Paired median warm time saved ranged from 17.6% to 90.5%. NeuralPDE.jl's fresh clock includes Julia startup, symbolic lowering, and Enzyme compilation. [Frozen comparison rules](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/nexde-protocol.md#frozen-direct-comparison) · [Earlier dev62 replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/published-cpu-dev62-three-seed.md)

### Representative equal-update benchmarks

Each panel uses the same 13 ODE, PDE and DAE workloads, three seeds and 1,500 observed Adam updates. Bold values cleared the 15% confidence gate against the fastest eligible independent control for each clock.

| Device and preview | Fresh pairs qualified | Fresh time change | Warm fit change | Time to common target change |
|---|---:|---:|---:|---:|
| Apple CPU dev64 | 39/39 | **−39.0%** | **−18.0%** | **−69.7%** |
| Linux CPU dev64 | 39/39 | +2.4% | +121.3% | **−41.0%** |
| Apple Metal dev64 | 39/39 | **−34.6%** | **−37.9%** | **−22.5%** |
| NVIDIA CUDA XLA dev64 | 39/39 | **−17.9%** | **−19.3%** | **−17.4%** |

The largest absolute final-loss difference against the selected controls was 0.31% on Apple CPU, 3.16% on Metal, and 2.73% on CUDA XLA. Across four 4,096- to 8,192-point PDEs, dev64 used 17.5–24.4% less warm time on Apple CPU-XLA and 21.3–36.1% less on CUDA XLA against compiled JAX. Compiled JAX led warm fitting on the native Apple CPU route for those four PDEs. CUDA XLA used 5.1% more warm time on the beam and 4.3% more on the condition bundle. The Metal oscillator used 4.1% more fresh time, and an earlier Metal replay missed the time-to-target confidence gate. [Apple timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-apple.md) · [Latest CUDA timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-cuda-xla.md) · [Earlier full CUDA roster](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev63-cuda-xla.md) · [Earlier Metal replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev63-metal.md)

On the Linux Xeon workstation, the frozen roster used native CPU for nine workloads and CPU-XLA for four. The latter four used 23.3–29.4% less warm time than compiled JAX. The largest same-seed final-loss difference across the Linux roster was 0.29%. [Linux CPU results, routes, and slower cases](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev64-linux-cpu.md)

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

- **0.9.4.dev64 preview** binds the fixed input basis for periodic linear Fourier fits on Metal and loads the public Python modules on demand. Median process time for a bare import fell from 84.3 ms to 18.5 ms on Apple silicon. [Fixed-update and import results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)
- **0.9.4.dev63 preview** caches fixed Fourier modes and input derivatives for eligible periodic fits. The installed CUDA XLA wheel used up to 57.7% less warm fit time than compiled JAX with matched loss and accuracy. [Fixed-update replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/LINEAR_TRUNK_RESULTS.md)
- **0.9.4.dev62 preview** shares a Fourier fit across complete input grids with `devices` in Python, JSON CLI, and MCP. [Darcy example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/fourier_operator.py) · [Equal-update timings and final losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/DEVICE_SHARING_RESULTS.md)
- **0.9.4.dev61 preview** shares one mesh fit across local XLA devices with `devices`. [Coupled diffusion example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/distributed_mesh.py) · [Fixed-update timings and final loss](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/DEVICE_SHARING_RESULTS.md)
- **0.9.4.dev60 preview** learns temporal Fourier modes on regular and irregular mesh trajectories through `temporal_modes`. [Oscillatory diffusion example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/spectral_mesh.py) · [Fixed-update timings and final loss](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/SPECTRAL_RESULTS.md)
- **0.9.4.dev59 preview** fits coupled PDEs on deforming triangle and tetrahedron meshes. Supply per-frame positions to use physical time derivatives and boundary normals through Python, JSON, CLI, or MCP. [Moving mesh example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/moving_mesh.py)
- **0.9.4.dev58 preview** reads built-in CUDA mesh losses from the compiled Adam executable to shorten the complete fit. [Matched 1,500-update replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/temporal/LOSS_RESULTS.md)
- **0.9.4.dev57 preview** fits time-dependent PDE systems on fixed spatial meshes. Pass `time_axis="t"` and sample times to learn trajectories with initial, final, and lateral conditions. [Python and JSON example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/temporal_mesh.py)
- **0.9.4.dev56 preview** adds rotation-equivariant mesh fitting. Declare vector components in coordinate order to fit coupled scalar and vector fields on triangles and tetrahedra in different frames. [Runnable example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/equivariant_mesh.py) · [Fixed-update results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/equivariance/RESULTS.md)
- **0.9.4.dev55 preview** speeds up multiscale mesh training on CPU and CUDA XLA. At the same 600 updates, total time fell 20.2% to 26.7% against compiled JAX, with matched final loss and field error. [XLA replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/multiscale/XLA_REPLAY_RESULTS.md)
- **0.9.4.dev54 preview** adds multiscale mesh operators. Set `graph_levels` to pass messages across coarse and fine resolutions of each mesh. [Mesh API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#fit-a-physics-informed-mesh-operator) · [Fixed-update comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/multiscale/RESULTS.md)
- **0.9.4.dev53 preview** selects a faster contraction for thin CUDA-XLA operator fits. At 6,144 points, warm time fell 12.8% from dev52, and all six comparisons met the loss and independent accuracy checks. [Installed CUDA comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/adaptive-operator/README.md#installed-dev53-confirmation)
- **0.9.4.dev52 preview** reuses trunk and sensor derivatives across full Cartesian grids. For 6,144 collocation rows, the same 1,500 updates took 62.6% less warm time on Apple CPU-XLA than dev50. The largest same-seed loss difference was 0.015%. Small float32 fits preserve their established reduction order. [Matched run times and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/adaptive-operator/README.md)
- **0.9.4.dev50 preview** learns shared or layer-wise activation scales in the coordinate trunk and each sensor branch of a DeepONet. The Poisson example checks four unseen forcing profiles after 1,500 updates. [Python example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/adaptive_operator.py) · [JSON example](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/data/adaptive-operator.json)
- **0.9.4.dev49 preview** sets on-demand CUDA allocation before Linux XLA device discovery, including for a CPU-first session. An empty CUDA mask produces a normal device error. [CUDA repeat and allocator settings](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#repeat-a-fit)
- **0.9.4.dev48 preview** shards a single collocation fit across local XLA devices and reduces the loss and gradients before each optimizer update. Python, the CLI, and agent tools accept the same device list. [API and runnable example](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#share-one-fit-across-xla-devices)
- **0.9.4.dev47 preview** fuses the narrow coordinate and scalar-output products for large CUDA XLA fits on Blackwell. The installed wheel used 26.6% less warm time than the fastest qualifying compiled JAX control across 12 large-PDE pairs at 1,500 updates. The largest same-seed final-loss difference was 2.10%. [Per-case times, losses, and held-out errors](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-small-products/README.md#installed-dev47-on-the-large-pdes)
- **0.9.4.dev46 preview** applies fixed affine residuals and local quadrature to the hidden features before the scalar readout in eligible Metal fits. The source archive includes the runnable examples and benchmark test inputs. [Installed Metal timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/representative-dev46-metal.md)
- **0.9.4.dev45 preview** defaults CUDA XLA to on-demand GPU memory allocation so an existing fit and parallel repeat workers can share a device. [Python repeat settings](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#repeat-a-fit)
- **0.9.4.dev44 preview** uses the fused native coordinate and scalar reverse kernels for smaller eligible derivative batches on Apple silicon. [Counted CPU measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/apple-cpu-warm/README.md)
- **0.9.4.dev43 preview** compiles CUDA XLA value prediction with vendor GEMM for eligible scalar, coupled, and inverse fits on NVIDIA Blackwell. [CUDA startup and warm-fit results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-coupled/README.md)
- **0.9.4.dev42 preview** uses system Accelerate for eligible dense products on Apple silicon with OpenBLAS-linked NumPy. [Apple CPU comparison](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/apple-cpu-blas/README.md)
- **0.9.4.dev41 preview** reuses a captured CUDA XLA Adam executable for eligible scalar Blackwell fits and initializes Adam moments without compiling GPU broadcasts. [CUDA setup and equal-update results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-startup/README.md)
- **0.9.4.dev40 preview** batches JAX value prediction through hard initial and boundary conditions in the compiled network. [CUDA setup and equal-update results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-startup/README.md)
- **0.9.4.dev39 preview** uses fixed-bound CUDA XLA Adam blocks on smaller jet batches and the dynamic loop on larger batches. [Equal-update CUDA measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-affine/README.md)
- **0.9.4.dev38 preview** statically bounds full CUDA XLA Adam blocks and shares the coordinate weight and bias reduction for eligible first-order fits. [Equal-update CUDA measurements](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-xla-affine/README.md)
- **0.9.4.dev37 preview** derives hidden constraints and consistent initial values for semi-explicit DAEs from Python or JSON. The index-three example uses the same fit, checkpoint, CLI, and MCP interfaces as the ODE and PDE examples. [DAE example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/index_reduced_dae.py) · [Installed device checks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/dae-index-reduction/README.md)
- **0.9.4.dev36 preview** differentiates through a Fourier operator's decoder, including mixed derivatives and hard constraints. [Python and JSON](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#fit-a-physics-informed-fourier-operator) · [Runnable Darcy example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/fourier_operator.py) · [Equal-update timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/fourier-decoder/README.md)
- **0.9.4.dev35 preview** uses an exact-count Adam loop on CUDA XLA. It used 19.5% less warm time than the previous wheel across eight cases at 1,500 updates. [Comparator timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-counted-loop/README.md)
- **0.9.4.dev34 preview** infers measurement noise jointly with model parameters and physical coefficients. [Runnable inverse ODE](https://github.com/Lakshay-13/NeXDE/blob/main/examples/bayesian_noise.py) · [Independent reference and device checks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/bayesian-inferred-noise/README.md)
- **0.9.4.dev33 preview** learns a dense mass matrix during HMC or NUTS warmup for correlated model parameters and physical coefficients. [Python API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#sample-a-bayesian-posterior) · [Closed-form inverse example and device checks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/bayesian-dense-mass/README.md)
- **0.9.4.dev32 preview** accepts correlated observation errors in HMC and NUTS Bayesian inverse fits. Specify a covariance matrix by residual term in Python or JSON. [Closed-form inverse example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/bayesian_correlated.json)
- **0.9.4.dev31 preview** supports analytic activations such as `expr:sin(z) + 0.05*z**3` in Python, JSON, CLI, and MCP. NeXDE differentiates the expression in the network and retains it in checkpoints. [Activation API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#choose-network-activations) · [Same-update PDE replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/activations/expression.md)
- **0.9.4.dev30 preview** uses precompiled, operation-ordered CUDA derivative kernels in eager tanh Adam fits. [Paired CUDA results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/eager-derivatives/README.md)
- **0.9.4.dev29 preview** adds fixed and adaptive physical volume quadrature on affine moving domains. Run `nexde demo moving-quadrature` to fit a forced heat equation on an expanding interval. [Python example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/moving_quadrature.py)
- **0.9.4.dev28 preview** reuses the fixed affine residual plan in CPU Adam fits. The installed benchmark reports time, final loss, and held-out error at the same 1,500 updates. [CPU replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/cpu-affine-mse/README.md)
- **0.9.4.dev27 preview** combines readout optimization with adaptive sampling, quadrature, and loss weighting. Run `nexde demo adaptive-readout` to fit a localized annulus problem. [Runnable example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/adaptive_readout.py)
- **0.9.4.dev26 preview** refines curved quadrature along the coordinate with the strongest residual variation. [Paired accuracy, loss, and timing results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/curved-quadrature/directional/README.md)
- **0.9.4.dev25 preview** adds fixed and adaptive volume quadrature on ellipsoids, concentric shells, and space-time extrusions. Run `nexde demo ellipsoid-poisson` to fit a PDE with an exact curved boundary. [Python examples](https://github.com/Lakshay-13/NeXDE/blob/main/examples/curved_quadrature.py)
- **0.9.4.dev24 preview** fuses higher-order tanh derivatives for eager Metal fits. Across 21 matched pairs, warm fit time fell 20.1% at the median with identical model and Adam state. [Installed timings, losses, and misses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/eager-derivatives/README.md)
- **0.9.4.dev23 preview** adds diagonal mass adaptation for HMC and NUTS on inverse problems with parameters at different scales. Enable it through Python, JSON, or MCP. [Sampling API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#sample-a-bayesian-posterior) · [Runnable inverse ODE request](https://github.com/Lakshay-13/NeXDE/blob/main/examples/bayesian_diagonal.json)
- **0.9.4.dev22 preview** supports packaged affine-residual CUDA kernels with `compile=False` or `--no-compile`. Across seven cold-cache development workloads, it used 59.5% less fresh time than dev21's graph route and 17.2% less warm time than dev21's eager route. All paired final and target accuracy checks passed. [Times, losses, and installed wheel checks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-affine-mse/eager-dev22.md)
- **0.9.4.dev21 preview** binds fixed affine residuals once and evaluates the loss and its backward pass in one CUDA kernel. In a cold-cache development replay, the prototype used 46.2% less fresh time than the previous NeXDE solver across 39 matched pairs. [CUDA workloads, losses, accuracy, and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-affine-mse/README.md)
- **0.9.4.dev20 preview** reuses a compiled XLA graph for posterior prediction and evaluates hard constraints in that graph. Compared with dev19, the two NVIDIA CUDA XLA cases used 41.2–48.6% less time on the first call and 95.5–98.1% less time on repeated calls. [CPU and CUDA timings, accuracy, and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/posterior-prediction/README.md#reusing-the-xla-prediction-graph)
- **0.9.4.dev19 preview** evaluates dense posterior draws in bounded batches on XLA and MLX. Warm field prediction used 97.6–98.7% less time on the two Metal cases and 93.1–96.0% less on CUDA MLX. The prediction report includes first-call regressions on XLA. [Posterior benchmark](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/posterior-prediction/README.md)
- **0.9.4.dev17 preview** carries the caller's Python import paths into repeat workers so a solver can load callbacks from local modules. [Repeat API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#repeat-a-fit) · [Installed CPU, Metal, CUDA, and Ray checks](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/structured-matrix-dev16.md#installed-compatibility)
- **0.9.4.dev16 preview** fits shaped outputs and batched Python residuals. The matrix ODE example checks its complex isometry, coordinate derivative, and fixed cross-sector terms on independent points. [Runnable example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/structured_matrix_ode.py) · [Tensor callback API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#fit-tensor-valued-outputs-and-residuals) · [Matched matrix timings and losses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/structured-matrix-dev16.md)
- **0.9.4.dev15 preview** adds checkpointed step-size schedules to the Python, CLI, and MCP solvers. [Runnable ODE](https://github.com/Lakshay-13/NeXDE/blob/main/examples/learning_rate_schedule.py) · [Schedule API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#schedule-step-sizes) · [CUDA schedule timings and accuracy misses](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cuda-target/README.md#early-adam-schedules)
- **0.9.4.dev14 preview** adds a first-order formulation of a coupled wave system. The example learns two fields, their derivatives, and a common forcing, then checks the original second-order equations on independent points. [Python example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/derivative_system.py) · [Packaged problem](https://github.com/Lakshay-13/NeXDE/blob/main/src/nexde/data/first-order-wave.json) · [Installed verification](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/data/nexde-094dev14-first-order-wave.json)
- **0.9.4.dev13** stops coordinate, Fourier, and mesh fits once they reach a specified held-out field error. Python, JSON, and MCP report actual updates per seed. [Runnable target-stopping example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/target_stopping.py) · [Python and CLI](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#stop-at-a-held-out-target) · [Installed verification](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/data/nexde-094dev13-target-stopping.json)
- **0.9.4.dev12** reuses the scaled Jacobian across readout updates for affine residuals. [Matched timing and accuracy](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/joint-readout/affine-cache.md)
- **0.9.4.dev11** extends readout refinement to weak forms, integral and fractional equations, paired conditions, and stochastic moments. Native differentiation carries the readout Jacobian through the same row operators used to evaluate the equations. [Runnable nonlocal examples](https://github.com/Lakshay-13/NeXDE/blob/main/examples/nonlocal_equations.py) · [Python API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#refine-a-fitted-models-readout)
- **0.9.4.dev10** adds joint refinement of a dense model's output layer and physical coefficients. It holds the hidden layers fixed and solves a damped least-squares system on the selected device. [Inverse PDE example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/readout_refinement.py) · [Matched timing and accuracy](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/joint-readout/README.md)

- **0.9.4.dev9** adds shared and per-layer trainable activation scales for dense PINNs. The periodic PDE example shows learned scales and separate held-out errors for both fields. [Python, JSON, and CLI](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#train-activation-scales) · [Matched timing, loss, and accuracy](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/adaptive-activations/README.md)
- **0.9.4.dev8** reuses the native CPU derivative stencil for configurable activations. The 4,096-point sine/GELU PDE used 23.1% less fresh time on Apple CPU and 19.7% less on Linux CPU than dev7, with matching held-out accuracy. [Timing, loss, and memory](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/cpu-activation-stencil/README.md)
- **0.9.4.dev7** fixes fit synchronization on older supported MLX versions, including Apple Metal with MLX 0.27.1. [Installed verification](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/activations/stream-compatibility.json)
- **0.9.4.dev6** adds configurable activations across dense PINNs and neural operators, with analytic coordinate derivatives and checkpoint support. The new two-field periodic PDE example uses sine and GELU layers and checks both fields independently. [Activation API](https://github.com/Lakshay-13/NeXDE/blob/main/docs/python.md#choose-network-activations) · [Runnable PDE example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/activation_system.py)
- **0.9.4.dev5** shares matrix products across collocation groups with sparse readouts in CUDA XLA forward fits. At 8,192 Poisson points, the installed preview used 18.9% less fresh time than the previous XLA wheel and 34.8% less warm time than PINNx across two matched seeds. Compiled MLX still led fresh time. [Timings, final loss, and held-out errors](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/grouped-xla/README.md)
- **0.9.3** fuses the scalar readout and tanh pullback for large CPU fits. At matched accuracy, four large Poisson and heat workloads took 8.2% less warm time on Apple CPU and 18.4% less on Linux CPU than the previous NeXDE wheel. Compiled JAX still led on the full training budget. [Paired timings, loss, and accuracy](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/experimental/scalar-readout/README.md) · [Verified release artifacts](https://github.com/Lakshay-13/NeXDE/actions/runs/47077527884)
- **0.9.3.dev35** uses full float32 matrix multiplication in MLX fits and predictions. The coupled heat example reaches its independent accuracy target with the default CUDA launch settings. [Precision checks and matched timings](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/mlx-precision/RESULTS.md)
- **0.9.3.dev34** fixes the native Windows mesh kernels. Two Ray workers passed the inverse ODE check, and the repeated mesh predictions matched the serial fit exactly. [Windows verification](https://github.com/Lakshay-13/NeXDE/actions/runs/47064606185)
- **0.9.3.dev31** adds Hammersley and Sobol collocation and Chebyshev grids in Python, JSON, and MCP. [Generator example](https://github.com/Lakshay-13/NeXDE/blob/main/examples/collocation_generators.py)
- **0.9.3.dev27** adds the coupled heat example and seven-library speed and loss comparisons. The source distribution and 30 native wheels passed build and install checks, including a two-worker Windows repeat and resume test. [Distribution checks](https://github.com/Lakshay-13/NeXDE/actions/runs/47057060974) · [Experimental accelerator L-BFGS results](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/optimizer-host/RESULTS.md)
- **0.9.3.dev25** batches stencil preparation and groups complete meshes during Linux CPU training. The 4,981-vertex Linux fit used 34.6% less paired fresh time at matched accuracy. [Matched replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/message-blocks/RESULTS.md)
- **0.9.3.dev24** fuses sparse mesh differentiation and its reverse pass on CPU. The 4,981-vertex Apple CPU fit took 2.14 s fresh and 0.98 s to a common field-error target. [Matched CPU replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/cpu-stencils/RESULTS.md)
- **0.9.3.dev23** reuses stationary L-BFGS checks within a fit. A coupled inverse problem went from 1.50 s to 0.25 s on Metal and from 1.77 s to 0.78 s on CUDA MLX. Final losses and held-out errors were identical to dev22. [Paired replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/STATIONARY_RESULTS.md)
- **0.9.3.dev22** reuses accepted line search evaluations and accelerates the unstructured mesh operator on CPU and Metal. The installed replays report both wins and misses by device. [Paired replay](https://github.com/Lakshay-13/NeXDE/blob/main/benchmarks/graph/RELEASE_COMPARISON.md)
- Read stored checkpoints through the legacy `pinnrun` and `pinnfit` import paths. Resume training with the original problem definition. [Migration guide](https://github.com/Lakshay-13/NeXDE/blob/main/docs/migration.md) · [Changelog](https://github.com/Lakshay-13/NeXDE/blob/main/CHANGELOG.md)

## What's next

- Speed up large collocation fits on the native CPU route and large Fourier fits on Metal. Close the CUDA XLA warm-fit gap to the 15% mesh target.
- Shorten warm CUDA fits on the beam and condition bundle, and reduce fresh setup time on inverse and coupled systems.
- Partition individual Fourier grids, learn mesh motion, and extend trainable activation modules. Measure single-fit scaling across physical GPUs.

## License and artwork

NeXDE is open source under the MIT License. Download the vector logo or the 1584 × 396 social banner. [MIT License](https://github.com/Lakshay-13/NeXDE/blob/main/LICENSE) · [Logo](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/logo.svg) · [Banner](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/banner.png) · [Palette and vector artwork](https://github.com/Lakshay-13/NeXDE/blob/main/assets/brand/README.md)
