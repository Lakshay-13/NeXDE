# Python API

## Solve and evaluate

`solve(problem, **overrides)` accepts a validated `Problem` or a dictionary conforming to the problem JSON Schema. It returns a `Solution` for one fit and a `RepeatResult` for multiple seeds. `validate_problem` checks the description and reports sample counts without selecting a device. `Solution.predict(points)` and `Solution(points)` take a nonempty two-dimensional array and return a NumPy array of shape `(points, fields)`. [Problem schema](../src/nexde/data/schema.json)

```python
from nexde import example, solve

run = solve(example("poisson"), device="cpu", steps=1200, seed=7)
print(run([[0.25], [0.50]]))
print(run.model.derivatives([[0.4]], [(), (0,), (0, 0)]))
print(run.report["validation"]["field_errors"])
```

`model.derivatives` returns a dictionary keyed by canonical coordinate-index tuples. Use `()` for the field, `(0,)` for its first derivative, and `(0, 1)` for a mixed partial. `D(expr,x,y)` in a problem or `expr.d(0,1)` in Python differentiates a pointwise expression built from fields, coordinates and elementary functions. Coordinate derivatives through custom operations and discrete row operators require an explicit formulation.

`Solution.report` records field and coordinate names, the device and dtype, optimizer, training time, and final loss. `validation.interior_rms`, `region_rms`, and `condition_rms` report residuals on freshly sampled validation points. Deterministic point conditions reuse their supplied locations and appear in `fixed_conditions`. `observation_training_rms` reports errors at the fitted observation points. `relative_l2_error` divides the prediction error norm by the analytic field norm across held-out points. The relative metric is null when the reference norm is zero. Absolute RMS is available in that case.

## Inspect native execution

NeXDE 0.15.1 preserves the active NumPy reduction buffer when computing long CPU L-BFGS directions on NumPy before 2.3. With float32 on NumPy 1.x the recursion uses NumPy to preserve scalar promotion. The objective can still run in C++. [0.15.1 comparison](../benchmarks/native-015/patch/RESULTS.md)

The same Python problem works with the CPU wheel, CPU-XLA, Metal and CUDA. Leave `compile` unset for automatic selection. At the end of a fit, read `fit.report["device"]`, `fit.report["dtype"]` and `fit.report["execution_engine"]`. A low-level `Trainer` exposes the same engine through `trainer.execution_engine`. The `compile` field reports graph compilation by an array backend. A CPU wheel can use its prebuilt C++ extension with that field set to false.

```python
import nexde as nx

problem = nx.example("poisson")
solution = nx.solve(problem, steps=100, seed=7)
print(solution.report["execution_engine"])
print(solution([[0.25], [0.50]]))
```

For a controlled CPU reference, pass `compile=False` to `solve`, `solver.fit` or `Trainer`. This runs the NumPy objective and update loop. Individual array operations may still use installed native kernels. Use the CLI flag `--no-compile` for the same setting. Ordinary CPU training needs neither a JIT compiler nor a compiler cache. [Runnable fit, checkpoint and gradient check](../examples/native_training.py)

| Engine | When NeXDE uses it |
|---|---|
| `cpp` | An installed extension, a dense CPU tanh MLP with at least one hidden layer, pointwise mean-square residuals, fixed loss weights and Adam or L-BFGS. Supports float32 and float64, multiple outputs, trainable physical coefficients, eligible hard constraints, sample weights, mixed second partials and univariate third and fourth derivatives. |
| `numpy` | CPU array execution, including unsupported graphs, adaptive loss weighting, other activations, nonlocal operators and installations without a compiled extension. |
| `metal` or `cuda` | An MLX trainer with at least one specialized nonlinear or inverse residual kernel. Other groups in that trainer can still use array operations. Metal specializes a kernel to the graph. CUDA uses packaged PTX for short instructions and can specialize a longer supported graph at runtime. |
| `mlx`, `jax` or `torch` | The corresponding array backend runs the objective. This can include existing affine, derivative and optimizer kernels. Choose `cuda-mlx` for CUDA via MLX, `cuda-xla` for XLA or `cuda` for the PyTorch device backend. |

The C++ executor binds residual instructions and constants when training points change. It computes the requested coordinate derivatives and backpropagates through them. Adam keeps its moments in the same call for up to 50 updates, with blocks ending at report or callback boundaries. L-BFGS evaluates trial points with the same objective and uses a compiled two-loop direction. The Python driver owns the line search, stopping decisions and curvature history. On Linux, ordered L-BFGS evaluations use NumPy's vectorized tanh to limit rounding differences that can change line-search decisions.

Execution depends on the entire problem. The dense program limits widths to 4,096, derivative planes to 64 and residual tapes to 512 instructions. A nonlocal residual or an unsupported operation takes the existing array route. A CPU array fallback preserves the requested dtype. Unsupported device and precision combinations raise a configuration error. A saved checkpoint contains model and optimizer state, without compiled programs or scratch buffers. Loading rebuilds the execution plan on the requested device.

For standalone functions, `program = nx.compile_value_and_grad(fn, *examples)` traces the value and its gradients together. Inspect `program.backend` to distinguish native differentiation, eager control flow and the PyTorch bridge. Inspect `program.execution_engine` for the preferred implementation of the last signature. The C++ tensor plan supports contiguous real scalars, vectors and matrices, elementwise arithmetic, common unary functions, sums, broadcasting, reshaping, transposition and matrix products. NeXDE uses array primitives for strided inputs or more general graphs. Both paths use the same differentiation rules. Passing `backend="native"` excludes the optional PyTorch bridge.

[Matched release protocol](../benchmarks/native-015/PROTOCOL.md) · [Timing, accuracy and exceptions](../benchmarks/native-015/RESULTS.md)

## Compose a solver from components

Instantiate `Solver` with coordinate intervals, equations, conditions and generators, or call `solver_1d(bounds, equations, ...)`, `solver_2d(first_bounds, second_bounds, equations, axes=..., ...)`, or `solver_nd(coordinates, equations, ...)`. Each accepts the same conditions, observations, coefficients, regions, hard constraints, features, reference, and training options. Equations and conditions accept strings, expression objects, or a callable that builds expressions from a read-only mapping of coordinate, field, and coefficient names. A reference callable receives coordinates. Write systems by returning one residual per equation.

For a coupled PDE, declare the field names in prediction-column order and refer to any named field in each equation. Each condition can also contain multiple residuals. The heat exchange example fits two temperatures using a shared initial slice and exact zero temperature at both ends. It checks each field independently on points outside the training and validation grids. [Python example](../examples/coupled_heat.py) · [Packaged JSON](../src/nexde/data/coupled-heat.json)

```python
from nexde import Condition, Grid, RandomSampler, Solver

solver = Solver(
    coordinates={"x": (0., 1.), "t": (0., 1.)},
    equations=lambda s: s["u"].d(1) - 1,
    conditions=[Condition.initial({"t": "low"}, lambda s: s["u"]-s["x"])],
    train_generator=RandomSampler("latin"),
    validation_generator=Grid((8, 8)),
    reference=lambda s: s["x"]+s["t"],
    training={"hidden": [], "validation": 64, "optimizer": "lbfgs"},
)
fits = solver.fit(25, repeats=4, workers=2, seed=19)
print(fits.predict([[.25, .5]]))
```

Use `train_generator` and `validation_generator` on a solver, condition, or region. Pass `"uniform"`, `"latin"`, `"halton"`, `"hammersley"`, `"sobol"`, or a mapping such as `{"type": "chebyshev", "shape": [8, 8]}` in Python or JSON. Grid, Chebyshev, and Gauss–Legendre generators supply their own counts when those counts are omitted. A condition or region can specify `validation_points` independently. For point clouds set `type="point_cloud"` and supply `points` plus optional `normals`, `weights`, and `replace`. Use a geometry's boundary generator or provide known points and normals for a whole boundary. `make_generator` builds reusable generator objects and `sample_points` exposes their draws and optional weights. [Runnable examples](../examples/public_solvers.py)

`Hammersley()` draws a seeded, shifted finite design. `Sobol()` uses the SciPy sampler, available with the `qmc` extra, for a seeded scramble. Both support interiors, coordinate slices, and rejection sampling on irregular domains. For Sobol draws over a box, a power-of-two count preserves the balance of the complete design. `Chebyshev((8, 8))` forms a tensor grid of roots on the unfixed coordinates. Set `endpoints=True` for the extrema and endpoints along axes with at least two nodes. These grids carry no quadrature weights. [Poisson example](../examples/collocation_generators.py) · [SciPy Sobol documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)

Use `Condition.on_boundary(..., at={"x": "high"})` for a face or omit `at` for the whole boundary. Its residual can impose Dirichlet, Neumann or Robin data. `normal_derivative(u, dimensions)` supplies the outward derivative in Python expressions. Use `Condition.at_points` for fixed locations and `Condition.between` with `left` and `right` for periodic or interface constraints. `Region` groups a geometry and its equations, and `Observation` takes coordinates with known named-field values. The solver also accepts explicit `coefficients`, `hard_constraints`, input `features`, and an overall or per-condition `Loss`. [Runnable inverse example](../examples/composable_solver.py)

The solver's generators draw points for global equations and held-out field metrics. Each `Region` and sampled `Condition` can declare its own `train_generator` and `validation_generator`. `RandomSampler` uses the geometry's random or Latin sampler. `Grid` takes one size per unfixed axis and its product must match the requested row count. `PointCloud` draws rows from an existing array with optional normals. A custom generator receives a `SampleRequest` with `count`, `geometry`, a seeded NumPy `rng`, `fixed` axis and value pairs, and a `boundary` flag. Return rows in coordinate order or a `SampleBatch` with outward unit normals. `request.draw()` uses the geometry's default sampler. Use separate held-out points or a separate generator for validation.

Generators with a variable count also supply candidates for adaptive collocation, which can request four times the normal interior batch. Fixed-size grids stay fixed while other terms resample. Keep the generator configuration and seeded behavior consistent when resuming. Each `Solver.fit()` starts a fresh fit by default. Pass `resume` to continue saved optimizer state. The returned `Solution` or `RepeatResult` supports prediction, reports, and saving.

### Express a PDE using first-order equations

Declare auxiliary derivative fields alongside the physical fields. For a wave equation, use `D(ut,t)-D(ux,x)-forcing` and add the compatibility equations `ut-D(u,t)` and `ux-D(u,x)`. Conditions can refer to the auxiliary fields, so `ut` can impose the initial velocity. Supply a reference expression for each fitted field to use the validation report. The coupled wave example learns two fields, a common forcing field, and four auxiliary fields. It verifies the original second-order equations on independent points. [Runnable example](../examples/derivative_system.py) · [NeuralPDE formulation](https://docs.sciml.ai/NeuralPDE/stable/tutorials/derivative_neural_network/)

```sh
nexde demo first-order-wave
```

### Fit a differential-algebraic equation

Use `dae_solver` to pass explicit rates for the differential fields, one scalar constraint per algebraic field, and the differential initial values. Write constraints as expressions equal to zero. Each rate and constraint can use the time coordinate, any declared field value, and trainable scalar coefficients.

```python
from nexde import GaussLegendre, dae_solver

solver = dae_solver(
    (0., .8),
    rates={"x": "vx", "y": "vy", "vx": "-lam*x", "vy": "-lam*y"},
    constraints="x*x+y*y-1",
    algebraic=("lam",),
    initial={"x": 1., "y": 0., "vx": 0., "vy": 1.},
    train_generator=GaussLegendre(64),
    training={"hidden": [16, 16], "optimizer": "lbfgs", "steps": 400, "seed": 1021},
)
print(solver.describe()["dae"])
fit = solver.fit()
print(fit([[.4]]))  # cos(.4), sin(.4), -sin(.4), cos(.4), 1
```

NeXDE differentiates each constraint in time until it contains an algebraic field, substituting the corresponding first-order rates during differentiation. The fit includes the original and differentiated constraints. In the example, differentiating the fixed-radius condition twice exposes the constraint on `lam`. The default `max_differentiations=2` covers this index-three system. The terminal constraints must have a full-rank Jacobian in the algebraic fields at initialization. Set `algebraic_guess` to select a solution branch if needed, and `consistency_tolerance` to set the absolute tolerance for the initial residuals. Check `report["dae"]` for the differentiation orders and initial values.

The default field order is the differential rate names followed by the algebraic names. An explicit `fields` order can contain the same names in any order. The solver enforces determined initial values through exact output transforms. If you supply a custom transform for a field, NeXDE adds its initial condition as a fitted residual. If the algebraic start depends on a trainable coefficient, the reported algebraic start uses the coefficient's initial estimate and the fit enforces consistency as the coefficient changes. [Independent circle solution and executable example](../examples/index_reduced_dae.py)

In JSON, put `rates`, `algebraic`, `constraints`, and `initial` under `dae` and give `coordinates` one time interval. Run `nexde example dae-index3` to retrieve the complete problem or `nexde demo dae-index3` to fit it. Send the same problem to the MCP `fit_and_predict` tool with prediction points such as `[{"t": 0.4}]`. [Packaged JSON](../src/nexde/data/dae-index3.json)

## Choose network activations

Set `activation="sin"` in `Solver`, `solver_1d`, `solver_2d`, `solver_nd`, or `solve` for a shared hidden activation. Pass a sequence with one name per hidden layer for mixed activations. In a problem file use `training.activation`. The defaults are tanh hidden layers and a linear output. [Periodic system in Python](../examples/activation_system.py) · [Packaged JSON](../src/nexde/data/activation-system.json)

```python
from nexde import example, solve

solution = solve(example("activation-system"), activation=("sin", "gelu"))
print(solution([[0.35, -0.2]]))
print(solution.model.derivatives([[0.35, -0.2]], [(0, 1), (0, 0, 1, 1)]))
```

The supported names are `tanh`, `sin`, `sigmoid`, `softplus`, `silu` (`swish`), `relu`, `elu`, `selu`, `gelu`, and `identity` (`linear`). Choose a smooth function for a strong-form equation that uses second or higher derivatives. The piecewise functions use their nonpositive branch at zero. Strong-form derivatives are classical pointwise derivatives on each branch.

| Model | Python options | JSON options |
|---|---|---|
| Dense PINN and parameter bundle | `activation` | `training.activation` |
| DeepONet | `trunk_activation`, `branch_activation` on `operator_solver` | `training.activation`, `operator.branch_activation` |
| Multi-fidelity | `low_activation`, `correction_activation` on `multifidelity_solver` | `training.activation`, `multifidelity.correction_activation` |
| Deep Galerkin | `gate_activation`, `candidate_activation`, `output_activation` | The same keys in `dgm` |
| Fourier operator | `activation` or one name per block | `problem.activation` in a grid request |
| Mesh operator | One `activation` for all message layers | `problem.activation` in a mesh request |

For multi-fidelity corrections, supply one shared activation or one activation specification per correction stage. A stage accepts either a shared activation or one per hidden layer. The Deep Galerkin gate choice also sets the input embedding. Checkpoints store the selected activations, and resume and weight transfer require a matching configuration. `nexde capabilities` lists the built-in names and expression syntax for tools.

Use `expr:` followed by an analytic expression in `z` to define an activation. The variable `z` is the preactivation at each hidden unit. Expressions use the scalar equation syntax, including arithmetic, literal powers, `sin`, `cos`, `exp`, `log`, and `tanh`. The solver differentiates the expression for coordinate derivatives and parameter gradients. The same string can appear in a layer schedule, a checkpoint, or a Python, JSON, CLI, or MCP request. [Runnable ODE example](../examples/expression_activation.py)

```python
from nexde import example, solve

fit = solve(example("expression-activation"), activation="expr:sin(z) + 0.05*z**3")
print(fit([[0.4]]))
```

```sh
nexde demo expression-activation --activation 'expr:sin(z) + 0.05*z**3'
```

### Train activation scales

Dense PINNs and parameter bundles accept `adaptive_activation="shared"` for one trainable scale or `"layerwise"` for one per hidden layer. Each scale starts at 1 and multiplies the hidden preactivation before applying the selected function. The optimizer updates the scales alongside the network and any physical coefficients. The result reports `activation_scales` in hidden-layer order, with one entry in shared mode. [Runnable two-field PDE](../examples/activation_system.py)

```python
from nexde import example, solve

solution = solve(example("activation-system"), adaptive_activation="layerwise")
print(solution.model.activation_scales)
```

Use `training.adaptive_activation` in JSON and MCP requests or `--adaptive-activation layerwise` with `nexde solve` and `nexde demo`. Checkpoints retain the learned scales and optimizer moments.

## Fit a family of solutions

`bundle_solver(coordinates, parameters, equations, ...)` uses the same condition and generator options as `solver_nd`. It trains one field over parameter ranges. A parameter can represent an initial value, boundary data, a coefficient, or the amplitude of a forcing basis. Call `.bind(**parameters)` on the fitted solution, a single repeat, or the full repeat result to fix inputs. Repeat predictions have shape `(seeds, points, fields)`.

Pass `parameters={"start": (0., .4), "initial": (.4, 1.4), "rate": (.5, 2.)}` alongside `coordinates={"t": (0., 1.)}`. The solver samples this product domain and appends the parameter names to the prediction columns. A condition can reference these names in its residual or exact lift. Geometry boundaries default to the physical axes, so a range endpoint for `rate` does not create a boundary condition. `coefficients` holds the separately fitted scalar model state.

The packaged bundle uses elapsed time `t`, defines physical time as `t + start`, and enforces `u(0) = initial` exactly. A lift of `initial + slope*t` with factor `t**2` also imposes a parameterized initial derivative. Call `bundle.bind(start=.2, initial=1., rate=1.5)` to get a callable that takes only the remaining coordinates. You can pass a full table of coordinates and varying parameters directly to `bundle.predict` or a repeated result. [Bundle JSON](../src/nexde/data/bundle.json) · [Independent validation example](../examples/advanced_workflows.py)

When inputs are samples of a forcing or boundary function, declare their values as bundle parameters and reconstruct the function in the residual. The sensor example fits one rod solution over a three-dimensional forcing family. It binds three previously unseen measured profiles and checks each against an independently integrated solution. [Sampled forcing example](../examples/sensor_bundle.py)

For a one-dimensional family you can specify exact per-field initial data directly. For example, `initial={"u": "a"}`, `initial_at="start"` and `initial_derivatives={"u": "b"}` give `u=a+b*(t-start)+(t-start)**2*N`. With just the initial value, the correction is `(t-start)*N`. The default starting position is the lower coordinate endpoint. The solver samples the full coordinate interval, including any times before a variable start. Use elapsed time for forward-only training. For a two-point problem use `boundary_values={"u": ("left", "right")}` instead. These shortcuts accept numbers and expressions in the parameters, and cannot replace another exact constraint on the same field.

Use `fit.predict_bundle(t[:, None], a=[[.3], [.5]], b=.2, start=.1, rate=[1.3, 1.6, 1.9])` to evaluate six parameter combinations in one call. The returned shape is `(2, 3, len(t), n_fields)`. For one physical coordinate you can also pass a flat vector. Repeated fits prepend a seed axis. Scalar parameters broadcast. A pair of equally sized vectors selects pairs, so give independent axes singleton dimensions to form a product. JSON can express the same lifts using `hard_constraints`. [Full example](../examples/solution_families.py) · [Solution bundles, Flamant et al.](https://arxiv.org/abs/2006.14372) · [NeuroDiffEq bundle API](https://neurodiffeq.readthedocs.io/en/latest/api.html)

## Fit a neural operator

`operator_solver(coordinates, sensors, equations, ...)` fits a DeepONet with separate coordinate and sensor networks. Give `sensors` a name and range for each sampled value in column order. A condition or equation can refer to those names. `rank` is the number of trunk–branch products per output. Set `training.hidden` for the trunk, `branch_hidden` for the branches, and optionally group the sensor names with `branches`, one group per input function. Each group uses its own branch network. `features` can map physical coordinates before they enter the trunk. The model accepts equation, observation-only, and mixed training objectives, as well as exact output constraints.

```python
import numpy as np
from nexde import operator_solver

rod = operator_solver(
    {"x": (0, 1)}, {"f0": (-1, 1), "f1": (-1, 1)},
    "D(u,x,x) - ((1-x)*f0 + x*f1)",
    hard_constraints={"u": {"factor": "x*(1-x)"}},
    features=["x"], rank=3, branch_hidden=(),
    training={"hidden": [], "optimizer": "lbfgs"},
)
fit = rod.fit(70)
print(fit.model.predict_grid(np.linspace(0, 1, 5)[:, None], [[.2, .8], [-.4, .3]]))
```

`model.predict_grid` returns `(functions, coordinates, fields)`. For arbitrary pairs, pass flat rows with physical coordinates followed by sensor values to `fit.predict` or `model.derivatives`. Both sides support exact input derivatives, including mixed partials across coordinates and sensors. `fit.bind(f0=.2, f1=.8)` makes a callable for one profile. Use `fit.save` for training resume and `load_model(path, device=...)` for prediction. `fit` accepts `repeats`, `workers` and `seeds` as for other solvers.

In JSON, put the sensor names under `parameters`. Set `"operator": {"rank": 3, "branch_hidden": []}` and optionally add `"branches": [["f0", "f1"], ["g0", "g1"]]` for multiple functions. Use `nexde example operator` for a complete problem or pass it to `fit_and_predict` through Python, the CLI or MCP. [Runnable analytic example](../examples/neural_operator.py) · [Packaged JSON](../src/nexde/data/operator.json)

With hidden layers on the relevant network, set `trunk_adaptive_activation` or `branch_adaptive_activation` to `"shared"` or `"layerwise"`. Each branch owns its scales, starting at 1. In JSON and MCP, use `training.adaptive_activation` for the trunk and `operator.branch_adaptive_activation` for the branches. After fitting, read the learned values in `fit.model.activation_scales` or `report.operator.activation_scales`. Run `nexde demo adaptive-operator` for a Poisson problem with the solution `u(x) = a*b*sin(pi*x)`. The packaged and Python examples both check a 2% relative field error limit. The Python example also checks four unseen pairs of sensor values. [Python](../examples/adaptive_operator.py) · [JSON](../src/nexde/data/adaptive-operator.json)

A Cartesian generator can arrange collocation points so the trunk and each sensor branch evaluate their inputs once and reuse the results across the full grid. Float32 multi-branch fits use the contraction at 1,024 or more collocation rows. On CUDA XLA, scalar float32 fits with rank 4 or below use the rowwise contraction. For the Poisson example, the axes below are ordered `x`, `a`, and `b`. [Measured run times and losses](../benchmarks/experimental/adaptive-operator/README.md)

```python
from nexde import example, solve

problem = example("adaptive-operator")
problem["train_generator"] = {"type": "grid", "shape": [32, 3, 4]}
fit = solve(problem)
```

## Fit a physics-informed Fourier operator

`fourier_operator_solver(coordinates, input_fields, equations, ...)` learns a mapping from complete sampled functions to a solution grid. Each layer combines pointwise mixing and learned Fourier modes across the full domain. Use equation strings, expressions or a callable receiving named symbols, as with `Solver`. Input fields can appear in equations and be differentiated with respect to physical coordinates.

Use `activation="identity"` with the linear decoder for a linear Fourier operator. Pass one supported activation name per block to customize nonlinear layers. The default uses tanh in all Fourier blocks. Set `decoder_width=8` to add an 8-unit tanh layer before the final output. [Activation names](#choose-network-activations)

```python
import numpy as np
from nexde import FourierData, fourier_operator_solver

solver = fourier_operator_solver(
    {"x": (0, 2*np.pi)}, ("f",), "u - D(u,x,x) - 2*f",
    periodic=True, modes=1, width=4, layers=1, positional_encoding=False, activation="identity",
    training={"lr": .01, "seed": 312},
)
x = 2*np.pi * np.arange(8) / 8
source = {"f": np.stack((np.sin(x), .6*np.cos(x)))}
query = {"f": -.8*np.sin(x[None, :] + .2)}
fit = solver.fit(source, 100, validation=FourierData(query, {"u": query["f"]}))
print(fit.predict(query).shape)
```

Named input arrays have shape `(samples, *grid_shape)`. Packed arrays have shape `(samples, *grid_shape, input_fields)`. The coordinate mapping orders the grid axes. Periodic axes use `[low, high)` and spectral derivatives. Other axes include both ends and use finite-difference derivatives, with one-sided stencils at the ends. The solver supports mixed derivatives, named physical coefficients, exact output lifts and factors, and soft conditions on on-grid slices or the exterior faces. Use `N(u)` on a specific nonperiodic face when a residual needs the outward derivative. A grid length must be at least two and large enough to represent both signs of each retained mode, `2 * modes + 1`.

The default `differentiation="grid"` applies the grid derivative operators to the decoded output. `differentiation="decoder"` applies them to the latent grid, then uses the chain rule through the decoder and hard constraints. This differentiates the nonlinear decoder analytically, including higher and mixed partials. The latent partials still use the grid's spectral or finite-difference discretization. Use `problem.differentiation` and `problem.decoder_width` in JSON. The Darcy example checks pressure, first derivatives, and pure and mixed second derivatives for unseen inputs at a new resolution.

```sh
python examples/fourier_operator.py --differentiation decoder --decoder-width 8
```

The periodic screened Poisson example learns two Fourier modes with different eigenvalues. It checks the field and its mixed partial on unseen forcing profiles at a new resolution. [Runnable periodic example](../examples/periodic_fourier.py) · [Installed CPU and Metal checks](../benchmarks/data/affine-basis-dev64/periodic-example.json)

Pass known grid outputs as `observations={"u": values}` and optional masks or importance weights as `observation_weights={"u": weights}`. Supply finite values throughout the array and use zero weights at unobserved positions. `interior_weights` weights pointwise PDE residuals on the full grid. Use `FourierData` to carry input fields, observed outputs and weights together. The optimizer accepts `adam` or `lbfgs`. `fit` also accepts `device`, `dtype`, `compile`, `repeats`, `workers`, `seeds` and `executor`. Pass `devices` to [share a fit over complete Fourier grids](#share-a-fit-over-fourier-grids).

`fit.predict(inputs)` returns `(samples, *grid_shape, fields)`. Repeats add a leading seed axis. Prediction can change grid resolution and sample count on the same physical intervals. `fit.model.derivatives(inputs, [(0,), (0, 1)])` gives shaped grid partials keyed by axis tuples. Use `fit.save(path)` and `solver.fit(original_data, resume=path)` to continue training. Use `load_model(path, device=...)` or `nexde predict` for prediction from a saved model. For lower-level objectives, use `FourierOperator.training_points(inputs)` and build the usual `Term` objects on those complete grids.

The CLI and MCP tool accept the same named or packed inputs. `nexde fit-grid-predict-schema` gives the request specification. The response includes the field order, predictions, loss, and optional held-out validation. [Runnable Darcy example](../examples/fourier_operator.py) · [Runnable JSON request](../examples/fourier_request.json)

## Fit a physics-informed mesh operator

`mesh_operator_solver(coordinates, input_fields, equations, ...)` learns nodal fields across triangle and tetrahedron meshes. Its graph uses both directions of every simplex edge. Each layer updates directed edge states from their endpoints and updates the nodes from averaged incoming messages. The model transfers between meshes with different sizes and connectivities.

Set `graph_levels=4` to request up to four graph resolutions. At each coarse level, the solver pairs adjacent vertices using short edges and pools their coordinate and input features with lumped nodal volume weights. Vertices exchange messages within each resolution and in both directions between resolutions. Predictions, boundary conditions, and derivative stencils use the original mesh vertices. The default `graph_levels=1` fits on a single resolution.

```python
from nexde import MeshData, SimplexMesh, mesh_operator_solver

triangle = SimplexMesh([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
solver = mesh_operator_solver(("x", "y"), ("source",), "u - source", width=4, layers=1, graph_levels=3)
train = MeshData(triangle, inputs={"source": [0.2, 0.5, -0.1]},
                 observations={"u": [0.2, 0.5, -0.1]})
fit = solver.fit(train, 80, optimizer="lbfgs")
values = fit.predict(train)
```

`MeshData.inputs` accepts one array per named input field or an array of shape `(vertices, input_fields)`. `fit.predict(data)` returns `(vertices, output_fields)` for one mesh and a tuple of arrays for a batch. Input arrays follow the mesh vertex order. A batch groups each mesh as its own graph. Repeats add a leading seed axis to each mesh array. Trainable physical coefficients, exact output lifts and factors, Adam, L-BFGS, `repeats` and `workers` use the same APIs as other solvers. Resume supplies the original training data and mesh order.

Derivatives requested by `D` come from weighted local polynomial reconstructions of nodal values. A reconstruction is exact on polynomials through its stencil degree where the sampled neighborhood spans that basis. The degree defaults to the highest derivative requested and can be configured with `stencil_degree`. The solver expands neighborhoods up to `stencil_rings` connected edge rings to find a well-conditioned stencil. Use `fit.model.derivatives(data, [(0, 1)])` to evaluate a mixed nodal partial. These derivatives act on the constrained output sampled at vertices.

`MeshCondition("u - g", boundary="outer")` selects vertices incident to a named group of exterior facets. Use `boundary="boundary"` for all exterior facets. A `MeshData.boundary_tags` entry contains indices into `SimplexMesh.boundary_facets`. Conditions using `N(u)` use an area-weighted unit normal over the selected facets. Physics and observations use lumped nodal volumes and give each participating mesh equal total weight. `physics_weights` and `observation_weights` can multiply those volumes or set a vertex's weight to zero. Analytic hard constraints are applied before the discrete derivatives.

The CLI and local MCP accept the same arrays and facet tags. Use `nexde fit-mesh-predict-schema` to generate the request schema and `fit_mesh_and_predict` to call it from Python or MCP. `nexde predict` accepts the same mesh object or list of mesh objects with a saved checkpoint. [Analytic diffusion operator](../examples/mesh_operator.py) · [Python and CLI schema example](../examples/mesh_request.json)

### Rotate scalar and vector mesh fields

Set `equivariance` on `mesh_operator_solver` or `MeshOperator` to use the same model on rigidly transformed triangles or tetrahedra. An empty object enables invariant scalar fields. Name the components of each vector in coordinate order. Fields outside the declared groups are scalars.

```python
from nexde import mesh_operator_solver

solver = mesh_operator_solver(
    ("x", "y"), ("source", "fx", "fy"),
    ["u - fx", "v - fy", "p - source"],
    fields=("p", "u", "v"), graph_levels=3,
    equivariance={"vector_inputs": [("fx", "fy")], "vector_outputs": [("u", "v")]},
)
```

The processor uses relative distances and vector dot products. The readout weights relative displacements and sampled input vectors with learned scalars. With vector inputs rotated or reflected along with the mesh, scalar predictions stay fixed and vector predictions transform with the mesh. The default omits absolute positional features in this mode. Hard constraints preserve the symmetry when their lifts and factors transform with the declared fields. Equations and discrete partials continue to use physical coordinates.

The equivariant hierarchy contracts mutually unique nearest neighbors and pools their data by nodal volume. Near ties at float32 precision keep their connectivity. Models retain the vector layout in their checkpoint and use the same layout through the JSON and MCP APIs. The complete example fits coupled screened equations and checks independent pressure and velocity on rotated meshes.

```sh
python examples/equivariant_mesh.py --dimensions 3 --device cpu
python examples/equivariant_mesh.py --request | nexde fit-mesh-predict -
```

[2D and 3D analytic examples](../examples/equivariant_mesh.py) · [Rigid-motion and adjoint tests](../tests/test_mesh_equivariance.py)

### Fit a time-dependent mesh system

Pass `time_axis="t"` to append a time coordinate after the spatial axes. Each `MeshData` trajectory supplies its own strictly increasing `times` on a fixed triangular or tetrahedral mesh. Named inputs can contain one array of shape `(vertices,)` shared across frames, or a different field at each time with shape `(times, vertices)`. Include a trailing field dimension for packed inputs. Predictions on one trajectory have shape `(times, vertices, fields)`. A batch of different trajectories returns a tuple in input order. Repeats add a leading seed axis to each predicted array.

```python
from nexde import MeshCondition, MeshData, mesh_operator_solver

solver = mesh_operator_solver(
    ("x", "y"), ("temperature0",),
    "D(u,t) - .05*(D(u,x,x) + D(u,y,y))",
    time_axis="t",
    conditions=[MeshCondition.initial("u - temperature0"), MeshCondition("u")],
)
data = MeshData(mesh, inputs={"temperature0": initial_values}, times=[0., .15, .40, .68, 1.])
fit = solver.fit(data, 600, repeats=2, workers=2)
values = fit.predict(data)
```

`MeshCondition.initial` and `MeshCondition.final` select the first or last frame of each trajectory. Their default evaluates every vertex. Pass a named `boundary` to select exterior facets. Normals on lateral boundaries are spatial. Physics and observations use lumped spatial volumes and trapezoidal time weights. A zero observation or physics weight can mask individual rows.

Time differences use local polynomial stencils, including one-sided stencils at the two ends. A derivative of order (k) needs at least (k+1) time samples in each trajectory. Combine time and space in a residual such as `D(u,x,t)`. The graph connects corresponding vertices across adjacent times and keeps the declared spatial equivariance. A trajectory can include future forcing values when those values are known.

```sh
python examples/temporal_mesh.py --dimensions 3 --device cpu
python examples/temporal_mesh.py --request | nexde fit-mesh-predict -
```

JSON uses `problem.time_axis` and each sample's `times`. Set `time` to `"initial"` or `"final"` on a JSON condition. Set `boundary` to `null` for all vertices at the selected time. `fit_mesh_and_predict`, the CLI, and MCP accept the same request. [Coupled diffusion example and reference](../examples/temporal_mesh.py) · [Derivative, checkpoint, and tool tests](../tests/test_mesh_time.py)

#### Fit on prescribed moving meshes

Pass physical vertex coordinates at each time in `frame_vertices`. The array has shape `(frames, vertices, spatial_dimensions)`. Keep the mesh's vertex IDs, cells, and exterior facet tags aligned across the sampled frames. Each triangle or tetrahedron keeps its orientation through the trajectory.

```python
data = MeshData(
    mesh,
    inputs={"temperature0": temperatures},
    times=times,
    frame_vertices=positions,
)
fit = solver.fit(data, 600)
values = fit.predict(data)
```

With moving coordinates, `D(u,t)` evaluates the partial derivative at a fixed physical location. Local Taylor polynomials reconstruct neighboring frames at that location before time differentiation. The same operator supports mixed and higher partials. The default spatial reconstruction degree covers the largest requested space-time derivative order. If you set `stencil_degree`, use at least that order. Initial and final conditions use their own frame geometry. Space-time weights combine trapezoidal time weights with the physical volume or tagged boundary area at each frame. [Fixed-position time derivatives](https://docu.ngsolve.org/ngs24/SaS/fsi_intro.html)

Use the same `frame_vertices` field on each JSON training, validation, or prediction sample. The installed CLI and MCP tool share the schema. A checkpoint can predict on a new trajectory using the saved operator. To resume an optimizer, supply the original objective and frame geometry.

```sh
python examples/moving_mesh.py --dimensions 3 --device cpu
python examples/moving_mesh.py --request | nexde fit-mesh-predict -
```

The example fits a coupled diffusion system with a lateral Robin condition and checks held-out values on independently generated, rotated and reflected moving meshes. [Example](../examples/moving_mesh.py) · [Derivative, boundary, and checkpoint tests](../tests/test_moving_mesh.py)

#### Mix time samples with Fourier modes

Pass `temporal_modes` to the mesh solver when a field depends on the trajectory across many time samples. Use a positive integer to select the maximum number of positive Fourier frequencies. The mean mode is included. Each trajectory uses the frequencies its supplied times can resolve. Set `temporal_modes=0` to use the adjacent-frame graph alone.

```python
solver = mesh_operator_solver(
    ("x", "y"), ("forcing",), "D(u,t) - .02*(D(u,x,x)+D(u,y,y)) - forcing",
    time_axis="t", temporal_modes=2, graph_levels=3,
    conditions=[MeshCondition.initial("u"), MeshCondition("u")],
)
fit = solver.fit(training_trajectories, 1500, validation=held_out)
```

At each graph level, a learned channel transform mixes the retained Fourier coefficients of corresponding vertices over the supplied time window. Regular samples use the real Fourier basis. Irregular samples use a quadrature-weighted least-squares projection in that basis. The period is the time window plus its mean sample interval. The spectral layer can use any supplied frame in the same trajectory. Physical PDE derivatives still use the frame geometry and the recorded times. [Equivariant temporal Fourier layers](https://proceedings.mlr.press/v235/xu24j.html)

Use `problem.temporal_modes` for JSON, CLI, and MCP requests. Checkpoints store the modal weights alongside the spatial graph weights. Prediction accepts a compatible batch with different spatial resolutions and time grids.

```sh
python examples/spectral_mesh.py --dimensions 3 --device cpu
python examples/spectral_mesh.py --request | nexde fit-mesh-predict -
```

The examples verify two coupled oscillatory fields on uniform fixed meshes and irregular moving meshes. The tests cover the complex multiplier in real coordinates, its transpose, rigid-motion symmetry, checkpoint resume, and the public tools. [Spectral mesh example](../examples/spectral_mesh.py) · [Regression tests](../tests/test_mesh_spectral.py)

## Fit a stacked multi-fidelity model

`multifidelity_solver` uses independent measurements at each level. Higher levels receive the input features and the preceding level's constrained predictions. The network learns an affine readout and a gated nonlinear correction at each stage. Set `residual=True` to learn corrections around the preceding prediction. Each level can contain multiple fields and refer to any level in an equation, condition, observation, or analytic reference. Training and validation generators follow the same interface as `solver_nd`.

```python
from nexde import Condition, Observation, multifidelity_solver

model = multifidelity_solver(
    {"x": (0, 1)}, "D(fine,x) - 1.2",
    levels=(("coarse",), ("fine",)), low_hidden=(), correction_hidden=((),),
    conditions=[Condition.initial({"x": "low"}, "fine - 0.2", points=1)],
    observations=[Observation(points=[[.25], [.75]], values={"coarse": [.1875, .5625]})],
    hard_constraints={"coarse": {"factor": "x"}},
    reference=("0.75*x", "0.2 + 1.2*x"),
    training={"optimizer": "lbfgs"},
)
fit = model.fit(70)
print(fit([[.4], [.6]]))  # columns are coarse, fine
```

Supply level names from coarsest to finest, with the same number of distinct fields in each group. Set `low_hidden` for the base network and one width sequence per higher level in `correction_hidden`. An empty width sequence selects an affine branch. In JSON, use a `multifidelity` object with `levels`, optional `correction_hidden`, `residual`, and `trainable`, plus `training.hidden` for the base network.

For two-stage training, fit coarse data with `trainable=(True, False)`, then use `fit(warm_start=coarse_fit)` with `trainable=(False, True)` and the fine objective. A resume restores weights and optimizer state and requires the same architecture and trainable flags. Posterior sampling conditions on weights from frozen stages. Use `MultiFidelity` with `Term` and `Trainer` when supplying explicit residual clouds. Use `nexde example multifidelity` to generate a JSON problem for the CLI or MCP fit-and-predict tool. [Python example](../examples/multifidelity.py) · [Packaged JSON](../src/nexde/data/multifidelity.json)

## Fit a Deep Galerkin network

`dgm_solver` selects a coordinate embedding, `layers` gated blocks of the given `width`, and a readout for each field. It defaults to tanh in the embedding, gates and candidates, with a linear readout. Each block takes the input coordinates or feature map and the preceding hidden state. Native coordinate derivatives pass through the gates and their products, including mixed and higher derivatives. [Activation options](#choose-network-activations)

```python
from nexde import dgm_solver

solver = dgm_solver(
    {"t": (0, .6), "x": (-1, 1)}, "D(u,t) + u*D(u,x) - 0.05*D(u,x,x)",
    width=12, layers=2, train_generator="halton",
    hard_constraints={"u": {"lift": "0.045*pi*sin(pi*x)/(1+0.45*cos(pi*x))", "factor": "t*(1-x*x)"}},
    training={"optimizer": "lbfgs", "interior": 128},
)
fit = solver.fit(70)
print(fit([[.2, .4], [.4, -.3]]))
```

Use `DeepGalerkin` with `Term` and `Trainer` for explicit collocation arrays. In JSON, set `"dgm": {"width": 12, "layers": 2}`. Use `nexde example dgm` to generate the full problem with validation. The model works with saved optimizer state, warm starts, seeded repeats and posterior sampling. [Python example and independent solution](../examples/deep_galerkin.py) · [Packaged JSON](../src/nexde/data/dgm.json)

## Spherical coordinates

In Python, `spherical_to_cartesian(r, theta, phi)` returns analytic coordinate expressions suitable for `features`. Use `spherical_laplacian(u, radial=0, polar=1, azimuth=2)` for a scalar field, or `spherical_laplacian(u,r,theta,phi)` in a JSON residual. `theta` is colatitude and `phi` is longitude in radians. Sample the spherical chart away from the origin and poles. For fields that cross a chart singularity, a Cartesian coordinate formulation or overlapping charts avoids divisions by zero. `N(u)` gives the signed radial derivative on a radial face. On angular faces, include the metric factor explicitly using `D(u,theta)/r` or `D(u,phi)/(r*sin(theta))` and the outward sign. The shell example uses Cartesian input features for azimuthal periodicity and separate radial value and flux conditions. [Spherical shell example](../src/nexde/data/spherical.json)

## Weight residuals with quadrature

Use `GaussLegendre((8, 6))` to train on a tensor-product quadrature of the pointwise loss. The rule supports boxes, ellipsoids, and concentric shells whose inner and outer radii are proportional. On curved domains, its orders apply to a radial and angular chart plus any extra box coordinates such as time. A coordinate slice may fix the extra box coordinates. The product of the orders matches the sample count. The returned points are physical coordinates and the weights account for the change of variables.

An affine `MovingGeometry` uses the rule of its reference geometry on the spatial axes and a Gauss rule on time. Volume weights include the absolute determinant of the spatial matrix at each time. A time slice uses the transformed cross-section at that exact time and can supply initial or terminal conditions. Choose `GaussLegendre` as the training generator to apply physical volume weights from the first update. [Moving heat example](../examples/moving_quadrature.py) · [JSON problem](../src/nexde/data/moving-quadrature.json)

`SampleBatch(points, weights=...)` allows a custom generator to supply its own nonnegative weights. The training objective normalizes each term's row weights to unit sum, then multiplies by the term's overall `weight`. Weighted validation uses the same convention. A low-level `Term` takes `sample_weights` with one weight per residual row. This works with the built-in pointwise losses. A custom scalar `Loss` can define its own weighting within its gradient function. Adaptive point replacement retains quadrature nodes and weights. [Quadrature and coupled-equation examples](../examples/advanced_workflows.py)

For a spatially varying coefficient, declare an output field and constrain it with the governing equations and observations. The inverse-field example recovers a conductivity function and its scalar slope from field measurements. A semi-explicit index-one DAE travels through the same coupled system API using algebraic and differential residuals with consistent initial conditions. A complex field can use real and imaginary channels and the corresponding pair of residuals. [Inverse field JSON](../src/nexde/data/inverse-field.json) · [DAE and complex ODE examples](../examples/advanced_workflows.py)

## Refine quadrature during training

Pass `adaptive_every` and `adaptive_quadrature` to `solve` or `Solver.fit`, or set them under `training` in a JSON problem. The training generator supplies the initial points. At each refresh, two tensor Gauss–Legendre rules estimate each equation's volume-averaged squared residual. The solver bisects cells where the estimated error uses the largest fraction of its tolerance and replaces the equation points with the accepted high-order nodes and weights. Curved regions use the same radial and angular chart as fixed `GaussLegendre`. After the initial cover, the solver uses the existing fine-rule samples to estimate which coordinate contributes the most variation to the error.

```python
from nexde import AdaptiveQuadrature, example, solve

fit = solve(example("cubature"), adaptive_every=10,
            adaptive_quadrature=AdaptiveQuadrature(order=3, atol=1e-8, rtol=0.001, max_points=1400))
print(fit.report["adaptation"]["quadrature"]["last_refresh"])
```

Use pointwise equations with scalar constants and the MSE equation loss in the interior or an equation region. Conditions and observations keep their own losses and samples. The refinement starts with up to four cells within the point budget. Set `min_cells` to a positive integer to set the initial coverage explicitly. A very narrow residual between all initial nodes may still be underestimated. The refinement criterion is `estimated_error <= atol + rtol * abs(estimate)` for each region equation, and `max_points` caps the high-order nodes per region. The report gives the estimate, tolerance, node count, and whether the estimate reached its tolerance before the cap. Checkpoint resume preserves the selected nodes, weights, last refinement report, and optimizer state. Mapped checkpoints verify the reference geometry and the symbolic motion expression or deterministic probes of a Python motion callback. Supply the same callback and its parameters when resuming. To resume an adaptive quadrature checkpoint from 0.9.3.dev9, specify `min_cells=1` to restore the same partition policy. Run `nexde demo cubature`, `nexde demo ellipsoid-poisson`, or `nexde demo moving-quadrature` through the CLI. [Box example](../examples/adaptive_quadrature.py) · [Curved example](../examples/curved_quadrature.py) · [Moving example](../examples/moving_quadrature.py) · [NeuralPDE training strategies](https://docs.sciml.ai/NeuralPDE/stable/manual/training_strategies/)

## Reuse weights on a related problem

Pass a fitted `Solution`, `MLP`, `DeepONet`, `MultiFidelity`, `DeepGalerkin`, or checkpoint path to `solve(..., warm_start=...)` or `Solver.fit(..., warm_start=...)`. The new fit copies the network weights and takes its equations, conditions, trainable coefficient values, sampled points, and optimizer from the new problem. Use the same network widths and field order. DeepONet also requires the same trunk, branch, sensor, output, and rank layout. Multi-fidelity warm starts permit new stage trainability flags with the same parameter layout. Each repeat starts from the supplied weights with its own seed and fresh optimizer.

```python
pretrained = source_solver.fit(600)
transferred = target_solver.fit(100, warm_start=pretrained)
```

```sh
nexde solve target.json --warm-start source.npz --steps 100
```

Use `resume` to advance an existing optimizer and preserve its sampled objective. Use `warm_start` when the objective changes. [Independent ODE example](../examples/transfer_learning.py)

## Transfer a solution

| Goal | Call | What is reused |
|---|---|---|
| Continue exactly the same objective | `target.fit(20, resume=path)` | Weights, physical coefficients, optimizer, step counter and saved sampling state |
| Fine-tune related equations | `target.fit(20, warm_start=source)` | Compatible network weights, with a fresh optimizer |
| Solve an affine target on a fixed basis | `target.transfer(source)` | Dense hidden layers and activation scales. The target gets a new readout |
| Teach another architecture | `Observation.from_solution(source, points)` | Predictions, fixed at the requested points |

One-shot transfer accepts a dense model, solution or .npz file. Use `solve(target_problem, transfer=source)` or `nexde solve target.json --transfer source.npz`. Set the target device to `cpu`. The input feature map must match and the target may change the output field count. The target's equations, conditions and observations must be affine in the unknown output weights and any free coefficients, with fixed MSE weights. The solver forms the weighted residual system, including the target's lifts and sample weights, and uses NumPy least squares. Inspect `report["transfer"]` for the row count, column count, numerical rank and smallest returned singular value. A rank-deficient solution can have a small training loss and extrapolate poorly. Check independent points. For nonlinear equations use a compatible warm start and train, optionally with `optimizer="readout"`. [One-shot transfer, Desai et al.](https://arxiv.org/abs/2110.11286)

`Observation.from_solution(fit.bind(**parameters), points, source_points=mapped, fields=["u"])` pairs source predictions on `mapped` with target coordinates `points`. Provide one target name per source field. Combine multiple teachers with independent names and loss weights in `observations`. Include target residuals and check teacher bias with independent data. [Example with a different student network](../examples/solution_families.py) · [NeuralPDE neural adapters](https://docs.sciml.ai/NeuralPDE/stable/tutorials/neural_adapter/)

## Map residuals and bound errors

`fit.residual_map(points)` returns one signed column per pointwise interior equation in declaration order. Supply `bind={...}` to evaluate a single parameter slice. Fixed row data and nonlocal operators cannot be moved to arbitrary points this way. Fourier solutions take complete input grids at training resolution and mesh solutions take `MeshData`. The last axis indexes equations. Residuals are in equation units. They can be small while the solution violates initial data or a global stability constraint.

```python
import numpy as np
from nexde import solver_1d

ode = solver_1d((0, 1), "D(u,x)+u", hard_constraints={"u": {"lift": 1, "factor": "x"}})
fit = ode.fit(3, hidden=[5], seed=13)
x = np.linspace(0, 1, 101)
diagnostic = fit.error_bound(x, initial=1.)
error = abs(fit(x[:, None])[:, 0] - np.exp(-x))
assert np.all(error <= diagnostic.bound + 1e-12)
```

Supply strictly increasing physical coordinates with known data at the left end for an IVP, or both ends for Dirichlet Poisson. Bind all family parameters. The bound is conditional on these data, the equation and its coefficients, stability and regularity, and neglects numerical roundoff. It does not bound parameter identification error. For inverse fits it concerns the equation with the **fitted** coefficients.

- **First-order systems.** The leading derivative matrix must be constant and invertible. NeXDE normalizes the residual to `r = y' - f(x,y)`. For linear dynamics with constant matrix `A` it uses the largest eigenvalue of `(A+A.T)/2` as the growth rate. For variable or nonlinear dynamics supply `growth`, a valid upper bound on the one-sided Lipschitz constant of `f` along the solution and approximation. Starting from the Euclidean initial mismatch, each interval of length `h` updates the envelope by `exp(growth*h)*E + M*expm1(growth*h)/growth`. The second term is `M*h` for zero growth. `residual_error_bound` accepts normalized defects directly, including along a known transport characteristic.
- **Scalar Poisson.** Pass `boundary=(left, right)` for a 1D equation with constant leading coefficient and field-independent forcing. NeXDE integrates the nonnegative Dirichlet Green kernel against the cell bounds and adds the linearly interpolated endpoint mismatches. For a Cartesian box call `poisson_error_bound(axes, residuals, boundary_error=B, residual_lipschitz=L)` with the residual of `-Laplacian(u)=f` in `ij` grid order. `B` must bound error over the entire boundary. The solver adds the largest sampled absolute residual plus `L` times the grid covering radius, multiplied by the smallest of the axis barriers `(x-a)*(b-x)/2`. Results follow flattened grid order.
- **Between samples.** A cell bound `M` is the larger endpoint residual norm plus `h*L/2` for a valid upper bound `L` on the normalized residual derivative norm. For supported dense networks, NeXDE propagates absolute derivative bounds through input features, layers, exact constraints and residuals. Automatic bounds support identity, tanh, sigmoid and sine activations and a subset of scalar expressions. They can be conservative. For other models supply `residual_lipschitz` globally or one value per interval. This must hold throughout each cell.
- **Estimates.** With `sampled=True`, or when the standalone helpers have no variation bound, `.bound` is `None`. Use `.envelope` for the estimate. JSON returns `estimate` instead of `bound`. Sampled extrema can miss interior spikes. [Analytic tests and counterexample](../tests/test_solution_families.py)

The approach builds on residual-based error analysis for differential equations. NeXDE implements the specific stability, interpolation and Poisson constructions above. [Liu, Huang and Protopapas, UAI 2023](https://proceedings.mlr.press/v216/liu23b.html)

For `fit_and_predict` and `nexde fit-predict` send a single fit with `"residuals": true` and, where applicable, `"error_bound": {"initial": 1.0}` or `"error_bound": {"boundary": [0, 0]}`. For a source trained within the same request set `transfer_from` to its problem object. This interface takes no checkpoint path.

## Choose Metal compilation

The `metal` device compiles the training graph by default. Set `compile=False` for eager updates. In dense tanh Adam fits, eager training uses device kernels for eligible second- through fourth-order derivatives. Those kernels use the same float32 operation order as the eager array solver. First-order-only plans use the array path.

```sh
nexde demo poisson --device metal --no-compile
```

## Choose CUDA compilation

The `cuda-mlx` device uses MLX graph compilation by default. With `compile=False`, a dense tanh Adam fit uses the preview wheel's precompiled CUDA stencils for supported coordinate derivative patterns and eager array operations for other patterns. The stencils preserve eager float32 operation order. Eligible affine residuals also use a packaged kernel. The CLI uses the same option through `--no-compile`. [CUDA timing and same-seed loss checks](../benchmarks/experimental/eager-derivatives/README.md)

```python
from nexde import example, solve

fit = solve(example("poisson"), device="cuda-mlx", compile=False)
print(fit.report["validation"]["relative_l2_error"])
```

```sh
nexde demo poisson --device cuda-mlx --no-compile
```

## Share one fit across XLA devices

Pass `devices` to `solve`, `Solver.fit`, or `Trainer` with compiled Adam or L-BFGS. Use local ordinals and include the primary device selected by `device`. The devices split collocation rows, reduce the gradients, and apply one update to the same model. Training reports list the devices used. [Coupled PDE example](../examples/coupled_heat.py)

```python
from nexde import example, solve

fit = solve(example("coupled-heat"), device="cuda-xla", devices=[0, 1])
print(fit.report["devices"], fit([[.4, .6]]))
```

```sh
nexde demo coupled-heat --device cuda-xla --devices 0 1
XLA_FLAGS=--xla_force_host_platform_device_count=3 JAX_PLATFORMS=cpu \
  python examples/coupled_heat.py --device cpu-xla --devices 0 1 2
```

Use the CPU command to check collectives on three logical XLA devices. For JSON problems use `training.device` and `training.devices`. The `fit_and_predict` Python, JSON CLI, and MCP request also accepts `device` and `devices` at the top level.

Dense PINNs, Deep Galerkin, DeepONet, stacked multi-fidelity models, Fourier operators, and mesh operators accept device sharing. Pointwise residual groups can evaluate their loss locally when their rows are independent. Periodic pairs, integral constraints, and custom residuals can use a gather of the field values and required derivatives. Validation, prediction, and posterior sampling run on the primary device. Checkpoints retain the same format, and you can select a different device list on resume. A change in device layout can change floating-point summation order. Repeats using a shared device list run serially.

### Share a fit over Fourier grids

Pass `devices=[0, 1]` to `FourierSolver.fit` with `device="cpu-xla"` or `device="cuda-xla"`. Supply at least one complete input grid per device. Each device computes its own grid transforms and contributes to one globally normalized loss and optimizer update. Integral terms and other row-coupled conditions receive field values and derivatives in the original training order.

```sh
XLA_FLAGS=--xla_force_host_platform_device_count=3 JAX_PLATFORMS=cpu \
  python examples/fourier_operator.py --device cpu-xla --devices 0 1 2 --differentiation decoder --decoder-width 12
```

Set `training.devices` in a request to `nexde fit-grid-predict` or the MCP tool `fit_grid_and_predict`. Both return the devices in the training report. [Runnable Darcy example](../examples/fourier_operator.py) · [JSON example](../examples/fourier_request.json)

### Share a fit over multiple meshes

Pass `devices=[0, 1]` to `MeshSolver.fit` with `device="cpu-xla"` or `device="cuda-xla"`. The fit needs at least one independent mesh or complete trajectory per device. It assigns whole graphs by estimated work and normalizes each loss term over the full batch. Integral conditions and custom losses that couple rows receive fields and derivatives in the original batch order. [Runnable mesh example](../examples/distributed_mesh.py)

```sh
export XLA_FLAGS=--xla_force_host_platform_device_count=2
export JAX_PLATFORMS=cpu
python examples/distributed_mesh.py --device cpu-xla --devices 0 1
python examples/distributed_mesh.py --device cpu-xla --devices 0 1 --request | nexde fit-mesh-predict -
```

The same JSON request uses `training.devices` with the MCP tool `fit_mesh_and_predict`. Use `--dimensions 3` for moving tetrahedra or `--device cuda-xla --devices 0 1` in an environment with two visible, usable NVIDIA GPUs. [Feature matrix](feature-matrix.md)

## Stop at a held-out target

Pass `stop_on_target=True` with a positive `accuracy_target` to `solve` or `Solver.fit`. The target uses the reported relative L2 error over the independent reference field. Each fit checks its fixed validation sample at `record_every` updates and at the end of a training block. Adaptive fitting also checks at the end of each refresh interval. Resuming continues from the stored update count and optimizer state. [Runnable ODE example](../examples/target_stopping.py)

```python
fit = solver.fit(500, accuracy_target=1e-3, record_every=25, stop_on_target=True)
print(fit.report["updates"], fit.report["validation"]["relative_l2_error"])
```

For Fourier and mesh operators, provide independent output observations with `validation=`. Each repeat checks its own held-out data and reports `requested_steps`, `updates`, and `stopped_on_target`. A fit that uses the full budget reports `stopped_on_target=False`, with `validation.target_met` giving the last accuracy check.

Set `training.stop_on_target` to `true` in problem JSON or a CLI or MCP tool request. The low-level `Trainer.fit` also accepts a Python `callback(iteration, loss)` at each report. Return `True` to stop after the recorded update.

```sh
nexde demo periodic --stop-on-target --record-every 25
```

## Refine a fitted model's readout

Use `optimizer="readout"` to update the final affine layer and trainable physical coefficients together. The optimizer holds hidden parameters fixed and takes damped least-squares steps on the current MSE residuals. A step is accepted when it lowers the objective on the current training cloud. Sample weights and exact output constraints are supported.

For residuals that are affine in the fitted parameters, NeXDE reuses the column-scaled Jacobian while the hidden representation, points, and weights are fixed. Set `adaptive_every` to combine readout with residual-guided resampling, adaptive quadrature, or loss reweighting. Each objective refresh rebuilds the Jacobian and resets the damping. Checkpoints store the adopted samples and weights, damping, and cumulative accepted steps. Run `nexde demo adaptive-readout` to fit an annular projection with integration error control. [Adaptive readout example](../examples/adaptive_readout.py)

```python
from nexde import solve

warm = solve(problem, steps=200)
refinement = {**problem, "coefficients": warm.model.coefficients}
fit = solve(refinement, optimizer="readout", warm_start=warm, steps=20)
print(fit.report["coefficients"], fit.report["readout"]["accepted_steps"])
```

The example uses a problem mapping with trainable coefficients. When fitting a forward problem, pass the original mapping to the second call. For a CLI warm start, put the starting coefficients in the new problem JSON and pass `--optimizer readout --warm-start first.npz`. Use `--resume` with a readout checkpoint to restore its damping and accepted-step count. JSON tools select the optimizer through `training.optimizer`. [Runnable inverse PDE](../examples/readout_refinement.py)

Readout differentiates MSE residuals that combine multiple collocation rows, including paired conditions, weighted weak forms, Volterra integrals, Caputo derivatives, spatial fractional equations, and observations of stochastic moments. Python expressions can include a custom elementwise operation with declared input partials. Warm-start a nonlinear inverse fit from suitable model weights and fitted coefficients. The stochastic-moment example uses 100 Adam steps at a learning rate of `0.015` before readout refinement. [Weak, integral, and fractional example](../examples/nonlocal_equations.py) · [Stochastic-moment test](../tests/test_readout.py)

```sh
python examples/nonlocal_equations.py --optimizer readout
```

## Domains and conditions

Declare coordinate intervals in `coordinates`. Set `geometry` for a box, ball, ellipsoid, polygon, simplex mesh, moving region, or a constructive union, intersection, or difference. `axes` selects the geometry's coordinates. Unselected intervals form a Cartesian product, such as a disk crossed with time. For Python sampling, use `Box`, `Ellipsoid`, `Polygon`, `SimplexMesh`, `MovingGeometry`, `CSG`, `Extrusion`, or supply a `Geometry` subclass with membership and boundary methods.

`SimplexMesh(vertices, cells)` uses a conforming, nonoverlapping triangle mesh in 2D or tetrahedral mesh in 3D. Use zero-based vertex indices. It samples cells by volume and exterior facets by surface measure. Interior facets are excluded from ordinary boundary sampling. JSON accepts the same arrays under a geometry with `"type": "mesh"`. [Mesh example](../src/nexde/data/mesh.json)

`MovingGeometry(reference, bounds, time_axis=..., transform=...)` applies an affine map at each time. The callback receives a vector of times and returns matrices and offsets with one leading row per time, or constant arrays broadcast across the vector. In JSON, set `"type": "moving"`, a declared `time` coordinate, the `reference` geometry, and optional `matrix` and `offset` entries given as numbers or expressions in time. They default to the identity and zero translation. Supply coordinate bounds that enclose the motion throughout the time interval. Sampling draws times independently and transforms reference samples at each time. Lateral boundary normals are outward spatial unit vectors with zero time component. Use `at` for initial or final slices. [Moving-domain example](../src/nexde/data/moving.json)

Each condition chooses one point selection.

| Selection | Example |
|---|---|
| `at` | `{"at":{"t":"low"},"residual":"u - sin(pi*x)"}` |
| `boundary` | `{"boundary":true,"residual":"N(u) + u - 3"}` |
| `locations` | `{"locations":[[0,0]],"residual":"u"}` |
| `paired` | `{"paired":{"from":{"x":"low"},"to":{"x":"high"}},"residual":"left(u)-right(u)"}` |

`N(u)` represents the outward normal derivative on a sampled boundary or a single box face. At explicit locations, supply outward unit vectors under `normals`. Write a Neumann condition as `N(u)-flux` and a Robin condition as `N(u)+a*u-b`. Use `regions` for different equations in subdomains and impose field and flux jumps on their shared interface. [Disk example](../src/nexde/data/disk.json) · [Interface example](../src/nexde/data/interface.json)

`hard_constraints` maps field names to analytic `lift` and `factor` expressions. The output is `lift + factor * raw_field`, and the solver differentiates the full expression. Use a factor that vanishes with the needed multiplicity on the constrained surface. `features` replaces the raw inputs with analytic coordinate expressions, for example `["cos(2*pi*x)", "sin(2*pi*x)"]` imposes period-one behavior on each output. Python exposes `HardConstraint` and `FeatureMap` for the same transformations. [Clamped beam example](../src/nexde/data/beam.json) · [Hard periodic example](../src/nexde/data/hard-periodic.json)

## Repeat a fit

Pass the repeat settings directly to the Python solver.

```python
from nexde import example, solve

fits = solve(example("inverse"), steps=800, repeats=4, workers=2, seeds=[19, 27, 41, 53])
print(fits.predict([[.25], [.5]]).shape)  # (4, 2, 1)
print(fits.report["validation"])
```

Alternatively, `seed=19` keeps 19 for the first fit and derives the other seeds deterministically. Results stay in seed order. One seed returns a `Solution`. Multiple seeds return a `RepeatResult`. [Runnable repeat example](../examples/repeat_experiments.py)

`fits[i]` exposes the individual run and its model, report and history. `fits.predict(points)` returns an array of shape `(repeats, points, fields)`. The aggregate report gives the mean, population standard deviation and range of field errors and inferred coefficients. Accuracy passes when every run meets its requested target.

| Executor | Operation |
|---|---|
| `auto` | One worker for GPU routes and up to four workers for CPU routes. Windows selects Ray when it is installed and multiple workers are requested. |
| `serial` | Fit each seed in the calling process. |
| `process` | Use local multiprocessing with spawn on Linux, macOS and Windows. This works from scripts, CLI tools and notebooks. |
| `ray` | Run `python -m pip install "nexde[ray]"` and set `executor="ray"` for a local Ray scheduler. |

Specify the desired maximum with `workers`. Explicit GPU workers use the selected accelerator concurrently. Each worker has its own model, runtime and optimizer state. [Python multiprocessing](https://docs.python.org/3.11/library/multiprocessing.html) · [Ray accelerator scheduling](https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html)

NeXDE selects on-demand CUDA memory allocation by default before its first XLA device lookup on Linux, including when the lookup is for CPU-XLA. Parallel repeat workers use the same policy. Set an explicit JAX allocator or memory policy before the CUDA client starts to select a different policy. An empty CUDA device mask reports the routes as unavailable. [JAX GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html) · [NVIDIA device visibility](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)

On CUDA XLA, the installed dev45 wheel ran direct and serial fits followed by two parallel workers on one GPU. The two worker counts produced identical losses and predictions at 153 updates per seed. The CLI also validated two coupled-heat fits at 200 updates each. [Installed verification](../benchmarks/data/nexde-094dev45-cuda-repeats.json)

Separate CUDA XLA processes can select different kernels for the same seed. For the verified deterministic configuration, start Python with `XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"`. Serial and two-worker predictions matched exactly on both checked seeds. [CUDA XLA compiler behavior](https://openxla.org/xla/determinism) · [Repeat verification](../benchmarks/experimental/grouped-xla/README.md#installed-wheel-verification)

On the dev48 CUDA XLA coupled-heat replay, both worker counts met the analytic accuracy criteria at 200 L-BFGS updates per seed. The default configuration produced different losses for one seed. The deterministic configuration returned identical losses and predictions for both seeds. [Per-seed verification](../benchmarks/data/collocation-dev48/verification.json)

The Windows CPU check uses two Ray workers for the inverse ODE example and a repeated mesh fit. The mesh predictions agree exactly with serial execution. [Seeds, loss, and held-out results](../benchmarks/data/nexde-093dev34-windows-ray.json)

`fits.save("repeats")` creates a new directory containing a report and a checkpoint named `seed-<seed>.npz` for each run. Resume the batch with `solve(spec, seeds=fits.seeds, steps=200, resume="repeats")`. Use a single seed checkpoint to resume or predict one fitted model. The CLI accepts the same flags and uses a checkpoint directory for multiple seeds.

## Inverse fitting and optimization

`coefficients` maps names to initial scalar values. Refer to a name in any training residual. Use `observations` with one point array and a named value column for each observed field. A problem can use relative loss weights to balance experimental and physical residuals. Access the fitted values through `solution.model.coefficients`. In Python expressions, use `coefficient("name")`.

`solve` uses full-batch Adam with learning rate 0.003 by default. Set `optimizer="lbfgs"` to use limited-memory BFGS, a quasi-Newton method that estimates curvature from gradient changes. Its default Armijo line search shrinks the initial step until the loss decreases sufficiently. Choose `line_search="strong-wolfe"` to check directional curvature as well. This search can expand past the initial `lr` and uses a decreasing trial if its evaluation budget runs out before finding suitable curvature. Each step uses the same training points and loss throughout the search.

L-BFGS defaults to an initial line-search step of 1 and a history length of 10. Set `line_search`, `lr`, or `history_size` in `Trainer`, `solve`, or Fourier and mesh training settings. The CLI accepts `--optimizer lbfgs --line-search strong-wolfe`, and JSON training objects accept the same settings. Training reports and checkpoints record the selected line search. Resume with the saved mode, or create a new `Trainer` on the fitted model to start a fresh optimizer. [Line-search and L-BFGS algorithms](https://users.iems.northwestern.edu/~nocedal/book/toc.html)

### Schedule step sizes

Set `lr_schedule` in training or pass it to `solve`, `solver.fit`, or `Trainer`. Write each entry as `(completed_updates, rate)` with strictly increasing update counts. For example, `[(0, .006), (400, .003), (1000, .00075)]` starts at 0.006 and uses 0.003 on update 401. If the first count is greater than zero, the base `lr` applies until then. For L-BFGS the rate is the initial line-search step, and for readout refinement it scales the proposed update.

The schedule follows the absolute update count when resuming. To replace it, pass a new schedule on resume. Use `lr_schedule=[]` to return to the base `lr`. A scheduled report includes the milestones and `next_lr`. The JSON tools accept the same field in `training`, including Fourier and mesh fit requests. [Runnable ODE and checkpoint example](../examples/learning_rate_schedule.py)

```sh
nexde solve problem.json --lr-schedule '[[0,0.006],[400,0.003],[1000,0.00075]]' --checkpoint fit.npz
nexde solve problem.json --resume fit.npz --steps 100
```

### Adapt collocation and weights

Choose `sampling="latin"` for Latin hypercube collocation or supply points directly. Set `adaptive_every` to refresh regional and interior collocation after that many optimizer updates. Half of each refresh comes from high-residual points and half from an independent sample. Set `adaptive_sampling=False` when adapting loss weights on a fixed collocation set. On a compiled route, fixed-collocation weight changes reuse the training graph. Adam carries its moments across objective changes. L-BFGS resets its curvature history when the objective changes.

- `adaptive_weights="residual"` scales term weights using the relative RMS of their residuals. `True` selects the same policy.
- `adaptive_weights="gradient"` balances condition and observation weights against the maximum absolute equation gradients, measured with respect to the model weights and biases.
- `adaptive_weights="softadapt"` uses a stabilized softmax of the current unweighted losses divided by the previous losses plus `1e-12`. The multipliers sum to the number of terms and scale each original weight. The temperature is one and the smallest relative logit is −60.
- `adaptive_weights="relobralo"` initially compares against the starting losses. Subsequent updates blend the latest relative weights with a 0.999 anchor weight. With probability 0.99 the anchor uses the previous multipliers, otherwise it compares current to initial losses. The lookback stream depends on the fit seed and iteration. Both methods store the initial and latest loss vectors at checkpoints. Use fixed points for consistent comparisons across updates. [NVIDIA loss balancing formulas](https://docs.nvidia.com/deeplearning/modulus/modulus-sym-v130/user_guide/theory/advanced_schemes.html) · [ReLoBRaLo](https://arxiv.org/abs/2110.09813)
- `adaptive_weights="minimax"` takes a mirror-ascent step toward terms with higher loss. It retains the total initial weight and assigns at least 0.1% of each term's initial weight to that term. `adaptive_rate` controls the update rate and defaults to 0.2.

For example, call `solver.fit(adaptive_every=35, adaptive_weights="gradient", adaptive_sampling=False)`. The CLI accepts `--adaptive-every 35 --adaptive-weights gradient --no-adaptive-sampling`. Inspect the resulting weights in `report["adaptation"]["final_weights"]`. [Runnable example](../examples/gradient_weighting.py) · [NeuralPDE adaptive loss methods](https://docs.sciml.ai/NeuralPDE/stable/manual/adaptive_losses/)

### Save and resume a fit

```python
from nexde import MLP, example, solve

spec = example("inverse")
first = solve(spec, steps=200)
first.save("fit.npz")
final = solve(spec, steps=150, resume="fit.npz")
restored = MLP.load("fit.npz", device="cpu")
```

`Solution.save` and `Trainer.save` include optimizer state. Resume with the same problem and sampling settings. Specify the number of additional updates in `steps`. Python users can call `Trainer.load(path, terms)` with their original terms. `MLP.save` writes a weight-only model for prediction. Checkpoints use pickle-free NumPy archives, preserve existing files, and can be loaded on another supported device or dtype. Predict from old `pinnrun` weight checkpoints through `MLP.load`.

`checkpoint_info(path)` or `nexde checkpoint-info fit.npz` reads metadata without instantiating a model. `resumable` identifies trainer state. Loading still validates the objective and arrays. For a resumed fit check `report["initialization"] == "checkpoint"` and compare `report["resumed_from_iteration"]` with `checkpoint_info(path)["trainer"]["iteration"]`. The iteration count includes earlier updates. The default resume restores saved optimizer settings, seed, collocation and model overrides, and a repeat directory restores seed order. Supply the original problem and any Python callbacks. Choose the device and workers for this run. Older files may need the original overrides. For exact comparisons keep the same backend and precision. [State inspection tests](../tests/test_resume_matrix.py)

Choose a new filename in an existing directory for every save. An existing file raises `FileExistsError`. On filesystems without hard links such as exFAT, NeXDE reserves the name with an empty file before replacing it with the completed checkpoint. If the process is killed during that brief interval, a zero-byte file can remain. Resume from the previous complete checkpoint in that case.

## Sample a Bayesian posterior

`sample_posterior` takes a fitted `Solution` or a `Trainer` and uses Hamiltonian Monte Carlo with the same residual gradients and device as the fit. Provide Gaussian noise standard deviations, covariance matrices, or variance priors by term name. A fixed standard deviation weights each mean-square residual by its row count divided by the variance. If you omit `noise`, the current MSE term weights define the likelihood directly.

```python
from nexde import example, sample_posterior, solve

fit = solve(example("inverse"))
posterior = sample_posterior(
    fit, noise={"residual": 0.4, "origin": 0.2, "calibration": 0.1},
    coefficient_priors={"rate": (0.0, 2.0)},
    method="nuts", max_tree_depth=7, chains=2, warmup=100, draws=250,
    step_size=0.008, seed=17,
)
print(posterior.coefficient_samples["rate"].mean())
print(posterior.predict([[0.25], [0.50]]).shape)
```

A covariance matrix must be real, finite, symmetric, and positive definite, with one row and column per residual row in evaluation order. Each equation or tensor component in a named term uses the same row covariance independently. Split equations with different observation covariances into named terms. When sample or quadrature weights are present, the sampler multiplies residual rows by the square roots of their relative precisions before whitening. Run `python examples/bayesian_inverse.py --correlated` to recover a coefficient and a latent field from five correlated observations. It checks both against a closed-form posterior. [Correlated observation request](../examples/bayesian_correlated.json) · [Installed-device checks](../benchmarks/bayesian-covariance/README.md)

Use `InverseGammaNoise(shape=3, scale=0.08)` to infer a term's Gaussian standard deviation. The prior applies to its variance. One scale is shared across all residual equations and tensor components in the named term. With sample weights, rows of zero precision contribute neither a residual nor a Gaussian normalization factor. The sampler integrates out the variance during each field and coefficient trajectory, then draws it from its exact conditional distribution for each retained state. Read the standard deviation draws from `posterior.noise_samples["measurements"]` as a read-only array of shape `(chains, draws)`. [Inverse-gamma parameterization](https://mc-stan.org/docs/functions-reference/gamma-distribution.html#inverse-gamma-distribution) · [Runnable inverse ODE](../examples/bayesian_noise.py)

The prediction shape is `(chains, draws, points, fields)`. Each parameter block also has a leading chain and draw axis. Priors are independent normal distributions specified as `(mean, standard_deviation)`, with standard normal defaults. These arrays represent latent field uncertainty. Add the observation-noise model to obtain predictive draws for future noisy measurements. [Analytic posterior example](../examples/bayesian_inverse.py)

Dense MLP predictions on XLA and MLX evaluate posterior draws in bounded batches. The batch size depends on the number of points and the size of the model. Compiled XLA prediction can reuse its network and hard-constraint graph across calls with the same shapes and new point coordinates.

`method="nuts"` grows a slice-based Hamiltonian trajectory until it turns back, diverges, or reaches `max_tree_depth` (default 8). The posterior exposes read-only `trajectory_steps`, `divergences`, and `depth_limit_hits` arrays in chain and draw order. The default `method="hmc"` uses a fixed `leapfrog_steps` and a Metropolis acceptance check. Both methods use an identity mass matrix by default and jitter the nominal step size per draw. The reported chain acceptance rate is the fraction of draws that moved. [Hoffman and Gelman](https://jmlr.org/papers/v15/hoffman14a.html)

Set `target_acceptance` to adapt the step size with dual averaging during positive warmup. NUTS defaults to 0.8 during warmup. Use `warmup=0` to retain a fixed step size. Read the final step sizes from `posterior.step_sizes`.

Set `adapt_mass=True` when network parameters and fitted coefficients have different posterior scales. HMC and NUTS estimate a diagonal inverse mass from regularized variances in each chain during at least 20 warmup transitions. Step-size adaptation defaults to a target of 0.8 and restarts after each mass update. All kept draws use the final metric and step-size setting, with the usual per-draw jitter. `posterior.inverse_mass_diagonal` returns read-only arrays in parameter order with one leading chain axis. Frozen blocks retain unit entries and fixed draws. [Diagonal warmup method](https://mc-stan.org/docs/reference-manual/mcmc.html)

Set `adapt_mass="dense"` to learn cross-parameter correlations from regularized warmup covariances. Each chain estimates one matrix on the host and uses it during trajectory integration on the fit device. `posterior.inverse_mass_dense` has shape `(chains, active_parameters, active_parameters)`. Its rows and columns follow `posterior.inverse_mass_block_indices`, with each parameter block flattened in C order after its chain and draw axes. The dense metric uses quadratic storage and is intended for smaller joint models. Run `python examples/bayesian_inverse.py --correlated --dense-mass --method nuts` for an inverse ODE with an analytic posterior. [Dense warmup method](https://mc-stan.org/docs/reference-manual/mcmc.html)

Run `nexde sample-predict-schema` for the shared JSON request. `nexde sample-predict examples/bayesian_nuts.json`, `sample_and_predict(**request)`, and the MCP tool `sample_and_predict` fit one model and report posterior means, standard deviations, and the 5th, 50th and 95th percentiles. The request uses named points and optional `bind` and puts the Hamiltonian settings under `sampling`. The NUTS summary includes each chain's mean trajectory length and its counts of divergences and depth-limit hits. [NUTS request](../examples/bayesian_nuts.json) · [Fixed-length HMC request](../examples/bayesian_inverse.json)

To infer a noise scale through JSON or MCP, set the named entry in `sampling.noise` to `{"inverse_gamma": {"shape": 3, "scale": 0.08}}`. Its summary appears in `posterior.noise`. Other terms can keep fixed scales or covariances. [Inferred-noise request](../examples/bayesian_noise.json)

Use `true` or `"dense"` for `adapt_mass` under `sampling` in the shared request. The compact JSON response reports the minimum and maximum diagonal entry per chain. The dense response also gives the matrix dimension and active block indices. [Diagonal-mass request](../examples/bayesian_diagonal.json) · [Dense-mass request](../examples/bayesian_dense.json)

## Fit stochastic ODEs

Use `sde_solver` for a path bundle over time and independent Gaussian Wiener coefficients. Pass a diffusion matrix with one row per field and one column per Wiener driver. With one field and driver, pass a scalar expression. Drift and diffusion can be strings or Python expressions built from the named states, time and physical coefficients.

```python
import numpy as np
from nexde import sde_solver

solver = sde_solver(
    (0, 1), "0.18*u", "0.15*u", initial=1, modes=1,
    training={"optimizer": "lbfgs", "hidden": [16, 16], "steps": 260},
)
fit = solver.fit()
times = np.linspace(0, 1, 21)
noise = solver.sample_noise(100, seed=42)
paths = solver.predict_paths(fit, times, noise)
mean, variance = solver.moments(fit, times, noise)
```

The solver uses a finite Karhunen–Loève expansion for each Wiener driver. The columns in `noise_order` are ordered by driver and then by mode. The default Itô form applies half of the state Jacobian contraction for each diffusion column to the drift. Use `calculus="stratonovich"` for a Stratonovich specification. With a custom diffusion operation, supply its Itô-to-Stratonovich correction as `ito_correction`. The training domain for each Wiener coefficient is `[-noise_limit, noise_limit]`. Compare mode counts and, when evaluating the tails, the training bounds to assess the effects of both approximations. [Smooth-driver convergence](https://doi.org/10.1214/aoms/1177699916) · [Stochastic physics-informed ODEs](https://arxiv.org/abs/2109.01621)

Paths have shape `(paths, times, fields)` with a leading repeat axis when using `repeats`. Use `brownian_paths` to inspect the driver values and `parameters={...}` on prediction to bind other physical family coordinates. For an inverse fit with path-labeled observations, use `Observation` with the same time and noise inputs and declare trainable values in `coefficients`. Exact initial conditions, checkpoint resume, sample generators and worker settings use the ordinary solver interface. [Coupled stochastic example](../examples/stochastic_process.py)

For JSON or the MCP connector, use an `sde` block with `drift`, `diffusion` and `initial` and one physical time coordinate. Run `nexde example stochastic` for the full request. The validation report gives the additional noise input names and their order. [Packaged JSON](../src/nexde/data/stochastic.json)

## Fit an SDE from observed moments

Pass `moments=[...]` to `sde_solver`, or put the same list under `sde.moments` in a JSON problem. Each entry gives `times` and a `mean` or `variance` vector with one value per time. It can supply both. Use `field` for systems and `parameters` to fix physical family inputs for the observed ensemble. Individual path labels are unnecessary.

```python
solver = sde_solver(
    (0, 1), "mu", "exp(log_sigma)", initial=1, modes=1,
    coefficients={"mu": 0.1, "log_sigma": -2.12},
    moments=[{"times": [0.25, 0.75], "mean": [1.0675, 1.2025],
              "variance": [0.0038463, 0.0224161], "variance_weight": 200}],
)
fit = solver.fit()
mean, variance = solver.moments(fit, [0.4, 0.6], quadrature_order=7)
```

The training rule uses five standard-normal Gauss–Hermite nodes per Wiener mode by default. `quadrature_order` sets the order. The automatic product supports up to 4,096 nodes. Use `noise_rule={"points": [...], "weights": [...]}` for an explicit rule, including high-dimensional ensembles. Weights are normalized and each point follows `noise_order`. Training nodes must lie within `noise_limit`. Separate `mean_weight` and `variance_weight` values scale their mean-square losses. The variance is computed around the predicted mean. The fit reports each measurement's scaled residual RMS in `validation.condition_rms`. [Gauss–Hermite rule](https://numpy.org/doc/stable/reference/generated/numpy.polynomial.hermite_e.hermegauss.html)

`solver.moments(fit, times)` predicts moments with the Gaussian quadrature rule. Use explicit `noise` and optional `weights` for a different population rule. The return values have shape `(times, fields)`, with a leading seed axis for repeated fits. Run `nexde demo stochastic-moments` to check an inverse example with an independent analytic reference. The same JSON problem works with the `fit_and_predict` tool. [Python example](../examples/stochastic_moments.py) · [Packaged JSON](../src/nexde/data/stochastic-moments.json)

## Fit a probability density

Use `fokker_planck_solver` to derive a conservation equation from the drift and diffusion matrix of an Itô or Stratonovich process. The diffusion matrix has one row per spatial coordinate in declaration order and one column per Wiener driver. A scalar represents one spatial coordinate and one driver. Its entries are noise amplitudes. The solver forms their covariance and automatically computes its spatial derivatives.

```python
from math import sqrt
from nexde import fokker_planck_solver

density = fokker_planck_solver(
    {"x": (-1, 1), "t": (0, 1)},
    drift=0,
    diffusion=sqrt(2 * 0.12),
    initial="(1+0.35*cos(pi*x))/2",
)
fit = density.fit()
print(fit.predict([[0.25, 0.5]]))
```

The initial density is exact at the lower time bound. Supply a density expression over space and any sampled physical parameters. Set `time` to choose a time coordinate other than `t`. Reflecting flux is the default on rectangular domains and stationary spatial geometries such as disks and polygons. Supply a spatial geometry just as for other PDEs. Set `reflecting=False` and supply your own conditions for other boundaries. Prediction returns the density field itself. Trainable coefficients and point observations use the usual solver inputs.

Put the dynamics under `fokker_planck` in JSON, then use the same CLI and MCP tools as other problems. The example verifies the density against an analytic solution, total mass with separate Gauss nodes, and boundary flux on held-out points. For exact positivity, use the separate log-density formulation and exponentiate the output. It demonstrates adding an explicit mass condition with `quadrature`. [Python density builder example](../examples/density_from_dynamics.py) · [Packaged JSON](../src/nexde/data/fokker-planck.json) · [Log-density example](../examples/fokker_planck.py) · [NeuralPDE SDE solvers](https://docs.sciml.ai/NeuralPDE/dev/manual/pinns/#SDE-Solvers)

## Differentiate a Python function

```python
import nexde as nx

x = nx.Tensor([.25, .75])
loss = (x.sin() + x**3).sum()
g = nx.grad(loss, x, create_graph=True)
print(g.numpy())                      # cos(x) + 3*x**2
print(nx.hessian(loss, x).numpy())     # diagonal entries 6*x - sin(x)
print(nx.jvp(g, x, [1., 0.]).numpy())
```

`Tensor` holds real float32 or float64 arrays. Gradients use reverse accumulation. For a vector output supply an output-shaped seed as the third argument to `grad`. `jvp` propagates an input direction, and `jacobian` materializes all rows. `loss.backward()` accumulates into each leaf's `.grad` array. Clear it with `zero_grad()`. Call `numpy()` for a detached copy outside a traced function.

### Tensor operations and graph reuse

For a scalar objective, `nx.value_and_grad(fn, *inputs)` returns a NumPy value and a tuple of gradients in input order. Use `nx.hvp(loss, x, direction)` for a Hessian-vector product without constructing the full Hessian. The [probability example](../examples/tensor_graph.py) checks the gradient analytically and tests an invariant direction.

```python
import numpy as np
import nexde as nx

def nll(logits):
    return -logits.log_softmax(axis=1)[:, 0].mean()

batch = np.array([[3., 1., 2.], [1., 2., 3.]])
run = nx.compile_value_and_grad(nll, batch, dynamic=True, max_graphs=4)
value, (gradient,) = run(batch)
value_one, (gradient_one,) = run(batch[:1])
print(run.backend, run.operation_count, run.cache_info())
```

Each pure function traces into a sequence of array operations. The evaluator shares repeated subexpressions, folds scalar constants and reuses storage slots once the last consumer has read them. The default requires fixed shapes and dtypes. `dynamic=True` caches up to `max_graphs` signatures (default eight), evicting the least recently used signature. A scalar Python branch such as `if x.sum() > 0` then executes eagerly on each call. Use `nx.where` to keep both branches in the graph. Call `run.clear_cache()` after changing a captured constant. Pass trainable values explicitly. Avoid mutation, side effects and conversion to detached arrays inside the function.

| Operation family | Supported examples |
|---|---|
| Matrix and array operations | Arithmetic, `**` or `pow`, `@` or `matmul`, `dot` for two equal-length vectors, `tensordot`, `outer`, `reshape`, `flatten`, `transpose`, `permute`, `swapaxes`, `moveaxis`, `broadcast_to` |
| Assembly | Positive-step basic slices, `squeeze`, `unsqueeze`, `split` by chunk size, `unbind`, `repeat_interleave` by scalar count, `flip`, `nx.cat`, `nx.stack` |
| Reductions | `sum`, `mean`, `var`, `std`, Euclidean `norm`, `min`, `max`, `cumsum`, `diff`, single-axis `softmax`, `log_softmax` and `logsumexp` |
| Scalar functions | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh` and inverses, `erf`, `exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `logaddexp`, `sqrt`, `rsqrt`, `reciprocal`, `square` |
| Nonlinearities | `sigmoid`, `relu`, `softplus`, `silu`, `gelu` (tanh approximation), `abs`, `sign`, `minimum`, `maximum`, `clip`, `ceil`, `floor`, `round`, `nx.where` |

Use `axis` for dimensions. Some NumPy functions dispatch to the same operators, including `np.sin`, `np.diff`, `np.var` and `np.tensordot`. Variance and standard deviation default to `ddof=0`. Equally extreme entries share the derivative of a minimum or maximum. The norm at zero has a zero subgradient. Comparisons `>`, `<`, `>=`, `<=`, `==` and `!=` produce masks with zero derivative. A field network must preserve independent collocation rows. Apply normalization across features, never across the point axis. `nx.SiLU`, `nx.Softplus`, `nx.GELU` and `nx.Softmax` are available as layers.

### Use PyTorch for an unsupported function

With `nexde[torch]`, `backend="auto"` can rerun a pure function with PyTorch when a tensor method is missing, for example `lambda x: x.lgamma().sum()`. Set `backend="native"` to disable retries. If the same function cannot run on both tensor types, pass `torch_fn=` and raise `NotImplementedError` for an unsupported native operation, or select PyTorch directly.

```python
import nexde as nx
import torch

value, (gradient,) = nx.value_and_grad(
    lambda x: torch.linalg.svdvals(x).sum(), [[2., 0.], [0., 1.]], backend="torch"
)
assert value == 3.
```

These standalone functions take real CPU arrays. A PyTorch fallback runs the whole scalar function eagerly and returns first derivatives. Check `run.backend` after a call. It reports `native` for a reusable NeXDE graph, `eager` for a NeXDE branch evaluated directly, or `torch` for PyTorch. A data-dependent branch can change this value between calls with the same input shape. Validation failures such as invalid shapes propagate to the caller. PyTorch-specific functions like `torch.linalg.svdvals` need an explicit backend.

Solver callbacks have a separate interface. Use [`torch_loss`](#use-a-pytorch-operation-in-one-loss) to delegate one penalty or supply a [PyTorch module](#choose-the-differentiation-backend) for a full network. Passing a native model to `device="cuda"` uses PyTorch for array operations and NeXDE for differentiation. The `cuda-mlx` and `cuda-xla` routes use their respective array runtimes.

### Prepare the XLA cache after installation

Python wheels already include the native CPU extension on supported platforms. For a known XLA workload, add the following step to your environment setup. Set the same cache variable before launching later fits. The cache is executable code, so use a trusted directory private to your account (mode `0700` on Unix).

```sh
python -m pip install "nexde[xla]"
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/nexde/xla"
nexde precompile poisson --device cpu-xla --seed 7
nexde demo poisson --device cpu-xla --seed 7 --compile
```

Use `nexde precompile --problem problem.json` or `nx.precompile(nx.example("poisson"), seed=7)` for your own JSON definition. Pass `cache_dir=` or `--cache-dir` to choose a directory explicitly. The returned report gives the resolved path, device, dtype, iterations, elapsed seconds and total cache contents. NeXDE runs a disposable one-step fit in a separate process with a five-minute timeout. It saves no model and leaves your current process configuration unchanged. Use `steps=` or `--steps` to exercise more of a schedule. This supports a single Adam or L-BFGS fit on `cpu-xla` or `cuda-xla[:index]` with the corresponding JAX installation. Prepare on the target machine. Changes to the program, shapes, precision, driver, hardware or XLA version can trigger new compilation. [JAX cache guidance](https://docs.jax.dev/en/latest/persistent_compilation_cache.html) · [Measured preparation and reuse](../benchmarks/tensor-014/README.md)

## Build your own network

Pass `model=` to `Solver`, the dimension-specific builders, `solve` or `fit`. Use a zero-argument factory to initialize a fresh network for each training seed. An instance supplies fixed starting weights and stays unchanged during training.

```python
import nexde as nx

class Skip(nx.Module):
    def __init__(self):
        self.body = nx.Sequential(nx.Linear(1, 12), nx.Tanh(), nx.Linear(12, 1))
        self.scale = nx.Parameter(0.2)

    def forward(self, x):
        return self.body(x) + self.scale * x

solver = nx.solver_1d((0, 1), "D(u,x)+u", model=Skip,
                      conditions=[nx.Condition.initial({"x": 0}, "u-1")])
fit = solver.fit(200, seed=7)
net = Skip()
net.load_state_dict(fit.model.state_dict())
print(fit([[0.4]]))
```

The input has shape `(points, features)`. Without a feature map, columns follow coordinate order. Return `(points, fields)` in field order. Keep the leading axis independent. Cross-point reductions or permutations invalidate pointwise partials. The trace supports native tensor operations, slicing, skip connections and shared layers. Use `nx.cat([a, b], axis=1)` for multiple heads. `nx.Linear` stores weights in input-by-output order. Attributes and nested lists or dictionaries register `Parameter` objects once per identity.

For independent fields use `models={"u": Skip, "v": Skip}` in place of `model`. Each module must return one column. See the [coupled oscillator with two networks](../examples/custom_network.py). Use single-device Adam or L-BFGS. The model defines the layers and nonlinearities. Feature maps, hard conditions, observations and `additional_loss` still apply.

`fit.save(path)` stores the operation graph, weights and trainer state without pickling Python. Use `nx.load_model(path)` for standalone prediction. For exact continuation call `solver.fit(more_steps, resume=path)` with the same architecture and objectives. For a fresh optimizer pass `warm_start=fit`.

## Choose the differentiation backend

`backend="auto"` is the default. NeXDE uses its own derivatives for built-in architectures and `nx.Module`. Pass a `torch.nn.Module` to select PyTorch automatically. Choose `backend="native"` to require a native model, or `backend="torch"` to run the standard dense architecture or a native module graph with PyTorch autograd. The solver, objective assembly, Adam and L-BFGS stay in NeXDE. Existing applications can keep calling `solve` with no backend argument.

```sh
python -m pip install "nexde[torch]"
```

```python
import nexde as nx
import torch

def network():
    return torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))

solver = nx.solver_1d((0, 1), "D(u,x)+u", model=network,
                      conditions=[nx.Condition.initial({"x": 0}, "u-1")])
fit = solver.fit(100, backend="auto", seed=7)
trained = network().double()
trained.load_state_dict(fit.model.state_dict())
print(fit.report["backend"], fit([[0.25]]))
```

The PyTorch bridge requires single-device CPU, MPS or CUDA and eager autograd. Pick `device="mps"` for PyTorch on Apple GPUs. `device="metal"` runs the native path on MLX. `device="cuda"` uses PyTorch array primitives with native derivatives by default. For MLX use `device="cuda-mlx"`. PyTorch is optional on the standard CPU path.

External networks are copied, converted to the solver dtype and evaluated in eval mode with pointwise `torch.vmap` and `torch.func.functional_call`. Return a real matrix with one row per point and one column per field. Use deterministic, differentiable operations compatible with these transforms. Stateful updates, stochastic layers in training mode and cross-sample interactions are outside the contract. Use `models=` for separate networks with a single backend across fields. An external factory should construct its layers on CPU. The solver seeds PyTorch's CPU generator during construction and restores its state, including when a factory first imports PyTorch in a process worker. With a native factory function, specify `backend="native"` to avoid probing for PyTorch. Native module classes and instances work directly without this probe.

For a custom PyTorch class, use `nx.load_model(path, model=network())` or `nx.load_model(path, model=field_dict)` for prediction. Pass the same class, forward code and frozen state. NeXDE stores weights and an architecture fingerprint, never executable Python. The fingerprint checks module representation and frozen tensors and cannot detect every edit to a forward method. Keep the original code under version control. To continue training use the same solver and `solver.fit(steps, resume=path)`. See [the runnable PyTorch example](../examples/torch_network.py) for a prediction check outside NeXDE.

These Python hooks do not accept executable code from JSON, the CLI or MCP. For a declarative agent workflow, use the equation and observation fields of the existing schema.

### Use a PyTorch operation in one loss

```python
import nexde as nx
import torch

penalty = nx.torch_loss(lambda u, ux: torch.special.i0(u + ux).mean() - 1,
                        "u", ("u", "x"), key="bessel-v1")
fit = nx.solver_1d((0, 1), "D(u,x)+u", additional_loss=penalty).fit(10)
```

Specify the inputs in callback order. Strings select a field, coordinate or fitted coefficient. Tuples such as `("u", "x", "y")` select a mixed partial. Each input is a vector on the interior points, including a repeated value for a fitted coefficient. Return a differentiable scalar on the input device and dtype. NeXDE uses PyTorch only to differentiate that term, then passes the result to the solver. Use eager `cpu`, `mps` or `cuda` with `compile=False`. A CPU NumPy fit copies the term inputs into PyTorch. Reattach your function with the same key on resume. Change the key when the objective or its constants change. [Robust data loss example](../examples/torch_penalty.py)

## Add an objective to a solver

`solver_1d`, `solver_2d`, `solver_nd`, `Solver`, `fit` and `solve` accept `additional_loss`. Keep using `Observation` for data with its own coordinates. Each additional function returns one differentiable scalar, including its multiplier. Pass a dictionary of named functions to add several terms. No derivative callback is required.

```python
import nexde as nx

def penalty(c):
    u, v = c.fields["u"], c.fields["v"]
    return .1*((u*u + v*v - 1)**2).mean()

solver = nx.solver_1d(
    (0, 1), ["D(u,x)-v", "D(v,x)+u"], fields=["u", "v"],
    conditions=[nx.Condition.initial({"x": 0}, ["u-1", "v"])],
    additional_loss={"energy": penalty, "smooth": lambda c: .001*c.derivative("u", "x").square().mean()},
)
fit = solver.fit(50)
```

The callback is traced once per fit. Its tensors are evaluated on the current interior points at each objective evaluation. `fields` and `coords` contain named vectors, `coefficients` contains fitted scalars and `residuals` is the unweighted point-by-equation matrix for scalar interior equations. Use `derivative("u", "x", "y")` for a mixed partial. The original equation and condition losses remain in the objective. An extra term is added directly, with no implicit squaring. [Independent gradient and resume tests](../tests/test_autograd.py) · [Data example](../examples/additional_loss.py)

Use a single device and Adam or L-BFGS. Scalar reductions use the weighting written in the callback, independent of quadrature sample weights. Variable-size adaptive quadrature, residual-RMS balancing and the readout optimizer are unsupported with additional objectives. For a checkpoint, supply the original function again. NeXDE checks its operations and constants against the saved objective signature and never deserializes callback code.

## Supply terms and losses

```python
import numpy as np
from nexde import MLP, Term, Trainer, coordinate, field, sin

x, u = coordinate(0), field()
points = np.linspace(.01, .99, 128)[:, None]
model = MLP((1, 32, 32, 1), device="cpu", seed=7)
trainer = Trainer(model, [
    Term(points, u.d(0, 0) + np.pi**2*sin(np.pi*x)),
    Term([[0.], [1.]], u, weight=10, name="boundary"),
], lr=.003)
trainer.fit(1500)
print(model.predict([[.25], [.5]]))
```

`Term` accepts one expression or a sequence. A fixed forcing array supplies one scalar per point. Use `loss="mae"`, `"huber"`, or `"logcosh"` to change the default mean squared error. Use `Loss(name, value_and_gradient)` for a custom scalar loss and derivative with respect to the residual vector. `operation(name, evaluate, partial, *arguments)` adds an elementwise operation with explicit argument partials. Its callbacks receive the selected array runtime. Use stable names that identify custom function settings when resuming a checkpoint.

`Trainer.step()` returns the pre-update loss and `Trainer.fit(n)` returns recorded iteration/loss pairs. `loss_and_gradient()` returns host gradients in weight and bias order, with an additional coefficient vector when applicable. `residual_values(model, points, expression)` evaluates the supplied residuals. Use `paired=True` with two equal-sized clouds stacked by side, and `normals=` with one unit vector per row when needed.

### Fit tensor-valued outputs and residuals

Use `tensor(entries)` to arrange real scalar expressions in a vector or matrix. The entries can depend on coordinates, trainable fields, their derivatives, and physical coefficients. Select an entry with `head[i, j]`, differentiate all entries with `head.d(0)`, and evaluate them on a fitted solution with `head.evaluate(fit, points)`. The result has shape `(points, *head.shape)`. Put real and imaginary parts on the last axis for a complex field, as in the two-column Gram normalization example. [Runnable matrix ODE](../examples/structured_matrix_ode.py)

```python
from nexde import Condition, solver_1d, tensor, tensor_operation


def residual(xp, value, derivative):
    return derivative + xp.stack((value[:, 1], -value[:, 0]), axis=1)


def pullback(xp, args, value, bar):
    return xp.stack((-bar[:, 1], bar[:, 0]), axis=1), bar


def equations(symbols):
    state = tensor([symbols["a"], symbols["b"]])
    return tensor_operation("rotation-v1", residual, pullback, state, state.d(0), shape=(2,))


solver = solver_1d((0, 1), equations, fields=("a", "b"),
                   conditions=[Condition.initial({"x": "low"}, ["a-1", "b"])])
fit = solver.fit()
```

The evaluation callback receives `xp, *args`. Each argument starts with a point axis. Return a real array of the solver's dtype and shape `(points, *shape)`. The pullback receives `xp, args, result, cotangent` and returns one same-shaped adjoint per input. Keep callbacks in the supplied array runtime. The optimizer sums the per-component collocation means, the same normalization as separate scalar equations. Sample weights apply per point. A custom scalar `Loss` receives the flattened residual in point-major order.

To differentiate through a callback, supply `derivative(args, tangents)`. It receives symbolic operands and their coordinate or state derivatives and must return a `TensorExpr` of the declared shape. The readout optimizer uses `pushforward(xp, args, result, tangents)` for its numeric Jacobian, while Adam and L-BFGS use the pullback. Use a stable operation name that includes any configuration revision, and rebuild the same Python definition on checkpoint resume. The JSON and MCP fit requests accept the existing declarative scalar equations. [Regression tests](../tests/test_tensor_residual.py)

## Weak, integral, and fractional forms

`linear(expression, weights)` applies fixed quadrature or test-function weights. `quadrature(expression, weights)` evaluates one quadrature row per contiguous input block. `volterra` builds a left-sided Gauss–Legendre grid and accepts an optional kernel. `caputo` integrates the appropriate integer derivative for a fixed noninteger order between zero and two. `fractional_laplacian` uses a shifted Grünwald stencil for order between one and two, with zero exterior values in one to three spatial dimensions. Its order can be a trainable scalar expression such as `1 + 1/(1+exp(-coefficient("raw_order")))`. The inverse disk example fits the order and field together and evaluates the result on independent points. Refine the stencil and angular rule to check discretization separately from fitting error. [Runnable examples](../examples/nonlocal_equations.py) · [Analytic fractional disk reference](https://arxiv.org/abs/1103.3387)

Set `reduction="centered"` to reduce cancellation in the signed stencil. It accumulates each shifted field minus the local field and accounts for the remaining stencil mass separately. The default `"direct"` reduction preserves the objective format used by earlier checkpoints. Resume a saved fractional fit with the same reduction and stencil settings used to create it. [Fractional timing and accuracy protocol](../benchmarks/PROTOCOL.md#centered-fractional-comparison)

For a trainable-order stencil acting directly on the field or a field derivative of an affine model, nexde can contract the fixed features and hard constraints during setup. It builds those moments in float64 and fits the parameters in the requested dtype on the selected device. Hidden-layer models and nonlinear expressions inside the stencil use the general residual path. [Installed-wheel results](../benchmarks/fractional.md)

For a time-dependent equation, use `spatial_axes` to select the columns shifted by the stencil. For points ordered as `(t, x)`, use `spatial_axes=(1,)` and combine `grid.integral(u)` with `grid.local(u.d(0))`. Each shifted point retains its original time. [Time-dependent fractional equation](../examples/fractional_time.py)

## Call nexde from a Python tool

`problem_schema()` returns the CLI schema as a fresh dictionary. `examples/tool.py` accepts a problem and prediction points and gives a JSON-serializable result. [Runnable Python tool](../examples/tool.py) · [CLI contract](../llms.txt)
