"""Construct solvers through the same public components in any dimension."""

from collections.abc import Callable, Mapping, Sequence

from ._activation import ActivationSpec, AdaptiveActivation
from .expression import Expr, coordinate, expression
from .constraints import fixed_graph
from .formulation import Condition, Residual
from .problem import Solver, _parse
from .sampling import GeneratorInput


_Rate = str | Expr | float


def dae_solver(bounds: Sequence[float], rates: Mapping[str, _Rate | Callable[[Mapping[str, Expr]], _Rate]],
               constraints: Residual, *, initial: Mapping[str, float], algebraic: Sequence[str],
               coordinate: str = "t", algebraic_guess: Mapping[str, float] | None = None,
               max_differentiations: int = 2, consistency_tolerance: float = 1e-9,
               conditions: Sequence[Condition | Mapping] = (), train_generator: GeneratorInput | None = None,
               validation_generator: GeneratorInput | None = None, **components) -> Solver:
    """Fit a semi-explicit DAE from first-order rates and algebraic residuals.

    Differentiate constraints as needed, compute consistent algebraic initial values,
    and retain the original constraints and their differentiated forms during training.
    """
    dae = {"rates": rates, "constraints": constraints, "initial": initial, "algebraic": algebraic,
           "algebraic_guess": {} if algebraic_guess is None else algebraic_guess,
           "max_differentiations": max_differentiations, "consistency_tolerance": consistency_tolerance}
    return Solver(coordinates={coordinate: bounds}, dae=dae, conditions=conditions, train_generator=train_generator,
                  validation_generator=validation_generator, **components)


def solver_1d(bounds: Sequence[float], equations: Residual, *, coordinate: str = "x",
              conditions: Sequence[Condition | Mapping] = (), train_generator: GeneratorInput | None = None,
              validation_generator: GeneratorInput | None = None, **components) -> Solver:
    """Build a one-coordinate ODE or boundary-value solver. Call fit() to train."""
    return Solver(coordinates={coordinate: bounds}, equations=equations, conditions=conditions,
                  train_generator=train_generator, validation_generator=validation_generator, **components)


def solver_2d(first_bounds: Sequence[float], second_bounds: Sequence[float], equations: Residual, *,
              axes: tuple[str, str] = ("x", "y"), conditions: Sequence[Condition | Mapping] = (),
              train_generator: GeneratorInput | None = None, validation_generator: GeneratorInput | None = None,
              **components) -> Solver:
    """Build a solver for two named coordinates, including space–time pairs."""
    if (not isinstance(axes, (tuple, list)) or len(axes) != 2 or not all(isinstance(axis, str) for axis in axes)
            or axes[0] == axes[1]):
        raise ValueError("axes must contain two distinct coordinate names")
    return Solver(coordinates=dict(zip(axes, (first_bounds, second_bounds))), equations=equations,
                  conditions=conditions, train_generator=train_generator, validation_generator=validation_generator,
                  **components)


def solver_nd(coordinates: Mapping[str, Sequence[float]], equations: Residual | None = None, *,
              conditions: Sequence[Condition | Mapping] = (), train_generator: GeneratorInput | None = None,
              validation_generator: GeneratorInput | None = None, **components) -> Solver:
    """Build a solver with named coordinate ranges in prediction-column order."""
    return Solver(coordinates=coordinates, equations=equations, conditions=conditions,
                  train_generator=train_generator, validation_generator=validation_generator, **components)


def bundle_solver(coordinates: Mapping[str, Sequence[float]], parameters: Mapping[str, Sequence[float]],
                  equations: Residual | None = None, *, conditions: Sequence[Condition | Mapping] = (),
                  train_generator: GeneratorInput | None = None, validation_generator: GeneratorInput | None = None,
                  initial: Mapping[str, _Rate] | None = None, initial_at: _Rate | None = None,
                  initial_derivatives: Mapping[str, _Rate] | None = None,
                  boundary_values: Mapping[str, Sequence[_Rate]] | None = None,
                  **components) -> Solver:
    """Fit a family over named parameters with optional exact 1D initial or endpoint data."""
    if any(v is not None for v in (initial, initial_at, initial_derivatives, boundary_values)):
        if not isinstance(coordinates, Mapping) or len(coordinates) != 1 or not isinstance(parameters, Mapping):
            raise ValueError("bundle initial and endpoint shortcuts need one physical coordinate and named parameters")
        axes = (*coordinates, *parameters)
        lo, hi = next(iter(coordinates.values()))
        fixed = dict(components.pop("hard_constraints", {}) or {})

        def value(raw):
            expr = expression(_parse(raw, axes, (), reference=True) if isinstance(raw, str) else raw)
            graph = fixed_graph(expr, len(axes))
            if any(node.op == "coordinate" and node.value == 0 for node, _ in graph.nodes):
                raise ValueError("bundle data may depend on parameters only")
            return expr

        def impose(name, lift, factor):
            if name in fixed:
                raise ValueError(f"duplicate hard constraint for {name!r}")
            fixed[name] = {"lift": lift, "factor": factor}

        initial = {} if initial is None else initial
        slopes = {} if initial_derivatives is None else initial_derivatives
        endpoints = {} if boundary_values is None else boundary_values
        if any(not isinstance(data, Mapping) for data in (initial, slopes, endpoints)):
            raise ValueError("bundle conditions must map field names to values")
        if slopes.keys() - initial.keys() or (initial_at is not None and not initial):
            raise ValueError("each initial derivative and initial_at needs an initial value")
        t = coordinate(0)
        delta = t - value(lo if initial_at is None else initial_at)
        for name, start in initial.items():
            if name in slopes:
                impose(name, value(start) + delta * value(slopes[name]), delta**2)
            else:
                impose(name, value(start), delta)
        for name, pair in endpoints.items():
            if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not hi > lo:
                raise ValueError("bundle endpoints need two values on an increasing interval")
            fraction = (t - lo) / (hi - lo)
            impose(name, (1 - fraction)*value(pair[0]) + fraction*value(pair[1]), (t - lo)*(hi - t))
        components["hard_constraints"] = fixed
    if not isinstance(parameters, Mapping) or not parameters:
        raise ValueError("a bundle needs at least one named parameter interval")
    return Solver(coordinates=coordinates, parameters=parameters, equations=equations, conditions=conditions,
                  train_generator=train_generator, validation_generator=validation_generator, **components)


def operator_solver(coordinates: Mapping[str, Sequence[float]], sensors: Mapping[str, Sequence[float]],
                    equations: Residual | None = None, *, rank: int = 16,
                    branch_hidden: Sequence[int] = (32, 32),
                    trunk_activation: ActivationSpec | None = None, branch_activation: ActivationSpec = "tanh",
                    trunk_adaptive_activation: AdaptiveActivation | None = None,
                    branch_adaptive_activation: AdaptiveActivation | None = None,
                    branches: Sequence[Sequence[str]] | None = None,
                    conditions: Sequence[Condition | Mapping] = (), train_generator: GeneratorInput | None = None,
                    validation_generator: GeneratorInput | None = None, **components) -> Solver:
    """Train a DeepONet over sampled function values, with optional independent input branches."""
    operator = {"rank": rank, "branch_hidden": branch_hidden, "branch_activation": branch_activation}
    if branches is not None:
        operator["branches"] = branches
    if trunk_activation is not None:
        components["activation"] = trunk_activation
    if trunk_adaptive_activation is not None:
        components["adaptive_activation"] = trunk_adaptive_activation
    if branch_adaptive_activation is not None:
        operator["branch_adaptive_activation"] = branch_adaptive_activation
    return bundle_solver(coordinates, sensors, equations, operator=operator, conditions=conditions,
                         train_generator=train_generator, validation_generator=validation_generator, **components)


def multifidelity_solver(coordinates: Mapping[str, Sequence[float]], equations: Residual | None = None, *,
                         levels: Sequence[Sequence[str]], low_hidden: Sequence[int] | None = None,
                         correction_hidden: Sequence[Sequence[int]] | None = None, residual: bool = False,
                         low_activation: ActivationSpec | None = None,
                         correction_activation: str | Sequence[ActivationSpec] = "tanh",
                         trainable: Sequence[bool] | None = None,
                         conditions: Sequence[Condition | Mapping] = (), train_generator: GeneratorInput | None = None,
                         validation_generator: GeneratorInput | None = None, **components) -> Solver:
    """Build a solver whose higher fidelities learn from lower-level predictions."""
    config = {"levels": levels, "residual": residual, "correction_activation": correction_activation}
    if correction_hidden is not None:
        config["correction_hidden"] = correction_hidden
    if trainable is not None:
        config["trainable"] = trainable
    if low_hidden is not None:
        components["training"] = {**(components.get("training") or {}), "hidden": low_hidden}
    if low_activation is not None:
        components["activation"] = low_activation
    return solver_nd(coordinates, equations, conditions=conditions, train_generator=train_generator,
                     validation_generator=validation_generator, multifidelity=config, **components)


def dgm_solver(coordinates: Mapping[str, Sequence[float]], equations: Residual | None = None, *, width: int = 32,
               layers: int = 3, conditions: Sequence[Condition | Mapping] = (),
               gate_activation: str = "tanh", candidate_activation: str = "tanh",
               output_activation: str = "identity",
               train_generator: GeneratorInput | None = None, validation_generator: GeneratorInput | None = None,
               **components) -> Solver:
    """Build a solver using a Deep Galerkin network with the requested gated blocks."""
    dgm = {"width": width, "layers": layers, "gate_activation": gate_activation,
           "candidate_activation": candidate_activation, "output_activation": output_activation}
    return solver_nd(coordinates, equations, conditions=conditions, train_generator=train_generator,
                     validation_generator=validation_generator, dgm=dgm, **components)
