"""Fit physics-informed Fourier operators from full input-function grids."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from ._activation import ActivationSpec
from ._fourier import FourierDifferentiation
from .expression import field
from .formulation import Condition, Residual
from .losses import Loss, normalized_weights
from .problem import (_expressions, _fit_settings, _hard_constraints, _known_keys, _loss_name, _mapping, _name, _number,
                      _positions, _settings)
from .repeats import RepeatResult, repeat_seeds, run_repeats
from .solver import FourierOperator, Term, Trainer, _FitTarget, _LAYOUT_ONLY, _real_grid_array, residual_values


GridInputs: TypeAlias = Mapping[str, ArrayLike] | ArrayLike
_FIT_OPTIONS = ("steps", "device", "devices", "dtype", "compile", "seed", "lr", "lr_schedule", "optimizer",
                "history_size", "line_search", "record_every",
                "repeats", "workers", "seeds", "executor", "accuracy_target", "stop_on_target")


@dataclass(frozen=True)
class FourierData:
    """Full input functions with optional known output fields and per-grid weights."""

    inputs: GridInputs
    observations: Mapping[str, ArrayLike] | None = None
    observation_weights: Mapping[str, ArrayLike] | None = None


@dataclass(frozen=True)
class FourierSolution:
    """A trained Fourier operator, its fit history and held-out grid diagnostics."""

    model: FourierOperator
    report: dict
    history: tuple
    trainer: Trainer

    def predict(self, inputs: GridInputs) -> np.ndarray:
        return self.model.predict_grid(inputs)

    __call__ = predict

    def residual_map(self, inputs: GridInputs) -> np.ndarray:
        """Evaluate the learned physics on complete input grids in sample, grid, equation order."""
        term = self.trainer.terms[0]
        if term.name != "physics":
            raise ValueError("a residual map needs physics equations")
        points = self.model.training_points(inputs)
        values = residual_values(self.model, points, term.residual)
        return np.column_stack(values).reshape(-1, *self.model.grid.shape, len(values))

    def save(self, path: str | Path) -> None:
        """Save a portable checkpoint including the optimizer state."""
        self.trainer.save(path)


def _named_columns(data, fields, shape):
    if data.observations is None:
        if data.observation_weights is not None:
            raise ValueError("observation_weights needs observations")
        return ()
    targets = _mapping(data.observations, "observations")
    masks = {} if data.observation_weights is None else _mapping(data.observation_weights, "observation_weights")
    if not targets or targets.keys() - set(fields) or masks.keys() - targets.keys():
        raise ValueError("observations must name output fields, with weights for observed fields only")
    columns = []
    for name in fields:
        if name not in targets:
            continue
        values = _real_grid_array(targets[name], f"observations for {name!r}")
        if values.shape != shape:
            raise ValueError(f"observations for {name!r} must have shape {shape}")
        weights = _grid_weights(masks[name], shape, f"weights for {name!r}") if name in masks else None
        columns.append((name, values, weights))
    return tuple(columns)


def _grid_weights(raw, shape, label):
    weights = _real_grid_array(raw, label)
    if weights.shape == shape[1:]:
        weights = np.broadcast_to(weights, shape)
    if weights.shape != shape:
        raise ValueError(f"{label} must have shape {shape[1:]} or {shape}")
    normalized_weights(weights.reshape(-1))
    return weights


@dataclass(frozen=True)
class _GridCondition:
    name: str
    equations: tuple
    weight: float
    loss: str | Loss
    where: tuple
    normal: tuple | None

    def term(self, model, points):
        grid = model.grid
        mask = np.zeros(grid.shape, dtype=bool)
        if self.where:
            picks = [slice(None) for _ in grid.shape]
            for axis, value in self.where:
                lo, hi = grid.bounds[axis]
                nodes = grid.axes()[axis]
                index = int(np.argmin(abs(nodes - value)))
                if abs(nodes[index] - value) > 2e-12 * (hi - lo):
                    raise ValueError(f"condition {self.name!r} is off grid on axis {model.coordinate_names[axis]!r}")
                picks[axis] = index
            mask[tuple(picks)] = True
        else:
            for axis, periodic in enumerate(grid.periodic):
                if not periodic:
                    face = [slice(None) for _ in grid.shape]
                    face[axis] = [0, -1]
                    mask[tuple(face)] = True
        if not np.any(mask):
            raise ValueError(f"condition {self.name!r} has no physical boundary on this grid")
        weights = np.tile(mask.reshape(-1), len(points) // grid.rows)
        normals = None
        if self.normal is not None:
            normals = np.zeros_like(points)
            axis, sign = self.normal
            normals[:, axis] = sign
        return Term(points, self.equations, self.weight, self.name, normals=normals, loss=self.loss,
                    sample_weights=weights)


def _condition(value, index, axes, bounds, periodic, fields, coefficients):
    raw = value._spec() if isinstance(value, Condition) else _mapping(value, "Fourier condition")
    _known_keys(raw, ("residual", "name", "weight", "loss", "at", "boundary"), "Fourier condition")
    at = "at" in raw
    if at == (raw.get("boundary") is True) or ("boundary" in raw and raw["boundary"] is not True):
        raise ValueError("a Fourier condition needs one grid slice or boundary=True")
    name = raw.get("name", f"condition_{index + 1}")
    weight = _number(raw.get("weight", 10.), "condition weight")
    if not isinstance(name, str) or not name or weight <= 0:
        raise ValueError("a condition needs a name and a positive weight")
    where = _positions(raw["at"], axes, bounds) if at else ()
    normal = None
    if len(where) == 1:
        (axis, x), = where
        lo, hi = bounds[axis]
        if not periodic[axis] and x in (lo, hi):
            normal = (axis, -1 if x == lo else 1)
    equations = _expressions(raw.get("residual"), name, axes, fields, coefficients=coefficients,
                             normals=normal is not None)
    loss = _loss_name(raw.get("loss", "mse"))
    if isinstance(loss, Loss):
        raise ValueError("Fourier face conditions need a built-in pointwise loss with mask support")
    return _GridCondition(name, equations, weight, loss, where, normal)


class FourierSolver:
    """Compose physics and observations for a Fourier operator on a Cartesian grid."""

    def __init__(self, coordinates: Mapping[str, Sequence[float]], input_fields: Sequence[str],
                 equations: Residual | None = None, *, fields: Sequence[str] = ("u",),
                 conditions: Sequence[Condition | Mapping] = (), hard_constraints: Mapping | None = None,
                 coefficients: Mapping[str, float] | None = None, modes: int | Sequence[int] = 3,
                 width: int = 16, layers: int = 2, periodic: bool | Sequence[bool] = False,
                 positional_encoding: bool = True, activation: ActivationSpec = "tanh",
                 decoder_width: int | None = None, differentiation: FourierDifferentiation = "grid",
                 equation_weight: float = 1., observation_weight: float = 1.,
                 loss: str | Loss = "mse", observation_loss: str | Loss = "mse", training: Mapping | None = None):
        coordinates = _mapping(coordinates, "coordinates")
        axes = tuple(coordinates)
        if not axes or any(not _name(name) for name in axes):
            raise ValueError("coordinates needs at least one valid axis name")
        bounds = _real_grid_array(tuple(coordinates.values()), "coordinate bounds")
        if bounds.shape != (len(axes), 2) or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("coordinate bounds must be increasing pairs")
        bounds = tuple(tuple(map(float, row)) for row in bounds)
        self.coordinates = dict(zip(axes, bounds))
        self.input_fields = FourierOperator._names(input_fields, "input_fields")
        self.fields = FourierOperator._names(fields, "fields")
        self.coefficients = {} if coefficients is None else {name: _number(value, f"coefficient {name!r}")
                             for name, value in _mapping(coefficients, "coefficients").items()}
        names = (*axes, *self.fields, *self.input_fields, *self.coefficients)
        if any(not _name(name) for name in names) or len(set(names)) != len(names):
            raise ValueError("coordinates, fields and coefficients need distinct valid names")
        self.periodic = (periodic,) * len(axes) if type(periodic) is bool else tuple(periodic)
        if len(self.periodic) != len(axes) or any(type(flag) is not bool for flag in self.periodic):
            raise ValueError("periodic needs one boolean or a boolean for each axis")
        variables = (*self.fields, *self.input_fields)
        self.equations = (() if equations is None else
                          _expressions(equations, "equations", axes, variables, coefficients=self.coefficients))
        self.conditions = tuple(_condition(row, index, axes, bounds, self.periodic, variables, self.coefficients)
                                for index, row in enumerate(conditions))
        self.constraints = (() if hard_constraints is None else _hard_constraints(hard_constraints, axes, self.fields))
        self.modes, self.width, self.layers = modes, width, layers
        self.activation = activation
        self.positional_encoding = positional_encoding
        self.decoder_width, self.differentiation = decoder_width, differentiation
        self.equation_weight = _number(equation_weight, "equation_weight")
        self.observation_weight = _number(observation_weight, "observation_weight")
        if self.equation_weight <= 0 or self.observation_weight <= 0:
            raise ValueError("equation_weight and observation_weight must be positive")
        self.loss = _loss_name(loss)
        self.observation_loss = _loss_name(observation_loss)
        self.training = {} if training is None else dict(_mapping(training, "training"))
        _known_keys(self.training, _FIT_OPTIONS, "Fourier training")
        _settings(self.training)

    def fit(self, train: FourierData | GridInputs, steps: int | None = None, *,
            observations: Mapping[str, ArrayLike] | None = None,
            observation_weights: Mapping[str, ArrayLike] | None = None,
            interior_weights: ArrayLike | None = None, validation: FourierData | None = None,
            resume: str | Path | None = None, devices: Sequence[int] | None = None,
            repeats: int | None = None, workers: int | None = None,
            seeds: Sequence[int] | None = None, executor: str | None = None, stop_on_target: bool | None = None,
            **overrides) -> FourierSolution | RepeatResult:
        """Fit one or more seeds, optionally sharing each fit across local XLA devices."""
        if isinstance(train, FourierData):
            if observations is not None or observation_weights is not None:
                raise ValueError("supply observations either in FourierData or to fit")
        else:
            train = FourierData(train, observations, observation_weights)
        if validation is not None and not isinstance(validation, FourierData):
            raise ValueError("validation must be a FourierData with held-out input functions")
        options = {**overrides, **{name: value for name, value in
                   (("devices", devices), ("repeats", repeats), ("workers", workers), ("seeds", seeds), ("executor", executor),
                    ("steps", steps), ("stop_on_target", stop_on_target)) if value is not None}}
        _known_keys(options, _FIT_OPTIONS, "Fourier training")
        cfg = _fit_settings(self.training, options, resume)
        if cfg["accuracy_target"] is not None and (validation is None or validation.observations is None):
            raise ValueError("accuracy_target needs held-out output observations")
        if not self.equations and not self.conditions and train.observations is None:
            raise ValueError("Fourier training needs equations, conditions, or observations")
        request = self, train, interior_weights, validation
        count = cfg["repeats"] or (len(cfg["seeds"]) if cfg["seeds"] is not None else 1)
        chosen = repeat_seeds(count, cfg["seed"], cfg["seeds"])
        if count > 1:
            return run_repeats(request, cfg, resume, chosen, solve_one=_fit_one)
        return _fit_one(request, {**cfg, "seed": chosen[0]}, resume)


def _held_out(model, validation, target):
    empty = {"samples": 0, "grid_shape": None, "relative_l2_error": None, "absolute_field_rms": None,
             "target": target, "target_met": None, "fields": {}}
    if validation is None:
        return empty
    packed, grid = model._pack_inputs(validation.inputs)
    columns = _named_columns(validation, model.fields, packed.shape[:-1])
    if not columns:
        raise ValueError("validation needs one or more held-out output fields")
    prediction = model.predict_grid(packed)
    stats = {}
    squared = magnitude = 0.
    for name, expected, weights in columns:
        estimate = prediction[..., model.fields.index(name)].astype("float64")
        expected = expected.astype("float64")
        difference = estimate - expected
        weights = normalized_weights(weights.reshape(-1), expected.size).reshape(expected.shape) if weights is not None else (
            1 / expected.size)
        error = float(np.sum(difference * difference * weights))
        norm = float(np.sum(expected * expected * weights))
        stats[name] = {"absolute_field_rms": math.sqrt(error), "relative_l2_error": math.sqrt(error / norm) if norm else None}
        squared += error
        magnitude += norm
    relative = math.sqrt(squared / magnitude) if magnitude else None
    if target is not None and relative is None:
        raise ValueError("a relative accuracy target needs a nonzero held-out reference")
    return {"samples": len(packed), "grid_shape": grid.shape, "relative_l2_error": relative,
            "absolute_field_rms": math.sqrt(squared / len(columns)), "target": target,
            "target_met": None if target is None else relative <= target, "fields": stats}


def _fit_one(request, cfg, resume):
    solver, train, interior_weights, validation = request
    raw = train.inputs
    if isinstance(raw, Mapping):
        if raw.keys() != set(solver.input_fields):
            raise ValueError(f"grid inputs need exactly the fields {solver.input_fields}")
        shape = np.shape(next(iter(raw.values())))[1:]
    else:
        shape = np.shape(raw)[1:-1]
    start = perf_counter()
    model = FourierOperator(solver.coordinates, shape, solver.input_fields, solver.fields, modes=solver.modes,
                            width=solver.width, layers=solver.layers, periodic=solver.periodic,
                            positional_encoding=solver.positional_encoding, activation=solver.activation,
                            decoder_width=solver.decoder_width, differentiation=solver.differentiation,
                            device=cfg["device"], dtype=cfg["dtype"],
                            seed=cfg["seed"], coefficients=solver.coefficients, hard_constraints=solver.constraints,
                            parameters=None if resume is None else _LAYOUT_ONLY)
    packed, grid = model._pack_inputs(raw)
    points = model._grid_cloud(packed, grid)
    terms = []
    if solver.equations:
        weights = None if interior_weights is None else _grid_weights(
            interior_weights, packed.shape[:-1], "interior_weights").reshape(-1)
        terms.append(Term(points, solver.equations, solver.equation_weight, "physics", loss=solver.loss,
                          sample_weights=weights))
    elif interior_weights is not None:
        raise ValueError("interior_weights needs equations")
    terms.extend(condition.term(model, points) for condition in solver.conditions)
    for name, targets, weights in _named_columns(train, model.fields, packed.shape[:-1]):
        residual = field(model.fields.index(name)) - targets.reshape(-1)
        terms.append(Term(points, residual, solver.observation_weight, f"observations:{name}",
                          loss=solver.observation_loss, sample_weights=None if weights is None else weights.reshape(-1)))
    if resume is None:
        trainer = Trainer(model, terms, compile=cfg["compile"], optimizer=cfg["optimizer"], lr=cfg["lr"],
                          history_size=cfg["history_size"], line_search=cfg["line_search"],
                          lr_schedule=cfg["lr_schedule"], devices=cfg["devices"])
    else:
        trainer = Trainer.load(resume, terms, device=cfg["device"], dtype=cfg["dtype"], compile=cfg["compile"],
                               devices=cfg["devices"])
        if not isinstance(trainer.model, FourierOperator) or trainer.model._architecture() != model._architecture():
            raise ValueError("checkpoint Fourier architecture differs from the requested architecture")
        if trainer.optimizer != cfg["optimizer"] or trainer.history_size != cfg["history_size"]:
            raise ValueError("checkpoint optimizer settings differ from the problem")
        if trainer._checkpoint_context is not None and trainer._checkpoint_context.get("seed") != cfg["seed"]:
            raise ValueError("checkpoint seed differs from the requested seed")
        if cfg["lr"] is not None:
            trainer.lr = cfg["lr"]
        if cfg["line_search"] is not None and trainer.line_search != cfg["line_search"]:
            raise ValueError("checkpoint line_search differs from the requested line search")
        model = trainer.model
        if cfg["lr_schedule"] is not None:
            trainer.lr_schedule = cfg["lr_schedule"]
    trainer._checkpoint_context = {"seed": cfg["seed"]}
    initial = trainer.loss()
    initial_iteration = trainer.iteration
    target = (_FitTarget(lambda: _held_out(model, validation, cfg["accuracy_target"]))
              if cfg["stop_on_target"] else None)
    setup = perf_counter() - start
    history = trainer.fit(cfg["steps"], record_every=cfg["record_every"], callback=target)
    fit_time = perf_counter() - start - setup
    final = trainer.loss()
    validation_report = target.result if target is not None else _held_out(model, validation, cfg["accuracy_target"])
    report = {"version": 1, "status": "completed", "device": model.backend.device, "dtype": model.backend.dtype_name,
              "compile": trainer.compiled, "seed": cfg["seed"], **trainer._optimizer_report(),
              "coordinate_order": model.coordinate_names, "input_fields": model.input_fields, "fields": model.fields,
              "differentiation": model.differentiation, "decoder_width": model.decoder_width,
              "grid_shape": model.grid.shape, "samples": len(packed), "coefficients": model.coefficients,
              "steps": trainer.iteration, "initial_training_loss": initial, "final_training_loss": final,
              "validation": validation_report, "time_seconds": {"prepare": setup, "fit": fit_time,
                                                                 "total": perf_counter() - start}}
    if target is not None:
        report.update(target.summary(cfg["steps"], trainer.iteration - initial_iteration))
    report["iterations"] = trainer.iteration
    if resume is not None:
        report.update(initialization="checkpoint", resumed_from_iteration=initial_iteration)
    if trainer.devices is not None:
        report["devices"] = list(trainer.devices)
    return FourierSolution(model, report, tuple(history), trainer)


def fourier_operator_solver(coordinates: Mapping[str, Sequence[float]], input_fields: Sequence[str],
                            equations: Residual | None = None, **options) -> FourierSolver:
    """Create a Fourier operator for learned mappings between functions on a regular grid."""
    return FourierSolver(coordinates, input_fields, equations, **options)
