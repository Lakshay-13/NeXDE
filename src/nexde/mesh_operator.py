"""Fit mesh graph operators with nodal observations and differential equations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from ._mesh_equivariance import MeshEquivariance, _MeshEquivariance, _mesh_positional_encoding
from ._mesh_spectral import _temporal_modes
from .expression import EquationGraph, field
from .formulation import Residual
from .losses import Loss, normalized_weights
from .mesh import MeshData, _real_array
from .problem import (_expressions, _fit_settings, _hard_constraints, _known_keys, _loss_name, _mapping, _name,
                      _number, _settings)
from .repeats import RepeatResult, repeat_seeds, run_repeats
from .solver import FourierOperator, MeshOperator, Term, Trainer, _FitTarget, _LAYOUT_ONLY, residual_values


_FIT_OPTIONS = ("steps", "device", "devices", "dtype", "compile", "seed", "lr", "lr_schedule", "optimizer",
                "history_size", "line_search", "record_every",
                "repeats", "workers", "seeds", "executor", "accuracy_target", "stop_on_target")


@dataclass(frozen=True)
class MeshCondition:
    """Apply a residual on exterior facets or all vertices, optionally at a time endpoint."""

    residual: Residual
    boundary: str | None = "boundary"
    name: str | None = None
    weight: float = 10.
    loss: str = "mse"
    time: str | None = None

    @classmethod
    def initial(cls, residual: Residual, *, boundary: str | None = None, **options) -> "MeshCondition":
        """Apply an equation on the first frame of each trajectory."""
        return cls(residual, boundary, time="initial", **options)

    @classmethod
    def final(cls, residual: Residual, *, boundary: str | None = None, **options) -> "MeshCondition":
        """Apply an equation on the last frame of each trajectory."""
        return cls(residual, boundary, time="final", **options)


@dataclass(frozen=True)
class MeshSolution:
    """A trained graph operator, with its optimizer and held-out nodal errors."""

    model: MeshOperator
    report: dict
    history: tuple
    trainer: Trainer

    def predict(self, data: MeshData | Sequence[MeshData]) -> np.ndarray | tuple[np.ndarray, ...]:
        return self.model.predict(data)

    __call__ = predict

    def residual_map(self, data: MeshData | Sequence[MeshData]) -> np.ndarray | tuple[np.ndarray, ...]:
        """Return signed physics residuals at each mesh vertex, preserving the trajectory layout."""
        term = self.trainer.terms[0]
        if term.name != "physics":
            raise ValueError("a residual map needs physics equations")
        batch = self.model.training_points(data)
        values = batch.unpack(np.column_stack(residual_values(self.model, batch, term.residual)))
        return values[0] if isinstance(data, MeshData) else values

    def save(self, path: str | Path) -> None:
        self.trainer.save(path)


def _vector(raw, size, label):
    values = _real_array(raw, label)
    if values.shape != (size,):
        raise ValueError(f"{label} needs one value per vertex")
    return values


def _mass_weights(mass, given, label):
    if given is None:
        return mass
    weights = _vector(given, len(mass), label).astype(float)
    if np.any(weights < 0):
        raise ValueError(f"{label} must be nonnegative")
    if np.any(weights > 0):
        return normalized_weights(mass * (weights / weights.max()))
    return weights


def _boundary_data(data, name, with_normals):
    mesh = data.mesh
    facets, areas = mesh.boundary_facets, mesh.boundary_areas
    if name != "boundary":
        tags = _mapping(data.boundary_tags, "boundary_tags") if data.boundary_tags is not None else {}
        if name not in tags:
            raise ValueError(f"mesh has no exterior facet tag {name!r}")
        indices = np.asarray(tags[name])
        if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
                or np.any(indices < 0) or np.any(indices >= len(facets)) or len(np.unique(indices)) != len(indices)):
            raise ValueError(f"boundary tag {name!r} needs distinct exterior facet indices in range")
        facets, areas = facets[indices], areas[indices]
        face_normals = mesh.boundary_normals[indices] if with_normals else None
    else:
        face_normals = mesh.boundary_normals if with_normals else None
    weights = np.zeros(len(mesh.vertices))
    scaled = areas / areas.max()
    np.add.at(weights, facets, scaled[:, None])
    if with_normals:
        normals = np.zeros_like(mesh.vertices)
        np.add.at(normals, facets, (scaled[:, None]*face_normals)[:, None, :])
        active = weights > 0
        lengths = np.linalg.norm(normals[active], axis=1)
        if np.any(lengths <= weights[active]*1e-12):
            raise ValueError(f"boundary tag {name!r} has a vertex with no unique averaged outward direction")
        normals[active] /= lengths[:, None]
        normals[~active, 0] = 1.
    else:
        normals = None
    return normalized_weights(weights), normals, areas


def _condition(value, index, axes, variables, coefficients, *, timed):
    if isinstance(value, Mapping):
        value = MeshCondition(**value)
    if not isinstance(value, MeshCondition):
        raise ValueError("mesh conditions must be MeshCondition objects or mappings")
    tag = value.boundary
    name = f"condition_{index+1}" if value.name is None else value.name
    weight = _number(value.weight, f"condition {name!r} weight")
    if (tag is not None and (not isinstance(tag, str) or not tag) or not isinstance(name, str) or not name
            or weight <= 0):
        raise ValueError("a mesh condition needs a name, an optional boundary label, and positive weight")
    if value.time is not None and (not timed or value.time not in ("initial", "final")):
        raise ValueError("a mesh time condition needs a declared time axis and time='initial' or 'final'")
    loss = _loss_name(value.loss)
    if isinstance(loss, Loss):
        raise ValueError("a mesh boundary condition needs a built-in pointwise loss for its facet weights")
    equations = _expressions(value.residual, f"mesh condition {name!r}", axes, variables,
                             normals=True, coefficients=coefficients)
    normals = any(node.op == "normal" for eq in equations for node, _ in EquationGraph(eq).nodes)
    if normals and tag is None:
        raise ValueError("mesh normal derivatives need an exterior boundary condition")
    return name, tag, equations, weight, loss, normals, value.time


def _condition_data(batch, tag, normals, time):
    if time is not None:
        scales = np.zeros(len(batch.data))
        for series in batch.timelines:
            scales[series.start if time == "initial" else series.stop-1] = 1.
    else:
        scales = batch.frame_weights if tag is None else None
    pieces, cached = [], {}
    if tag is None:
        pieces = [(mass, None, None) for mass in batch.masses]
    else:
        for entry in batch.data:
            key = id(entry.mesh), id(entry.boundary_tags)
            if key not in cached:
                cached[key] = _boundary_data(entry, tag, normals)
            pieces.append(cached[key])
        if time is None:
            scales = batch.integration_weights([areas for _, _, areas in pieces])
    if scales is None:
        return [(weights, directions) for weights, directions, _ in pieces]
    return [(weights * scale, directions) for scale, (weights, directions, _) in zip(scales, pieces)]


def _observations(data, masses, fields, frame_weights=None):
    parsed = []
    for sample, entry in enumerate(data):
        targets = _mapping(entry.observations, "observations") if entry.observations is not None else {}
        weights = _mapping(entry.observation_weights, "observation_weights") if entry.observation_weights is not None else {}
        if targets.keys() - set(fields) or weights.keys() - targets.keys():
            raise ValueError(f"mesh {sample} observations must name output fields and weights require corresponding values")
        parsed.append((targets, weights))
    for name in fields:
        if not any(name in targets for targets, _ in parsed):
            continue
        values, weights = [], []
        for (targets, masks), mass in zip(parsed, masses):
            if name in targets:
                values.append(_vector(targets[name], len(mass), f"observations for {name!r}"))
                weights.append(_mass_weights(mass, masks.get(name), f"observation weights for {name!r}"))
            else:
                values.append(np.zeros(len(mass)))
                weights.append(np.zeros(len(mass)))
        if frame_weights is not None:
            weights = [weight * scale for weight, scale in zip(weights, frame_weights)]
        yield name, np.concatenate(values), normalized_weights(np.concatenate(weights))


def _held_out(model, data, target):
    if data is None:
        return {"meshes": 0, "mesh_vertex_counts": (), "fields": {}, "relative_l2_error": None,
                "absolute_field_rms": None, "target_met": None, "target": target}
    batch = model.training_points(data)
    reference = tuple(_observations(batch.data, batch.masses, model.fields, batch.frame_weights))
    if not reference:
        raise ValueError("mesh validation needs held-out observations")
    prediction = np.concatenate([value.reshape(-1, model.output_dimensions) for value in model.predict(batch)])
    if not np.isfinite(prediction).all():
        raise FloatingPointError("mesh prediction contains nonfinite values")
    errors, magnitudes, info = [], [], {}
    for name, expected, weights in reference:
        actual = prediction[:, model.fields.index(name)].astype(float)
        error = float(weights @ (actual-expected)**2)
        magnitude = float(weights @ expected.astype(float)**2)
        errors.append(error)
        magnitudes.append(magnitude)
        info[name] = {"absolute_field_rms": math.sqrt(error),
                      "relative_l2_error": math.sqrt(error/magnitude) if magnitude else None}
    magnitude = sum(magnitudes)
    relative = math.sqrt(sum(errors)/magnitude) if magnitude else None
    if target is not None and relative is None:
        raise ValueError("a relative accuracy target needs a nonzero held-out reference")
    return {"meshes": len(batch.vertex_counts), "mesh_vertex_counts": batch.vertex_counts, "fields": info,
            "relative_l2_error": relative, "absolute_field_rms": math.sqrt(sum(errors)/len(errors)),
            "target_met": None if target is None else relative <= target, "target": target}


class MeshSolver:
    """Compose a physics-informed operator for batches of unstructured meshes."""

    def __init__(self, coordinates: Sequence[str], input_fields: Sequence[str], equations: Residual | None = None, *,
                 fields: Sequence[str] = ("u",), conditions: Sequence[MeshCondition | Mapping] = (),
                 hard_constraints: Mapping | None = None, coefficients: Mapping[str, float] | None = None,
                 width: int = 32, layers: int = 2, activation: str = "tanh", positional_encoding: bool | None = None,
                 graph_levels: int = 1, equivariance: MeshEquivariance | None = None, time_axis: str | None = None,
                 temporal_modes: int = 0, stencil_degree: int | None = None, stencil_rings: int = 4, equation_weight: float = 1.,
                 observation_weight: float = 1., loss: str | Loss = "mse",
                 observation_loss: str | Loss = "mse", training: Mapping | None = None):
        self.coordinates = FourierOperator._names(coordinates, "coordinates")
        if len(self.coordinates) not in (2, 3):
            raise ValueError("a mesh operator needs two triangle or three tetrahedron coordinates")
        self.axes = self.coordinates if time_axis is None else (*self.coordinates, time_axis)
        self.input_fields = () if isinstance(input_fields, (tuple, list)) and not input_fields else (
            FourierOperator._names(input_fields, "input fields"))
        self.fields = FourierOperator._names(fields, "fields")
        self.coefficients = {} if coefficients is None else {name: _number(value, f"coefficient {name!r}")
                            for name, value in _mapping(coefficients, "coefficients").items()}
        variables = (*self.fields, *self.input_fields)
        names = (*self.axes, *variables, *self.coefficients)
        if any(not _name(name) for name in names) or len(set(names)) != len(names):
            raise ValueError("coordinates, fields and coefficients need distinct valid names")
        self.equations = (() if equations is None else _expressions(
            equations, "mesh equations", self.axes, variables, coefficients=self.coefficients))
        parsed_conditions = tuple(_condition(value, index, self.axes, variables, self.coefficients,
                                             timed=time_axis is not None)
                                  for index, value in enumerate(conditions))
        self.conditions = tuple(record[:-1] for record in parsed_conditions)
        self._condition_times = tuple(record[-1] for record in parsed_conditions)
        self.constraints = (() if hard_constraints is None else
                            _hard_constraints(hard_constraints, self.axes, self.fields))
        layout = _MeshEquivariance.parse(equivariance, self.input_fields, self.fields, len(self.coordinates))
        self.architecture = {"width": width, "layers": layers, "activation": activation,
                             "graph_levels": graph_levels, "equivariance": None if layout is None else
                             layout.spec(self.input_fields, self.fields),
                             "positional_encoding": _mesh_positional_encoding(positional_encoding, layout),
                             "stencil_degree": stencil_degree, "time_axis": time_axis,
                             "stencil_rings": stencil_rings, "temporal_modes": _temporal_modes(temporal_modes, time_axis)}
        self.equation_weight = _number(equation_weight, "equation_weight")
        self.observation_weight = _number(observation_weight, "observation_weight")
        if self.equation_weight <= 0 or self.observation_weight <= 0:
            raise ValueError("equation_weight and observation_weight must be positive")
        self.loss, self.observation_loss = _loss_name(loss), _loss_name(observation_loss)
        self.training = {} if training is None else dict(_mapping(training, "training"))
        _known_keys(self.training, _FIT_OPTIONS, "mesh operator training")
        _settings(self.training)

    def fit(self, train: MeshData | Sequence[MeshData], steps: int | None = None, *,
            validation: MeshData | Sequence[MeshData] | None = None, resume: str | Path | None = None,
            devices: Sequence[int] | None = None, repeats: int | None = None,
            workers: int | None = None, seeds: Sequence[int] | None = None,
            executor: str | None = None, stop_on_target: bool | None = None, **overrides) -> MeshSolution | RepeatResult:
        """Fit complete training meshes, optionally sharing the work across local XLA devices."""
        options = {**overrides, **{name: value for name, value in
                    (("steps", steps), ("devices", devices), ("repeats", repeats), ("workers", workers), ("seeds", seeds),
                     ("executor", executor), ("stop_on_target", stop_on_target)) if value is not None}}
        _known_keys(options, _FIT_OPTIONS, "mesh operator training")
        cfg = _fit_settings(self.training, options, resume)
        if cfg["accuracy_target"] is not None and validation is None:
            raise ValueError("accuracy_target needs held-out mesh observations")
        count = cfg["repeats"] or (len(cfg["seeds"]) if cfg["seeds"] is not None else 1)
        chosen = repeat_seeds(count, cfg["seed"], cfg["seeds"])
        request = self, train, validation
        if count > 1:
            return run_repeats(request, cfg, resume, chosen, solve_one=_fit_one)
        return _fit_one(request, {**cfg, "seed": chosen[0]}, resume)


def _mesh_terms(solver, model, batch):
    frame_weights = batch.frame_weights
    terms = []
    if solver.equations:
        if isinstance(solver.loss, Loss):
            if any(entry.physics_weights is not None for entry in batch.data):
                raise ValueError("physics_weights for a custom loss must be applied in its value_and_gradient callable")
            weights = None
        else:
            pieces = [_mass_weights(mass, entry.physics_weights, "physics_weights")
                      for entry, mass in zip(batch.data, batch.masses)]
            weights = np.concatenate(pieces if frame_weights is None else
                                     [w * scale for w, scale in zip(pieces, frame_weights)])
        terms.append(Term(batch, solver.equations, solver.equation_weight, "physics", loss=solver.loss,
                          sample_weights=weights))
    elif any(entry.physics_weights is not None for entry in batch.data):
        raise ValueError("physics_weights requires mesh equations")
    for (name, tag, equations, weight, loss, with_normals), time in zip(solver.conditions, solver._condition_times):
        pieces = _condition_data(batch, tag, with_normals, time)
        weights = np.concatenate([piece[0] for piece in pieces])
        normals = None
        if with_normals:
            spatial = np.concatenate([piece[1] for piece in pieces])
            normals = np.pad(spatial, ((0, 0), (0, model.input_dimensions - model.spatial_dimensions)))
        terms.append(Term(batch, equations, weight, name, normals=normals, loss=loss, sample_weights=weights))
    for name, observations, weights in _observations(batch.data, batch.masses, model.fields, frame_weights):
        residual = field(model.fields.index(name)) - observations
        if isinstance(solver.observation_loss, Loss):
            if any(name not in (entry.observations or {}) or name in (entry.observation_weights or {})
                   for entry in batch.data):
                raise ValueError("a custom observation loss needs complete, unweighted data for each field")
            weights = None
        terms.append(Term(batch, residual, solver.observation_weight, f"observations:{name}",
                          loss=solver.observation_loss, sample_weights=weights))
    if not terms:
        raise ValueError("mesh training needs equations, conditions, or observations")
    return tuple(terms)


def _fit_one(request, cfg, resume):
    solver, train, validation = request
    start = perf_counter()
    model = MeshOperator(solver.coordinates, solver.input_fields, solver.fields, **solver.architecture,
                         coefficients=solver.coefficients, hard_constraints=solver.constraints,
                         device=cfg["device"], dtype=cfg["dtype"], seed=cfg["seed"],
                         parameters=None if resume is None else _LAYOUT_ONLY)
    batch = model.training_points(train)
    terms = _mesh_terms(solver, model, batch)
    if resume is None:
        trainer = Trainer(model, terms, compile=cfg["compile"], optimizer=cfg["optimizer"], lr=cfg["lr"],
                          history_size=cfg["history_size"], line_search=cfg["line_search"],
                          lr_schedule=cfg["lr_schedule"], devices=cfg["devices"])
    else:
        trainer = Trainer.load(resume, terms, device=cfg["device"], dtype=cfg["dtype"], compile=cfg["compile"],
                               devices=cfg["devices"])
        if not isinstance(trainer.model, MeshOperator) or trainer.model._architecture() != model._architecture():
            raise ValueError("checkpoint mesh architecture differs from the requested architecture")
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
    target = None
    if cfg["stop_on_target"]:
        held_out = model.training_points(validation)
        target = _FitTarget(lambda: _held_out(model, held_out, cfg["accuracy_target"]))
    setup = perf_counter() - start
    history = trainer.fit(cfg["steps"], record_every=cfg["record_every"], callback=target)
    fit_time = perf_counter() - start - setup
    final = trainer.loss()
    validated = target.result if target is not None else _held_out(model, validation, cfg["accuracy_target"])
    report = {"version": 1, "status": "completed", "device": model.backend.device, "dtype": model.backend.dtype_name,
              "compile": trainer.compiled, "seed": cfg["seed"], **trainer._optimizer_report(),
              "coordinate_order": model.coordinate_names, "input_fields": model.input_fields, "fields": model.fields,
              "mesh_vertex_counts": batch.vertex_counts, "coefficients": model.coefficients,
              "steps": trainer.iteration, "initial_training_loss": initial, "final_training_loss": final,
              "validation": validated, "time_seconds": {"prepare": setup, "fit": fit_time,
                                                        "total": perf_counter()-start}}
    report["iterations"] = trainer.iteration
    if resume is not None:
        report.update(initialization="checkpoint", resumed_from_iteration=initial_iteration)
    if trainer.devices is not None:
        report["devices"] = list(trainer.devices)
    if target is not None:
        report.update(target.summary(cfg["steps"], trainer.iteration - initial_iteration))
    if model.graph_levels > 1:
        report["graph_levels"] = model.graph_levels
    if model._equivariance is not None:
        report["equivariance"] = model.equivariance
    if batch.timelines:
        report["mesh_time_counts"] = tuple(len(series.times) for series in batch.timelines)
    if model.temporal_modes:
        report["temporal_modes"] = model.temporal_modes
    if batch.moving:
        report["moving_meshes"] = sum(series.moving for series in batch.timelines)
    return MeshSolution(model, report, tuple(history), trainer)


def mesh_operator_solver(coordinates: Sequence[str], input_fields: Sequence[str],
                         equations: Residual | None = None, **options) -> MeshSolver:
    """Create a physics-informed neural operator for variable simplex mesh batches."""
    return MeshSolver(coordinates, input_fields, equations, **options)
