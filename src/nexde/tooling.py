"""JSON-compatible problem discovery and fit/predict for Python and tool clients."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike

from ._activation import ACTIVATION_NAMES, ADAPTIVE_ACTIVATIONS
from ._hamiltonian import MIN_MASS_WARMUP
from ._lbfgs import LINE_SEARCHES
from ._version import __version__
from .backend import DEVICE_CHOICES
from .fourier import FourierData, FourierSolver
from .mesh import MeshData, SimplexMesh
from .mesh_operator import MeshSolver
from .prediction import _bind_prediction, _binding
from .posterior import POSTERIOR_METHODS, sample_posterior
from .problem import EXAMPLES, Problem, _cloud, problem_schema, solve
from .repeats import EXECUTORS, RepeatResult
from .sampling import GENERATOR_KINDS
from .solver import OPTIMIZERS


def capabilities() -> dict:
    """List available entry points without loading an optional device runtime."""
    return {"name": "nexde", "version": __version__, "problem_version": 1,
            "examples": list(EXAMPLES), "generators": list(GENERATOR_KINDS), "devices": DEVICE_CHOICES,
            "executors": list(EXECUTORS), "optimizers": list(OPTIMIZERS), "lbfgs_line_searches": list(LINE_SEARCHES),
            "data_parallel": {"python": "devices", "training": "devices", "cli": "--devices",
                              "backends": ["cpu-xla", "cuda-xla"], "optimizers": ["adam", "lbfgs"]},
            "activations": list(ACTIVATION_NAMES),
            "activation_expression": {"prefix": "expr:", "variable": "z", "example": "expression-activation"},
            "adaptive_activations": list(ADAPTIVE_ACTIVATIONS),
            "deeponet": {"python": "operator_solver", "adaptive_example": "adaptive-operator",
                         "adaptive_activation": {"trunk": "training.adaptive_activation",
                                                 "branches": "operator.branch_adaptive_activation"}},
            "python_builders": ["solver_1d", "solver_2d", "solver_nd", "bundle_solver", "operator_solver",
                                "fourier_operator_solver", "mesh_operator_solver", "multifidelity_solver", "dgm_solver", "sde_solver",
                                "fokker_planck_solver", "dae_solver"],
            "dae": {"python": "dae_solver", "problem_field": "dae", "example": "dae-index3",
                    "form": "semi-explicit first-order rates and scalar algebraic constraints"},
            "fourier_operator": {"cli": "fit-grid-predict", "mcp": "fit_grid_and_predict",
                                 "schema": "fit-grid-predict-schema", "differentiation": ["grid", "decoder"],
                                 "devices": "training.devices"},
            "mesh_operator": {"cli": "fit-mesh-predict", "mcp": "fit_mesh_and_predict",
                              "schema": "fit-mesh-predict-schema", "equivariance": "problem.equivariance",
                              "time_axis": "problem.time_axis", "moving_vertices": "frame_vertices",
                              "temporal_modes": "problem.temporal_modes", "devices": "training.devices"},
            "warm_start": {"python": "warm_start", "cli": "--warm-start"},
            "transfer": {"python": "transfer", "cli": "--transfer", "fit_and_predict": "transfer_from",
                         "method": "one-shot", "device": "cpu"},
            "checkpoint_info": {"python": "checkpoint_info", "cli": "checkpoint-info"},
            "diagnostics": {"python": ["residual_map", "error_bound", "residual_error_bound", "poisson_error_bound"],
                            "fit_and_predict": ["residuals", "error_bound"]},
            "stop_on_target": {"python": "stop_on_target", "training": "stop_on_target", "cli": "--stop-on-target"},
            "adaptive_quadrature": {"python": "AdaptiveQuadrature", "training": "adaptive_quadrature",
                                    "geometries": ["box", "ball", "ellipsoid", "concentric ellipsoidal shell",
                                                   "extrusion", "affine moving domain"],
                                    "example": "ellipsoid-poisson", "readout_example": "adaptive-readout",
                                    "moving_example": "moving-quadrature"},
            "tensor_residuals": {"python": ["tensor", "tensor_operation"]},
            "posterior": {"python": "sample_posterior", "cli": "sample-predict", "mcp": "sample_and_predict",
                          "methods": list(POSTERIOR_METHODS), "diagonal_mass_adaptation": "adapt_mass",
                          "dense_mass_adaptation": {"adapt_mass": "dense"},
                          "noise": ["standard_deviation", "row_covariance", "inverse_gamma"]}}


def fit_predict_schema() -> dict:
    """Describe the request shared by the CLI and MCP fit_and_predict tool."""
    problem = problem_schema()
    definitions = problem.pop("$defs")
    draft = problem.pop("$schema")
    nonnegative = {"type": "integer", "minimum": 0}
    positive = {"type": "integer", "minimum": 1}
    named = {"type": "object", "minProperties": 1, "additionalProperties": {"type": "number"}}
    number = {"type": "number"}
    vector = {"type": "array", "minItems": 1, "items": number}
    slope = {"type": "number", "minimum": 0}
    bounds = {"type": "object", "additionalProperties": False,
              "oneOf": [{"required": ["initial"]}, {"required": ["boundary"]}],
              "properties": {"initial": {"oneOf": [number, vector]},
                             "boundary": {**vector, "minItems": 2, "maxItems": 2},
                             "growth": number, "sampled": {"type": "boolean"},
                             "residual_lipschitz": {"oneOf": [slope, {**vector, "items": slope}]}}}
    return {"$schema": draft, "$defs": {**definitions, "problem": problem},
            "type": "object", "required": ["problem", "points"], "additionalProperties": False,
            "properties": {
                "problem": {"$ref": "#/$defs/problem"},
                "transfer_from": {"$ref": "#/$defs/problem"},
                "residuals": {"type": "boolean"}, "error_bound": bounds,
                "points": {"type": "array", "minItems": 1, "items": {"oneOf": [
                    {"type": "array", "minItems": 1, "items": {"type": "number"}}, named]}},
                "bind": named, "device": {"type": "string", "description": DEVICE_CHOICES},
                "devices": {"$ref": "#/$defs/localDevices"},
                "dtype": {"enum": ["float32", "float64"]},
                "steps": positive, "seed": nonnegative, "repeats": positive, "workers": positive,
                "seeds": {"type": "array", "minItems": 1, "uniqueItems": True, "items": nonnegative},
                "executor": {"enum": list(EXECUTORS)}}}


def _tool_queries(parsed, points, bind):
    axes = parsed.coordinates if bind is None else _binding(parsed.coordinates, bind)[0]
    if isinstance(points, (list, tuple)) and any(isinstance(row, Mapping) for row in points):
        if any(not isinstance(row, Mapping) or row.keys() != set(axes) for row in points):
            raise ValueError(f"named prediction rows must have exactly the coordinates {axes}")
        points = [[row[axis] for axis in axes] for row in points]
    return axes, _cloud(points, axes, "prediction points")


def fit_and_predict(problem: Problem | Mapping, points: ArrayLike | Sequence[Mapping[str, float]], *,
                    bind: Mapping[str, float] | None = None, device: str | None = None,
                    devices: Sequence[int] | None = None,
                    dtype: str | None = None, steps: int | None = None, seed: int | None = None,
                    repeats: int | None = None, workers: int | None = None, seeds: Sequence[int] | None = None,
                    executor: str | None = None, residuals: bool = False, error_bound: Mapping | None = None,
                    transfer_from: Mapping | None = None) -> dict:
    """Fit once or by seed and return JSON-compatible predictions and diagnostics."""
    parsed = problem if isinstance(problem, Problem) else Problem.from_dict(problem)
    axes, queries = _tool_queries(parsed, points, bind)
    overrides = {name: value for name, value in
                 (("device", device), ("dtype", dtype), ("steps", steps), ("seed", seed)) if value is not None}
    if type(residuals) is not bool or (error_bound is not None and not isinstance(error_bound, Mapping)):
        raise ValueError("residuals must be boolean and error_bound must be an options object")
    if transfer_from is not None:
        if not isinstance(transfer_from, Mapping):
            raise ValueError("transfer_from requires a problem description")
        source = solve(transfer_from)
        if isinstance(source, RepeatResult):
            raise ValueError("transfer_from requires one source fit")
        overrides["transfer"] = source
    solution = solve(parsed, repeats=repeats, workers=workers, seeds=seeds, executor=executor, devices=devices, **overrides)
    extra = {}
    if isinstance(solution, RepeatResult) and (residuals or error_bound is not None):
        raise ValueError("request one fitted seed at a time for pointwise diagnostics")
    if residuals:
        extra["residuals"] = solution.residual_map(queries, bind=bind).tolist()
    if error_bound is not None:
        extra["error_map"] = solution.error_bound(queries, bind=bind, **error_bound).to_dict()
    prediction = solution if bind is None else solution.bind(**bind)
    values = prediction.predict(queries)
    if not np.isfinite(values).all():
        raise FloatingPointError("prediction contains non-finite values")
    return {"version": 1, "status": "completed", "coordinate_order": list(axes), "fields": list(parsed.fields),
            "report": solution.report, "values": values.tolist(), **extra}


def fit_grid_predict_schema() -> dict:
    """Describe the shared Fourier operator request for Python, the CLI, and MCP."""
    definitions = problem_schema()["$defs"]
    shared_definitions = {name: definitions[name]
                          for name in ("activation", "activationSpec", "activationSchedule", "localDevices")}
    number = {"type": "number"}
    positive = {**number, "exclusiveMinimum": 0}
    count = {"type": "integer", "minimum": 1}
    index = {"type": "integer", "minimum": 0}
    boolean = {"type": "boolean"}
    name = {"type": "string", "minLength": 1}
    losses = {"enum": ["mse", "mae", "huber", "logcosh"]}
    array = {"$ref": "#/$defs/gridArray"}
    vector = {"type": "array", "minItems": 1}
    names = {**vector, "items": name, "uniqueItems": True}
    by_name = {"type": "object", "minProperties": 1, "additionalProperties": array}
    inputs = {"oneOf": [array, by_name],
              "description": "Packed (samples, *grid_shape, input_fields) or (samples, *grid_shape) for each named input"}
    residual = {"oneOf": [name, {**vector, "items": name}],
                "description": "Expressions may refer to output fields, input functions, coordinates and coefficients"}

    def record(properties, required=()):
        return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}

    training = record({"steps": count, "record_every": count, "device": {"type": "string", "description": DEVICE_CHOICES},
                       "dtype": {"enum": ["float32", "float64"]}, "compile": boolean, "seed": index, "lr": positive,
                       "devices": {"$ref": "#/$defs/localDevices"},
                       "lr_schedule": problem_schema()["properties"]["training"]["properties"]["lr_schedule"],
                       "optimizer": {"enum": ["adam", "lbfgs"]}, "history_size": count, "accuracy_target": positive,
                       "line_search": {"enum": [*LINE_SEARCHES, None]},
                       "stop_on_target": {**boolean, "default": False,
                                          "description": "Stop when the held-out fields reach accuracy_target"},
                       "repeats": count, "workers": count, "seeds": {**vector, "items": index, "uniqueItems": True},
                       "executor": {"enum": list(EXECUTORS)}})
    training["allOf"] = [{
        "if": {"required": ["line_search"], "properties": {"line_search": {"type": "string"}}},
        "then": {"required": ["optimizer"], "properties": {"optimizer": {"const": "lbfgs"}}},
    }]
    problem_training = {**training,
                        "if": {"required": ["stop_on_target"], "properties": {"stop_on_target": {"const": True}}},
                        "then": {"required": ["accuracy_target"]}}
    condition = record({"residual": residual, "name": name, "weight": positive, "loss": losses,
                        "at": {"type": "object", "minProperties": 1,
                               "additionalProperties": {"oneOf": [number, {"enum": ["low", "high"]}]}},
                        "boundary": {"const": True}}, ("residual",))
    condition["oneOf"] = [{"required": ["at"]}, {"required": ["boundary"]}]
    interval = {"type": "array", "minItems": 2, "maxItems": 2, "items": number}
    hard = record({"lift": {"oneOf": [number, name]}, "factor": {"oneOf": [number, name]}}, ("factor",))
    problem = record({
        "coordinates": {"type": "object", "minProperties": 1, "additionalProperties": interval},
        "input_fields": names, "fields": names, "equations": residual, "conditions": {"type": "array", "items": condition},
        "hard_constraints": {"type": "object", "additionalProperties": hard},
        "coefficients": {"type": "object", "additionalProperties": number},
        "modes": {"oneOf": [count, {**vector, "items": index, "contains": count}]}, "width": count, "layers": count,
        "periodic": {"oneOf": [boolean, {**vector, "items": boolean}]}, "positional_encoding": boolean,
        "activation": {"$ref": "#/$defs/activationSchedule"},
        "decoder_width": {"oneOf": [count, {"type": "null"}], "description": "Hidden width of the tanh decoder"},
        "differentiation": {"enum": ["grid", "decoder"], "default": "grid",
                            "description": "Differentiate decoded grid values or propagate latent partials through the decoder"},
        "equation_weight": positive, "observation_weight": positive, "loss": losses, "observation_loss": losses,
        "training": problem_training}, ("coordinates", "input_fields"))
    data = {"inputs": inputs, "observations": by_name, "observation_weights": by_name}
    train = record(data, ("inputs",))
    train["dependentRequired"] = {"observation_weights": ["observations"]}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$defs": {"gridArray": {**vector, "oneOf": [{"items": number}, {"items": array}]}, **shared_definitions},
            **record({"problem": problem, "train": train, "inputs": inputs, "interior_weights": array,
                      "validation": record(data, ("inputs", "observations")), "training": training},
                     ("problem", "train", "inputs"))}


def fit_grid_and_predict(problem: Mapping, train: Mapping, inputs: ArrayLike | Mapping[str, ArrayLike], *,
                         validation: Mapping | None = None, interior_weights: ArrayLike | None = None,
                         training: Mapping | None = None) -> dict:
    """Fit a Fourier operator and return JSON-compatible grid predictions and diagnostics."""
    builder = FourierSolver(**problem)
    validation = None if validation is None else FourierData(**validation)
    fit = builder.fit(FourierData(**train), validation=validation, interior_weights=interior_weights,
                      **({} if training is None else training))
    values = fit.predict(inputs)
    if not np.isfinite(values).all():
        raise FloatingPointError("Fourier operator predictions contain non-finite values")
    return {"version": 1, "status": "completed", "coordinate_order": list(builder.coordinates),
            "input_fields": list(builder.input_fields), "fields": list(builder.fields), "report": fit.report,
            "values": values.tolist()}


def fit_mesh_predict_schema() -> dict:
    """Describe the shared unstructured mesh operator request."""
    grid = fit_grid_predict_schema()
    grid_problem = grid["properties"]["problem"]["properties"]
    name = {"type": "string", "minLength": 1}
    index = {"type": "integer", "minimum": 0}
    number = {"type": "number"}
    nonnegative = {"type": "number", "minimum": 0}
    count = {"type": "integer", "minimum": 1}

    def vector(items, minimum=1, maximum=None):
        schema = {"type": "array", "items": items, "minItems": minimum}
        if maximum is not None:
            schema["maxItems"] = maximum
        return schema

    def record(properties, required):
        return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}

    def named(items):
        return {"type": "object", "additionalProperties": vector(items)}

    def snapshots(items):
        return {"oneOf": [vector(items), vector(vector(items))]}

    def named_values(items):
        return {"type": "object", "additionalProperties": snapshots(items)}

    inputs = vector(vector(number, 0))
    vertices = vector(vector(number, 2, 3))
    mesh = record({"vertices": vertices, "cells": vector(vector(index, 3, 4))},
                  ("vertices", "cells"))
    sample = record({"mesh": mesh, "inputs": {"oneOf": [inputs, vector(inputs), named_values(number)]},
                     "observations": named_values(number), "observation_weights": named_values(nonnegative),
                     "physics_weights": snapshots(nonnegative), "boundary_tags": named(index),
                     "times": {**vector(number), "description": "Strictly increasing sample times"},
                     "frame_vertices": {**vector(vertices),
                                        "description": "Physical vertex coordinates at each sample time"}},
                    ("mesh",))
    sample["dependentRequired"] = {"observation_weights": ["observations"], "frame_vertices": ["times"]}
    batch = {"oneOf": [sample, vector(sample)]}
    training = grid["properties"]["training"]
    problem_training = grid_problem["training"]
    condition = record({"residual": grid_problem["equations"], "name": name,
                        "boundary": {"oneOf": [name, {"type": "null"}]}, "time": {"enum": ["initial", "final", None]},
                        "weight": grid_problem["equation_weight"], "loss": grid_problem["loss"]}, ("residual",))
    problem = record({
        **{key: grid_problem[key] for key in ("equations", "fields", "hard_constraints", "coefficients", "width",
                                              "layers", "equation_weight", "observation_weight",
                                              "loss", "observation_loss")},
        "training": problem_training,
        "coordinates": {**vector(name, 2, 3), "uniqueItems": True},
        "time_axis": {"oneOf": [name, {"type": "null"}], "description": "Time coordinate appended after spatial axes"},
        "temporal_modes": {"type": "integer", "minimum": 0, "default": 0,
                           "description": "Positive Fourier modes to mix along each mesh trajectory"},
        "input_fields": {**vector(name, 0), "uniqueItems": True}, "conditions": vector(condition, 0),
        "activation": {"$ref": "#/$defs/activationSpec"},
        "positional_encoding": {"type": ["boolean", "null"],
                                "description": "Defaults to mesh coordinates for standard operators"},
        "graph_levels": {**count, "default": 1, "description": "Maximum number of mesh graph resolutions"},
        "equivariance": {"oneOf": [record({key: vector({**vector(name, 2, 3), "uniqueItems": True}, 0)
                                          for key in ("vector_inputs", "vector_outputs")}, ()), {"type": "null"}],
                         "description": "Enable rigid-motion symmetry and declare vector fields in coordinate order"},
        "stencil_degree": {"oneOf": [count, {"type": "null"}]}, "stencil_rings": count,
    }, ("coordinates", "input_fields"))
    definitions = {name: grid["$defs"][name] for name in ("activation", "activationSpec", "localDevices")}
    return {"$schema": grid["$schema"], "$defs": definitions,
            **record({"problem": problem, "train": batch, "inputs": batch,
                      "validation": batch, "training": training}, ("problem", "train", "inputs"))}


def _mesh_request(data):
    if isinstance(data, (tuple, list)) and data:
        return tuple(_mesh_request_sample(item) for item in data)
    return _mesh_request_sample(data)


def _mesh_request_sample(data):
    if isinstance(data, MeshData):
        return data
    if not isinstance(data, Mapping) or not isinstance(data.get("mesh"), Mapping):
        raise ValueError("each mesh sample needs a mesh object with vertices and cells")
    values = dict(data)
    values["mesh"] = SimplexMesh(**values["mesh"])
    return MeshData(**values)


def _mesh_json_values(values):
    if isinstance(values, tuple):
        return [_mesh_json_values(value) for value in values]
    if not np.isfinite(values).all():
        raise FloatingPointError("mesh predictions contain non-finite values")
    return values.tolist()


def fit_mesh_and_predict(problem: Mapping, train: Mapping | Sequence[Mapping], inputs: Mapping | Sequence[Mapping], *,
                         validation: Mapping | Sequence[Mapping] | None = None, training: Mapping | None = None) -> dict:
    """Fit a physics-informed graph operator and return values on one or more input meshes."""
    builder = MeshSolver(**problem)
    validation = None if validation is None else _mesh_request(validation)
    fit = builder.fit(_mesh_request(train), validation=validation, **({} if training is None else training))
    values = fit.predict(_mesh_request(inputs))
    return {"version": 1, "status": "completed", "coordinate_order": list(builder.axes),
            "input_fields": list(builder.input_fields), "fields": list(builder.fields), "report": fit.report,
            "values": _mesh_json_values(values)}


def sample_predict_schema() -> dict:
    """Describe the shared JSON request for an uncertainty estimate."""
    schema = fit_predict_schema()
    properties = schema["properties"]
    for name in ("repeats", "workers", "seeds", "executor"):
        properties.pop(name)
    positive = {"type": "number", "exclusiveMinimum": 0}
    covariance = {"type": "array", "minItems": 1,
                  "items": {"type": "array", "minItems": 1, "items": {"type": "number"}},
                  "description": "Symmetric positive-definite covariance matrix in residual row order."}
    inverse_gamma = {
        "type": "object", "required": ["inverse_gamma"], "additionalProperties": False,
        "properties": {"inverse_gamma": {"type": "object", "required": ["shape", "scale"],
                                         "additionalProperties": False,
                                         "properties": {"shape": positive, "scale": positive}}},
        "description": "Infer this term's Gaussian standard deviation with an inverse-gamma variance prior.",
    }
    prior = {"type": "array", "prefixItems": [{"type": "number"}, positive], "items": False,
             "minItems": 2, "maxItems": 2}
    count = {"type": "integer", "minimum": 1}
    properties["sampling"] = {
        "type": "object", "additionalProperties": False, "properties": {
            "method": {"enum": list(POSTERIOR_METHODS), "default": "hmc"},
            "draws": count, "warmup": {"type": "integer", "minimum": 0},
            "adapt_mass": {"enum": [False, True, "dense"], "default": False,
                           "description": "Estimate a diagonal (true) or dense inverse mass in each chain during warmup."},
            "chains": count, "leapfrog_steps": count, "max_tree_depth": count,
            "step_size": positive, "seed": {"type": "integer", "minimum": 0}, "network_prior": prior,
            "target_acceptance": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
            "coefficient_priors": {"type": "object", "additionalProperties": prior},
            "noise": {"type": "object", "minProperties": 1,
                      "additionalProperties": {"oneOf": [positive, covariance, inverse_gamma]}}},
        "if": {"properties": {"method": {"const": "nuts"}}, "required": ["method"]},
        "then": {"not": {"required": ["leapfrog_steps"]}},
        "else": {"not": {"required": ["max_tree_depth"]}},
        "allOf": [{"if": {"properties": {"adapt_mass": {"enum": [True, "dense"]}}, "required": ["adapt_mass"]},
                   "then": {"properties": {"warmup": {"minimum": MIN_MASS_WARMUP}}}}],
    }
    return schema


def sample_and_predict(problem: Problem | Mapping, points: ArrayLike | Sequence[Mapping[str, float]], *,
                       bind: Mapping[str, float] | None = None, device: str | None = None,
                       devices: Sequence[int] | None = None,
                       dtype: str | None = None, steps: int | None = None, seed: int | None = None,
                       sampling: Mapping | None = None) -> dict:
    """Fit one model, draw a posterior, and summarize the latent field at points."""
    parsed = problem if isinstance(problem, Problem) else Problem.from_dict(problem)
    axes, queries = _tool_queries(parsed, points, bind)
    if sampling is not None and not isinstance(sampling, Mapping):
        raise ValueError("sampling must be an object of Hamiltonian sampling options")
    settings = {name: value for name, value in
                (("device", device), ("dtype", dtype), ("steps", steps), ("seed", seed)) if value is not None}
    single = replace(parsed, training={**parsed.training, "repeats": 1, "seeds": None,
                                       "workers": None, "executor": "serial"})
    solution = solve(single, devices=devices, **settings)
    posterior = sample_posterior(solution, **(sampling or {}))
    prediction = posterior.predict
    if bind is not None:
        prediction = _bind_prediction(parsed.coordinates, prediction, bind).predict
    values = prediction(queries)

    def summarize(draws):
        if not np.isfinite(draws).all():
            raise FloatingPointError("posterior contains nonfinite values")
        draws = draws.astype(np.float64, copy=False)
        return {"mean": draws.mean(axis=(0, 1)).tolist(), "std": draws.std(axis=(0, 1)).tolist(),
                "quantiles": np.quantile(draws, [.05, .5, .95], axis=(0, 1)).tolist()}

    summary = {"method": posterior.method, "quantile_levels": [.05, .5, .95],
               "acceptance_rate": list(posterior.acceptance_rate),
               "warmup_acceptance_rate": list(posterior.warmup_acceptance_rate),
               "step_sizes": list(posterior.step_sizes), "field": summarize(values),
               "coefficients": {name: summarize(draws) for name, draws in posterior.coefficient_samples.items()}}
    if inferred_noise := posterior.noise_samples:
        summary["noise"] = {name: summarize(draws) for name, draws in inferred_noise.items()}
    if posterior.inverse_mass_diagonal is not None:
        chains = len(posterior.step_sizes)
        blocks = tuple(block.reshape(chains, -1) for block in posterior.inverse_mass_diagonal)
        summary["mass_matrix"] = {
            "kind": "diagonal",
            "inverse_mass_min": np.min([block.min(axis=1) for block in blocks], axis=0).tolist(),
            "inverse_mass_max": np.max([block.max(axis=1) for block in blocks], axis=0).tolist()}
    if posterior.inverse_mass_dense is not None:
        diagonal = np.diagonal(posterior.inverse_mass_dense, axis1=1, axis2=2)
        summary["mass_matrix"] = {"kind": "dense", "dimension": diagonal.shape[1],
                                  "active_block_indices": list(posterior.inverse_mass_block_indices),
                                  "inverse_mass_diagonal_min": diagonal.min(axis=1).tolist(),
                                  "inverse_mass_diagonal_max": diagonal.max(axis=1).tolist()}
    if posterior.trajectory_steps is not None:
        summary["mean_trajectory_steps"] = posterior.trajectory_steps.mean(axis=1).tolist()
        summary["divergences"] = posterior.divergences.sum(axis=1).tolist()
        summary["depth_limit_hits"] = posterior.depth_limit_hits.sum(axis=1).tolist()
    return {"version": 1, "status": "completed", "coordinate_order": list(axes), "fields": list(parsed.fields),
            "report": solution.report, "posterior": summary}
