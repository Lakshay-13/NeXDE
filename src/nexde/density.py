"""Lower drift and diffusion to a Fokker–Planck equation and its boundary flux."""

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Literal

from .expression import EquationGraph, Expr, coordinate, field, normal
from .formulation import Condition
from .geometry import Extrusion, Geometry
from .problem import Solver, _known_keys, _mapping, _symbols
from .stochastic import _Diffusion, _Value, _Vector, _call, _diffusion_rows, _pointwise


def _reflecting_conditions(geometry, bounds, names, indices, flux, options):
    settings = {"points": options.get("boundary_points"), "weight": options.get("boundary_weight", 10.)}
    if geometry is None:
        conditions = tuple(
            Condition.on_boundary(sign * component, at={name: side}, name=f"reflecting-{name}-{side}", **settings)
            for name, component in zip(names, flux, strict=True)
            for side, sign in (("low", -1), ("high", 1))
        )
        return geometry, conditions
    if isinstance(geometry, Mapping):
        geometry_axes = geometry.get("axes", names)
        if (not isinstance(geometry_axes, (list, tuple)) or len(geometry_axes) != len(names)
                or any(name not in geometry_axes for name in names)):
            raise ValueError("automatic reflecting flux requires a geometry on the spatial coordinates")
        geometry = {**geometry, "axes": geometry_axes}
    elif isinstance(geometry, Geometry) and len(geometry.bounds) == len(names):
        geometry = Extrusion(geometry, indices, bounds)
    else:
        raise ValueError("automatic reflecting flux requires a geometry on the spatial coordinates")
    outward_flux = sum(normal(index) * component for index, component in zip(indices, flux, strict=True))
    return geometry, (Condition.on_boundary(outward_flux, name="reflecting", **settings),)


def _lower_fokker_planck(options, physical_axes, axes, bounds, fields, coefficients, geometry):
    options = _mapping(options, "fokker_planck")
    _known_keys(options, {"drift", "diffusion", "initial", "time", "calculus", "reflecting",
                          "boundary_points", "boundary_weight"}, "fokker_planck")
    if {"drift", "diffusion", "initial"} - options.keys():
        raise ValueError("fokker_planck requires drift, diffusion and initial")
    time = options.get("time", "t")
    if time not in physical_axes or len(physical_axes) < 2 or len(fields) != 1:
        raise ValueError("fokker_planck needs one time coordinate, at least one spatial coordinate and one density field")
    calculus = options.get("calculus", "ito")
    if calculus not in ("ito", "stratonovich"):
        raise ValueError("fokker_planck calculus must be 'ito' or 'stratonovich'")
    reflecting = options.get("reflecting", True)
    if type(reflecting) is not bool:
        raise ValueError("fokker_planck reflecting must be a boolean")
    if not reflecting and options.keys() & {"boundary_points", "boundary_weight"}:
        raise ValueError("boundary_points and boundary_weight require reflecting=True")

    time_index = axes.index(time)
    space = tuple(name for name in physical_axes if name != time)
    indices = tuple(axes.index(name) for name in space)
    symbols = MappingProxyType(_symbols(axes, (), coefficients, False))

    def pointwise(value, label):
        return _pointwise(value, label, axes, (), coefficients)

    drift = _call(options["drift"], symbols)
    if len(space) == 1 and isinstance(drift, (Expr, str, int, float)):
        drift = (drift,)
    if not isinstance(drift, (list, tuple)) or len(drift) != len(space):
        raise ValueError("fokker_planck drift needs one expression per spatial coordinate")
    drift = tuple(pointwise(entry, "density drift") for entry in drift)
    diffusion = _diffusion_rows(_call(options["diffusion"], symbols), len(space), "spatial coordinate")
    diffusion = tuple(tuple(pointwise(entry, "density diffusion") for entry in row) for row in diffusion)
    initial = pointwise(_call(options["initial"], symbols), "initial density")
    graph = EquationGraph(initial)
    if graph.coefficients or any(node.op == "coordinate" and node.value == time_index for node, _ in graph.nodes):
        raise ValueError("the exact initial density must depend only on space and sampled parameters")

    if calculus == "stratonovich":
        drift = tuple(
            component + .5 * sum(value.d(axis) * other[driver]
                                  for axis, other in zip(indices, diffusion, strict=True)
                                  for driver, value in enumerate(row))
            for row, component in zip(diffusion, drift, strict=True)
        )

    density = field()
    covariance = {(i, j): sum(a * b for a, b in zip(diffusion[i], diffusion[j], strict=True))
                  for i in range(len(space)) for j in range(i, len(space))}
    flux = tuple(
        component * density - .5 * sum(
            (covariance[min(i, j), max(i, j)] * density).d(axis) for j, axis in enumerate(indices)
        ) for i, component in enumerate(drift)
    )
    residual = density.d(time_index) + sum(component.d(axis) for axis, component in zip(indices, flux, strict=True))
    constraints = {fields[0]: {"lift": initial, "factor": coordinate(time_index) - bounds[time_index][0]}}
    boundaries = ()
    if reflecting:
        geometry, boundaries = _reflecting_conditions(geometry, bounds, space, indices, flux, options)
    return residual, constraints, geometry, boundaries


def fokker_planck_solver(
    coordinates: Mapping[str, Sequence[float]],
    drift: _Vector | Callable[[Mapping[str, Expr]], _Vector],
    diffusion: _Diffusion | Callable[[Mapping[str, Expr]], _Diffusion],
    *,
    initial: _Value | Callable[[Mapping[str, Expr]], _Value],
    time: str = "t",
    calculus: Literal["ito", "stratonovich"] = "ito",
    reflecting: bool = True,
    boundary_points: int | None = None,
    boundary_weight: float | None = None,
    fields: Sequence[str] = ("p",),
    **components,
) -> Solver:
    """Build a density solver with an exact initial density and optional reflecting flux."""
    spec = {"drift": drift, "diffusion": diffusion, "initial": initial, "time": time,
            "calculus": calculus, "reflecting": reflecting}
    if boundary_points is not None:
        spec["boundary_points"] = boundary_points
    if boundary_weight is not None:
        spec["boundary_weight"] = boundary_weight
    return Solver(coordinates=coordinates, fields=fields, fokker_planck=spec, **components)
