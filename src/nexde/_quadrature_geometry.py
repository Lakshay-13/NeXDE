"""Coordinate maps and normalized volume densities for quadrature."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from math import pi, prod

import numpy as np

from .geometry import Box, CSG, Ellipsoid, Extrusion, MovingGeometry


@dataclass(frozen=True)
class _MappedDomain:
    points_and_density: Callable[[np.ndarray, tuple[tuple[int, float], ...]], tuple[np.ndarray, np.ndarray]]
    geometry: dict
    axes: tuple[int, ...]


def _sine_integral(power):
    parity = power % 2
    return (2. if parity else pi) * prod((k - 1) / k for k in range(2 + parity, power + 1, 2))


def _radial_map(ellipsoid, inner):
    center, radii = ellipsoid.center, ellipsoid.radii
    dimensions = len(radii)
    # The geometric sum avoids cancellation for a thin shell.
    radial_scale = dimensions / sum(inner**k for k in range(dimensions))
    powers = tuple(range(dimensions - 2, 0, -1))
    angular_scales = tuple(pi / _sine_integral(power) for power in powers)

    def points_and_density(unit, fixed=()):
        radius = inner + (1 - inner) * unit[:, 0]
        density = radial_scale * radius**(dimensions - 1)
        direction = np.empty_like(unit)
        remaining = np.ones(len(unit))
        for axis, (power, scale) in enumerate(zip(powers, angular_scales)):
            angle = pi * unit[:, axis + 1]
            sine = np.sin(angle)
            direction[:, axis] = remaining * np.cos(angle)
            remaining *= sine
            density *= scale * sine**power
        azimuth = 2*pi * unit[:, -1]
        direction[:, -2] = remaining * np.cos(azimuth)
        direction[:, -1] = remaining * np.sin(azimuth)
        return center + direction * radius[:, None] * radii, density

    identity = {"type": "ellipsoid" if inner == 0 else "ellipsoidal_shell",
                "center": center.tolist(), "radii": radii.tolist()}
    if inner:
        identity["inner_radius_ratio"] = inner
    return _MappedDomain(points_and_density, identity, tuple(range(dimensions)))


def _log_volume(matrix):
    sign, log_volume = np.linalg.slogdet(matrix)
    if np.any(sign == 0) or not np.isfinite(log_volume).all():
        raise ValueError("moving quadrature needs invertible affine matrices with finite log volume")
    return log_volume


def _moving_map(geometry):
    base = _quadrature_mapping(geometry.reference)
    time_axis, space = geometry.time_axis, geometry.space
    start, stop = geometry.bounds[time_axis]
    low, high = geometry.reference.bounds.T
    motion = getattr(geometry, "_motion_spec", None)
    # A single determinant scale is shared by every adaptive cell.
    fractions = np.array([.5]) if motion is not None else .5 - .5*np.cos(pi*(np.arange(9)+.5)/9)
    matrix, offset = geometry._matrix_offset(start + (stop - start)*fractions)
    log_scale = _log_volume(matrix).max()
    if motion is None:
        samples = np.column_stack((matrix.reshape(len(fractions), -1), offset))
        motion = {"probes": len(fractions), "sha256": sha256(samples.astype("<f8").tobytes()).hexdigest()}

    def points_and_density(unit, fixed=()):
        held_time = dict(fixed).get(time_axis)
        if held_time is None:
            time = start + (stop - start)*unit[:, time_axis]
            times, rows = np.unique(time, return_inverse=True)
        else:
            time = np.full(len(unit), held_time)
            times, rows = np.array([held_time]), np.zeros(len(unit), dtype=np.intp)
        matrix, offset = geometry._matrix_offset(times)
        log_volume = _log_volume(matrix)
        chart = unit[:, space]
        if base is None:
            reference = low + (high - low)*chart
            density = np.ones(len(unit))
        else:
            reference, density = base.points_and_density(chart, ())
        if held_time is None:
            with np.errstate(over="ignore", under="ignore"):
                volume = np.exp(log_volume - log_scale)
            if not np.isfinite(volume).all():
                raise ValueError("moving quadrature volume ratios exceed the float64 range")
            density = density * volume[rows]
        return geometry._physical(time, reference, matrix[rows], offset[rows]), density

    reference = base.geometry if base is not None else {"type": "box", "bounds": geometry.reference.bounds.tolist()}
    identity = {"type": "moving", "time_axis": time_axis, "bounds": geometry.bounds.tolist(),
                "reference": reference, "motion": motion}
    return _MappedDomain(points_and_density, identity, space)


def _quadrature_mapping(geometry):
    if isinstance(geometry, Box):
        return None
    if isinstance(geometry, Extrusion):
        base = _quadrature_mapping(geometry.geometry)
        if base is None:
            return None
        axes = geometry.axes
        low, high = geometry.bounds.T

        def points_and_density(unit, fixed=()):
            points = low + (high - low) * unit
            subspace = tuple((axes.index(axis), value) for axis, value in fixed if axis in axes)
            points[:, axes], density = base.points_and_density(unit[:, axes], subspace)
            return points, density

        return _MappedDomain(points_and_density, {"type": "extrusion", "axes": list(axes),
                                                  "bounds": geometry.bounds.tolist(), "geometry": base.geometry},
                             tuple(axes[i] for i in base.axes))
    if isinstance(geometry, Ellipsoid):
        return None if len(geometry.radii) == 1 else _radial_map(geometry, 0.)
    if isinstance(geometry, MovingGeometry):
        return _moving_map(geometry)
    if (isinstance(geometry, CSG) and geometry.operation == "difference"
            and isinstance(geometry.left, Ellipsoid) and isinstance(geometry.right, Ellipsoid)):
        outer, inner = geometry.left, geometry.right
        ratios = inner.radii / outer.radii
        tolerance = 16 * np.finfo(float).eps
        if (len(ratios) > 1 and np.array_equal(inner.center, outer.center)
                and 0 < ratios[0] < 1 - tolerance and np.allclose(ratios, ratios[0], rtol=tolerance, atol=0.)):
            return _radial_map(outer, float(ratios[0]))
    raise ValueError("requires a box, ellipsoid, concentric ellipsoidal shell, or an extrusion or affine motion of one")
