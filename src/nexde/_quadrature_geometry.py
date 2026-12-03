"""Coordinate maps and normalized volume densities for quadrature."""

from collections.abc import Callable
from dataclasses import dataclass
from math import pi, prod

import numpy as np

from .geometry import Box, CSG, Ellipsoid, Extrusion


@dataclass(frozen=True)
class _MappedDomain:
    points_and_density: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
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

    def points_and_density(unit):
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


def _quadrature_mapping(geometry):
    if isinstance(geometry, Box):
        return None
    if isinstance(geometry, Extrusion):
        base = _quadrature_mapping(geometry.geometry)
        if base is None:
            return None
        axes = geometry.axes
        low, high = geometry.bounds.T

        def points_and_density(unit):
            points = low + (high - low) * unit
            points[:, axes], density = base.points_and_density(unit[:, axes])
            return points, density

        return _MappedDomain(points_and_density, {"type": "extrusion", "axes": list(axes),
                                                  "bounds": geometry.bounds.tolist(), "geometry": base.geometry},
                             tuple(axes[i] for i in base.axes))
    if isinstance(geometry, Ellipsoid):
        return None if len(geometry.radii) == 1 else _radial_map(geometry, 0.)
    if (isinstance(geometry, CSG) and geometry.operation == "difference"
            and isinstance(geometry.left, Ellipsoid) and isinstance(geometry.right, Ellipsoid)):
        outer, inner = geometry.left, geometry.right
        ratios = inner.radii / outer.radii
        tolerance = 16 * np.finfo(float).eps
        if (len(ratios) > 1 and np.array_equal(inner.center, outer.center)
                and 0 < ratios[0] < 1 - tolerance and np.allclose(ratios, ratios[0], rtol=tolerance, atol=0.)):
            return _radial_map(outer, float(ratios[0]))
    raise ValueError("requires a box, ellipsoid, concentric ellipsoidal shell, or an extrusion of one")
