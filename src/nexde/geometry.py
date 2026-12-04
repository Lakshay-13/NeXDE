"""Seeded interior and boundary sampling for PINN collocation."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np


Sampling = Literal["random", "latin"]


def _box_draw(bounds, count, rng, method):
    low, high = bounds.T
    if method == "random":
        return rng.uniform(low, high, (count, len(bounds)))
    if method != "latin":
        raise ValueError("sampling must be random or latin")
    strata = np.column_stack([rng.permutation(count) for _ in bounds])
    return low + (high - low) * (strata + rng.random(strata.shape)) / count


def _rejection(count, generate, message):
    chunks, found = [], 0
    for _ in range(128):
        points = generate(max(32, 2 * (count - found)))
        chunks.append(points)
        found += len(points)
        if found >= count:
            return np.concatenate(chunks, axis=0)[:count]
    raise ValueError(message)


class Geometry(ABC):
    """A bounded region with a membership test and outward boundary normals."""

    bounds: np.ndarray

    @abstractmethod
    def contains(self, points: np.ndarray) -> np.ndarray:
        """Return one membership flag per point, including the boundary."""

    @abstractmethod
    def boundary(self, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw boundary points and the corresponding outward unit normals."""

    def sample(self, count: int, rng: np.random.Generator, *, fixed=(),
               method: Sampling = "random") -> np.ndarray:
        """Draw interior points, optionally holding coordinates fixed on a slice."""
        bounds = self.bounds.copy()
        for axis, value in fixed:
            bounds[axis] = value
        if np.all(bounds[:, 0] == bounds[:, 1]) and not self.contains(bounds[:, :1].T)[0]:
            raise ValueError("the fixed point lies outside the geometry")

        def candidates(n):
            points = _box_draw(bounds, n, rng, method)
            return points[self.contains(points)]

        return _rejection(count, candidates, "the chosen slice has too little interior measure to draw collocation points")


class Box(Geometry):
    def __init__(self, bounds):
        self.bounds = np.asarray(bounds, dtype=float)
        if (self.bounds.ndim != 2 or self.bounds.shape[1] != 2 or len(self.bounds) == 0
                or not np.isfinite(self.bounds).all() or np.any(self.bounds[:, 0] >= self.bounds[:, 1])):
            raise ValueError("box bounds need one finite increasing interval per axis")

    def contains(self, points):
        return np.all((points >= self.bounds[:, 0]) & (points <= self.bounds[:, 1]), axis=-1)

    def sample(self, count, rng, *, fixed=(), method="random"):
        points = _box_draw(self.bounds, count, rng, method)
        for axis, value in fixed:
            if not 0 <= axis < len(self.bounds) or not self.bounds[axis, 0] <= value <= self.bounds[axis, 1]:
                raise ValueError("fixed coordinate lies outside the box")
            points[:, axis] = value
        return points

    def boundary(self, count, rng):
        # Areas are proportional to the inverse side lengths.
        widths = np.diff(self.bounds, axis=1).ravel()
        area = widths.min() / widths
        axes = rng.choice(len(widths), size=count, p=area / area.sum())
        sides = rng.integers(0, 2, count)
        rows = np.arange(count)
        points = self.sample(count, rng)
        normals = np.zeros_like(points)
        points[rows, axes] = self.bounds[axes, sides]
        normals[rows, axes] = 2*sides - 1
        return points, normals


class Ellipsoid(Geometry):
    def __init__(self, center, radii):
        self.center = np.asarray(center, dtype=float)
        self.radii = np.asarray(radii, dtype=float)
        if (self.center.ndim != 1 or not len(self.center) or self.radii.shape != self.center.shape
                or not np.isfinite(self.center).all() or not np.isfinite(self.radii).all()
                or np.any(self.radii <= 0)):
            raise ValueError("ellipsoid center and positive radii must have one finite value per axis")
        self.bounds = np.stack((self.center - self.radii, self.center + self.radii), axis=1)

    def contains(self, points):
        r2 = np.square((points - self.center) / self.radii).sum(axis=-1)
        return r2 <= 1 + 8*np.finfo(float).eps

    def _directions(self, count, rng):
        directions = rng.normal(size=(count, len(self.center)))
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def sample(self, count, rng, *, fixed=(), method="random"):
        if fixed or method != "random":
            return super().sample(count, rng, fixed=fixed, method=method)
        direction = self._directions(count, rng)
        radius = rng.random((count, 1)) ** (1 / len(self.center))
        return self.center + radius * direction * self.radii

    def boundary(self, count, rng):
        def candidates(n):
            directions = self._directions(n, rng)
            transform = directions / self.radii
            norm = np.linalg.norm(transform, axis=1, keepdims=True)
            keep = rng.random(n) <= norm[:, 0] * self.radii.min()
            points = self.center + directions * self.radii
            normals = transform / norm
            return np.stack((points[keep], normals[keep]), axis=1)

        values = _rejection(count, candidates, "ellipsoid boundary sampling could not fill the requested batch")
        return values[:, 0], values[:, 1]


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _segments_cross(a, b, c, d):
    if np.any(np.maximum(np.minimum(a, b), np.minimum(c, d)) > np.minimum(np.maximum(a, b), np.maximum(c, d))):
        return False
    p, q = _cross(b - a, c - a), _cross(b - a, d - a)
    r, s = _cross(d - c, a - c), _cross(d - c, b - c)
    return bool(min(p, q) <= 0 <= max(p, q) and min(r, s) <= 0 <= max(r, s))


class Polygon(Geometry):
    def __init__(self, vertices):
        points = np.asarray(vertices, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("a polygon needs at least three finite 2D vertices")
        if np.array_equal(points[0], points[-1]):
            points = points[:-1]
        if len(points) < 3 or len(np.unique(points, axis=0)) != len(points):
            raise ValueError("polygon vertices must be distinct")
        ends = np.roll(points, -1, axis=0)
        centered = points - points[0]
        signed_area = _cross(centered, np.roll(centered, -1, axis=0)).sum() / 2
        if signed_area == 0:
            raise ValueError("polygon area must be nonzero")
        for i, (a, b) in enumerate(zip(points, ends)):
            for j in range(i+2, len(points)):
                if (i != 0 or j != len(points)-1) and _segments_cross(a, b, points[j], ends[j]):
                    raise ValueError("polygon edges must not intersect")
        self.vertices = points
        self.edges = ends - points
        self.lengths = np.linalg.norm(self.edges, axis=1)
        self.normals = np.sign(signed_area) * self.edges[:, [1, 0]] * [1, -1] / self.lengths[:, None]
        self.bounds = np.stack((points.min(axis=0), points.max(axis=0)), axis=1)

    def contains(self, points):
        limits = np.max(np.ptp(self.bounds, axis=1))
        tol = 16*np.finfo(float).eps*limits
        inside = np.zeros(len(points), dtype=bool)
        on_edge = np.zeros_like(inside)
        for start, edge, length in zip(self.vertices, self.edges, self.lengths):
            relative = points - start
            along = relative @ edge / length
            on_edge |= (np.abs(_cross(edge, relative)) <= tol*length) & (along >= -tol) & (along <= length + tol)
            if edge[1] != 0:
                y, top = relative[:, 1], relative[:, 1] - edge[1]
                crossed = (y >= 0) != (top >= 0)
                inside ^= crossed & (relative[:, 0] < y * (edge[0]/edge[1]))
        return inside | on_edge

    def boundary(self, count, rng):
        indexes = rng.choice(len(self.vertices), size=count, p=self.lengths/self.lengths.sum())
        points = self.vertices[indexes] + rng.random((count, 1)) * self.edges[indexes]
        return points, self.normals[indexes]


class CSG(Geometry):
    """Union, intersection, or difference of two sampleable regions."""

    def __init__(self, left: Geometry, right: Geometry, operation: str):
        if left.bounds.shape != right.bounds.shape or operation not in ("union", "intersection", "difference"):
            raise ValueError("CSG needs two geometries of the same dimension and a valid operation")
        self.left, self.right, self.operation = left, right, operation
        if operation == "union":
            self.bounds = np.stack((np.minimum(left.bounds[:, 0], right.bounds[:, 0]),
                                    np.maximum(left.bounds[:, 1], right.bounds[:, 1])), axis=1)
        elif operation == "intersection":
            self.bounds = np.stack((np.maximum(left.bounds[:, 0], right.bounds[:, 0]),
                                    np.minimum(left.bounds[:, 1], right.bounds[:, 1])), axis=1)
        else:
            self.bounds = left.bounds
        if np.any(self.bounds[:, 1] <= self.bounds[:, 0]):
            raise ValueError("CSG intersection has empty bounding volume")

    def contains(self, points):
        a, b = self.left.contains(points), self.right.contains(points)
        if self.operation == "union":
            return a | b
        if self.operation == "intersection":
            return a & b
        return a & ~b

    def boundary(self, count, rng):
        scale = max(float(np.max(np.ptp(self.bounds, axis=1))), float(np.max(np.abs(self.bounds))))
        epsilon = 1e-8 * scale

        def candidates(n):
            a, b = self.left.boundary(n, rng), self.right.boundary(n, rng)
            points = np.concatenate((a[0], b[0]))
            normals = np.concatenate((a[1], b[1]))
            inside = self.contains(points - epsilon*normals)
            outside = self.contains(points + epsilon*normals)
            keep = inside != outside
            oriented = np.where(inside[:, None], normals, -normals)
            result = np.stack((points[keep], oriented[keep]), axis=1)
            return result[rng.permutation(len(result))]

        result = _rejection(count, candidates, "CSG boundary sampling found too few exposed boundary points")
        return result[:, 0], result[:, 1]


class Extrusion(Geometry):
    """A geometry along selected coordinates, with box intervals along the rest."""

    def __init__(self, geometry, axes, bounds):
        self.geometry, self.axes, self.box = geometry, tuple(axes), Box(bounds)
        if (len(self.axes) != len(geometry.bounds) or len(set(self.axes)) != len(self.axes)
                or any(type(i) is not int or not 0 <= i < len(self.box.bounds) for i in self.axes)):
            raise ValueError("extrusion axes must match the geometry dimensions and box coordinates")
        self.bounds = self.box.bounds.copy()
        self.bounds[list(self.axes)] = geometry.bounds

    def contains(self, points):
        return self.box.contains(points) & self.geometry.contains(points[:, self.axes])

    def sample(self, count, rng, *, fixed=(), method="random"):
        points = self.box.sample(count, rng, fixed=fixed, method=method)
        subspace = tuple((self.axes.index(axis), value) for axis, value in fixed if axis in self.axes)
        points[:, self.axes] = self.geometry.sample(count, rng, fixed=subspace, method=method)
        return points

    def boundary(self, count, rng):
        points = self.box.sample(count, rng)
        normals = np.zeros_like(points)
        points[:, self.axes], normals[:, self.axes] = self.geometry.boundary(count, rng)
        return points, normals


class MovingGeometry(Geometry):
    """Apply a time-dependent affine map to a reference spatial geometry."""

    def __init__(self, reference: Geometry, bounds, *, time_axis: int,
                 transform: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]):
        self.reference = reference
        self._box = Box(bounds)
        self.bounds = self._box.bounds
        if type(time_axis) is not int or not 0 <= time_axis < len(self.bounds):
            raise ValueError("moving geometry time axis is outside the coordinate intervals")
        self.time_axis = time_axis
        self.space = tuple(i for i in range(len(self.bounds)) if i != time_axis)
        if not self.space or len(reference.bounds) != len(self.space) or not callable(transform):
            raise ValueError("moving geometry needs a matching spatial region and an affine transform")
        self.transform = transform
        self._motion_spec = getattr(transform, "_nexde_motion_spec", None)

    def _matrix_offset(self, time):
        size = len(self.space)
        try:
            matrix, offset = self.transform(time)
            matrix = np.broadcast_to(np.asarray(matrix, dtype=float), (len(time), size, size))
            offset = np.broadcast_to(np.asarray(offset, dtype=float), (len(time), size))
        except (TypeError, ValueError) as error:
            raise ValueError("moving geometry needs a spatial matrix and offset at each time") from error
        if not np.isfinite(matrix).all() or not np.isfinite(offset).all():
            raise ValueError("moving geometry affine transform must be finite")
        return matrix, offset

    def _affine(self, time):
        matrix, offset = self._matrix_offset(time)
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError("moving geometry affine matrices must be invertible") from error
        if not np.isfinite(inverse).all():
            raise ValueError("moving geometry affine matrices must have finite inverses")
        return matrix, inverse, offset

    def _physical(self, time, spatial, matrix, offset):
        points = np.empty((len(time), len(self.bounds)))
        points[:, self.time_axis] = time
        points[:, self.space] = np.einsum("nij,nj->ni", matrix, spatial) + offset
        lo, hi = self.bounds.T
        tolerance = 16 * np.finfo(float).eps * np.maximum(np.abs(lo), np.abs(hi))
        if not np.isfinite(points).all() or np.any((points < lo - tolerance) | (points > hi + tolerance)):
            raise ValueError("moving geometry extends outside the declared coordinate intervals")
        return points.clip(lo, hi)

    def contains(self, points: np.ndarray) -> np.ndarray:
        cloud = np.asarray(points)
        if cloud.ndim != 2 or cloud.shape[1] != len(self.bounds):
            raise ValueError("moving geometry points need one column per coordinate")
        included = self._box.contains(cloud)
        if not included.any():
            return included
        _, inverse, offset = self._affine(cloud[included, self.time_axis])
        spatial = cloud[included][:, self.space] - offset
        included[included] = self.reference.contains(np.einsum("nij,nj->ni", inverse, spatial))
        return included

    def sample(self, count: int, rng: np.random.Generator, *, fixed=(), method: Sampling = "random"):
        for axis, value in fixed:
            if not 0 <= axis < len(self.bounds) or not self.bounds[axis, 0] <= value <= self.bounds[axis, 1]:
                raise ValueError("fixed coordinate lies outside the moving geometry bounds")
        if any(axis != self.time_axis for axis, _ in fixed):
            return super().sample(count, rng, fixed=fixed, method=method)
        time = _box_draw(self.bounds[[self.time_axis]], count, rng, method)[:, 0]
        if fixed:
            time.fill(fixed[0][1])
        matrix, _, offset = self._affine(time)
        return self._physical(time, self.reference.sample(count, rng, method=method), matrix, offset)

    def boundary(self, count: int, rng: np.random.Generator):
        time = _box_draw(self.bounds[[self.time_axis]], count, rng, "random")[:, 0]
        matrix, inverse, offset = self._affine(time)
        spatial, source_normals = self.reference.boundary(count, rng)
        points = self._physical(time, spatial, matrix, offset)
        transformed_normals = np.einsum("nji,nj->ni", inverse, source_normals)
        normals = np.zeros_like(points)
        normals[:, self.space] = transformed_normals / np.linalg.norm(transformed_normals, axis=1, keepdims=True)
        return points, normals


def geometry_from_dict(spec, coordinates, bounds, *, parse_motion=None, default_axes=None):
    physical = coordinates if default_axes is None else default_axes
    physical_ids = tuple(coordinates.index(name) for name in physical)
    if spec is None:
        geometry, axes = Box([bounds[i] for i in physical_ids]), physical_ids
    elif isinstance(spec, Geometry):
        geometry = spec
        axes = tuple(range(len(coordinates))) if len(geometry.bounds) == len(coordinates) else physical_ids
    else:
        if not isinstance(spec, Mapping):
            raise ValueError("geometry must be an object or a Geometry instance")
        names = spec.get("axes", physical)
        if (not isinstance(names, (list, tuple)) or not names or
                any(not isinstance(name, str) or name not in coordinates for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("geometry axes must be distinct declared coordinates")
        axes = tuple(coordinates.index(name) for name in names)

        def decode(data, limits, labels):
            if not isinstance(data, Mapping):
                raise ValueError("each geometry must be an object")
            kind = data.get("type")
            expected = {"box": {"bounds"}, "ball": {"center", "radius"}, "ellipsoid": {"center", "radii"},
                        "polygon": {"vertices"}, "mesh": {"vertices", "cells"},
                        "moving": {"time", "reference", "matrix", "offset"},
                        "union": {"left", "right"}, "difference": {"left", "right"}, "intersection": {"left", "right"}}
            if not isinstance(kind, str) or kind not in expected:
                raise ValueError(f"geometry type must be one of {', '.join(expected)}")
            if set(data) - {"type"} - expected[kind]:
                raise ValueError(f"unexpected property in {kind} geometry")
            try:
                if kind == "box":
                    return Box(data.get("bounds", limits))
                if kind == "ball":
                    return Ellipsoid(data["center"], np.full(len(limits), data["radius"]))
                if kind == "ellipsoid":
                    return Ellipsoid(data["center"], data["radii"])
                if kind == "polygon":
                    return Polygon(data["vertices"])
                if kind == "mesh":
                    from .mesh import SimplexMesh
                    return SimplexMesh(data["vertices"], data["cells"])
                if kind == "moving":
                    time = data["time"]
                    if not isinstance(time, str) or time not in labels or len(labels) < 2:
                        raise ValueError("moving geometry needs a declared time coordinate and at least one spatial axis")
                    if parse_motion is None:
                        raise ValueError("symbolic motion must be constructed through Problem.from_dict")
                    space = tuple(label for label in labels if label != time)
                    spatial_limits = [limits[i] for i, label in enumerate(labels) if label != time]
                    reference = decode(data["reference"], spatial_limits, space)
                    transform = parse_motion(time, len(space), data)
                    return MovingGeometry(reference, limits, time_axis=labels.index(time), transform=transform)
                left, right = decode(data["left"], limits, labels), decode(data["right"], limits, labels)
                return CSG(left, right, kind)
            except KeyError as error:
                raise ValueError(f"{kind} geometry needs {error.args[0]!r}") from error

        geometry = decode({k: v for k, v in spec.items() if k != "axes"}, [bounds[i] for i in axes], tuple(names))
    limits = np.asarray(bounds)[list(axes)]
    if (geometry.bounds.shape != limits.shape or np.any(geometry.bounds[:, 0] < limits[:, 0])
            or np.any(geometry.bounds[:, 1] > limits[:, 1])):
        raise ValueError("geometry bounds must fit inside the declared coordinate intervals")
    if axes == tuple(range(len(coordinates))):
        return geometry
    return Extrusion(geometry, axes, bounds)
