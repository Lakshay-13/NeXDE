"""Composable collocation generators for the Python solver."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, isqrt, prod
from numbers import Real
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike

from ._quadrature_geometry import _quadrature_mapping
from .geometry import Box, Geometry, Sampling, _rejection
from .losses import normalized_weights


@dataclass(frozen=True)
class SampleBatch:
    """Point rows, optional outward unit normals, and optional quadrature weights."""

    points: ArrayLike
    normals: ArrayLike | None = None
    weights: ArrayLike | None = None


@dataclass(frozen=True)
class SampleRequest:
    """The geometry, row count, and seeded random state for one collocation draw."""

    geometry: Geometry
    count: int
    rng: np.random.Generator
    fixed: tuple[tuple[int, float], ...] = ()
    boundary: bool = False
    method: Sampling = "random"

    def draw(self, method: Sampling | None = None) -> SampleBatch:
        """Use the geometry's default training or boundary sampler."""
        if self.boundary:
            points, normals = self.geometry.boundary(self.count, self.rng)
            return SampleBatch(points, normals)
        return SampleBatch(self.geometry.sample(self.count, self.rng, fixed=self.fixed,
                                                method=self.method if method is None else method))


PointGenerator: TypeAlias = Callable[[SampleRequest], SampleBatch | ArrayLike]
GeneratorSpec: TypeAlias = str | Mapping[str, object]
GeneratorInput: TypeAlias = PointGenerator | GeneratorSpec

_GENERATOR_FIELDS = {
    "uniform": (), "latin": (), "halton": (), "hammersley": (), "sobol": (),
    "grid": ("shape", "endpoints"), "chebyshev": ("shape", "endpoints"), "gauss_legendre": ("shape",),
    "point_cloud": ("points", "normals", "weights", "replace"),
}
GENERATOR_KINDS = tuple(_GENERATOR_FIELDS)


@dataclass(frozen=True)
class RandomSampler:
    """Draw random or Latin-hypercube points using the request's geometry."""

    method: Sampling = "random"

    def __post_init__(self):
        if self.method not in ("random", "latin"):
            raise ValueError("RandomSampler method must be random or latin")

    def __call__(self, request: SampleRequest) -> SampleBatch:
        return request.draw(self.method)


@dataclass(frozen=True)
class Halton:
    """Generate a seed-shifted Halton sequence for interiors and coordinate slices."""

    def __call__(self, request: SampleRequest) -> SampleBatch:
        low, high, free = _quasi_axes(request, "Halton")
        bases = _prime_bases(len(free))
        shifts = request.rng.random(len(free))
        cursor = 1

        def draw(count):
            nonlocal cursor
            indexes = np.arange(cursor, cursor + count, dtype=np.int64)
            cursor += count
            points = np.broadcast_to(low, (count, len(low))).copy()
            for axis, base, shift in zip(free, bases, shifts):
                fraction = _radical_inverse(indexes, base)
                points[:, axis] += (high[axis] - low[axis]) * ((fraction + shift) % 1.)
            return points

        return _accept_quasi_points(request, draw, "Halton")


@dataclass(frozen=True)
class Hammersley:
    """Draw seed-shifted Hammersley sets for interiors and coordinate slices."""

    def __call__(self, request: SampleRequest) -> SampleBatch:
        low, high, free = _quasi_axes(request, "Hammersley")
        bases = _prime_bases(len(free) - 1)

        def draw(count):
            indexes = np.arange(count, dtype=np.int64)
            unit = np.column_stack(((indexes + .5) / count,
                                    *(_radical_inverse(indexes, base) for base in bases)))
            return (unit + request.rng.random(len(free))) % 1.

        return _quasi_points(request, low, high, free, draw, "Hammersley")


@dataclass(frozen=True)
class Sobol:
    """Draw scrambled Sobol points through the optional SciPy sampler."""

    def __call__(self, request: SampleRequest) -> SampleBatch:
        low, high, free = _quasi_axes(request, "Sobol")
        engine = None

        def draw(count):
            nonlocal engine
            if engine is None:
                try:
                    from scipy.stats import qmc
                except ImportError as error:
                    raise RuntimeError("Install nexde[qmc] to use the Sobol generator") from error
                # The request RNG state determines the scramble across checkpoints.
                seed = int(request.rng.integers(0, 2**63, dtype=np.uint64))
                engine = qmc.Sobol(len(free), rng=seed)
            if engine.num_generated or count <= 1 or count.bit_count() == 1:
                return engine.random(count)
            # Keep the exact prefix for arbitrary counts. The first call to SciPy
            # uses one point, so only the requested remainder is generated.
            return np.concatenate((engine.random_base2(0), engine.random(count - 1)))

        return _quasi_points(request, low, high, free, draw, "Sobol")


def _quasi_axes(request, name):
    if request.boundary:
        raise ValueError(f"{name} samples interiors or coordinate slices")
    bounds = request.geometry.bounds.copy()
    for axis, value in request.fixed:
        bounds[axis] = value
    low, high = bounds.T
    return low, high, np.flatnonzero(low != high)


def _quasi_points(request, low, high, free, draw, name):
    def propose(count):
        points = np.broadcast_to(low, (count, len(low))).copy()
        if len(free):
            points[:, free] += (high[free] - low[free]) * draw(count)
        return points

    return _accept_quasi_points(request, propose, name)


def _accept_quasi_points(request, draw, name):
    if isinstance(request.geometry, Box):
        return SampleBatch(draw(request.count))

    def candidates(count):
        points = draw(count)
        return points[request.geometry.contains(points)]

    points = _rejection(request.count, candidates, f"{name} found too few points inside the selected geometry")
    return SampleBatch(points)


def _radical_inverse(indexes, base):
    fraction = np.zeros(len(indexes))
    place = 1. / base
    while indexes.any():
        fraction += (indexes % base) * place
        indexes = indexes // base
        place /= base
    return fraction


def _prime_bases(count):
    primes = []
    candidate = 2
    while len(primes) < count:
        limit = isqrt(candidate)
        if all(candidate % prime for prime in primes if prime <= limit):
            primes.append(candidate)
        candidate += 1
    return primes


@dataclass(frozen=True)
class Grid:
    """Draw a Cartesian grid in the unfixed coordinate axes."""

    shape: tuple[int, ...] | int
    endpoints: bool = False

    def __post_init__(self):
        object.__setattr__(self, "shape", _grid_shape(self.shape))

    def __call__(self, request: SampleRequest) -> np.ndarray:
        coordinates = []
        for lo, hi, n in _grid_axes(request, self.shape):
            if n is None:
                coordinates.append([lo])
            else:
                coordinates.append(np.linspace(lo, hi, n) if self.endpoints
                                   else np.linspace(lo, hi, n + 2)[1:-1])
        return _grid_points(coordinates)


@dataclass(frozen=True)
class Chebyshev:
    """Draw a tensor grid of Chebyshev roots or endpoint-inclusive extrema."""

    shape: tuple[int, ...] | int
    endpoints: bool = False

    def __post_init__(self):
        object.__setattr__(self, "shape", _grid_shape(self.shape))
        if type(self.endpoints) is not bool:
            raise ValueError("Chebyshev endpoints must be a boolean")

    def __call__(self, request: SampleRequest) -> np.ndarray:
        coordinates = []
        for lo, hi, n in _grid_axes(request, self.shape):
            if n is None:
                coordinates.append([lo])
                continue
            inclusive = self.endpoints and n > 1
            angles = np.linspace(0., np.pi, n) if inclusive else np.pi * (np.arange(n) + .5) / n
            rows = lo + (hi - lo) * (.5 - .5*np.cos(angles))
            if inclusive:
                rows[0], rows[-1] = lo, hi
            coordinates.append(rows)
        return _grid_points(coordinates)


def _grid_shape(shape):
    try:
        shape = (shape,) if type(shape) is int else tuple(shape)
    except TypeError as error:
        raise ValueError("grid shape needs a positive integer per unfixed coordinate") from error
    if any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("grid shape needs a positive integer per unfixed coordinate")
    return shape


def _grid_axes(request, shape):
    fixed = dict(request.fixed)
    bounds = request.geometry.bounds
    _check_grid(shape, len(bounds) - len(fixed), request.count, request.boundary)
    orders = iter(shape)
    return [(fixed[axis], fixed[axis], None) if axis in fixed else (lo, hi, next(orders))
            for axis, (lo, hi) in enumerate(bounds)]


def _check_grid(shape, dimensions, count, boundary):
    if boundary:
        raise ValueError("a grid needs an explicit coordinate slice to sample a boundary")
    if len(shape) != dimensions or prod(shape) != count:
        raise ValueError(f"grid shape must cover {dimensions} unfixed axes and contain {count} points")


def _grid_points(coordinates):
    return np.stack(np.meshgrid(*coordinates, indexing="ij"), axis=-1).reshape(-1, len(coordinates))


@lru_cache(maxsize=32)
def _unit_gauss(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = .5*(nodes + 1), .5*weights
    nodes.flags.writeable = weights.flags.writeable = False
    return nodes, weights


@dataclass(frozen=True)
class GaussLegendre:
    """Tensor-product quadrature with volume weights on supported stationary and moving domains."""

    shape: tuple[int, ...] | int

    def __post_init__(self):
        object.__setattr__(self, "shape", _grid_shape(self.shape))

    def __call__(self, request: SampleRequest) -> SampleBatch:
        mapping = _check_gauss(request.geometry, request.fixed)
        axes, factors = [], []
        for lo, hi, order in _grid_axes(request, self.shape):
            if order is None:
                axes.append([lo] if mapping is None else [0.])
                factors.append([1.])
            else:
                nodes, weights = _unit_gauss(order)
                axes.append(lo + nodes*(hi - lo) if mapping is None else nodes)
                factors.append(weights)
        weights = np.prod(_grid_points(factors), axis=1)
        points = _grid_points(axes)
        if mapping is not None:
            points, density = mapping.points_and_density(points, request.fixed)
            weights *= density
            for axis, value in request.fixed:
                points[:, axis] = value
        return SampleBatch(points, weights=weights)


@dataclass(frozen=True)
class PointCloud:
    """Sample from supplied points and optional normals in matching rows."""

    points: ArrayLike
    normals: ArrayLike | None = None
    replace: bool = False
    weights: ArrayLike | None = None

    def __post_init__(self):
        points = np.array(self.points, dtype=float, copy=True)
        if points.ndim != 2 or not all(points.shape) or not np.isfinite(points).all():
            raise ValueError("PointCloud needs a nonempty finite point matrix")
        points.flags.writeable = False
        object.__setattr__(self, "points", points)
        if self.normals is not None:
            normals = np.array(self.normals, dtype=float, copy=True)
            _check_normals(normals, points.shape, "PointCloud")
            normals.flags.writeable = False
            object.__setattr__(self, "normals", normals)
        if self.weights is not None:
            weights = normalized_weights(self.weights, len(points))
            weights.flags.writeable = False
            object.__setattr__(self, "weights", weights)

    def __call__(self, request: SampleRequest) -> SampleBatch:
        if not self.replace and request.count > len(self.points):
            raise ValueError(f"PointCloud has {len(self.points)} rows and the sampler requested {request.count}")
        rows = request.rng.choice(len(self.points), request.count, replace=self.replace)
        normals = None if self.normals is None else self.normals[rows]
        weights = None if self.weights is None else self.weights[rows]
        return SampleBatch(self.points[rows], normals, weights)


def _check_normals(normals, shape, label):
    if (normals.shape != shape or not np.isfinite(normals).all()
            or not np.allclose(np.linalg.norm(normals, axis=1), 1.)):
        raise ValueError(f"{label} needs one outward unit normal per point")


def make_generator(spec: GeneratorSpec) -> PointGenerator:
    """Build a sampler from a name or a mapping with a type and its options."""
    if isinstance(spec, str):
        spec = {"type": spec}
    if not isinstance(spec, Mapping):
        raise ValueError("a generator spec must be a name or an object with a type")
    kind = spec.get("type")
    if not isinstance(kind, str) or kind not in _GENERATOR_FIELDS:
        raise ValueError(f"generator type must be one of {', '.join(GENERATOR_KINDS)}")
    options = dict(spec)
    del options["type"]
    extra = options.keys() - set(_GENERATOR_FIELDS[kind])
    if extra:
        raise ValueError(f"{kind} has unknown generator options {sorted(map(str, extra))}")
    for option in ("endpoints", "replace"):
        if option in options and type(options[option]) is not bool:
            raise ValueError(f"{kind} {option} must be a boolean")
    if kind in ("uniform", "latin"):
        return RandomSampler("random" if kind == "uniform" else "latin")
    sequences = {"halton": Halton, "hammersley": Hammersley, "sobol": Sobol}
    if kind in sequences:
        return sequences[kind]()
    required = "points" if kind == "point_cloud" else "shape"
    if required not in options:
        raise ValueError(f"{kind} requires {required}")
    constructor = {"grid": Grid, "chebyshev": Chebyshev, "gauss_legendre": GaussLegendre,
                   "point_cloud": PointCloud}[kind]
    return constructor(**options)


def _checked_generator(generator, label):
    if generator is None or callable(generator):
        return generator
    try:
        return make_generator(generator)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{label}: {error}") from error


def _grid_count(generator):
    return prod(generator.shape) if isinstance(generator, (Grid, Chebyshev, GaussLegendre)) else None


def _check_gauss(geometry, fixed):
    try:
        mapping = _quadrature_mapping(geometry)
    except ValueError as error:
        raise ValueError(f"GaussLegendre {error}") from error
    if mapping is not None and any(axis in mapping.axes for axis, _ in fixed):
        raise ValueError("GaussLegendre coordinate slices must fix only box axes of an extrusion or the moving time axis")
    return mapping


def _validate_generator(generator, geometry, count, label, *, fixed=(), boundary=False):
    try:
        if isinstance(generator, (Halton, Hammersley, Sobol)) and boundary:
            raise ValueError(f"{type(generator).__name__} samples interiors or coordinate slices")
        if isinstance(generator, (Grid, Chebyshev, GaussLegendre)):
            _check_grid(generator.shape, len(geometry.bounds) - len(fixed), count, boundary)
            if isinstance(generator, GaussLegendre):
                _check_gauss(geometry, fixed)
        if isinstance(generator, PointCloud):
            if generator.points.shape[1] != len(geometry.bounds):
                raise ValueError(f"PointCloud needs {len(geometry.bounds)} columns")
            if not generator.replace and count > len(generator.points):
                raise ValueError(f"PointCloud has {len(generator.points)} rows and the sampler requested {count}")
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from error


def sample_points(domain: Geometry | ArrayLike, count: int | None = None, *, generator: GeneratorInput = "uniform",
                  seed: int = 0, fixed: Mapping[int, float] | None = None, boundary: bool = False) -> SampleBatch:
    """Sample a geometry or box bounds, optionally fixing coordinate columns."""
    geometry = domain if isinstance(domain, Geometry) else Box(domain)
    sampler = _checked_generator(generator, "generator")
    count = _grid_count(sampler) if count is None else count
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer for this generator")
    if type(seed) is not int or seed < 0 or type(boundary) is not bool:
        raise ValueError("seed must be a nonnegative integer and boundary must be a boolean")
    if fixed is not None and not isinstance(fixed, Mapping):
        raise ValueError("fixed must map coordinate indexes to values")
    selection = tuple((fixed or {}).items())
    if boundary and selection:
        raise ValueError("use fixed for a coordinate slice or boundary=True for the whole boundary")
    for axis, value in selection:
        if (type(axis) is not int or not 0 <= axis < len(geometry.bounds) or isinstance(value, bool)
                or not isinstance(value, Real) or not isfinite(value)
                or not geometry.bounds[axis, 0] <= value <= geometry.bounds[axis, 1]):
            raise ValueError("fixed needs valid coordinate indexes and finite values inside their bounds")
    _validate_generator(sampler, geometry, count, "generator", fixed=selection, boundary=boundary)
    return _draw(sampler, geometry, count, np.random.default_rng(seed), method="random", label="generator",
                 fixed=selection, boundary=boundary)


def _draw(generator, geometry, count, rng, *, method, label, fixed=(), boundary=False):
    request = SampleRequest(geometry, count, rng, fixed, boundary, method)
    if generator is None:
        return request.draw()
    provided = generator(request)
    batch = provided if isinstance(provided, SampleBatch) else SampleBatch(provided)
    source = np.asarray(batch.points)
    shape = (count, len(geometry.bounds))
    if source.shape != shape or source.dtype.kind not in "fiu" or not np.isfinite(source).all():
        raise ValueError(f"{label} must return {count} finite point rows with {shape[1]} coordinates")
    points = source.astype(float, copy=True)
    precision = np.finfo(source.dtype).eps if source.dtype.kind == "f" else np.finfo(float).eps
    for axis, value in fixed:
        if np.any(np.abs(points[:, axis] - value) > 4*precision*max(1., abs(value))):
            raise ValueError(f"{label} returned points away from fixed axis {axis} at {value}")
        points[:, axis] = value
    if boundary:
        lo, hi = geometry.bounds.T
        included = ((lo <= points) & (points <= hi)).all(axis=1)
    else:
        included = geometry.contains(points)
    if not included.all():
        raise ValueError(f"{label} returned points outside the geometry")
    normals = None
    if batch.normals is not None:
        normals = np.array(batch.normals, dtype=float, copy=True)
        _check_normals(normals, shape, label)
    weights = None if batch.weights is None else normalized_weights(batch.weights, count)
    return SampleBatch(points, normals, weights)
