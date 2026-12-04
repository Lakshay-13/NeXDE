"""Volume and exterior-surface sampling on conforming simplex meshes."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math

import numpy as np
from numpy.typing import ArrayLike

from .geometry import Geometry, Sampling, _box_draw


@dataclass(frozen=True)
class _CellBounds:
    lower: np.ndarray
    upper: np.ndarray
    cells: np.ndarray | None
    children: tuple["_CellBounds", ...] = ()


def _tree(indices, lower, upper, centers):
    lo, hi = lower[indices].min(axis=0), upper[indices].max(axis=0)
    if len(indices) <= 8:
        return _CellBounds(lo, hi, indices)
    axis = np.argmax(np.ptp(centers[indices], axis=0))
    order = indices[np.argsort(centers[indices, axis], kind="stable")]
    middle = len(order) // 2
    children = tuple(_tree(side, lower, upper, centers) for side in (order[:middle], order[middle:]))
    return _CellBounds(lo, hi, None, children)


def _mixture(corners, cdf, count, rng, method):
    dimensions = corners.shape[1] - 1
    uniforms = _box_draw(np.broadcast_to([0., 1.], (dimensions + 1, 2)), count, rng, method)
    cells = np.searchsorted(cdf, cdf[-1] * uniforms[:, 0], side="right")
    stops = np.sort(uniforms[:, 1:], axis=1)
    weights = np.diff(stops, axis=1, prepend=0., append=1.)
    return np.einsum("ni,nik->nk", weights, corners[cells]), cells


class SimplexMesh(Geometry):
    """A conforming region defined by triangles in 2D or tetrahedra in 3D.

    Exterior facets follow the lexicographic order of their sorted vertex IDs.
    Boundary normals and measures use the same rows. Cell volumes follow cells.
    """

    def __init__(self, vertices, cells):
        points, cells = np.array(vertices, dtype=float, copy=True), np.array(cells, copy=True)
        if points.ndim != 2 or points.shape[1] not in (2, 3) or not np.isfinite(points).all():
            raise ValueError("mesh vertices need two or three finite coordinate columns")
        dimensions = points.shape[1]
        if (cells.ndim != 2 or cells.shape[1] != dimensions + 1 or not len(cells)
                or cells.dtype.kind not in "iu" or np.any(cells < 0) or np.any(cells >= len(points))):
            raise ValueError("mesh cells need three triangle or four tetrahedron vertex indices in range")
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("mesh vertex positions must be distinct")
        self.vertices, self.cells = points, cells
        self.vertices.flags.writeable = self.cells.flags.writeable = False
        self._corners = points[cells]
        self._origins = self._corners[:, 0]
        edges = (self._corners[:, 1:] - self._origins[:, None]).swapaxes(1, 2)
        signed = np.linalg.det(edges)
        determinant = np.abs(signed)
        if not np.isfinite(determinant).all() or np.any(determinant == 0):
            raise ValueError("mesh cells must have finite nonzero volume")
        self._cell_orientation = np.signbit(signed)
        self._cell_orientation.flags.writeable = False
        try:
            self._inverse = np.linalg.inv(edges)
        except np.linalg.LinAlgError as error:
            raise ValueError("mesh cells must have finite nonzero volume") from error
        if not np.isfinite(self._inverse).all():
            raise ValueError("mesh cell coordinates are too ill-conditioned to sample")
        volumes = determinant / math.factorial(dimensions)

        # The gradient of each barycentric coordinate points into its opposite vertex.
        gradients = np.concatenate((-self._inverse.sum(axis=1, keepdims=True), self._inverse), axis=1)
        gradients = gradients.reshape(-1, dimensions)
        gradient_lengths = np.linalg.norm(gradients, axis=1)
        if not np.isfinite(gradient_lengths).all() or np.any(gradient_lengths <= 0):
            raise ValueError("mesh facet normals must have finite nonzero length")
        normals = -gradients / gradient_lengths[:, None]
        local_faces = [np.delete(np.arange(dimensions + 1), i) for i in range(dimensions + 1)]
        faces = cells[:, local_faces].reshape(-1, dimensions)
        _, first, groups, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True,
                                              return_inverse=True, return_counts=True)
        if np.any(counts > 2):
            raise ValueError("each mesh facet may belong to at most two cells")
        shared = np.flatnonzero(counts[groups] == 2)
        pairs = shared[np.argsort(groups[shared], kind="stable")].reshape(-1, 2)
        if np.any(np.sum(normals[pairs[:, 0]] * normals[pairs[:, 1]], axis=1) >= 0):
            raise ValueError("cells sharing a mesh facet must lie on opposite sides")
        exterior = first[counts == 1]
        self._facets = points[faces[exterior]]
        self._normals = normals[exterior]
        areas = dimensions * volumes[exterior // (dimensions + 1)] * gradient_lengths[exterior]
        if (not len(exterior) or np.any(areas <= 0) or np.any(volumes <= 0)
                or not np.isfinite(areas).all()):
            raise ValueError("mesh needs positive volumes and a finite exterior")
        self._volume_cdf = np.cumsum(volumes / volumes.max())
        self._area_cdf = np.cumsum(areas / areas.max())
        self.boundary_facets = faces[exterior]
        self.boundary_normals = self._normals
        self.boundary_areas = areas
        self.cell_volumes = volumes
        for array in (self.boundary_facets, self.boundary_normals, self.boundary_areas, self.cell_volumes):
            array.flags.writeable = False

        low, high = self._corners.min(axis=1), self._corners.max(axis=1)
        self.bounds = np.stack((low.min(axis=0), high.max(axis=0)), axis=1)
        self._tree = _tree(np.arange(len(cells)), low, high, self._corners.mean(axis=1))
        self._tolerance = 64 * np.finfo(float).eps
        self._length_tolerance = self._tolerance * np.max(np.abs(self.bounds), axis=1)

    def contains(self, points: np.ndarray) -> np.ndarray:
        cloud = np.asarray(points)
        if cloud.ndim != 2 or cloud.shape[1] != len(self.bounds):
            raise ValueError("mesh points need one column per spatial axis")
        inside = np.zeros(len(cloud), dtype=bool)

        def check(node, rows):
            cloud_rows = cloud[rows]
            in_box = np.all((cloud_rows >= node.lower - self._length_tolerance)
                            & (cloud_rows <= node.upper + self._length_tolerance), axis=1)
            rows = rows[in_box & ~inside[rows]]
            if not len(rows):
                return
            if node.cells is None:
                for child in node.children:
                    check(child, rows)
                return
            delta = cloud[rows, None, :] - self._origins[node.cells]
            scaled = np.einsum("cij,ncj->nci", self._inverse[node.cells], delta)
            positive = (scaled >= -self._tolerance).all(axis=2)
            admissible = positive & (scaled.sum(axis=2) <= 1 + self._tolerance)
            inside[rows] = admissible.any(axis=1)

        check(self._tree, np.arange(len(cloud)))
        return inside

    def sample(self, count: int, rng: np.random.Generator, *, fixed=(), method: Sampling = "random"):
        if fixed:
            return super().sample(count, rng, fixed=fixed, method=method)
        return _mixture(self._corners, self._volume_cdf, count, rng, method)[0]

    def boundary(self, count: int, rng: np.random.Generator):
        points, facets = _mixture(self._facets, self._area_cdf, count, rng, "random")
        return points, self._normals[facets]


@dataclass(frozen=True)
class MeshData:
    """Per-vertex data on a simplex mesh, optionally sampled at several times.

    Pass frame_vertices with shape (times, vertices, dimensions) for moving coordinates.
    All frames share the vertex and cell indices of mesh.
    """

    mesh: SimplexMesh
    inputs: Mapping[str, ArrayLike] | ArrayLike | None = None
    observations: Mapping[str, ArrayLike] | None = None
    observation_weights: Mapping[str, ArrayLike] | None = None
    physics_weights: ArrayLike | None = None
    boundary_tags: Mapping[str, ArrayLike] | None = None
    times: ArrayLike | None = None
    frame_vertices: ArrayLike | None = None


def _real_array(values, label):
    try:
        result = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} needs a rectangular numeric array") from error
    if result.dtype.kind not in "biuf" or not np.isfinite(result).all():
        raise ValueError(f"{label} needs finite real numbers")
    return result


def _mesh_edges(mesh):
    """Store each oriented topological edge once, ordered by its receiver."""
    source, receiver = np.where(~np.eye(mesh.cells.shape[1], dtype=bool))
    edges = np.unique(np.stack((mesh.cells[:, receiver], mesh.cells[:, source]), axis=-1).reshape(-1, 2), axis=0)
    # SimplexMesh already checks every index against the vertex count.
    receivers = edges[:, 0].astype(np.intp, copy=False)
    degree = np.bincount(receivers, minlength=len(mesh.vertices))
    if np.any(degree == 0):
        raise ValueError("each mesh operator vertex must be incident to at least one cell")
    return edges, degree


@dataclass(frozen=True)
class _MeshTimeline:
    start: int
    times: np.ndarray
    weights: np.ndarray
    moving: bool

    @property
    def stop(self):
        return self.start + len(self.times)


@dataclass(frozen=True, eq=False)
class _MeshBatch:
    data: tuple[MeshData, ...]
    input_fields: tuple[str, ...]
    points: np.ndarray
    offsets: tuple[int, ...]
    edges: np.ndarray
    degree: np.ndarray
    boundary: np.ndarray
    masses: tuple[np.ndarray, ...]
    timelines: tuple[_MeshTimeline, ...] = ()

    def __len__(self):
        return len(self.points)

    def split(self, values):
        return tuple(values[a:b] for a, b in zip(self.offsets, self.offsets[1:]))

    def unpack(self, values):
        if not self.timelines:
            return self.split(values)
        return tuple(values[self.offsets[series.start]:self.offsets[series.stop]].reshape(
            len(series.times), len(self.masses[series.start]), *values.shape[1:]) for series in self.timelines)

    def shards(self, count):
        """Balance whole meshes or time trajectories and retain their global row indices."""
        series = self.timelines
        bounds = (tuple((row.start, row.stop) for row in series) if series else
                  tuple((i, i+1) for i in range(len(self.data))))
        if len(bounds) < count:
            raise ValueError(f"sharing a mesh fit across {count} devices needs at least {count} independent "
                             f"meshes or complete trajectories, got {len(bounds)}")
        offsets = self.offsets
        edge_offsets = np.r_[0, np.cumsum(self.degree)]
        work = [edge_offsets[offsets[stop]] - edge_offsets[offsets[start]] + offsets[stop] - offsets[start]
                for start, stop in bounds]
        loads, assigned = [0] * count, [[] for _ in range(count)]
        for index in sorted(range(len(bounds)), key=work.__getitem__, reverse=True):
            rank = min(range(count), key=loads.__getitem__)
            assigned[rank].append(index)
            loads[rank] += work[index]

        for indices in assigned:
            frames, rows, edges, local_offsets, local_series = [], [], [], [0], []
            for index in sorted(indices):
                start, stop = bounds[index]
                if series:
                    local_series.append(replace(series[index], start=len(frames)))
                a, b = offsets[start], offsets[stop]
                offset = local_offsets[-1]
                frames.extend(range(start, stop))
                rows.append(np.arange(a, b, dtype=np.intp))
                edges.append(self.edges[edge_offsets[a]:edge_offsets[b]] - a + offset)
                local_offsets.extend(offset + end - a for end in offsets[start+1:stop+1])
            rows = np.concatenate(rows)
            local = _MeshBatch(tuple(self.data[i] for i in frames), self.input_fields, self.points[rows],
                               tuple(local_offsets), np.concatenate(edges), self.degree[rows], self.boundary[rows],
                               tuple(self.masses[i] for i in frames), tuple(local_series))
            yield rows, local

    @property
    def vertex_counts(self):
        return (tuple(len(self.masses[series.start]) for series in self.timelines) if self.timelines
                else tuple(map(len, self.masses)))

    @property
    def frame_weights(self):
        volumes = [entry.mesh.cell_volumes for entry in self.data] if self.moving else None
        return self.integration_weights(volumes)

    @property
    def moving(self):
        return any(series.moving for series in self.timelines)

    def integration_weights(self, measures):
        if not self.timelines:
            return None
        pieces = []
        for series in self.timelines:
            weights = series.weights
            if series.moving and measures is not None:
                frames = measures[series.start:series.stop]
                scale = max(values.max() for values in frames)
                weights = weights * np.array([(values / scale).sum() for values in frames])
                weights /= weights.sum()
            pieces.append(weights)
        return np.concatenate(pieces)

    def topology_arrays(self):
        """Describe the graph in the training objective signature."""
        spatial = self.points, self.edges, np.asarray(self.offsets, dtype=np.int64), *(row.mesh.cells for row in self.data)
        if not self.timelines:
            return spatial
        starts = np.asarray([series.start for series in self.timelines], dtype=np.int64)
        return *spatial, starts


def _time_array(raw, frames, shape, label):
    array = _real_array(raw, label)
    if array.shape == shape:
        return np.broadcast_to(array, (frames, *shape))
    if array.shape != (frames, *shape):
        raise ValueError(f"{label} needs shape {shape} or {(frames, *shape)}")
    return array


def _time_fields(raw, frames, vertices, label, input_count=None):
    if raw is None:
        return (None,) * frames
    if isinstance(raw, Mapping):
        columns = {key: _time_array(value, frames, (vertices,), f"{label} {key!r}") for key, value in raw.items()}
        return tuple({key: column[i] for key, column in columns.items()} for i in range(frames))
    if input_count is None:
        raise ValueError(f"{label} must map output field names to nodal values")
    return _time_array(raw, frames, (vertices, input_count), label)


def _frame_meshes(row, count, label):
    if row.frame_vertices is None:
        return (row.mesh,) * count, False
    coordinates = _real_array(row.frame_vertices, f"{label} frame_vertices")
    shape = (count, *row.mesh.vertices.shape)
    if coordinates.shape != shape:
        raise ValueError(f"{label} frame_vertices needs shape {shape}")
    frames = []
    previous = row.mesh
    for index, vertices in enumerate(coordinates):
        if not np.array_equal(vertices, previous.vertices):
            try:
                previous = (row.mesh if np.array_equal(vertices, row.mesh.vertices)
                            else SimplexMesh(vertices, row.mesh.cells))
            except ValueError as error:
                raise ValueError(f"{label} frame {index}: {error}") from error
        if frames and not np.array_equal(frames[0]._cell_orientation, previous._cell_orientation):
            raise ValueError(f"{label} frame {index} changes the orientation of a mesh cell")
        frames.append(previous)
    return frames, any(mesh is not frames[0] for mesh in frames)


def _mesh_frames(rows, input_count):
    frames, timelines = [], []
    for sample, row in enumerate(rows):
        if row.times is None:
            raise ValueError(f"mesh {sample} needs times for the declared time axis")
        times = np.array(_real_array(row.times, f"mesh {sample} times"), dtype=float, copy=True)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
            raise ValueError(f"mesh {sample} times must be a nonempty vector of finite values")
        if not math.isfinite(float(times[-1]) - float(times[0])):
            raise ValueError(f"mesh {sample} needs a finite time span")
        gaps = np.diff(times)
        if not np.isfinite(gaps).all() or np.any(gaps <= 0):
            raise ValueError(f"mesh {sample} times must be strictly increasing with finite intervals")
        count, vertices = len(times), len(row.mesh.vertices)
        weights = np.ones(1)
        if len(gaps):
            scaled = gaps / gaps.max()
            weights = (np.r_[0., scaled] + np.r_[scaled, 0.]) / (2 * scaled.sum())
        times.flags.writeable = weights.flags.writeable = False
        meshes, moving = _frame_meshes(row, count, f"mesh {sample}")
        timelines.append(_MeshTimeline(len(frames), times, weights, moving))
        inputs = _time_fields(row.inputs, count, vertices, f"mesh {sample} inputs", input_count)
        observations = _time_fields(row.observations, count, vertices, f"mesh {sample} observations")
        target_weights = _time_fields(row.observation_weights, count, vertices, f"mesh {sample} observation weights")
        physics = ((None,) * count if row.physics_weights is None else
                   _time_array(row.physics_weights, count, (vertices,), f"mesh {sample} physics weights"))
        frames.extend(MeshData(mesh, x, y, w, p, row.boundary_tags)
                      for mesh, x, y, w, p in zip(meshes, inputs, observations, target_weights, physics))
    return frames, tuple(timelines)


def _pack_mesh_data(data, axes, fields, *, timed=False):
    rows = (data,) if isinstance(data, MeshData) else data
    if not isinstance(rows, (list, tuple)) or not rows or any(not isinstance(row, MeshData) for row in rows):
        raise ValueError("mesh input must be a MeshData or a nonempty list or tuple of MeshData")
    for sample, row in enumerate(rows):
        if not isinstance(row.mesh, SimplexMesh) or row.mesh.vertices.shape[1] != len(axes):
            raise ValueError(f"mesh {sample} needs a SimplexMesh with {len(axes)} coordinate columns")
        if not timed and row.times is not None:
            raise ValueError(f"mesh {sample} provides times without a declared time axis")
        if not timed and row.frame_vertices is not None:
            raise ValueError(f"mesh {sample} provides frame_vertices without a declared time axis")
    timelines, times = (), None
    if timed:
        rows, timelines = _mesh_frames(rows, len(fields))
        times = np.concatenate([series.times for series in timelines])
    points, edges, degrees, boundaries, masses = [], [], [], [], []
    offsets = [0]
    topology = {}
    for sample, row in enumerate(rows):
        mesh = row.mesh
        count = len(mesh.vertices)
        raw = row.inputs
        if isinstance(raw, Mapping):
            if raw.keys() != set(fields):
                raise ValueError(f"mesh {sample} inputs must contain exactly {fields}")
            columns = [_real_array(raw[name], f"mesh {sample} input {name!r}") for name in fields]
            if any(column.shape != (count,) for column in columns):
                raise ValueError(f"each input on mesh {sample} needs {count} nodal values")
            inputs = np.column_stack(columns) if columns else np.empty((count, 0))
        elif raw is None and not fields:
            inputs = np.empty((count, 0))
        else:
            inputs = _real_array(raw, f"mesh {sample} inputs")
            if inputs.shape != (count, len(fields)):
                raise ValueError(f"mesh {sample} inputs must have shape {(count, len(fields))}")
        if id(mesh) not in topology:
            local_edges, degree = _mesh_edges(mesh)
            boundary = np.zeros(count, dtype=bool)
            boundary[mesh.boundary_facets.reshape(-1)] = True
            mass = np.zeros(count, dtype=float)
            fraction = mesh.cell_volumes / mesh.cell_volumes.max() / mesh.cells.shape[1]
            np.add.at(mass, mesh.cells, fraction[:, None])
            mass /= mass.sum()
            mass.flags.writeable = False
            topology[id(mesh)] = local_edges, degree, boundary, mass
        local_edges, degree, boundary, mass = topology[id(mesh)]
        coordinates = (mesh.vertices,) if times is None else (mesh.vertices, np.full(count, times[sample]))
        points.append(np.column_stack((*coordinates, inputs)))
        edges.append(local_edges + offsets[-1])
        degrees.append(degree)
        boundaries.append(boundary)
        masses.append(mass)
        offsets.append(offsets[-1] + count)
    arrays = tuple(np.concatenate(seq) for seq in (points, edges, degrees, boundaries))
    for array in arrays:
        array.flags.writeable = False
    points, edges, degree, boundary = arrays
    return _MeshBatch(tuple(rows), fields, points, tuple(offsets), edges, degree, boundary, tuple(masses), timelines)
