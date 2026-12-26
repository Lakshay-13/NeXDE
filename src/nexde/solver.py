"""Build a network and minimize collocation losses on a chosen device."""

from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import repeat
import math
from numbers import Real
import sys

import numpy as np

from ._checkpoint import encode_npz, objective_signature, read_spec, save_npz
from ._data_parallel import DataParallel, data_parallel_devices
from ._dgm import DGMJets
from ._fourier import FourierDifferentiation, FourierJets, GridLayout, grid_plan
from ._fractional_affine import compact as compact_fractional
from ._gpu_jets import eager_cuda_activation, eager_metal_activation, gpu_activation
from ._lbfgs import LBFGS, normalize_line_search
from ._mesh_equivariance import MeshEquivariance, _MeshEquivariance, _mesh_positional_encoding
from ._mesh_spectral import _temporal_modes
from ._meshgraph import MeshJets, MeshShardJets
from ._multifidelity import MultiFidelityJets
from ._pointwise_mse import bind_numpy_affine_mse
from ._readout import ReadoutLeastSquares
from ._readout_projection import bind_readout_projection, projected_loss_and_gradient
from ._activation import (ActivationSpec, AdaptiveActivation, activation_name, activation_schedule,
                          adaptive_activation_mode, bind_activations, scaled_affine_pullback, scaled_affines,
                          stage_activations)
from ._operator import OperatorJets, predict_grid as _operator_grid
from .backend import Backend, _CUDA_CAPTURED_ADAM_OPTIONS, _CUDA_VENDOR_GEMM_OPTIONS, _cuda_xla_combines_affines
from .constraints import BoundConstraints, FeatureMap, HardConstraint, fixed_graph
from .expression import EquationGraph, Expr
from .jets import JetPlan, forward, grouped_forward, grouped_pullback, pullback
from .losses import LOSS_NAMES, Loss, normalized_weights, value_and_gradient
from .mesh import MeshData, _MeshBatch, _pack_mesh_data


_XLA_BLOCK_UPDATES = 50
_CUDA_XLA_STATIC_JET_ROWS = 8192
_CUDA_XLA_NARROW_PRODUCT_ROWS = 4096
_OBSERVATION_TILE_ROWS = 512
_MIN_TILED_OBSERVATIONS = 4096
OPTIMIZERS = ("adam", "lbfgs", "readout")

# Operator solvers need grid/mesh metadata to validate a saved objective before
# Trainer.load restores the actual model. Do not initialize throwaway parameters.
_LAYOUT_ONLY = object()


def _point_array(points, backend, dimensions):
    array = backend.array(points)
    if array.ndim != 2 or array.shape[1] != dimensions or array.shape[0] < 1:
        raise ValueError(f"points must be a nonempty array with {dimensions} columns")
    return array


@lru_cache(maxsize=16)
def _jax_value_prediction(jax, xp, activations, adaptive_activation, *, batched=False, cuda_vendor_gemm=False):
    plan = JetPlan.from_derivatives((), 0)
    bound_activations = bind_activations(activations, 0)

    def evaluate(parameters, points, constraints=()):
        weights = scaled_affines(parameters, adaptive_activation)
        jet, _ = forward(weights, points, plan, xp, retain=False, activations=bound_activations)
        values = jet[0]
        if not constraints:
            return values
        columns = []
        for component, fixed in enumerate(constraints):
            value = values[:, component]
            if fixed is not None:
                lift, factor = fixed
                value = lift[0] + factor[0] * value
            columns.append(value)
        return xp.stack(columns, axis=-1)

    if batched:
        evaluate = jax.vmap(evaluate, in_axes=(0, None, None))
    if cuda_vendor_gemm:
        # Value-only evaluation can cheaply compile with vendor GEMM independently of Adam.
        options = {**_CUDA_VENDOR_GEMM_OPTIONS, "xla_gpu_autotune_level": 0}
        return jax.jit(evaluate, compiler_options=options)
    return jax.jit(evaluate)


class _FieldModel:
    def _initialize(self, layers, device, dtype, seed, parameters, coefficients, hard_constraints,
                    *, extras=(), initial_extras=(), without_bias=(), constraint_dimensions=None):
        if coefficients is None:
            coefficients = {}
        if (not isinstance(coefficients, Mapping) or
                any(not isinstance(k, str) or not k or not math.isfinite(v) for k, v in coefficients.items())):
            raise ValueError("coefficients must map names to finite initial scalars")
        self.coefficient_names = tuple(coefficients)
        self.hard_constraints = tuple(hard_constraints)
        components = set()
        dimensions = self.input_dimensions if constraint_dimensions is None else constraint_dimensions
        for constraint in self.hard_constraints:
            if (not isinstance(constraint, HardConstraint) or type(constraint.component) is not int
                    or not 0 <= constraint.component < self.output_dimensions or constraint.component in components):
                raise ValueError("each hard constraint must select a distinct output component")
            components.add(constraint.component)
            fixed_graph(constraint.lift, dimensions)
            fixed_graph(constraint.factor, dimensions)
        if parameters is _LAYOUT_ONLY:
            return
        self.backend = Backend(device, dtype, torch_cpu=getattr(self, "_torch_backend", False))
        affines = tuple((n, m) for widths in layers for n, m in zip(widths, widths[1:]))
        shapes = tuple(shape for i, (n, m) in enumerate(affines)
                       for shape in (((n, m),) if i in without_bias else ((n, m), (m,)))) + tuple(extras)
        if parameters is None:
            rng = np.random.default_rng(seed)
            values = []
            for i, (n, m) in enumerate(affines):
                radius = math.sqrt(6 / (n + m))
                values.append(rng.uniform(-radius, radius, (n, m)))
                if i not in without_bias:
                    values.append(np.zeros(m))
            values.extend(initial_extras or (np.zeros(shape) for shape in extras))
            parameters = values
        with self.backend.scope():
            self.parameters = tuple(self.backend.array(x) for x in parameters)
            if tuple(x.shape for x in self.parameters) != shapes:
                raise ValueError(f"parameter shapes must be {shapes}")
            self._coefficients = self.backend.array(tuple(coefficients.values())) if coefficients else None
            self.backend.evaluate(self._state())

    @property
    def coefficients(self) -> dict[str, float]:
        """The current values of any fitted physical coefficients."""
        if not self.coefficient_names:
            return {}
        return dict(zip(self.coefficient_names, map(float, self.backend.host(self._coefficients))))

    def _state(self):
        return (*self.parameters, self._coefficients) if self.coefficient_names else self.parameters

    def _set_state(self, state):
        if self.coefficient_names:
            self.parameters, self._coefficients = state[:-1], state[-1]
        else:
            self.parameters = state

    def _prefers_cuda_vendor_gemm(self):
        return (self.backend._cuda_vendor_gemm and type(self) is MLP and self.feature_map is None
                and self.adaptive_activation is None and all(name == "tanh" for name in self.activations))

    def predict(self, points):
        """Return field values as a NumPy array of shape (points, outputs)."""
        return self.derivatives(points, ((),))[()]

    def derivatives(self, points, derivatives):
        """Return requested partials keyed by coordinate tuples, with () denoting the field."""
        requested = tuple(tuple(sorted(d)) for d in derivatives)
        plan = JetPlan.from_derivatives(requested, self.input_dimensions)
        with self.backend.scope():
            points = _point_array(points, self.backend, self.input_dimensions)
            if (requested and len(plan.keys) == 1 and self.backend.kind == "jax"
                    and type(self) is MLP and self.feature_map is None):
                transform = self._output_transform(points, plan)
                constraints = () if transform is None else transform.value_coefficients(self.output_dimensions)
                evaluate = _jax_value_prediction(self.backend.jax, self.backend.xp, self.activations,
                                                 self.adaptive_activation,
                                                 cuda_vendor_gemm=self._prefers_cuda_vendor_gemm())
                return {(): self.backend.host(evaluate(self.parameters, points, constraints))}
            stack = self._inputs(points, plan)
            values = self._predict_jets(self.parameters, stack, plan)
            transform = self._output_transform(points, plan)
            if transform is not None:
                values = transform.forward(values)
            self.backend.evaluate(values)
            return {axes: self.backend.host(values[plan.keys.index(axes)]) for axes in requested}

    def _inputs(self, points, plan):
        if self.feature_map is None:
            return points
        return self.feature_map.stack(points, plan, self.backend)

    def _predict_jets(self, parameters, stack, plan):
        activations = bind_activations(self.activations, len(plan.keys[-1]))
        plan = plan.with_activation_rules(activations, retain=False)
        values, _ = forward(parameters, stack, plan, self.backend.xp, retain=False, activations=activations)
        return values

    def _output_transform(self, points, plan, fields=None):
        if not self.hard_constraints:
            return None
        transform = BoundConstraints(self.hard_constraints, points, plan, self.backend, fields=fields)
        return transform if transform.constraints else None

    def host_parameters(self):
        """Copy the trainable model arrays to the host in their stored order."""
        return tuple(self.backend.host(p).copy() for p in self.parameters)

    def save(self, path):
        """Save a portable weight checkpoint; an existing path raises FileExistsError."""
        save_npz(path, self._checkpoint_spec(), *self.host_parameters())

    def _checkpoint_data(self):
        return {"dtype": self.backend.dtype_name, "coefficients": self.coefficients,
                "hard_constraints": [item.to_spec(self.input_dimensions) for item in self.hard_constraints],
                "feature_map": self.feature_map.to_spec() if self.feature_map is not None else None}

    @classmethod
    def load(cls, path, *, device="cpu", dtype=None):
        """Load a saved model on the selected device."""
        with np.load(path, allow_pickle=False) as file:
            return cls._from_checkpoint(file, read_spec(file), device, dtype)

    @staticmethod
    def _restore_kwargs(file, spec, device, dtype, weight_count, feature_argument):
        try:
            weights = [file[f"arr_{i}"] for i in range(weight_count)]
            if any(weight.dtype.kind != "f" or not np.isfinite(weight).all() for weight in weights):
                raise ValueError("checkpoint weights must be finite floating-point arrays")
            stored_dtype = spec["dtype"]
        except (KeyError, TypeError) as error:
            raise ValueError("checkpoint is missing model dtype or weights") from error
        features = spec.get("feature_map")
        return {"device": device, "dtype": dtype if dtype is not None else stored_dtype, "parameters": weights,
                "coefficients": spec.get("coefficients"),
                "hard_constraints": [HardConstraint.from_spec(raw) for raw in spec.get("hard_constraints", ())],
                feature_argument: FeatureMap.from_spec(features) if features is not None else None}


class MLP(_FieldModel):
    """Dense network with configurable hidden layers and a linear output."""

    def __init__(self, widths, *, device="cpu", dtype=None, seed=0, parameters=None,
                 coefficients: Mapping[str, float] | None = None, hard_constraints=(),
                 feature_map: FeatureMap | None = None, activation: ActivationSpec = "tanh",
                 adaptive_activation: AdaptiveActivation | None = None):
        self.widths = tuple(widths)
        if len(self.widths) < 2 or any(not isinstance(w, int) or w < 1 for w in self.widths):
            raise ValueError("widths must contain positive input and output dimensions")
        if feature_map is not None and (
                not isinstance(feature_map, FeatureMap) or len(feature_map.features) != self.widths[0]):
            raise ValueError("feature map must provide one feature per network input")
        self.feature_map = feature_map
        self.input_dimensions = self.widths[0] if feature_map is None else feature_map.dimensions
        self.output_dimensions = self.widths[-1]
        hidden = len(self.widths) - 2
        self._has_hidden = hidden > 0
        self.activations = activation_schedule(activation, hidden)
        self.adaptive_activation = adaptive_activation_mode(adaptive_activation, hidden)
        extras, initial_extras = (), ()
        if self.adaptive_activation is not None:
            count = 1 if self.adaptive_activation == "shared" else hidden
            extras, initial_extras = ((count,),), (np.ones(count),)
            if parameters is not None:
                parameters = tuple(parameters)
                if len(parameters) == 2 * (hidden + 1):
                    parameters += initial_extras
        self._initialize((self.widths,), device, dtype, seed, parameters, coefficients, hard_constraints,
                         extras=extras, initial_extras=initial_extras)

    @property
    def activation_scales(self) -> tuple[float, ...]:
        """Return the learned preactivation scales in hidden layer order."""
        if self.adaptive_activation is None:
            return ()
        return tuple(map(float, self.backend.host(self.parameters[-1])))

    def _predict_jets(self, parameters, stack, plan):
        return super()._predict_jets(scaled_affines(parameters, self.adaptive_activation), stack, plan)

    def _architecture(self):
        data = {"widths": self.widths, "activation": self.activations}
        if self.adaptive_activation is not None:
            data["adaptive_activation"] = self.adaptive_activation
        return data

    def _checkpoint_spec(self):
        if self.adaptive_activation is None and all(name == "tanh" for name in self.activations):
            return {"format": "pinnfit-1", "widths": self.widths, **self._checkpoint_data()}
        return {"format": "nexde-dense-1", **self._architecture(), **self._checkpoint_data()}

    @classmethod
    def _from_checkpoint(cls, file, spec, device, dtype):
        if spec.get("format") == "nexde-operator-1":
            raise ValueError("use DeepONet.load or load_model for an operator checkpoint")
        if spec.get("format") == "nexde-multifidelity-1":
            raise ValueError("use MultiFidelity.load or load_model for a multi-fidelity checkpoint")
        if spec.get("format") == "nexde-dgm-1":
            raise ValueError("use DeepGalerkin.load or load_model for a Deep Galerkin checkpoint")
        try:
            widths = spec["widths"]
            scaling = adaptive_activation_mode(spec.get("adaptive_activation"), len(widths) - 2)
            count = 2 * (len(widths) - 1) + (scaling is not None)
        except (KeyError, TypeError) as error:
            raise ValueError("checkpoint is missing model widths") from error
        return cls(widths, activation=spec.get("activation", "tanh"), adaptive_activation=scaling,
                   **cls._restore_kwargs(file, spec, device, dtype, count, "feature_map"))


class DeepONet(_FieldModel):
    """Contract a coordinate trunk with one or more independent sensor branches.

    Flat inputs list physical coordinates first and sensor values second. Branches
    partition the zero-based sensor columns. Predictions can also use a Cartesian grid.
    """

    def __init__(self, coordinates: int, sensors: int, outputs: int = 1, *,
                 rank: int = 16, trunk_hidden: Sequence[int] = (32, 32),
                 branch_hidden: Sequence[int] = (32, 32), branches: Sequence[Sequence[int]] | None = None,
                 trunk_activation: ActivationSpec = "tanh", branch_activation: ActivationSpec = "tanh",
                 trunk_adaptive_activation: AdaptiveActivation | None = None,
                 branch_adaptive_activation: AdaptiveActivation | None = None,
                 trunk_features: FeatureMap | None = None, device: str = "cpu", dtype: str | None = None,
                 seed: int = 0, parameters=None, coefficients: Mapping[str, float] | None = None,
                 hard_constraints: Sequence[HardConstraint] = ()):
        if any(type(n) is not int or n < 1 for n in (coordinates, sensors, outputs, rank)):
            raise ValueError("coordinates, sensors, outputs and rank must be positive integers")
        for name, widths in (("trunk_hidden", trunk_hidden), ("branch_hidden", branch_hidden)):
            if not isinstance(widths, Sequence) or any(type(n) is not int or n < 1 for n in widths):
                raise ValueError(f"{name} must be a sequence of positive layer widths")
        if branches is None:
            branches = (tuple(range(sensors)),)
        if (not isinstance(branches, Sequence) or not branches
                or any(not isinstance(group, Sequence) or not group
                       or any(type(index) is not int for index in group) for group in branches)
                or sorted(index for group in branches for index in group) != list(range(sensors))):
            raise ValueError("branches must partition the zero-based sensor columns exactly once")
        if trunk_features is not None and (
                not isinstance(trunk_features, FeatureMap) or trunk_features.dimensions != coordinates):
            raise ValueError("trunk_features must use the physical coordinate dimensions")
        self.coordinates, self.sensors, self.rank = coordinates, sensors, rank
        self.input_dimensions, self.output_dimensions = coordinates + sensors, outputs
        self.branches = tuple(tuple(group) for group in branches)
        self.trunk_hidden, self.branch_hidden = tuple(trunk_hidden), tuple(branch_hidden)
        self.trunk_activations = activation_schedule(trunk_activation, len(self.trunk_hidden), "trunk_activation")
        self.branch_activations = activation_schedule(branch_activation, len(self.branch_hidden), "branch_activation")
        self.trunk_adaptive_activation = adaptive_activation_mode(
            trunk_adaptive_activation, len(self.trunk_hidden), "trunk_adaptive_activation")
        self.branch_adaptive_activation = adaptive_activation_mode(
            branch_adaptive_activation, len(self.branch_hidden), "branch_adaptive_activation")
        self.feature_map = trunk_features
        self._has_hidden = bool(self.trunk_hidden or self.branch_hidden)
        trunk_width = len(trunk_features.features) if trunk_features is not None else coordinates
        self._factors = ((tuple(range(coordinates)), (trunk_width, *self.trunk_hidden, outputs * rank),
                          trunk_features, self.trunk_activations),
                         *((tuple(coordinates + i for i in group), (len(group), *self.branch_hidden, outputs * rank),
                            None, self.branch_activations) for group in self.branches))
        widths = tuple(widths for _, widths, _, _ in self._factors)
        modes = (self.trunk_adaptive_activation,) + (self.branch_adaptive_activation,) * len(self.branches)
        scale_index = -1 - sum(mode is not None for mode in modes)
        cursor, scales, scaled_factors = 0, [], []
        for layers, mode in zip(widths, modes):
            end = cursor + 2 * (len(layers) - 1)
            if mode is not None:
                scaled_factors.append((slice(cursor, end), mode, scale_index))
                scales.append(np.ones(1 if mode == "shared" else len(layers) - 2))
                scale_index += 1
            cursor = end
        self._scaled_factors = tuple(scaled_factors)
        if parameters is not None and scales:
            parameters = tuple(parameters)
            if len(parameters) == cursor + 1:
                parameters = (*parameters[:-1], *scales, parameters[-1])
        self._initialize(widths, device, dtype, seed, parameters, coefficients, hard_constraints,
                         extras=(*(scale.shape for scale in scales), (self.output_dimensions,)),
                         initial_extras=(*scales, np.zeros(self.output_dimensions)))

    @property
    def activation_scales(self) -> dict[str, tuple]:
        """Return learned scales in trunk and sensor-branch order."""
        values = iter(tuple(map(float, self.backend.host(self.parameters[index])))
                      for _, _, index in self._scaled_factors)
        trunk = next(values) if self.trunk_adaptive_activation is not None else ()
        branches = tuple(next(values) if self.branch_adaptive_activation is not None else ()
                         for _ in self.branches)
        return {"trunk": trunk, "branches": branches}

    def _effective_parameters(self, parameters):
        if not self._scaled_factors:
            return parameters
        weights = list(parameters[:-len(self._scaled_factors)-1])
        for span, mode, index in self._scaled_factors:
            weights[span] = scaled_affines((*parameters[span], parameters[index]), mode)
        return (*weights, parameters[-1])

    def _parameter_pullback(self, parameters, gradients):
        weights, scales = list(gradients[:-1]), []
        for span, mode, index in self._scaled_factors:
            parts = scaled_affine_pullback((*parameters[span], parameters[index]), gradients[span],
                                           mode, self.backend.xp)
            weights[span] = parts[:-1]
            scales.append(parts[-1])
        return (*weights, *scales, gradients[-1])

    def _inputs(self, points, plan):
        return points

    def _predict_jets(self, parameters, stack, plan):
        values, _ = OperatorJets(self, stack, plan).forward(parameters, retain=False)
        return values

    def _bind_jets(self, points, plan, kernel_platform, components):
        return OperatorJets(self, points, plan, kernel_platform, reuse_rows=True)

    def predict_grid(self, coordinates, sensors):
        """Return fields on every function and coordinate pair in shape (functions, points, outputs)."""
        with self.backend.scope():
            xp = self.backend.xp
            queries = _point_array(coordinates, self.backend, self.coordinates)
            functions = _point_array(sensors, self.backend, self.sensors)
            values = _operator_grid(self, queries, functions)
            if self.hard_constraints:
                n, m = len(functions), len(queries)
                physical = xp.broadcast_to(queries[None, :, :], (n, m, self.coordinates))
                sampled = xp.broadcast_to(functions[:, None, :], (n, m, self.sensors))
                points = xp.concatenate((physical, sampled), axis=-1).reshape(-1, self.input_dimensions)
                plan = JetPlan.from_derivatives((), self.input_dimensions)
                constraints = BoundConstraints(self.hard_constraints, points, plan, self.backend)
                values = constraints.forward(values.reshape(1, n * m, self.output_dimensions))[0].reshape(values.shape)
            self.backend.evaluate(values)
            return self.backend.host(values)

    def _architecture(self):
        data = {"coordinates": self.coordinates, "sensors": self.sensors, "outputs": self.output_dimensions,
                "rank": self.rank, "trunk_hidden": self.trunk_hidden, "branch_hidden": self.branch_hidden,
                "branches": self.branches, "trunk_activation": self.trunk_activations,
                "branch_activation": self.branch_activations}
        if self.trunk_adaptive_activation is not None:
            data["trunk_adaptive_activation"] = self.trunk_adaptive_activation
        if self.branch_adaptive_activation is not None:
            data["branch_adaptive_activation"] = self.branch_adaptive_activation
        return data

    def _checkpoint_spec(self):
        return {"format": "nexde-operator-1", "architecture": self._architecture(), **self._checkpoint_data()}

    @classmethod
    def _from_checkpoint(cls, file, spec, device, dtype):
        if spec.get("format") in (None, "pinnfit-1", "nexde-dense-1"):
            raise ValueError("use MLP.load or load_model for a dense-network checkpoint")
        if spec.get("format") != "nexde-operator-1":
            raise ValueError("use load_model for a checkpoint from another network architecture")
        try:
            arch = spec["architecture"]
            count = 2 * (len(arch["trunk_hidden"]) + 1
                         + len(arch["branches"]) * (len(arch["branch_hidden"]) + 1)) + 1
            if arch.get("trunk_adaptive_activation") is not None:
                count += 1
            if arch.get("branch_adaptive_activation") is not None:
                count += len(arch["branches"])
            kwargs = cls._restore_kwargs(file, spec, device, dtype, count, "trunk_features")
            return cls(**arch, **kwargs)
        except (KeyError, TypeError) as error:
            raise ValueError("checkpoint is missing a valid operator architecture") from error


class MultiFidelity(_FieldModel):
    """Fit a base network and one or more learned corrections on its predictions.

    Columns are ordered by fidelity, then by field. Each correction sees the
    input features and the previous fidelity's predictions, with exact output
    constraints already applied. A frozen stage retains its weights during fitting.
    """

    def __init__(self, dimensions: int, fields_per_level: int = 1, *,
                 low_hidden: Sequence[int] = (32, 32),
                 correction_hidden: Sequence[Sequence[int]] = ((24, 24),),
                 low_activation: ActivationSpec = "tanh",
                 correction_activation: str | Sequence[ActivationSpec] = "tanh",
                 residual: bool = False, trainable: Sequence[bool] | None = None,
                 device: str = "cpu", dtype: str | None = None, seed: int = 0, parameters=None,
                 coefficients: Mapping[str, float] | None = None,
                 hard_constraints: Sequence[HardConstraint] = (), feature_map: FeatureMap | None = None):
        if any(type(n) is not int or n < 1 for n in (dimensions, fields_per_level)):
            raise ValueError("dimensions and fields_per_level must be positive integers")
        if not isinstance(correction_hidden, Sequence) or not correction_hidden:
            raise ValueError("correction_hidden needs one width sequence per higher fidelity")
        for widths in (low_hidden, *correction_hidden):
            if not isinstance(widths, Sequence) or any(type(n) is not int or n < 1 for n in widths):
                raise ValueError("each fidelity needs a sequence of positive hidden layer widths")
        if type(residual) is not bool:
            raise ValueError("residual must be boolean")
        self.levels = len(correction_hidden)+1
        if trainable is None:
            trainable = (True,) * self.levels
        if (not isinstance(trainable, Sequence) or len(trainable) != self.levels
                or any(type(item) is not bool for item in trainable)):
            raise ValueError("trainable needs one boolean per fidelity")
        if feature_map is not None and (
                not isinstance(feature_map, FeatureMap) or feature_map.dimensions != dimensions):
            raise ValueError("feature map dimensions must match the input dimensions")
        self.input_dimensions, self.fields_per_level = dimensions, fields_per_level
        self.output_dimensions = self.levels * fields_per_level
        self.feature_map = feature_map
        self.low_hidden = tuple(low_hidden)
        self.correction_hidden = tuple(map(tuple, correction_hidden))
        self.low_activations = activation_schedule(low_activation, len(self.low_hidden), "low_activation")
        self.correction_activations = stage_activations(correction_activation, self.correction_hidden)
        self.residual, self.trainable = residual, tuple(trainable)
        self._has_hidden = bool(self.low_hidden or any(self.correction_hidden))
        features = dimensions if feature_map is None else len(feature_map.features)
        lower = (features, *self.low_hidden, fields_per_level)
        joined = features + fields_per_level
        layers, without_bias = [lower], []
        layer_count = len(lower)-1
        cursor = 2 * layer_count
        self._base = slice(0, cursor)
        stages = []
        for hidden in self.correction_hidden:
            layers.extend(((joined, fields_per_level), (joined, *hidden, fields_per_level)))
            layer_count += len(hidden)+2
            without_bias.append(layer_count-1)
            end = cursor + 2*(len(hidden)+2)-1
            stages.append((slice(cursor, cursor+2), slice(cursor+2, end)))
            cursor = end
        self._stages = tuple((*stage, cursor+i) for i, stage in enumerate(stages))
        self._initialize(layers, device, dtype, seed, parameters, coefficients, hard_constraints,
                         extras=((2 if residual else 1,),)*len(stages), without_bias=tuple(without_bias))

    def _active_parameter_indices(self):
        base = tuple(range(self._base.stop)) if self.trainable[0] else ()
        stages = tuple(index for enabled, (linear, nonlinear, gate) in zip(self.trainable[1:], self._stages)
                       if enabled for index in (*range(linear.start, nonlinear.stop), gate))
        return tuple(sorted((*base, *stages)))

    def _inputs(self, points, plan):
        return points

    def _output_transform(self, points, plan, fields=None):
        # Each stage's constrained output is an input to the next stage.
        return None

    def _predict_jets(self, parameters, points, plan):
        values, _ = MultiFidelityJets(self, points, plan).forward(parameters, retain=False)
        return values

    def _bind_jets(self, points, plan, kernel_platform, components, *, counts=None):
        if counts is None:
            counts = (len(points),) * (components // self.fields_per_level)
        return MultiFidelityJets(self, points, plan, kernel_platform, counts=counts)

    def _architecture(self):
        return {"dimensions": self.input_dimensions, "fields_per_level": self.fields_per_level,
                "low_hidden": self.low_hidden, "correction_hidden": self.correction_hidden,
                "residual": self.residual, "trainable": self.trainable, "low_activation": self.low_activations,
                "correction_activation": self.correction_activations}

    def _checkpoint_spec(self):
        return {"format": "nexde-multifidelity-1", "architecture": self._architecture(), **self._checkpoint_data()}

    @classmethod
    def _from_checkpoint(cls, file, spec, device, dtype):
        if spec.get("format") != "nexde-multifidelity-1":
            raise ValueError("use load_model for a checkpoint from another model architecture")
        try:
            arch = spec["architecture"]
            count = 2*(len(arch["low_hidden"])+1) + sum(2*(len(h)+2) for h in arch["correction_hidden"])
            return cls(**arch, **cls._restore_kwargs(file, spec, device, dtype, count, "feature_map"))
        except (KeyError, TypeError) as error:
            raise ValueError("checkpoint is missing a valid multi-fidelity architecture") from error


class DeepGalerkin(_FieldModel):
    """Gated Deep Galerkin layers with configurable embedding, gates and readout.

    Every gated block takes the same model inputs as well as the preceding
    hidden state. Coordinate derivatives and parameter adjoints are evaluated
    by the same native jet machinery used by other nexde field models.
    """

    def __init__(self, dimensions: int, outputs: int = 1, *, width: int = 32, layers: int = 3,
                 gate_activation: str = "tanh", candidate_activation: str = "tanh",
                 output_activation: str = "identity",
                 device: str = "cpu", dtype: str | None = None, seed: int = 0, parameters=None,
                 coefficients: Mapping[str, float] | None = None, hard_constraints: Sequence[HardConstraint] = (),
                 feature_map: FeatureMap | None = None):
        if any(type(n) is not int or n < 1 for n in (dimensions, outputs, width, layers)):
            raise ValueError("Deep Galerkin dimensions, outputs, width and layers must be positive integers")
        if feature_map is not None and (
                not isinstance(feature_map, FeatureMap) or feature_map.dimensions != dimensions):
            raise ValueError("feature map dimensions must match the input dimensions")
        self.input_dimensions, self.output_dimensions = dimensions, outputs
        self.width, self.layers, self.feature_map = width, layers, feature_map
        self.gate_activation = activation_name(gate_activation, "gate_activation")
        self.candidate_activation = activation_name(candidate_activation, "candidate_activation")
        self.output_activation = activation_name(output_activation, "output_activation")
        self._has_hidden = True
        features = dimensions if feature_map is None else len(feature_map.features)
        joined = features + width
        blocks = ((joined, 3*width), (joined, width)) * layers
        topology = ((features, width), *blocks, (width, outputs))
        self._initialize(topology, device, dtype, seed, parameters, coefficients, hard_constraints)

    def _bind_jets(self, inputs, plan, kernel_platform, components):
        return DGMJets(self, inputs, plan, kernel_platform)

    def _predict_jets(self, parameters, inputs, plan):
        return self._bind_jets(inputs, plan, None, self.output_dimensions).forward(parameters, retain=False)[0]

    def _architecture(self):
        return {"dimensions": self.input_dimensions, "outputs": self.output_dimensions,
                "width": self.width, "layers": self.layers, "gate_activation": self.gate_activation,
                "candidate_activation": self.candidate_activation, "output_activation": self.output_activation}

    def _checkpoint_spec(self):
        return {"format": "nexde-dgm-1", "architecture": self._architecture(), **self._checkpoint_data()}

    @classmethod
    def _from_checkpoint(cls, file, spec, device, dtype):
        if spec.get("format") != "nexde-dgm-1":
            raise ValueError("use load_model for a checkpoint from another network architecture")
        try:
            architecture = spec["architecture"]
            layers = architecture["layers"]
            if type(layers) is not int or layers < 1:
                raise ValueError("the checkpoint needs a positive Deep Galerkin layer count")
            return cls(**architecture, **cls._restore_kwargs(file, spec, device, dtype, 4+4*layers, "feature_map"))
        except (KeyError, TypeError) as error:
            raise ValueError("checkpoint is missing a valid Deep Galerkin architecture") from error


def _real_grid_array(value, label):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} needs a rectangular numeric array") from error
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError(f"{label} needs finite real numbers")
    return array


class FourierOperator(_FieldModel):
    """Learn a map between named functions sampled on a uniform Cartesian grid."""

    def __init__(self, coordinates: Mapping[str, Sequence[float]], grid_shape: Sequence[int],
                 input_fields: Sequence[str], fields: Sequence[str] = ("u",), *, modes: int | Sequence[int] = 3,
                 width: int = 16, layers: int = 2, periodic: bool | Sequence[bool] = False,
                 positional_encoding: bool = True, activation: ActivationSpec = "tanh",
                 decoder_width: int | None = None, differentiation: FourierDifferentiation = "grid",
                 device: str = "cpu", dtype: str | None = None,
                 seed: int = 0, parameters=None, coefficients=None, hard_constraints=()):
        if not isinstance(coordinates, Mapping) or not coordinates:
            raise ValueError("coordinates needs a named interval for each grid axis")
        self.coordinate_names = tuple(coordinates)
        bounds = _real_grid_array(tuple(coordinates.values()), "coordinate bounds")
        self.spatial_dimensions = count = len(bounds)
        if bounds.shape != (count, 2) or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("coordinate bounds must be increasing pairs")
        bounds = tuple(tuple(map(float, row)) for row in bounds)
        self.input_fields = self._names(input_fields, "input fields")
        self.fields = self._names(fields, "output fields")
        self._names((*self.coordinate_names, *self.input_fields, *self.fields), "grid axes and fields")
        self.input_dimensions = count + len(self.input_fields)
        self.output_dimensions = len(self.fields)
        self.residual_dimensions = self.output_dimensions + len(self.input_fields)
        shape = tuple(grid_shape)
        if len(shape) != count or any(type(n) is not int or n < 2 for n in shape):
            raise ValueError("grid_shape needs an integer of at least two for every coordinate")
        self.modes = (modes,) * count if type(modes) is int else tuple(modes)
        if len(self.modes) != count or any(type(m) is not int or m < 0 for m in self.modes) or not any(self.modes):
            raise ValueError("modes needs a nonnegative integer per axis, including at least one positive mode")
        flags = (periodic,) * count if type(periodic) is bool else tuple(periodic)
        if len(flags) != count or any(type(flag) is not bool for flag in flags):
            raise ValueError("periodic needs one boolean or a boolean for each coordinate")
        self.grid = GridLayout(bounds, shape, flags)
        self._check_resolution(shape)
        if type(width) is not int or width < 1 or type(layers) is not int or layers < 1:
            raise ValueError("width and layers must be positive integers")
        if decoder_width is not None and (type(decoder_width) is not int or decoder_width < 1):
            raise ValueError("decoder_width must be a positive integer or None")
        if not isinstance(differentiation, str) or differentiation not in ("grid", "decoder"):
            raise ValueError("differentiation must be 'grid' or 'decoder'")
        self.decoder_width, self.differentiation = decoder_width, differentiation
        self.activations = activation_schedule(activation, layers, "Fourier activation")
        if type(positional_encoding) is not bool:
            raise ValueError("positional_encoding must be a boolean")
        self.positional_encoding = positional_encoding
        self.lift_width = len(self.input_fields) + (count + sum(flags) if positional_encoding else 0)
        self.width, self.layers, self.feature_map, self._has_hidden = width, layers, None, True
        modes_kept = (math.prod(2 * m + 1 for m in self.modes) - 1) // 2
        matrices = ((width, width), (width,), (width, width), (modes_kept, width, width),
                    (modes_kept, width, width))
        hidden = () if decoder_width is None else ((width, decoder_width), (decoder_width,))
        readout = width if decoder_width is None else decoder_width
        shapes = ((self.lift_width, width), (width,), *(matrices * layers), *hidden,
                  (readout, self.output_dimensions), (self.output_dimensions,))
        if parameters is None:
            rng = np.random.default_rng(seed)
            parameters = [np.zeros(shape) if len(shape) == 1 else
                          rng.uniform(-math.sqrt(6 / sum(shape[-2:])), math.sqrt(6 / sum(shape[-2:])), shape)
                          for shape in shapes]
        self._initialize((), device, dtype, seed, parameters, coefficients, hard_constraints, extras=shapes,
                         constraint_dimensions=count)

    @staticmethod
    def _names(values, label):
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
            raise ValueError(f"{label} needs nonempty names")
        names = tuple(values)
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError(f"{label} needs distinct nonempty names")
        return names

    def _check_resolution(self, shape):
        if any(n < max(2, 2 * m + 1) for n, m in zip(shape, self.modes)):
            raise ValueError("grid resolution must represent both signs of every retained Fourier mode")

    def _pack_inputs(self, inputs):
        if isinstance(inputs, Mapping):
            if inputs.keys() != set(self.input_fields):
                raise ValueError(f"grid inputs need exactly the fields {self.input_fields}")
            columns = tuple(_real_grid_array(inputs[name], f"input field {name!r}") for name in self.input_fields)
            if any(col.shape != columns[0].shape for col in columns[1:]):
                raise ValueError("input fields must use the same batch size and grid shape")
            values = np.stack(columns, axis=-1)
        else:
            values = _real_grid_array(inputs, "grid inputs")
        if (values.ndim != self.spatial_dimensions + 2 or not len(values)
                or values.shape[-1] != len(self.input_fields)):
            raise ValueError("grid inputs must have shape (samples, *grid_shape, input_fields)")
        shape = values.shape[1:-1]
        self._check_resolution(shape)
        return values, replace(self.grid, shape=shape)

    def _grid_cloud(self, packed, grid):
        points = np.tile(grid.coordinates(), (len(packed), 1))
        return np.concatenate((points, packed.reshape(len(points), -1)), axis=1)

    def training_points(self, inputs) -> np.ndarray:
        """Pack complete training grids for use with explicit Term objects."""
        values, grid = self._pack_inputs(inputs)
        if grid.shape != self.grid.shape:
            raise ValueError(f"training inputs must use grid_shape {self.grid.shape}")
        return self._grid_cloud(values, grid)

    def _validated_cloud(self, points):
        array = _real_grid_array(points, "Fourier training points")
        if (array.ndim != 2 or not len(array) or len(array) % self.grid.rows
                or array.shape[1] != self.input_dimensions):
            raise ValueError("Fourier terms must contain complete grids from model.training_points(inputs)")
        expected = self.grid.coordinates()
        coordinates = array[:, :self.spatial_dimensions].reshape(-1, *expected.shape)
        if not np.allclose(coordinates, expected, rtol=2e-7, atol=1e-12):
            raise ValueError("Fourier terms must contain regular Cartesian coordinates in grid order")
        return array

    def derivatives(self, points, derivatives):
        """Return grid values and partials, keyed by tuples of coordinate indices."""
        packed, grid = self._pack_inputs(points)
        requested = tuple(tuple(sorted(key)) for key in derivatives)
        plan = grid_plan(requested, self.spatial_dimensions)
        with self.backend.scope():
            arrays = self.backend.array(self._grid_cloud(packed, grid))
            bound = FourierJets(self, grid, arrays, plan, with_input_jets=False)
            jet = bound.predict(self.parameters)
            self.backend.evaluate(jet)
            return {key: self.backend.host(jet[plan.keys.index(key)]) for key in requested}

    def predict_grid(self, inputs) -> np.ndarray:
        """Evaluate complete input functions, also at a new compatible grid resolution."""
        return self.predict(inputs)

    def _bind_jets(self, points, plan, kernel_platform, components):
        return FourierJets(self, self.grid, points, plan)

    def _predict_jets(self, parameters, points, plan):
        return self._bind_jets(points, plan, None, self.residual_dimensions).forward(parameters, retain=False)[0]

    def _architecture(self):
        return (self.coordinate_names, self.grid, self.input_fields, self.fields, self.modes, self.width, self.layers,
                self.positional_encoding, self.activations, self.decoder_width, self.differentiation,
                tuple(c.to_spec(self.spatial_dimensions) for c in self.hard_constraints),
                self.coefficient_names)

    def _checkpoint_spec(self):
        decoder = ({"format": "nexde-fourier-1"} if self.decoder_width is None and self.differentiation == "grid" else
                   {"format": "nexde-fourier-2", "decoder_width": self.decoder_width,
                    "differentiation": self.differentiation})
        return {**decoder, **self._checkpoint_data(), "coordinates": self.coordinate_names,
                "bounds": self.grid.bounds, "grid_shape": self.grid.shape, "periodic": self.grid.periodic,
                "input_fields": self.input_fields, "fields": self.fields, "modes": self.modes, "width": self.width,
                "layers": self.layers, "positional_encoding": self.positional_encoding, "activation": self.activations}

    @classmethod
    def _from_checkpoint(cls, file, spec, device, dtype):
        try:
            version = spec.get("format")
            if version not in ("nexde-fourier-1", "nexde-fourier-2"):
                raise ValueError("checkpoint does not contain a FourierOperator")
            decoder = {} if version == "nexde-fourier-1" else {
                "decoder_width": spec["decoder_width"], "differentiation": spec["differentiation"]}
            count = 4 + 5 * spec["layers"] + 2 * (decoder.get("decoder_width") is not None)
            kwargs = cls._restore_kwargs(file, spec, device, dtype, count, "features")
            kwargs.pop("features")
            coordinates = dict(zip(spec["coordinates"], spec["bounds"], strict=True))
            return cls(coordinates, spec["grid_shape"], spec["input_fields"], spec["fields"], modes=spec["modes"],
                       width=spec["width"], layers=spec["layers"], periodic=spec["periodic"],
                       positional_encoding=spec["positional_encoding"], activation=spec.get("activation", "tanh"),
                       **decoder, **kwargs)
        except (KeyError, TypeError) as error:
            raise ValueError("checkpoint contains incomplete Fourier operator metadata") from error


class MeshOperator(_FieldModel):
    """Learn mappings between nodal fields on variable triangular or tetrahedral meshes."""

    def __init__(self, coordinates: Sequence[str], input_fields: Sequence[str], fields: Sequence[str] = ("u",), *,
                 width: int = 32, layers: int = 2, activation: str = "tanh", positional_encoding: bool | None = None,
                 graph_levels: int = 1, equivariance: MeshEquivariance | None = None, time_axis: str | None = None,
                 temporal_modes: int = 0, stencil_degree: int | None = None, stencil_rings: int = 4, device: str = "cpu",
                 dtype: str | None = None, seed: int = 0, parameters=None, coefficients=None, hard_constraints=()):
        self.coordinate_names = FourierOperator._names(coordinates, "coordinates")
        self.spatial_dimensions = len(self.coordinate_names)
        if self.spatial_dimensions not in (2, 3):
            raise ValueError("a mesh operator needs two triangle or three tetrahedron coordinates")
        self.time_axis = time_axis
        self.temporal_modes = _temporal_modes(temporal_modes, time_axis)
        if time_axis is not None:
            self.coordinate_names = FourierOperator._names((*self.coordinate_names, time_axis), "mesh coordinates and time")
        self.input_fields = () if isinstance(input_fields, (tuple, list)) and not input_fields else (
            FourierOperator._names(input_fields, "input fields"))
        self.fields = FourierOperator._names(fields, "output fields")
        FourierOperator._names((*self.coordinate_names, *self.input_fields, *self.fields), "mesh axes and fields")
        if type(width) is not int or width < 1 or type(layers) is not int or layers < 1:
            raise ValueError("width and layers must be positive integers")
        self._equivariance = _MeshEquivariance.parse(equivariance, self.input_fields, self.fields, self.spatial_dimensions)
        positional_encoding = _mesh_positional_encoding(positional_encoding, self._equivariance)
        if type(graph_levels) is not int or graph_levels < 1:
            raise ValueError("graph_levels must be a positive integer")
        if stencil_degree is not None and (type(stencil_degree) is not int or stencil_degree < 1):
            raise ValueError("stencil_degree must be a positive integer")
        if type(stencil_rings) is not int or stencil_rings < 1:
            raise ValueError("stencil_rings must be a positive integer")
        self.input_dimensions = len(self.coordinate_names) + len(self.input_fields)
        self.output_dimensions = len(self.fields)
        self.residual_dimensions = self.output_dimensions + len(self.input_fields)
        self.width, self.layers = width, layers
        self.activation = activation_name(activation, "mesh activation")
        self.positional_encoding = positional_encoding
        self.graph_levels = graph_levels
        self.stencil_degree, self.stencil_rings = stencil_degree, stencil_rings
        self.feature_map, self._has_hidden = None, True
        node_inputs = 1 + len(self.input_fields) + self.spatial_dimensions * positional_encoding
        edge_inputs = 1 + self.spatial_dimensions
        heads = ((width, self.output_dimensions), (self.output_dimensions,))
        if self._equivariance is not None:
            node_inputs = self._equivariance.node_features
            edge_inputs = self._equivariance.edge_features
            heads = self._equivariance.head_shapes(width)
        level_feature = int(graph_levels > 1)
        time_feature = int(time_axis is not None)
        graph = ((node_inputs + level_feature + time_feature, width), (width,),
                 (edge_inputs + level_feature + time_feature, width), (width,),
                 *((width, 2*width), (width, width), (width,), (width, width), (width, width), (width,)) * layers)
        spectral = ((1+2*temporal_modes, width, width),) * layers if temporal_modes else ()
        shapes = (*graph, *spectral, *heads)
        if parameters is None:
            rng = np.random.default_rng(seed)
            parameters = []
            for i, shape in enumerate((*graph, *heads)):
                if len(shape) == 1:
                    parameters.append(np.zeros(shape))
                else:
                    radius = math.sqrt(6 / sum(shape)) * (.5 if 4 <= i < 4+6*layers else 1.)
                    parameters.append(rng.uniform(-radius, radius, shape))
            parameters[len(graph):len(graph)] = [np.zeros(shape) for shape in spectral]
        self._initialize((), device, dtype, seed, parameters, coefficients, hard_constraints, extras=shapes,
                         constraint_dimensions=len(self.coordinate_names))

    def training_points(self, inputs: MeshData | Sequence[MeshData]) -> _MeshBatch:
        """Pack complete mesh graphs for use in one or more explicit terms."""
        if isinstance(inputs, _MeshBatch):
            if (inputs.points.shape[1] != self.input_dimensions or inputs.input_fields != self.input_fields
                    or bool(inputs.timelines) != (self.time_axis is not None)):
                raise ValueError("mesh batch dimensions, time axis or input field order differ from the operator")
            return inputs
        return _pack_mesh_data(inputs, self.coordinate_names[:self.spatial_dimensions], self.input_fields,
                               timed=self.time_axis is not None)

    def derivatives(self, points, derivatives):
        """Evaluate discrete nodal partials keyed by coordinate index tuples."""
        batch = self.training_points(points)
        requested = tuple(tuple(sorted(key)) for key in derivatives)
        plan = grid_plan(requested, len(self.coordinate_names))
        with self.backend.scope():
            bound = MeshJets(self, batch, self.backend.array(batch.points), plan, with_input_jets=False)
            jet = bound.predict(self.parameters)
            self.backend.evaluate(jet)
            result = {}
            for key in requested:
                value = self.backend.host(jet[plan.keys.index(key)])
                if isinstance(points, MeshData):
                    result[key] = batch.unpack(value)[0] if batch.timelines else value
                else:
                    result[key] = batch.unpack(value)
            return result

    def predict(self, points: MeshData | Sequence[MeshData]) -> np.ndarray | tuple[np.ndarray, ...]:
        """Return nodal fields in mesh order, with a leading time axis for trajectories."""
        return self.derivatives(points, ((),))[()]

    @property
    def equivariance(self) -> MeshEquivariance | None:
        """The declared physical vector components, if equivariance is enabled."""
        return None if self._equivariance is None else self._equivariance.spec(self.input_fields, self.fields)

    def _architecture(self):
        return (self.coordinate_names, self.input_fields, self.fields, self.width, self.layers, self.activation,
                self.positional_encoding, self.graph_levels, self.stencil_degree, self.stencil_rings,
                tuple(c.to_spec(len(self.coordinate_names)) for c in self.hard_constraints), self.coefficient_names,
                self.equivariance, self.time_axis, self.temporal_modes)

    def _checkpoint_spec(self):
        version = "nexde-mesh-2" if self.graph_levels > 1 else "nexde-mesh-1"
        levels = {"graph_levels": self.graph_levels} if self.graph_levels > 1 else {}
        if self._equivariance is not None:
            version = "nexde-mesh-3"
            levels = {"graph_levels": self.graph_levels, "equivariance": self.equivariance}
        if self.time_axis is not None:
            version = "nexde-mesh-4"
            levels = {"graph_levels": self.graph_levels, "equivariance": self.equivariance, "time_axis": self.time_axis}
        if self.temporal_modes:
            version = "nexde-mesh-5"
            levels["temporal_modes"] = self.temporal_modes
        return {"format": version, **self._checkpoint_data(), **levels,
                "coordinates": self.coordinate_names[:self.spatial_dimensions],
                "input_fields": self.input_fields, "fields": self.fields, "width": self.width,
                "layers": self.layers, "activation": self.activation, "positional_encoding": self.positional_encoding,
                "stencil_degree": self.stencil_degree, "stencil_rings": self.stencil_rings}

    @classmethod
    def _from_checkpoint(cls, file, spec, device, dtype):
        try:
            version = spec.get("format")
            if version not in ("nexde-mesh-1", "nexde-mesh-2", "nexde-mesh-3", "nexde-mesh-4", "nexde-mesh-5"):
                raise ValueError("checkpoint does not contain a MeshOperator")
            timed = version in ("nexde-mesh-4", "nexde-mesh-5")
            symmetry = spec["equivariance"] if timed or version == "nexde-mesh-3" else None
            time_axis = spec["time_axis"] if timed else None
            if (symmetry is not None or version == "nexde-mesh-3") and not isinstance(symmetry, Mapping):
                raise ValueError("equivariant mesh checkpoint needs an equivariance object")
            if timed and not isinstance(time_axis, str):
                raise ValueError("space-time mesh checkpoint needs a named time axis")
            modes = _temporal_modes(spec["temporal_modes"], time_axis) if version == "nexde-mesh-5" else 0
            if version == "nexde-mesh-5" and not modes:
                raise ValueError("spectral mesh checkpoint needs positive temporal_modes")
            vector_weights = 2 if symmetry is not None and symmetry.get("vector_outputs") else 0
            weight_count = 6 + (7 if modes else 6)*spec["layers"] + vector_weights
            kwargs = cls._restore_kwargs(file, spec, device, dtype, weight_count, "features")
            kwargs.pop("features")
            return cls(spec["coordinates"], spec["input_fields"], spec["fields"], width=spec["width"],
                       layers=spec["layers"], activation=spec["activation"], positional_encoding=spec["positional_encoding"],
                       graph_levels=1 if version == "nexde-mesh-1" else spec["graph_levels"], equivariance=symmetry,
                       time_axis=time_axis, temporal_modes=modes, stencil_degree=spec["stencil_degree"],
                       stencil_rings=spec["stencil_rings"], **kwargs)
        except (KeyError, TypeError) as error:
            raise ValueError("checkpoint contains incomplete mesh operator metadata") from error


def _model_from_checkpoint(file, spec, device, dtype, model=None):
    architectures = {"nexde-operator-1": DeepONet, "nexde-multifidelity-1": MultiFidelity, "nexde-dgm-1": DeepGalerkin,
                     "nexde-fourier-1": FourierOperator, "nexde-fourier-2": FourierOperator,
                     "nexde-mesh-1": MeshOperator, "nexde-mesh-2": MeshOperator, "nexde-mesh-3": MeshOperator,
                     "nexde-mesh-4": MeshOperator, "nexde-mesh-5": MeshOperator}
    if spec.get("format") == "nexde-torch-1":
        from ._torch_bridge import TorchModel
        return TorchModel.restore(file, spec, device, dtype, model)
    if spec.get("format") == "nexde-module-1":
        from ._module import ModuleModel
        return ModuleModel._from_checkpoint(file, spec, device, dtype)
    model_type = architectures.get(spec.get("format"), MLP)
    return model_type._from_checkpoint(file, spec, device, dtype)


FieldModel = MLP | DeepONet | MultiFidelity | DeepGalerkin | FourierOperator | MeshOperator


def load_model(path, *, device: str = "cpu", dtype: str | None = None, model=None) -> FieldModel:
    """Load the network architecture and weights stored in a portable checkpoint."""
    with np.load(path, allow_pickle=False) as file:
        return _model_from_checkpoint(file, read_spec(file), device, dtype, model)


@dataclass(frozen=True)
class Term:
    """One or more residual equations on a fixed point cloud, each targeting zero."""

    points: object
    residual: object
    weight: float = 1
    name: str = "residual"
    normals: object = None
    paired: bool = False
    loss: str | Loss = "mse"
    sample_weights: object = None


class _PreparedTerm:
    def __init__(self, term, model, *, affine_parameters=(), grid_data=None):
        self.xp = model.backend.xp
        self.components = model.output_dimensions
        is_coupled = isinstance(model, (FourierOperator, MeshOperator))
        dimensions = len(model.coordinate_names) if is_coupled else model.input_dimensions
        if is_coupled:
            self.components = model.residual_dimensions
        if not math.isfinite(term.weight) or term.weight <= 0:
            raise ValueError("term weights must be finite and positive")
        self.weight = term.weight
        self.weight_index = 0
        if not isinstance(term.loss, Loss) and term.loss not in LOSS_NAMES:
            raise ValueError(f"term loss must be one of {', '.join(LOSS_NAMES)} or a Loss instance")
        self.loss_function = term.loss
        if isinstance(term.loss, Loss):
            from ._additional import bind_loss
            self.loss_function = bind_loss(term.loss, model.backend)
        expressions = term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,)
        self.graphs = tuple(EquationGraph(eq) for eq in expressions)
        if not self.graphs:
            raise ValueError("a term needs at least one equation")
        used_fields = {item for graph in self.graphs for item in graph.fields}
        if isinstance(model, MultiFidelity):
            last = max((component for component, _ in used_fields), default=0)
            width = model.fields_per_level
            self.components = min(self.components, (last//width+1)*width)
        if grid_data is not None:
            points, plan = grid_data
        else:
            cloud = model._validated_cloud(term.points) if is_coupled else term.points
            points = _point_array(cloud, model.backend, model.input_dimensions)
            derivatives = (axes for _, axes in used_fields)
            plan = grid_plan(derivatives, dimensions) if is_coupled else JetPlan.from_derivatives(derivatives, dimensions)
        if type(term.paired) is not bool or (term.paired and points.shape[0] % 2):
            raise ValueError("paired terms need two equally sized point clouds stacked by side")
        self.sample_weights = None
        if term.sample_weights is not None:
            if isinstance(term.loss, Loss):
                raise ValueError("sample weights need a built-in pointwise loss")
            self.sample_weights = model.backend.array(normalized_weights(term.sample_weights))
            model.backend.evaluate(self.sample_weights)
        normals = None
        if term.normals is not None:
            directions = np.asarray(term.normals)
            if (directions.shape != points.shape or not np.isfinite(directions).all()
                    or not np.allclose(np.linalg.norm(directions, axis=1), 1, rtol=1e-5, atol=1e-7)):
                raise ValueError("term normals must have one unit vector per point")
            normals = model.backend.array(directions)
        self.plan = plan
        field_span = None
        field_points = points
        if not is_coupled and any(node.op == "select" for graph in self.graphs for node, _ in graph.nodes):
            spans = [graph.selected_field_span(len(points)) for graph in self.graphs if graph.fields]
            if spans:
                start = min(first for first, _ in spans)
                stop = max(last for _, last in spans)
                if start or stop < len(points):
                    field_span = start, stop
                    field_points = points[start:stop]
        self.stack = points if affine_parameters else model._inputs(field_points, self.plan)
        self.transform = (None if affine_parameters or is_coupled else
                          model._output_transform(field_points, self.plan, used_fields))
        coefficient_names = (*affine_parameters, *model.coefficient_names)
        coordinates = points[:, :dimensions] if is_coupled else points
        if is_coupled and normals is not None:
            normals = normals[:, :dimensions]
        for graph in self.graphs:
            graph.bind(coordinates, model.backend, self.plan, self.components, coefficient_names,
                       normals=normals, paired=term.paired, field_span=field_span)
            model.backend.evaluate([a for a in graph.fixed if a is not None])
        self.objectives = []
        for graph in self.graphs:
            samples, scale = self.sample_weights, 1
            if graph.result_shape:
                if samples is not None:
                    rows = graph.row_counts[graph.root] // graph.result_width
                    if samples.shape != (rows,):
                        raise ValueError("sample weights need one entry per tensor residual point")
                    samples = self.xp.broadcast_to(samples[:, None], (rows, graph.result_width)).reshape(-1)
                    model.backend.evaluate(samples)
                elif not isinstance(self.loss_function, Loss):
                    scale = graph.result_width
            self.objectives.append((graph, samples, scale))
        self.objectives = tuple(self.objectives)
        model.backend.evaluate(self.stack)

    def residuals(self, model):
        jet = model._predict_jets(model.parameters, self.stack, self.plan)
        if self.transform is not None:
            jet = self.transform.forward(jet)
        return self.residual_arrays(jet, model._coefficients)

    def residual_arrays(self, jet, coefficients):
        values = []
        for graph in self.graphs:
            residual = graph.values(jet, coefficients)[graph.root]
            if graph.result_shape:
                values.extend(residual.reshape((-1, graph.result_width)).T)
            else:
                values.append(residual)
        return tuple(values)

    def loss_and_adjoint(self, jet, coefficients, weight=None):
        weight = self.weight if weight is None else weight
        if self.transform is not None:
            jet = self.transform.forward(jet)
        # TorchDynamo traces these writes when the list has no mutable sublists.
        columns = [None] * (len(self.plan.keys) * self.components)
        coefficient_bar = [None] * coefficients.shape[0] if coefficients is not None else []
        loss = 0
        for graph, samples, scale in self.objectives:
            values = graph.values(jet, coefficients)
            residual = values[graph.root]
            equation_weight = weight if scale == 1 else weight * scale
            if self.loss_function == "mse" and samples is None:
                loss = loss + equation_weight * self.xp.mean(residual * residual)
                direction = residual * (2 * equation_weight / residual.shape[0])
            else:
                value, direction = value_and_gradient(self.loss_function, residual, self.xp, samples)
                loss = loss + equation_weight * value
                direction = equation_weight * direction
            for (slot, comp), part in graph.gradients(direction, values):
                if slot is None:
                    current = coefficient_bar[comp]
                    coefficient_bar[comp] = part if current is None else current + part
                    continue
                index = slot * self.components + comp
                current = columns[index]
                columns[index] = part if current is None else current + part
        zero = self.xp.zeros_like(jet[0, :, 0])
        rows = (columns[i:i + self.components] for i in range(0, len(columns), self.components))
        adjoint = self.xp.stack([self.xp.stack([zero if x is None else x for x in row], axis=1)
                                for row in rows], axis=0)
        if coefficient_bar:
            coefficient_bar = self.xp.stack([self.xp.zeros_like(coefficients[i]) if value is None else value
                                             for i, value in enumerate(coefficient_bar)])
        if self.transform is not None:
            adjoint = self.transform.pullback(adjoint)
        return loss, adjoint, coefficient_bar

    def loss(self, jet, coefficients, weight=None):
        weight = self.weight if weight is None else weight
        if self.transform is not None:
            jet = self.transform.forward(jet)
        total = 0
        for graph, samples, scale in self.objectives:
            residual = graph.values(jet, coefficients)[graph.root]
            value = (self.xp.mean(residual * residual) if self.loss_function == "mse" and samples is None
                     else value_and_gradient(self.loss_function, residual, self.xp, samples)[0])
            equation_weight = weight if scale == 1 else weight * scale
            total = total + equation_weight * value
        return total

def _group_points(terms, backend):
    point_axis = terms[0].stack.ndim-2
    splits = np.cumsum([term.stack.shape[point_axis] for term in terms], dtype=np.int64)
    ranges = tuple((int(a), int(b)) for a, b in zip((0, *splits[:-1]), splits))
    points = (terms[0].stack if len(terms) == 1 else
              backend.xp.concatenate([term.stack for term in terms], axis=point_axis))
    backend.evaluate(points)
    return ranges, points


class _TermGroup:
    def __init__(self, plan, terms, backend, *, kernel_platform=None, operator=None, shared_points=False,
                 bound_operator=None, activations=(), eager_platform=None, coordinate_reduction=False,
                 data_parallel=False):
        self.plan = plan.with_activation_rules(activations)
        self.terms = tuple(terms)
        self.xp = backend.xp
        self.activations = bind_activations(activations, len(plan.keys[-1]) + 1)
        self.affine_mse = None
        self.residual_kernel = None
        self.readout_projection = None
        self.output_slots = None
        if operator is None and backend.kind in ("numpy", "jax") and all(term.transform is None for term in self.terms):
            used = {axes for term in self.terms for graph in term.graphs for _, axes in graph.fields}
            if 0 < len(used) < len(plan.keys):
                self.output_slots = tuple(k for k, axes in enumerate(plan.keys) if axes in used)
        self.accelerator = None
        if operator is None and "tanh" in activations and 1 < len(plan.keys) <= 16:
            # Amortize the eager shader startup on second- and higher-order plans.
            if eager_platform == "cuda":
                self.accelerator = eager_cuda_activation(self.xp, plan)
            elif eager_platform == "metal" and 2 <= len(plan.keys[-1]) <= 4:
                self.accelerator = eager_metal_activation(self.xp, plan)
            elif kernel_platform and (not plan.chain or plan.univariate_order):
                self.accelerator = gpu_activation(self.xp, kernel_platform, plan.first_count, plan.pairs,
                                                  plan.univariate_order)
        self.shared_points = shared_points
        if shared_points:
            self.stack = self.terms[0].stack
            count = self.stack.shape[-2] if getattr(operator, "_custom_module", False) else len(self.stack)
            self.ranges = ((0, count),) * len(self.terms)
        else:
            self.ranges, self.stack = _group_points(self.terms, backend)
        self.coordinate_reduction = (coordinate_reduction and len(plan.keys[-1]) <= 1
                                     and len(plan.keys) * self.stack.shape[-2] <= _CUDA_XLA_STATIC_JET_ROWS)
        if data_parallel and isinstance(operator, DeepONet):
            self.operator = OperatorJets(operator, self.stack, plan, kernel_platform)
        else:
            self.operator = (operator._bind_jets(self.stack, plan, kernel_platform, self.terms[0].components)
                             if operator is not None and bound_operator is None else bound_operator)

    def loss_and_adjoint(self, jet, coefficients, weights):
        if self.residual_kernel is not None and weights is None:
            return self.residual_kernel(jet, coefficients)
        if self.affine_mse is not None and coefficients is None and weights is None:
            return self.affine_mse(jet)
        parts = [term.loss_and_adjoint(jet[:, a:b], coefficients,
                                       None if weights is None else weights[term.weight_index])
                 for term, (a, b) in zip(self.terms, self.ranges)]
        losses, adjoints, coefficient_bars = zip(*parts)
        if self.shared_points:
            adjoint = sum(adjoints[1:], adjoints[0])
        else:
            adjoint = adjoints[0] if len(adjoints) == 1 else self.xp.concatenate(adjoints, axis=1)
        return sum(losses), adjoint, sum(coefficient_bars) if coefficients is not None else None

    def _forward_jets(self, parameters, *, retain=True):
        if self.operator is None:
            return forward(parameters, self.stack, self.plan, self.xp, retain=retain, accelerator=self.accelerator,
                           output_slots=self.output_slots, activations=self.activations)
        return self.operator.forward(parameters, retain=retain)

    def _pullback_jets(self, adjoint, tape):
        if self.operator is None:
            return pullback(adjoint, tape, self.plan, self.xp, accelerator=self.accelerator,
                            output_slots=self.output_slots, coordinate_reduction=self.coordinate_reduction)
        return self.operator.pullback(adjoint, tape)

    def loss_and_gradient(self, parameters, coefficients=None, weights=None):
        if self.readout_projection is not None and coefficients is None and weights is None:
            return projected_loss_and_gradient(self, parameters)
        jet, tape = self._forward_jets(parameters)
        loss, adjoint, coefficient_bar = self.loss_and_adjoint(jet, coefficients, weights)
        gradients = self._pullback_jets(adjoint, tape)
        if coefficients is not None:
            gradients = (*gradients, coefficient_bar)
        return loss, gradients

    def loss(self, parameters, coefficients=None, weights=None):
        jet, _ = self._forward_jets(parameters, retain=False)
        total = 0
        for term, (a, b) in zip(self.terms, self.ranges):
            weight = None if weights is None else weights[term.weight_index]
            total = total + term.loss(jet[:, a:b], coefficients, weight)
        return total


def _prepare_coupled_terms(terms, model, *, mesh_shards=None):
    first = terms[0].points
    is_mesh = isinstance(model, MeshOperator)
    if is_mesh:
        if not isinstance(first, _MeshBatch) or any(term.points is not first for term in terms[1:]):
            raise ValueError("all mesh terms need the same batch from model.training_points(data)")
        cloud = model.training_points(first).points
    else:
        if any(term.points is not first and not np.array_equal(term.points, first) for term in terms[1:]):
            raise ValueError("all Fourier terms in a fit need the same complete input grids")
        cloud = model._validated_cloud(first)
    expressions = [eq for term in terms for eq in
                   (term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,))]
    fields = tuple(key for equation in expressions for key in EquationGraph(equation).fields)
    plan = grid_plan((axes for _, axes in fields), len(model.coordinate_names))
    with model.backend.scope():
        points = model.backend.array(cloud)
        prepared = [_PreparedTerm(term, model, grid_data=(points, plan)) for term in terms]
        for index, term in enumerate(prepared):
            term.weight_index = index
        if is_mesh:
            bound = (MeshJets(model, first, points, plan) if mesh_shards is None else
                     MeshShardJets(model, first, plan, mesh_shards))
        else:
            needed = {tuple(sorted(axes)) for component, axes in fields if component >= model.output_dimensions}
            bound = FourierJets(model, model.grid, points, plan, input_partials=needed)
        group = _TermGroup(plan, prepared, model.backend, operator=model, shared_points=True, bound_operator=bound)
    return terms, (group,)


class _SharedFidelityGroup:
    """Use a common lower-stage batch for terms at different fidelities."""

    def __init__(self, plan, terms, model, kernel_platform):
        self.terms = tuple(sorted(terms, key=lambda term: term.components, reverse=True))
        self.ranges, points = _group_points(self.terms, model.backend)
        self.xp = model.backend.xp
        self.width = model.fields_per_level
        levels = tuple(term.components // self.width for term in self.terms)
        # Each later fidelity sees only the prefix of rows that uses it.
        self.stage_terms = tuple(sum(n > i for n in levels) for i in range(levels[0]))
        counts = tuple(self.ranges[n-1][1] for n in self.stage_terms)
        self.operator = model._bind_jets(points, plan, kernel_platform, self.terms[0].components, counts=counts)

    def _views(self, jets):
        for term, (a, b) in zip(self.terms, self.ranges):
            levels = term.components // self.width
            yield (jets[0][:, a:b] if levels == 1 else
                   self.xp.concatenate([stage[:, a:b] for stage in jets[:levels]], axis=-1))

    def loss_and_gradient(self, parameters, coefficients=None, weights=None):
        jets, tape = self.operator.forward_levels(parameters)
        losses, adjoints, coefficient_bars = zip(*(
            term.loss_and_adjoint(view, coefficients, None if weights is None else weights[term.weight_index])
            for term, view in zip(self.terms, self._views(jets))
        ))
        directions = []
        for level, n in enumerate(self.stage_terms):
            block = slice(level*self.width, (level+1)*self.width)
            views = tuple(part[..., block] for part in adjoints[:n])
            directions.append(views[0] if n == 1 else self.xp.concatenate(views, axis=1))
        gradients = self.operator.pullback_levels(directions, tape)
        if coefficients is not None:
            gradients = (*gradients, sum(coefficient_bars))
        return sum(losses), gradients

    def loss(self, parameters, coefficients=None, weights=None):
        jets, _ = self.operator.forward_levels(parameters, retain=False)
        return sum(term.loss(view, coefficients, None if weights is None else weights[term.weight_index])
                   for term, view in zip(self.terms, self._views(jets)))


class _TiledObservation:
    def __init__(self, groups, fractions, weight_index):
        self.groups, self.fractions, self.weight_index = tuple(groups), tuple(fractions), weight_index

    def _weights(self, weights):
        if weights is None:
            return (None,) * len(self.groups)
        return tuple((weights[self.weight_index]*fraction,) for fraction in self.fractions)

    def loss_and_gradient(self, parameters, coefficients=None, weights=None):
        losses, gradients = zip(*(group.loss_and_gradient(parameters, coefficients, weight)
                                 for group, weight in zip(self.groups, self._weights(weights))))
        return sum(losses), tuple(sum(blocks) for blocks in zip(*gradients))

    def loss(self, parameters, coefficients=None, weights=None):
        return sum(group.loss(parameters, coefficients, weight)
                   for group, weight in zip(self.groups, self._weights(weights)))


def _tile_observation(term, model, index):
    # Pointwise observations can be sliced without changing any equation's
    # support. Scale each tile's mean by its fraction of all observation rows.
    points = term.points
    if (not isinstance(points, np.ndarray) or points.ndim != 2 or len(points) < _MIN_TILED_OBSERVATIONS
            or term.paired or term.normals is not None or term.sample_weights is not None or term.loss != "mse"):
        return None
    equations = term.residual if isinstance(term.residual, (tuple, list)) else (term.residual,)
    if not equations:
        return None
    smallest = len(points) % _OBSERVATION_TILE_ROWS or _OBSERVATION_TILE_ROWS
    if term.weight*(smallest/len(points)) == 0:
        return None
    observations = []
    for expr in equations:
        if not isinstance(expr, Expr) or expr.op != "sub" or len(expr.args) != 2:
            return None
        field_value, target = expr.args
        if (not isinstance(field_value, Expr) or field_value.op != "field"
                or not isinstance(field_value.value, tuple) or len(field_value.value) != 2 or field_value.value[1]
                or not isinstance(target, Expr) or target.op != "constant"
                or not isinstance(target.value, np.ndarray) or target.value.shape != (len(points),)):
            return None
        observations.append((field_value, target.value))
    groups, fractions = [], []
    for start in range(0, len(points), _OBSERVATION_TILE_ROWS):
        indices = slice(start, start+_OBSERVATION_TILE_ROWS)
        cloud = points[indices]
        fraction = len(cloud)/len(points)
        parts = tuple(value - target[indices] for value, target in observations)
        tile = replace(term, points=cloud, residual=parts, weight=term.weight*fraction)
        prepared = _PreparedTerm(tile, model)
        groups.append(_TermGroup(prepared.plan, (prepared,), model.backend, operator=model))
        fractions.append(fraction)
    return _TiledObservation(groups, fractions, index)


class _AffineFractionalTerm:
    def __init__(self, term, model, slots):
        self.term = _PreparedTerm(term, model, affine_parameters=slots)
        self.parameter_count = len(slots)
        self.weight_shape = model.widths
        self.xp = model.backend.xp
        self.jet = model.backend.array(np.zeros((1, len(term.points), model.output_dimensions)))
        model.backend.evaluate(self.jet)

    def _state(self, parameters, coefficients):
        weight, bias = parameters
        blocks = (weight.reshape(-1), bias)
        return self.xp.concatenate(blocks if coefficients is None else (*blocks, coefficients))

    def residual_arrays(self, parameters, coefficients):
        return self.term.residual_arrays(self.jet, self._state(parameters, coefficients))

    def loss(self, parameters, coefficients=None, weights=None):
        weight = None if weights is None else weights[self.term.weight_index]
        return self.term.loss(self.jet, self._state(parameters, coefficients), weight)

    def loss_and_gradient(self, parameters, coefficients=None, weights=None):
        weight = None if weights is None else weights[self.term.weight_index]
        loss, _, gradient = self.term.loss_and_adjoint(self.jet, self._state(parameters, coefficients), weight)
        split = self.parameter_count - self.weight_shape[1]
        network = (gradient[:split].reshape(self.weight_shape), gradient[split:self.parameter_count])
        return loss, network if coefficients is None else (*network, gradient[self.parameter_count:])


def _prepare_fractional(term, model):
    if type(model) is MLP and len(model.widths) == 2:
        result = compact_fractional(term, model)
        if result is not None:
            projected, slots = result
            return _AffineFractionalTerm(projected, model, slots)
    return None


def residual_values(model, points, residual, *, normals=None, paired=False):
    """Evaluate pointwise residuals on a separately supplied point cloud."""
    with model.backend.scope():
        if isinstance(model, MeshOperator):
            term = Term(model.training_points(points), residual, normals=normals, paired=paired)
            _, (group,) = _prepare_coupled_terms((term,), model)
            jet, _ = group.operator.forward(model.parameters, retain=False)
            values = group.terms[0].residual_arrays(jet, model._coefficients)
            model.backend.evaluate(values)
            return tuple(model.backend.host(x) for x in values)
        term = Term(points, residual, normals=normals, paired=paired)
        projected = _prepare_fractional(term, model)
        values = (_PreparedTerm(term, model).residuals(model) if projected is None
                  else projected.residual_arrays(model.parameters, model._coefficients))
        model.backend.evaluate(values)
        return tuple(model.backend.host(x) for x in values)


class _FitTarget:
    """Keep the last independent validation result from a training callback."""

    def __init__(self, validate):
        self.validate = validate
        self.result = None

    @property
    def met(self):
        return self.result is not None and self.result["target_met"]

    def __call__(self, _iteration, _loss):
        self.result = self.validate()
        return self.met

    def summary(self, requested, updates):
        return {"requested_steps": requested, "updates": updates,
                "stopped_on_target": self.met and updates < requested}


def _normalize_lr_schedule(schedule):
    if schedule is None:
        return None
    if not isinstance(schedule, Sequence) or isinstance(schedule, (str, bytes)):
        raise ValueError("lr_schedule must be a sequence of [completed_updates, rate] pairs")
    stages = []
    for stage in schedule:
        if not isinstance(stage, Sequence) or isinstance(stage, (str, bytes)) or len(stage) != 2:
            raise ValueError("each lr_schedule entry must be a [completed_updates, rate] pair")
        update, rate = stage
        if type(update) is not int or update < 0 or (stages and update <= stages[-1][0]):
            raise ValueError("lr_schedule update counts must be nonnegative integers in strictly increasing order")
        if not isinstance(rate, Real) or isinstance(rate, bool):
            raise ValueError("lr_schedule rates must be finite positive numbers")
        try:
            rate = float(rate)
        except OverflowError as error:
            raise ValueError("lr_schedule rates must be finite positive numbers") from error
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("lr_schedule rates must be finite positive numbers")
        stages.append((update, rate))
    return tuple(stages)


def _uses_builtin_objective(terms):
    return all(not isinstance(term.loss, Loss) and
               all(node.op not in ("custom", "tensor_call") for equation in
                   (term.residual if isinstance(term.residual, (tuple, list)) else (term.residual,))
                   for node, _ in EquationGraph(equation).nodes)
               for term in terms)


class Trainer:
    """Minimize full-batch losses with Adam, L-BFGS, or readout refinement."""

    def __init__(self, model: FieldModel, terms, *, lr: float | None = None, betas=(.9, .999),
                 epsilon: float = 1e-8, compile: bool | None = None, optimizer: str = "adam",
                 history_size: int = 10, line_search: str | None = None,
                 lr_schedule: Sequence[Sequence[int | float]] | None = None,
                 devices: Sequence[int] | None = None, _dynamic_weights: bool = False):
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {', '.join(OPTIMIZERS)}")
        if optimizer == "readout" and (type(model) is not MLP or _dynamic_weights):
            raise ValueError("the readout optimizer requires a dense MLP and fixed loss weights")
        if type(history_size) is not int or history_size < 1:
            raise ValueError("L-BFGS history_size must be a positive integer")
        if lr is None:
            lr = 1e-3 if optimizer == "adam" else 1.
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("lr and epsilon must be finite and positive")
        beta1, beta2 = betas
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("Adam beta values must be in [0, 1)")
        self.model = model
        self.lr = lr
        self.lr_schedule = lr_schedule
        self.betas = beta1, beta2
        self.epsilon = epsilon
        self.optimizer = optimizer
        self.history_size = history_size
        self.line_search = normalize_line_search(line_search, optimizer)
        self._checkpoint_context = None
        self._fit_options = {}
        self._balance_state = None
        self._checkpoint_base_objective = None
        self._checkpoint_adaptation = None
        self.backend = model.backend
        self.devices = data_parallel_devices(devices, device=self.backend.device, compile=compile, optimizer=optimizer)
        self._data_parallel = None if self.devices is None else DataParallel(self.backend, self.devices)
        self._adaptive_activation = getattr(model, "adaptive_activation", None)
        self.iteration = 0
        xp = self.backend.xp
        self._allow_native = compile is None
        self.compiled = self.backend.kind in ("mlx", "jax") if compile is None else bool(compile)
        self._cuda_eager_adam = (not self.compiled and self.backend.gpu_kernel == "cuda"
                                 and type(model) is MLP and model._has_hidden and optimizer == "adam")
        self._cuda_xla_adam = (self.compiled and self.backend.device.startswith("cuda-xla") and optimizer == "adam"
                               and self._data_parallel is None)
        if optimizer == "readout" and self.compiled and self.backend.device in ("cpu", "mps"):
            raise ValueError(COMPILE_CHOICES)
        self._dynamic_weights = _dynamic_weights
        self._bind_terms(terms)
        with self.backend.scope():
            self.m, self.v = (), ()
            if optimizer != "readout":
                state = model._state()
                if self._cuda_xla_adam and type(model) is MLP:
                    # JAX arrays are immutable. One host-initialized zero state serves both moments.
                    self.m = self.v = tuple(self.backend.array(np.zeros(p.shape, dtype=p.dtype)) for p in state)
                else:
                    self.m = tuple(xp.zeros_like(p) for p in state)
                    self.v = tuple(xp.zeros_like(p) for p in state)
                self.backend.evaluate(self.m, self.v)
        self._compile_steps()

    @property
    def lr_schedule(self) -> tuple[tuple[int, float], ...]:
        """Piecewise rates keyed by the number of already completed updates."""
        return self._lr_schedule

    @lr_schedule.setter
    def lr_schedule(self, stages: Sequence[Sequence[int | float]] | None):
        self._lr_schedule = _normalize_lr_schedule(stages) or ()
        self._lr_milestones = tuple(update for update, _ in self._lr_schedule)

    def _rate_at(self, completed):
        index = bisect_right(self._lr_milestones, completed)
        return self._lr_schedule[index - 1][1] if index else self.lr

    @property
    def current_lr(self) -> float:
        """Rate that will be used for the next update."""
        return self._rate_at(self.iteration) if self._lr_schedule else self.lr

    @property
    def execution_engine(self) -> str:
        """Engine evaluating this trainer's current objective and parameter gradients."""
        if self._native is not None:
            return "cpp"
        if any(getattr(g, "residual_kernel", None) is not None for g in self.groups):
            return self.backend.gpu_kernel
        return self.backend.kind

    def _optimizer_report(self):
        result = {"optimizer": self.optimizer}
        if self._lr_schedule:
            result.update(lr_schedule=[list(stage) for stage in self._lr_schedule], next_lr=self.current_lr)
        if self.line_search is not None:
            result["line_search"] = self.line_search
        return result

    def _prepare_terms(self, terms):
        terms = tuple(terms)
        if not terms:
            raise ValueError("training needs at least one loss term")
        if isinstance(self.model, (FourierOperator, MeshOperator)):
            shards = None if self.devices is None else len(self.devices)
            return _prepare_coupled_terms(terms, self.model, mesh_shards=shards)
        kernel = self.backend.gpu_kernel if self.compiled and self.model._has_hidden else None
        operator = self.model if isinstance(self.model, (DeepONet, MultiFidelity, DeepGalerkin)) else None
        activations = self.model.activations if operator is None else ()
        eager_platform = (self.backend.gpu_kernel if not self.compiled and type(self.model) is MLP
                          and self.optimizer == "adam" else None)
        bind_mse = None
        project_readout = False
        if (self.optimizer == "adam" and type(self.model) is MLP
                and not self.model.coefficient_names and not self._dynamic_weights):
            if self.backend.kind == "numpy":
                bind_mse = bind_numpy_affine_mse
            elif kernel == "cuda" or self._cuda_eager_adam:
                from ._cuda_affine_mse import bind_affine_mse
                bind_mse = bind_affine_mse
            elif self.backend.device == "metal":
                project_readout = self.compiled and self.model._has_hidden
        if getattr(self.model, "_custom_module", False):
            operator = self.model
        share_fidelities = isinstance(self.model, MultiFidelity) and self.backend.kind == "mlx"
        tile_observations = (isinstance(self.model, MultiFidelity) and self.backend.kind == "numpy"
                             and self.backend.dtype_name == "float64" and sys.platform == "linux")
        with self.backend.scope():
            by_plan = {}
            projected = []
            # Interior penalties on the same sites can use one jet and one pullback.
            from ._additional import _Objective
            shared = [i for i, t in enumerate(terms)
                      if i and isinstance(t.loss, Loss) and isinstance(t.loss.value_and_gradient, _Objective)
                      and (t.points is terms[0].points or np.array_equal(t.points, terms[0].points))]
            if shared and getattr(self.model, "_custom_module", False):
                shared = sorted(set([0, *shared]))
                joined = [terms[i] for i in shared]
                axes = (key for term in joined
                        for eq in (term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,))
                        for _, key in EquationGraph(eq).fields)
                plan = JetPlan.from_derivatives(axes, self.model.input_dimensions)
                data = _point_array(terms[0].points, self.backend, self.model.input_dimensions), plan
                batch = [_PreparedTerm(term, self.model, grid_data=data) for term in joined]
                for index, term in zip(shared, batch, strict=True):
                    term.weight_index = index
                projected.append(_TermGroup(plan, batch, self.backend, operator=operator, shared_points=True))
            else:
                shared = []
            for index, term in enumerate(terms):
                if index in shared:
                    continue
                tiled = _tile_observation(term, self.model, index) if tile_observations else None
                if tiled is not None:
                    projected.append(tiled)
                    continue
                fractional = _prepare_fractional(term, self.model) if self._data_parallel is None else None
                if fractional is None:
                    prepared = _PreparedTerm(term, self.model)
                    prepared.weight_index = index
                    key = (prepared.plan, 0 if share_fidelities else prepared.components)
                    by_plan.setdefault(key, []).append(prepared)
                else:
                    fractional.term.weight_index = index
                    projected.append(fractional)
            groups = []
            for (plan, _), prepared in by_plan.items():
                if share_fidelities and any(term.components != prepared[0].components for term in prepared[1:]):
                    group = _SharedFidelityGroup(plan, prepared, self.model, kernel)
                else:
                    group = _TermGroup(plan, prepared, self.backend, kernel_platform=kernel, operator=operator,
                                       activations=activations, eager_platform=eager_platform,
                                       coordinate_reduction=self._cuda_xla_adam and self.backend.dtype_name == "float32",
                                       data_parallel=self._data_parallel is not None)
                    if bind_mse is not None:
                        group.affine_mse = bind_mse(group.terms, group.ranges, self.backend)
                    if (kernel in ("metal", "cuda") and self.backend.kind == "mlx"
                            and type(self.model) is MLP and self.optimizer in ("adam", "lbfgs")
                            and not self._dynamic_weights and group.affine_mse is None):
                        from ._gpu_residual import bind
                        group.residual_kernel = bind(group, self.backend, len(self.model.coefficient_names))
                groups.append(group)
            if project_readout and len(groups) == 1 and not projected:
                groups[0].readout_projection = bind_readout_projection(groups[0], self.backend)
        return terms, (*groups, *projected)

    def _weight_arguments(self, terms):
        with np.errstate(over="ignore", under="ignore"):
            values = np.array([term.weight for term in terms], dtype=self.backend.dtype_name)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise FloatingPointError("adaptive weights must be finite and positive in the training dtype")
        with self.backend.scope():
            weights = self.backend.array(values)
            self.backend.evaluate(weights)
        return (weights,)

    def _bind_terms(self, terms):
        terms, groups = self._prepare_terms(terms)
        weights = self._weight_arguments(terms) if self._dynamic_weights else ()
        with self.backend.scope():
            distributed = None if self._data_parallel is None else self._data_parallel.bind(groups)
        self.terms, self.groups, self._weight_inputs = terms, groups, weights
        self._distributed_loss_gradient = distributed
        # Changing GEMM shapes affects float32 coefficient recovery at tight tolerances.
        self._grouped_affines = (
            self._distributed_loss_gradient is None and self.compiled and self.optimizer == "adam"
            and _cuda_xla_combines_affines(self.backend.device)
            and type(self.model) is MLP and self.model._has_hidden
            and all(name == "tanh" for name in self.model.activations)
            and len(groups) > 1 and not self.model.coefficient_names
            and all(type(group) is _TermGroup and group.operator is None and not group.shared_points for group in groups)
            and any(group.output_slots is not None for group in groups)
            and len({group.stack.ndim for group in groups}) == 1
        )
        self._narrow_grouped_products = (
            self._grouped_affines and self.backend.dtype_name == "float32"
            and self.model._prefers_cuda_vendor_gemm() and self.model.output_dimensions == 1
            and self.model.widths[0] <= 4 and groups[0].stack.ndim == 2
            and any(group.stack.shape[0] >= _CUDA_XLA_NARROW_PRODUCT_ROWS for group in groups)
        )
        self._term_measurement_graphs = {}

    def _compile_steps(self):
        xp = self.backend.xp
        compile = self.backend.compile if self._data_parallel is None else self._data_parallel.compile
        beta1, beta2 = self.betas
        epsilon = self.epsilon
        self._lbfgs = None
        self._readout = None
        self._training_block = None
        self._full_training_block = None
        native_gradient = getattr(self._loss_and_gradient, "__func__", None) is Trainer._loss_and_gradient
        self._reuse_cuda_mesh_loss = (self._cuda_xla_adam and type(self.model) is MeshOperator and native_gradient
                                     and _uses_builtin_objective(self.terms))
        ordinary_cuda = (self._cuda_xla_adam
                         and all(type(group) is _TermGroup and group.operator is None for group in self.groups))
        captured_cuda = (ordinary_cuda and self.model._prefers_cuda_vendor_gemm()
                         and self.model.output_dimensions == 1 and not self.model.coefficient_names
                         and not self._dynamic_weights and all(term.loss == "mse" for term in self.terms))
        # The static schedule reduces dispatch overhead on small jet batches.
        # Larger batches benefit from the existing dynamic CUDA schedule.
        static_cuda = (ordinary_cuda and not captured_cuda
                       and sum(len(group.plan.keys) * group.stack.shape[-2]
                               for group in self.groups) <= _CUDA_XLA_STATIC_JET_ROWS)
        compile_gradient = self.compiled and (self.optimizer == "lbfgs" or static_cuda)
        self._native = None
        if self._allow_native and native_gradient and self.backend.kind == "numpy":
            from ._native import bind
            self._native = bind(self)
        objective = self._native.evaluate if self._native is not None else self._loss_and_gradient
        if compile_gradient:
            # A fresh callable keeps a rebuilt objective from sharing a trace
            # with an earlier bound method that closed over different points.
            def evaluate(*args):
                return objective(*args)

            self._evaluate_loss_gradient = compile(evaluate, True)
        else:
            self._evaluate_loss_gradient = objective
        if self.optimizer == "readout":
            ordinary = tuple(group for group in self.groups if type(group) is _TermGroup)
            fractional = tuple(group for group in self.groups if type(group) is _AffineFractionalTerm)
            if len(ordinary) + len(fractional) != len(self.groups):
                raise ValueError("the readout optimizer requires dense MSE residuals")
            self._readout = ReadoutLeastSquares(self.model, ordinary, self.compiled, projected=fractional)
            return
        if self.optimizer == "lbfgs":
            evaluator = self._evaluate_loss_gradient
            if self._dynamic_weights:
                evaluator = lambda parameters: self._evaluate_loss_gradient(parameters, *self._weight_inputs)
            self._lbfgs = LBFGS(self.backend, evaluator, self.model._state(), self.history_size,
                                compiled=self.compiled, line_search=self.line_search)
            self._reuse_lbfgs = (
                type(self.model) in (MLP, DeepONet, MultiFidelity, DeepGalerkin, FourierOperator, MeshOperator)
                and native_gradient
                and _uses_builtin_objective(self.terms)
            )
            return

        def update(parameters, old_m, old_v, corrections, grad):
            m = tuple(beta1 * prev + (1 - beta1) * g for prev, g in zip(old_m, grad))
            v = tuple(beta2 * prev + (1 - beta2) * (g * g) for prev, g in zip(old_v, grad))
            parameters = tuple(p - corrections[0] * a / (xp.sqrt(b) / corrections[1] + epsilon)
                               for p, a, b in zip(parameters, m, v))
            return parameters, m, v

        def training_step(parameters, old_m, old_v, corrections, weights=None):
            loss, grad = self._loss_and_gradient(parameters, weights)
            parameters, m, v = update(parameters, old_m, old_v, corrections, grad)
            return parameters, m, v, loss

        self._training_step = compile(training_step, self.compiled)
        if self.backend.kind == "jax" and self.compiled:
            lax = self.backend.jax.lax

            def advance(state, correction, weights):
                parameters, old_m, old_v = state
                loss, grad = self._loss_and_gradient(parameters, weights)
                return update(parameters, old_m, old_v, correction, grad), loss, grad

            def block(state, corrections, count, weights=None):
                initial = state, xp.zeros_like(corrections[0, 0]), state[1]

                def step_block(index, carry):
                    return advance(carry[0], corrections[index], weights)

                return lax.fori_loop(0, count, step_block, initial)

            if captured_cuda:
                # CUDA can run the exact-count loop as one captured program for both inspection and fitting.
                self._training_block = self.backend.compile(block, True, compiler_options=_CUDA_CAPTURED_ADAM_OPTIONS)
            else:
                self._training_block = compile(block, True)
            if static_cuda:
                # XLA can schedule a constant-trip-count loop on CUDA without
                # reading a loop predicate back to the host for each update.
                def full_block(state, corrections, weights=None):
                    def step_full(index, carry):
                        updated, loss, _ = advance(carry[0], corrections[index], weights)
                        return updated, loss

                    return lax.fori_loop(0, _XLA_BLOCK_UPDATES, step_full, (state, xp.zeros_like(corrections[0, 0])))

                self._full_training_block = compile(full_block, True)
            else:
                with self.backend.scope():
                    self._inspection_corrections = self.backend.array([(0., 1.)] * _XLA_BLOCK_UPDATES)

    def replace_terms(self, terms):
        """Rebind the objective and rebuild its optimizer caches."""
        accepted = self._readout.accepted if self._readout is not None else 0
        self._bind_terms(terms)
        self._compile_steps()
        if self._readout is not None:
            self._readout.accepted = accepted

    def _update_fixed_weights(self, values):
        values = tuple(values)
        if len(values) != len(self.terms):
            raise ValueError("supply one adaptive weight per training term")
        if all(value == term.weight for value, term in zip(values, self.terms)):
            return
        terms = tuple(replace(term, weight=value) for term, value in zip(self.terms, values))
        if self._dynamic_weights:
            weights = self._weight_arguments(terms)
            self.terms, self._weight_inputs = terms, weights
            if self._lbfgs is not None:
                self._lbfgs.history.clear()
        else:
            self.replace_terms(terms)

    def _measure_terms(self, terms, *, gradients=False):
        xp = self.backend.xp
        with self.backend.scope():
            measure = self._term_measurement_graphs.get(gradients)
            if measure is None:
                groups = tuple(self._prepare_terms((replace(term, weight=1.),))[1][0] for term in terms)

                def evaluate(parameters, coefficients):
                    weights = scaled_affines(parameters, self._adaptive_activation)
                    if not gradients:
                        return xp.stack([group.loss(weights, coefficients) for group in groups])
                    maxima, means = [], []
                    for group in groups:
                        _, gradient = group.loss_and_gradient(weights, coefficients)
                        gradient = gradient[:len(weights)]
                        if self._adaptive_activation is not None:
                            gradient = scaled_affine_pullback(parameters, gradient, self._adaptive_activation, xp)
                        absolute = tuple(xp.abs(block) for block in gradient)
                        maxima.append(xp.max(xp.stack([xp.max(block) for block in absolute])))
                        means.append(sum(xp.sum(block) for block in absolute) /
                                     sum(math.prod(block.shape) for block in absolute))
                    return xp.stack((xp.stack(maxima), xp.stack(means)), axis=1)

                measure = evaluate
                if self._dynamic_weights:
                    measure = self.backend.compile(evaluate, self.compiled)
                    self._term_measurement_graphs[gradients] = measure
            result = measure(self.model.parameters, self.model._coefficients)
            self.backend.evaluate(result)
            return self.backend.host(result)

    def _loss_and_gradient(self, parameters, weights=None, *, distributed=True):
        if self.model.coefficient_names:
            parameters, coefficients = parameters[:-1], parameters[-1]
        else:
            coefficients = None
        effective = scaled_affines(parameters, self._adaptive_activation)
        xp = self.backend.xp
        if self._distributed_loss_gradient is not None and distributed:
            loss, gradients = self._distributed_loss_gradient(effective, coefficients, weights)
            losses = (loss,)
        elif self._grouped_affines:
            plans = tuple(group.plan for group in self.groups)
            points = tuple(group.stack for group in self.groups)
            slots = tuple(group.output_slots for group in self.groups)
            jets, tape = grouped_forward(effective, points, plans, xp, output_slots=slots,
                                         narrow_products=self._narrow_grouped_products)
            losses, adjoints, _ = zip(*(group.loss_and_adjoint(jet, None, weights)
                                        for group, jet in zip(self.groups, jets)))
            gradients = grouped_pullback(adjoints, tape, plans, xp, output_slots=slots,
                                         narrow_products=self._narrow_grouped_products)
        else:
            result = [group.loss_and_gradient(effective, coefficients, weights) for group in self.groups]
            losses, contributions = zip(*result)
            gradients = tuple(sum(block) for block in zip(*contributions))
        if self._adaptive_activation is not None:
            affine = scaled_affine_pullback(parameters, gradients[:len(effective)], self._adaptive_activation, xp)
            gradients = (*affine, *gradients[len(effective):])
        return sum(losses), gradients

    def _gradient_arrays(self):
        if self._training_block is None or self._full_training_block is not None:
            return self._evaluate_loss_gradient(self.model._state(), *self._weight_inputs)
        # A zero-rate update uses the training executable and discards the state.
        state = self.model._state(), self.m, self.v
        _, loss, grad = self._training_block(state, self._inspection_corrections, 1, *self._weight_inputs)
        return loss, grad

    def loss_and_gradient(self):
        """Return the current scalar loss and layer gradients as host arrays."""
        with self.backend.scope():
            loss, grad = self._gradient_arrays()
            self.backend.evaluate(loss, grad)
            return float(self.backend.host(loss)), tuple(self.backend.host(x) for x in grad)

    def loss(self):
        """Evaluate the current scalar training loss."""
        with self.backend.scope():
            if self._data_parallel is not None or self._reuse_cuda_mesh_loss:
                # Reuse the Adam executable for value reads on CUDA meshes.
                value, _ = self._gradient_arrays()
            else:
                weights = scaled_affines(self.model.parameters, self._adaptive_activation)
                value = sum(g.loss(weights, self.model._coefficients, *self._weight_inputs)
                            for g in self.groups)
            result = float(self.backend.host(value))
        if not math.isfinite(result):
            raise FloatingPointError(f"nonfinite loss at iteration {self.iteration}")
        return result

    def _advance_lbfgs(self, evaluation=None):
        with self.backend.scope():
            parameters, loss, evaluation = self._lbfgs.advance(self.model._state(), self.current_lr, evaluation)
            self.backend.evaluate(parameters)
        self.model._set_state(parameters)
        self.iteration += 1
        return loss, evaluation

    def step(self, *, report=True):
        """Take one optimizer step and optionally return its pre-update loss."""
        if self._readout is not None:
            with self.backend.scope():
                parameters, loss = self._readout.advance(self.model._state(), self.current_lr)
                self.backend.evaluate(parameters)
                self.model._set_state(parameters)
            self.iteration += 1
            return loss if report else None
        if self._lbfgs is not None:
            loss, _ = self._advance_lbfgs()
            return loss if report else None
        if self._training_block is not None:
            return self._advance_compiled_block(1, report=report)
        return self._advance(1, report=report)

    def _adam_corrections(self, count):
        completed = self.iteration
        rates = ((self._rate_at(i) for i in range(completed, completed + count))
                 if self._lr_schedule else repeat(self.lr, count))
        beta1, beta2 = self.betas
        return ((rate / (1 - beta1 ** i), math.sqrt(1 - beta2 ** i))
                for i, rate in enumerate(rates, completed + 1))

    def _advance(self, count, *, report, submit=None):
        if self._native is not None:
            loss = self._native.adam(self, count)
            return loss if report else None
        end = self.iteration + count
        state = (self.model._state(), self.m, self.v)
        initial = state
        with self.backend.scope():
            for update in self._adam_corrections(count):
                before_update = state
                corrections = self.backend.array(update)
                parameters, m, v, loss = self._training_step(*state, corrections, *self._weight_inputs)
                state = (parameters, m, v)
            if report:
                self.backend.evaluate(*state, loss)
                scalar = float(self.backend.host(loss))
                if not math.isfinite(scalar):
                    self._set_adam_state(before_update)
                    self.iteration = end - 1
                    raise FloatingPointError(f"nonfinite loss at iteration {end}")
            elif submit is None:
                self.backend.evaluate(*state)
            else:
                submit(*state)
                # Wait for the preceding block after submitting this one.
                # The queue stays bounded even with infrequent loss reports.
                self.backend.evaluate(*initial)
            self._set_adam_state(state)
            self.iteration = end
        return scalar if report else None

    def _set_adam_state(self, state):
        parameters, self.m, self.v = state
        self.model._set_state(parameters)

    def _advance_compiled_block(self, count, *, report):
        end = self.iteration + count
        values = list(self._adam_corrections(count))
        values.extend([(0., 1.)] * (_XLA_BLOCK_UPDATES - count))
        with self.backend.scope():
            old = self.model._state(), self.m, self.v
            corrections = self.backend.array(values)
            if self._full_training_block is not None and count == _XLA_BLOCK_UPDATES:
                state, loss = self._full_training_block(old, corrections, *self._weight_inputs)
            else:
                state, loss, _ = self._training_block(old, corrections, count, *self._weight_inputs)
            self.backend.evaluate(state, loss)
            if report:
                scalar = float(self.backend.host(loss))
                if not math.isfinite(scalar):
                    return self._advance(count, report=True)
            self._set_adam_state(state)
            self.iteration = end
        return scalar if report else None

    def save(self, path):
        """Save the model and optimizer state needed to resume training."""
        spec, weights, arrays = self._checkpoint_contents()
        save_npz(path, spec, *weights, **arrays)

    def _checkpoint_bytes(self):
        spec, weights, arrays = self._checkpoint_contents()
        return encode_npz(spec, *weights, **arrays)

    def _checkpoint_contents(self):
        self.backend.synchronize()
        spec = self.model._checkpoint_spec()
        spec["trainer"] = {"iteration": self.iteration, "optimizer": self.optimizer, "lr": self.lr,
                           "betas": self.betas, "epsilon": self.epsilon, "history_size": self.history_size,
                           "context": self._checkpoint_context, "objective": objective_signature(self.terms)}
        if self._balance_state is not None:
            spec["trainer"]["relative_losses"] = self._balance_state
        if self._fit_options:
            spec["trainer"]["fit_options"] = self._fit_options
        if self._lr_schedule:
            spec["trainer"]["lr_schedule"] = self._lr_schedule
        host = self.backend.host
        if self._readout is not None:
            spec["trainer"]["damping"] = self._readout.damping
            spec["trainer"]["accepted"] = self._readout.accepted
            arrays = {}
        elif self._lbfgs is None:
            arrays = {f"{name}_{i}": host(p) for name in ("m", "v") for i, p in enumerate(getattr(self, name))}
        else:
            head = self._lbfgs.history
            spec["trainer"]["curvature"] = [c for _, _, c in head]
            spec["trainer"]["line_search"] = self.line_search
            arrays = {f"{name}_{i}": host(pair[slot]) for i, pair in enumerate(head)
                      for slot, name in enumerate(("delta", "gradient_change"))}
        if self._checkpoint_base_objective is not None:
            spec["trainer"]["base_objective"] = self._checkpoint_base_objective
            spec["trainer"]["term_weights"] = [term.weight for term in self.terms]
            arrays.update({f"sample_{i}": np.asarray(term.points) for i, term in enumerate(self.terms)})
            arrays.update({f"sample_weights_{i}": np.asarray(term.sample_weights)
                           for i, term in enumerate(self.terms) if term.sample_weights is not None})
        if self._checkpoint_adaptation is not None:
            spec["trainer"]["adaptation"] = self._checkpoint_adaptation
        return spec, self.model.host_parameters(), arrays

    @classmethod
    def load(cls, path, terms, *, device="cpu", dtype=None, compile=None, devices: Sequence[int] | None = None,
             restore_samples=False, model=None,
             _dynamic_weights=False):
        """Restore a trainer on a chosen device with the supplied objective terms."""
        with np.load(path, allow_pickle=False) as file:
            spec = read_spec(file)
            state = spec.get("trainer")
            if not isinstance(state, dict):
                raise ValueError("checkpoint contains weights only and cannot resume optimizer state")
            terms = tuple(terms)
            base_objective = state.get("base_objective")
            if restore_samples and base_objective is not None:
                if base_objective != objective_signature(terms):
                    raise ValueError("checkpoint base objective differs from the supplied training terms")
                try:
                    weights = state["term_weights"]
                    terms = tuple(replace(term, points=file[f"sample_{i}"], weight=weights[i],
                                          sample_weights=file.get(f"sample_weights_{i}", term.sample_weights))
                                  for i, term in enumerate(terms))
                except (KeyError, TypeError, IndexError) as error:
                    raise ValueError("checkpoint contains incomplete adaptive samples") from error
            if state.get("objective") != objective_signature(terms):
                raise ValueError("checkpoint objective differs from the supplied training terms")
            model = _model_from_checkpoint(file, spec, device, dtype, model)
            try:
                trainer = cls(model, terms, lr=state["lr"], betas=state["betas"], epsilon=state["epsilon"],
                              optimizer=state["optimizer"], history_size=state["history_size"], compile=compile,
                              line_search=state.get("line_search"), lr_schedule=state.get("lr_schedule"),
                              devices=devices, _dynamic_weights=_dynamic_weights)
                iteration = state["iteration"]
                if type(iteration) is not int or iteration < 0:
                    raise ValueError("checkpoint iteration must be a nonnegative integer")
                trainer.iteration = iteration
                trainer._checkpoint_context = state.get("context")
                trainer._fit_options = state.get("fit_options", {})
                if "relative_losses" in state:
                    losses = np.asarray(state["relative_losses"], dtype=float)
                    if losses.shape != (2, len(terms)) or not np.isfinite(losses).all() or np.any(losses < 0):
                        raise ValueError("invalid checkpoint relative loss history")
                    trainer._balance_state = losses.tolist()
                trainer._checkpoint_base_objective = base_objective
                trainer._checkpoint_adaptation = state.get("adaptation")
                with trainer.backend.scope():
                    def restore(name, i, shape):
                        value = file[f"{name}_{i}"]
                        if value.shape != shape or not np.isfinite(value).all():
                            raise ValueError(f"invalid checkpoint array {name}_{i}, expected finite values with shape {shape}")
                        return trainer.backend.array(value)

                    if trainer._readout is not None:
                        trainer._readout.restore(state["damping"], state["accepted"], iteration)
                    elif trainer._lbfgs is None:
                        shapes = tuple(p.shape for p in model._state())
                        trainer.m, trainer.v = (tuple(restore(name, i, shape) for i, shape in enumerate(shapes))
                                                for name in ("m", "v"))
                        trainer.backend.evaluate(trainer.m, trainer.v)
                    else:
                        curvature = state["curvature"]
                        if len(curvature) > trainer.history_size or any(not math.isfinite(c) or c <= 0 for c in curvature):
                            raise ValueError("invalid L-BFGS checkpoint curvature")
                        shape = (trainer._lbfgs.ends[-1],)
                        trainer._lbfgs.history = [(restore("delta", i, shape), restore("gradient_change", i, shape), c)
                                                  for i, c in enumerate(curvature)]
            except (KeyError, TypeError) as error:
                raise ValueError("checkpoint contains incomplete optimizer state") from error
        return trainer

    def fit(self, steps, *, record_every=100, callback: Callable[[int, float], bool | None] | None = None):
        """Train and return (iteration, loss) pairs. A report callback can stop the fit."""
        if not isinstance(steps, int) or steps < 1 or not isinstance(record_every, int) or record_every < 1:
            raise ValueError("steps and record_every must be positive integers")
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")
        step = self.step
        default_step = getattr(step, "__func__", None) is Trainer.step
        use_groups = default_step and self.optimizer == "adam"
        reuse_lbfgs = default_step and self._lbfgs is not None and self._reuse_lbfgs
        group_size, advance = 1, self._advance
        if use_groups and self._native is not None:
            group_size = 50
        elif use_groups and self._training_block is not None:
            group_size, advance = _XLA_BLOCK_UPDATES, self._advance_compiled_block
        elif use_groups and self.backend.kind == "mlx" and (self.compiled or self._cuda_eager_adam):
            group_size = 8
            submit = getattr(self.backend.xp, "async_eval", None)
            if submit is not None:
                # Queue intermediate states while Python builds the next block.
                # Loss reports and fit return still synchronize the model.
                advance = partial(advance, submit=submit)
        history = []
        evaluation = None
        completed = 0
        next_report = min(record_every, steps)
        while completed < steps:
            count = min(group_size, next_report - completed)
            completed += count
            report = completed == next_report
            if reuse_lbfgs:
                # The accepted evaluation stays local to this fit call.
                loss, evaluation = self._advance_lbfgs(evaluation)
            else:
                loss = advance(count, report=report) if count > 1 else step(report=report)
            if report:
                history.append((self.iteration, loss))
                if callback is not None and callback(self.iteration, loss):
                    break
                next_report = min(next_report + record_every, steps)
        self.backend.synchronize()
        return history
