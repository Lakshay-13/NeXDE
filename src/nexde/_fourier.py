"""Fourier layers, grid differentiation, and their native parameter adjoints."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial, prod, sqrt
from numbers import Integral
from typing import Literal

import numpy as np

from ._activation import activation_derivatives, bind_activations
from .constraints import BoundConstraints
from .jets import JetPlan, forward as jet_forward, pullback as jet_pullback


FourierDifferentiation = Literal["grid", "decoder"]
_METAL_AFFINE_BASIS_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class GridLayout:
    bounds: tuple
    shape: tuple
    periodic: tuple

    @property
    def rows(self):
        return prod(self.shape)

    def axes(self):
        return tuple(np.linspace(lo, hi, size, endpoint=not periodic)
                     for (lo, hi), size, periodic in zip(self.bounds, self.shape, self.periodic))

    def coordinates(self):
        return np.stack(np.meshgrid(*self.axes(), indexing="ij"), axis=-1).reshape(self.rows, -1)


def grid_plan(derivatives, dimensions):
    # Grid derivatives act directly on values and do not need the MLP chain-rule closure.
    keys = {(), *(tuple(sorted(axes)) for axes in derivatives)}
    if any(not isinstance(axis, Integral) or not 0 <= axis < dimensions for key in keys for axis in key):
        raise ValueError(f"grid derivatives need coordinate indices in [0, {dimensions})")
    return JetPlan(tuple(sorted(keys, key=lambda key: (len(key), key))), 0, ())


def _index(values, backend):
    xp = backend.xp
    if backend.kind == "torch":
        return xp.as_tensor(values, dtype=xp.int64, device=backend.device)
    return xp.array(values, dtype=xp.int32)


class _RealFFT:
    def __init__(self, backend, axes, sizes):
        self.xp = xp = backend.xp
        self.fft = xp.fft.rfftn
        self.ifft = xp.fft.irfftn
        self.kwargs = {"dim" if backend.kind == "torch" else "axes": axes, "norm": "ortho"}
        self.inverse_kwargs = {**self.kwargs, "s": sizes}
        self.numpy_complex = np.dtype("complex64" if backend.dtype_name == "float32" else "complex128")

    def forward(self, value):
        spectrum = self.fft(value, **self.kwargs)
        # NumPy 1.x promotes single-precision Fourier transforms.
        return spectrum.astype(self.numpy_complex, copy=False) if self.xp is np else spectrum

    def inverse(self, spectrum):
        value = self.xp.real(self.ifft(spectrum, **self.inverse_kwargs))
        return value.astype(spectrum.real.dtype, copy=False) if self.xp is np else value


@lru_cache(maxsize=64)
def mode_indices(shape, modes):
    """Keep independent bins and identify the mirrors on the stored zero plane."""
    frequencies = product(*(range(-m, m + 1) for m in modes))
    positive = [key for key in frequencies if next((k > 0 for k in reversed(key) if k), False)]
    reflected = tuple(i for i, key in enumerate(positive) if key[-1] == 0)
    keys = [(0,) * len(shape), *positive, *(tuple(-k for k in positive[i]) for i in reflected)]
    sizes = (*shape[:-1], shape[-1]//2 + 1)
    indices = tuple(int(np.ravel_multi_index(tuple(k % n for k, n in zip(key, sizes)), sizes)) for key in keys)
    return sizes, indices, len(positive) + 1, reflected


class _SpectralLayer:
    def __init__(self, grid, modes, backend):
        self.xp = backend.xp
        self.kind = backend.kind
        self.fft = _RealFFT(backend, tuple(range(1, 1 + len(grid.shape))), grid.shape)
        self.zero_mode_scale = sqrt(grid.rows)
        self.spectrum_shape, indices, kept, reflected = mode_indices(grid.shape, modes)
        self.bins = prod(self.spectrum_shape)
        self.indices = _index(indices, backend)
        self.read_indices = self.indices[:kept]
        self.reflected = _index(reflected, backend) if reflected else None

    def _pack(self, spectrum):
        return spectrum.reshape(spectrum.shape[0], self.bins, spectrum.shape[-1])

    def _read(self, value):
        return self._pack(self.fft.forward(value))[:, self.read_indices, :]

    def _write(self, dc, positive):
        xp = self.xp
        parts = (dc, positive) if self.reflected is None else (dc, positive, xp.conj(positive[:, self.reflected]))
        blocks = xp.concatenate(parts, axis=1)
        empty = xp.zeros((blocks.shape[0], self.bins, blocks.shape[-1]), dtype=blocks.dtype,
                         **({"device": blocks.device} if self.kind == "torch" else {}))
        if self.kind == "numpy":
            empty[:, self.indices, :] = blocks
            spectrum = empty
        elif self.kind == "torch":
            spectrum = empty.index_copy(1, self.indices, blocks)
        elif self.kind == "jax":
            spectrum = empty.at[:, self.indices, :].set(blocks)
        else:
            spectrum = empty.at[:, self.indices, :].add(blocks)
        return self.fft.inverse(spectrum.reshape((blocks.shape[0], *self.spectrum_shape, blocks.shape[-1])))

    def forward(self, value, dc, real, imag):
        return self.forward_bins(self._read(value), dc, real, imag)

    def forward_bins(self, bins, dc, real, imag):
        rendered, cache = self.mix_bins(bins, dc, real, imag)
        return self._write(*rendered), cache

    def mix_bins(self, bins, dc, real, imag):
        weight = real + 1j * imag
        dc = bins[:, :1] @ dc.astype(bins.dtype) if self.kind != "torch" else bins[:, :1] @ dc.to(bins.dtype)
        xp = self.xp
        positive = xp.swapaxes(xp.swapaxes(bins[:, 1:], 0, 1) @ weight, 0, 1)
        return (dc, positive), (bins, weight)

    def pullback(self, direction, dc, cache):
        incoming, gradients = self.pullback_bins(direction, dc, cache)
        return self._write(*incoming), gradients

    def pullback_bins(self, direction, dc, cache):
        return self.bins_adjoint(self._read(direction), dc, cache)

    def bins_adjoint(self, bar, dc, cache):
        xp = self.xp
        bins, weight = cache
        dc_grad = xp.real(xp.einsum("bki,bko->io", xp.conj(bins[:, :1]), bar[:, :1]))
        source_modes, bar_modes = xp.swapaxes(bins[:, 1:], 0, 1), xp.swapaxes(bar[:, 1:], 0, 1)
        complex_grad = 2 * (xp.conj(xp.swapaxes(source_modes, 1, 2)) @ bar_modes)
        dc = dc.astype(bins.dtype) if self.kind != "torch" else dc.to(bins.dtype)
        positive = xp.swapaxes(bar_modes @ xp.conj(xp.swapaxes(weight, 1, 2)), 0, 1)
        return (bar[:, :1] @ dc.T, positive), (dc_grad, xp.real(complex_grad), xp.imag(complex_grad))


@lru_cache(maxsize=12)
def _mode_basis(shape, modes):
    """Real and imaginary parts of the retained orthonormal Fourier modes."""
    sizes, indices, kept, _ = mode_indices(shape, modes)
    raw = np.stack(np.unravel_index(indices[1:kept], sizes), axis=1)
    extents = np.asarray(shape)
    frequencies = np.where(raw > extents // 2, raw - extents, raw)
    locations = np.stack(np.meshgrid(*(np.arange(n)/n for n in shape), indexing="ij"), axis=-1)
    rows = prod(shape)
    phase = 2 * np.pi * (frequencies @ locations.reshape(rows, -1).T)
    return np.concatenate((np.ones((1, rows)), np.cos(phase), -np.sin(phase))) / sqrt(rows)


class _ProjectedModes(_SpectralLayer):
    """Apply a small bank of retained modes with real matrix products."""

    def __init__(self, grid, modes, backend):
        super().__init__(grid, modes, backend)
        self.shape = grid.shape
        self.basis = backend.array(_mode_basis(grid.shape, modes))
        self.kept = len(self.read_indices)

    def _read(self, value):
        parts = self.basis @ value.reshape(value.shape[0], -1, value.shape[-1])
        positive = parts[:, 1:self.kept] + 1j * parts[:, self.kept:]
        return self.xp.concatenate((parts[:, :1], positive), axis=1)

    def _write(self, dc, positive):
        xp = self.xp
        # Each independent nonzero bin contributes its conjugate partner.
        coefficients = xp.concatenate((xp.real(dc), 2*xp.real(positive), 2*xp.imag(positive)), axis=1)
        values = self.basis.T @ coefficients
        return values.reshape(values.shape[0], *self.shape, values.shape[-1])


class _AffineFourierBasis:
    """Apply the periodic linear trunk and its transpose on fixed input grids."""

    def __init__(self, grid, modes, backend, spectrum, factors, derivatives):
        self.xp = backend.xp
        self.count, samples = derivatives.shape[:2]
        channels = derivatives.shape[-1]
        bound = _mode_basis(grid.shape, modes).astype(backend.dtype_name)
        kept = spectrum.shape[1]
        phase = (bound[1:kept] - 1j * bound[kept:]).T
        spatial = backend.host(derivatives).reshape(self.count, samples, grid.rows, channels)
        differentiated = backend.host(factors) * backend.host(spectrum)[None, ...]
        waves = phase[None, None, :, :, None] * differentiated[:, :, None, 1:, :]

        # Real synthesis doubles each retained mode to include its conjugate.
        modal_columns = (kept - 1) * channels
        columns = 2 * channels + 2 * modal_columns + 1
        design = np.empty((*spatial.shape[:-1], columns), dtype=spatial.dtype)
        design[..., :channels] = spatial
        design[..., channels:2*channels] = differentiated[:, :, :1].real * bound[0, 0]
        shape = (*spatial.shape[:-1], modal_columns)
        np.multiply(waves.real.reshape(shape), 2, out=design[..., 2*channels:2*channels+modal_columns])
        np.multiply(waves.imag.reshape(shape), -2, out=design[..., 2*channels+modal_columns:-1])
        design[..., -1] = 0
        design[0, ..., -1] = 1
        self.design = backend.array(design.reshape(-1, columns))
        backend.evaluate(self.design)

    def forward(self, parameters):
        lift, lift_bias, local, bias, dc, real, imag = parameters[:7]
        width = lift.shape[1]
        constant = bias + lift_bias @ (local + dc)
        modal = tuple((lift @ part).reshape(-1, width) for part in (real, imag))
        weights = self.xp.concatenate((lift @ local, lift @ dc, *modal, constant[None, :]), axis=0)
        latent = (self.design @ weights).reshape(self.count, -1, width)
        return latent, (lift, lift_bias, local, dc, real, imag)

    def pullback(self, direction, tape):
        xp = self.xp
        lift, lift_bias, local, dc, real, imag = tape
        channels, width = lift.shape
        total = self.design.T @ direction.reshape(-1, width)
        local_bar, dc_bar = total[:channels], total[channels:2*channels]
        end = 2 * channels + real.shape[0] * channels
        real_bar = total[2*channels:end].reshape(-1, channels, width)
        imag_bar = total[end:-1].reshape(-1, channels, width)
        constant = total[-1]
        lift_bar = local_bar @ local.T + dc_bar @ dc.T
        for values, bars in ((real, real_bar), (imag, imag_bar)):
            lift_bar = lift_bar + xp.sum(bars @ xp.swapaxes(values, -1, -2), axis=0)
        constant_bar = lift_bias[:, None] * constant
        return (lift_bar, constant @ (local + dc).T, lift.T @ local_bar + constant_bar, constant,
                lift.T @ dc_bar + constant_bar, lift.T @ real_bar, lift.T @ imag_bar)


@lru_cache(maxsize=96)
def _difference_stencil(size, spacing, order):
    if order >= size:
        raise ValueError(f"a nonperiodic derivative of order {order} needs at least {order + 1} grid nodes")
    # Center the stencil in the interior and use the same polynomial degree at the faces.
    width = min(size, (order + 4) | 1)
    starts = np.arange(size).clip(width // 2, size - width + width // 2) - width // 2
    ids = starts[:, None] + np.arange(width)
    offsets = ids - np.arange(size)[:, None]
    rhs = np.zeros((width, 1))
    rhs[order, 0] = float(factorial(order)) / spacing**order
    _, inverse = np.unique(offsets[:, 0], return_inverse=True)
    offsets = np.unique(offsets, axis=0).astype(float)
    weights = np.linalg.solve(offsets[:, None, :] ** np.arange(width)[None, :, None], rhs[None, :, :])
    weights = weights[inverse, :, 0]
    # Store a second banded gather for the true transpose, including one-sided rows.
    transpose = [[] for _ in range(size)]
    for row, (columns, values) in enumerate(zip(ids, weights)):
        for col, value in zip(columns, values):
            transpose[col].append((row, float(value)))
    dual_width = max(map(len, transpose))
    dual_ids = np.zeros((size, dual_width), dtype=np.int64)
    dual_weights = np.zeros((size, dual_width), dtype=np.float64)
    for row, entries in enumerate(transpose):
        dual_ids[row, :len(entries)], dual_weights[row, :len(entries)] = zip(*entries)
    return ids, weights, dual_ids, dual_weights


class _Difference:
    def __init__(self, grid, axis, order, backend):
        self.axis = 1 + axis
        self.xp = backend.xp
        lo, hi = grid.bounds[axis]
        size = grid.shape[axis]
        ids, weights, dual_ids, dual_weights = _difference_stencil(size, (hi - lo)/(size - 1), order)
        shape = (size, -1, *((1,) * (len(grid.shape) + 1)))
        self.direct = _index(ids, backend), backend.array(weights).reshape(shape)
        self.transpose = _index(dual_ids, backend), backend.array(dual_weights).reshape(shape)

    def apply(self, value, *, adjoint=False):
        ids, weights = self.transpose if adjoint else self.direct
        moved = self.xp.swapaxes(value, 0, self.axis)
        gathered = moved[ids]
        if self.xp is np:
            applied = np.einsum("ni...,ni->n...", gathered, weights.reshape(moved.shape[0], -1))
        else:
            applied = self.xp.sum(gathered * weights, axis=1)
        return self.xp.swapaxes(applied, 0, self.axis)


def _multiplier(grid, orders, real_axis, backend):
    shape = (1, *grid.shape, 1)
    result = np.ones((1,) * len(shape), dtype=np.complex128)
    for axis, order in orders:
        size = grid.shape[axis]
        lo, hi = grid.bounds[axis]
        frequencies = np.fft.rfftfreq if axis == real_axis else np.fft.fftfreq
        frequency = 2 * np.pi * frequencies(size, d=(hi - lo) / size)
        one_axis = (1j * frequency)**order
        # An odd derivative of the real Nyquist cosine vanishes at every grid node.
        if size % 2 == 0 and order % 2:
            one_axis[size // 2] = 0
        dimensions = [1] * len(shape)
        dimensions[1 + axis] = len(frequency)
        result = result * one_axis.reshape(dimensions)
    return backend.array(result.real) + 1j * backend.array(result.imag)


class GridDerivatives:
    """Sparse mixed derivatives with an exact discrete transpose."""

    def __init__(self, grid, keys, backend, *, shared_spectrum=False):
        self.xp = backend.xp
        self.actions = []
        self.transforms = {}
        differences, transforms = {}, {}
        shared_axes = tuple(sorted({axis for key in keys for axis in key
                                    if grid.periodic[axis]})) if shared_spectrum else ()
        for key in keys:
            orders = tuple(sorted(Counter(key).items()))
            periodic = tuple((axis, order) for axis, order in orders if grid.periodic[axis])
            diff = []
            for axis, order in orders:
                if not grid.periodic[axis]:
                    if (axis, order) not in differences:
                        differences[axis, order] = _Difference(grid, axis, order, backend)
                    diff.append(differences[axis, order])
            if periodic and periodic not in self.transforms:
                axes = shared_axes or tuple(axis for axis, _ in periodic)
                if axes not in transforms:
                    transforms[axes] = _RealFFT(backend, tuple(axis + 1 for axis in axes),
                                                tuple(grid.shape[axis] for axis in axes))
                factor = _multiplier(grid, periodic, axes[-1], backend)
                self.transforms[periodic] = axes, transforms[axes], factor
            self.actions.append((periodic, tuple(diff)))

    def forward(self, value, *, slots=None):
        spectra, spectral_values = {}, {}
        outputs = []
        actions = self.actions if slots is None else (self.actions[index] for index in slots)
        for periodic, differences in actions:
            result = value
            if periodic:
                if periodic not in spectral_values:
                    axes, fft, factor = self.transforms[periodic]
                    if axes not in spectra:
                        spectra[axes] = fft.forward(value)
                    spectral_values[periodic] = fft.inverse(spectra[axes] * factor)
                result = spectral_values[periodic]
            for difference in differences:
                result = difference.apply(result)
            outputs.append(result)
        return tuple(outputs)

    def pullback(self, adjoints):
        total = 0
        spectra = {}
        for result, (periodic, differences) in zip(adjoints, self.actions):
            for difference in reversed(differences):
                result = difference.apply(result, adjoint=True)
            if periodic:
                axes, fft, factor = self.transforms[periodic]
                previous, _ = spectra.get(axes, (0, fft))
                spectra[axes] = previous + fft.forward(result) * self.xp.conj(factor), fft
            else:
                total += result
        return total + sum(fft.inverse(spectrum) for spectrum, fft in spectra.values())


class FourierJets:
    def __init__(self, model, grid, points, plan, *, with_input_jets=True, input_partials=None):
        self.xp = model.backend.xp
        self._gridwise_gradient = model.backend.device == "cpu-xla" and model.backend.dtype_name == "float32"
        self.plan = plan
        self.activations = bind_activations(model.activations, 1)
        self.outputs = model.output_dimensions
        self.decoder_size = 2 if model.decoder_width is None else 4
        self.analytic_decoder = model.differentiation == "decoder"
        self.linear_grid = self.decoder_size == 2 and not self.analytic_decoder
        self.decoder_plan = JetPlan.from_derivatives(plan.keys if self.analytic_decoder else (),
                                                     model.spatial_dimensions)
        keys = self.decoder_plan.keys if self.analytic_decoder else plan.keys
        self.requested = tuple(keys.index(key) for key in plan.keys)
        self.spectral = _SpectralLayer(grid, model.modes, model.backend)
        self.derivatives = GridDerivatives(grid, keys, model.backend, shared_spectrum=self.analytic_decoder)
        coordinates, fields = points[:, :model.spatial_dimensions], points[:, model.spatial_dimensions:]
        self.shape = (len(points) // grid.rows, *grid.shape)
        self.inputs = self._lift_inputs(coordinates, fields, model, grid)
        cache_lift = with_input_jets and model.backend.kind in ("jax", "mlx") and model.lift_width < model.width
        self.input_modes = self.spectral._read(self.inputs) if cache_lift else None
        self.linear_inputs = self.linear_factors = None
        self.affine_basis = None
        if cache_lift and self.analytic_decoder and self.activations == ("identity",) and len(keys) > 1 and all(grid.periodic):
            self._prepare_linear_trunk(model, grid, keys)
        self.fixed = self._fixed_input_partials(fields, input_partials) if with_input_jets else ()
        self.boundary = (BoundConstraints(model.hard_constraints, coordinates, self.decoder_plan, model.backend)
                         if model.hard_constraints else None)
        model.backend.evaluate(self.inputs, self.fixed, self.input_modes, self.linear_inputs, self.linear_factors)

    def _prepare_linear_trunk(self, model, grid, keys):
        # Fixed grid derivatives commute with both affine maps and the periodic convolution.
        self.linear_inputs = self.xp.stack(self.derivatives.forward(self.inputs))
        shape = (1, *self.spectral.spectrum_shape, 1)
        entries = [self.xp.ones_like(self.input_modes[0, :, 0])]
        for key in keys[1:]:
            orders = tuple(sorted(Counter(key).items()))
            factor = _multiplier(grid, orders, len(grid.shape) - 1, model.backend)
            full = self.xp.broadcast_to(factor, shape).reshape(-1)
            entries.append(full[self.spectral.read_indices])
        self.linear_factors = self.xp.stack(entries)[:, None, :, None]

        real_modes = 2 * len(self.spectral.read_indices) - 1
        # Limit the CPU projection to a small basis of at most 512 KiB in float64.
        if model.backend.device == "cpu-xla" and real_modes <= 25 and grid.rows * real_modes <= 65536:
            self.spectral = _ProjectedModes(grid, model.modes, model.backend)
        if model.backend.device == "metal":
            # A dense real transpose replaces both transforms when the input basis fits in a small buffer.
            columns = (real_modes + 1) * model.lift_width + 1
            size = len(keys) * self.shape[0] * grid.rows * columns * np.dtype(model.backend.dtype_name).itemsize
            if size <= _METAL_AFFINE_BASIS_BYTES:
                self.affine_basis = _AffineFourierBasis(grid, model.modes, model.backend, self.input_modes,
                                                       self.linear_factors, self.linear_inputs)

    def _fixed_input_partials(self, fields, input_partials):
        active = tuple(slot for key, slot in zip(self.plan.keys, self.requested, strict=True)
                       if input_partials is None or key in input_partials)
        values = self.derivatives.forward(fields.reshape((*self.shape, fields.shape[-1])), slots=active)
        bound = {slot: value.reshape(fields.shape) for slot, value in zip(active, values, strict=True)}
        zero = self.xp.zeros_like(fields) if len(active) != len(self.requested) else None
        return tuple(bound.get(slot, zero) for slot in self.requested)

    def _lift_inputs(self, coordinates, fields, model, grid):
        xp = self.xp
        features = [fields]
        if model.positional_encoding:
            for axis, ((lo, hi), periodic) in enumerate(zip(grid.bounds, grid.periodic)):
                position = (coordinates[:, axis:axis + 1] - lo) / (hi - lo)
                if periodic:
                    features.extend((xp.sin(2 * np.pi * position), xp.cos(2 * np.pi * position)))
                else:
                    features.append(2 * position - 1)
        return xp.concatenate(features, axis=1).reshape((*self.shape, model.lift_width))

    def _lifted_bins(self, weight, bias):
        # An affine lift maps cached input modes through its weights and adds bias only at DC.
        modes = self.input_modes @ weight.astype(self.input_modes.dtype)
        constant = modes[:, :1] + self.spectral.zero_mode_scale * bias
        return self.xp.concatenate((constant, modes[:, 1:]), axis=1)

    def _encode(self, parameters, retain):
        value = self.inputs @ parameters[0] + parameters[1]
        tape = []
        for index, activation in enumerate(self.activations):
            index = 2 + 5 * index
            local, bias, dc, real, imag = parameters[index:index + 5]
            if index == 2 and self.input_modes is not None:
                bins = self._lifted_bins(*parameters[:2])
                nonlocal_value, spectral_cache = self.spectral.forward_bins(bins, dc, real, imag)
            else:
                nonlocal_value, spectral_cache = self.spectral.forward(value, dc, real, imag)
            output = value @ local + bias + nonlocal_value
            slope = None
            if activation == "tanh":
                output = self.xp.tanh(output)
            elif activation != "identity":
                output, *derivatives = activation_derivatives(activation, output, int(retain), self.xp)
                if retain:
                    slope = derivatives[0]
            if retain:
                tape.append((value, output, local, dc, spectral_cache, activation, slope))
            value = output
        return value, tape

    def _encode_linear(self, parameters):
        if self.affine_basis is not None:
            return self.affine_basis.forward(parameters)
        xp = self.xp
        lift, lift_bias, local, bias, dc, real, imag = parameters[:7]
        modes, cache = self.spectral.mix_bins(self._lifted_bins(lift, lift_bias), dc, real, imag)
        output = xp.concatenate(modes, axis=1)
        weighted = (output[None, ...] * self.linear_factors).reshape(-1, *output.shape[1:])
        count = len(self.decoder_plan.keys)
        spectral = self.spectral._write(weighted[:, :1], weighted[:, 1:]).reshape(count, -1, local.shape[1])
        spatial = self.linear_inputs.reshape(count, -1, lift.shape[0]) @ (lift @ local)
        spatial = xp.concatenate((spatial[:1] + lift_bias @ local + bias, spatial[1:]), axis=0)
        return spatial + spectral, (lift, lift_bias, local, dc, cache)

    def _decode(self, value, parameters, retain, *, stack=None):
        if self.linear_grid:
            weight, bias = parameters
            result = (value @ weight + bias).reshape(1, -1, self.outputs)
            tape = (value, weight)
        else:
            if stack is None:
                latent = self.derivatives.forward(value) if self.analytic_decoder else (value,)
                stack = (value.reshape(1, -1, value.shape[-1]) if len(latent) == 1 else
                         self.xp.stack([part.reshape(-1, value.shape[-1]) for part in latent]))
            result, tape = jet_forward(parameters, stack, self.decoder_plan, self.xp, retain=retain)
        if self.boundary is not None:
            result = self.boundary.forward(result)
        if self.analytic_decoder:
            values = tuple(result[i].reshape((*self.shape, self.outputs)) for i in self.requested)
        else:
            values = self.derivatives.forward(result[0].reshape((*self.shape, self.outputs)))
        return values, tape

    def _predict(self, parameters, retain):
        if self.linear_inputs is not None:
            latent, blocks = self._encode_linear(parameters)
            values, decoder = self._decode(None, parameters[-self.decoder_size:], retain, stack=latent)
            return values, (blocks, None, decoder)
        value, blocks = self._encode(parameters, retain)
        values, decoder = self._decode(value, parameters[-self.decoder_size:], retain)
        return values, (blocks, value.shape, decoder)

    def forward(self, parameters, retain=True):
        values, tape = self._predict(parameters, retain)
        return self.xp.stack([self.xp.concatenate((value.reshape(-1, self.outputs), fixed), axis=1)
                              for value, fixed in zip(values, self.fixed)]), tape

    def predict(self, parameters):
        return self._predict(parameters, False)[0]

    def _decoder_pullback(self, adjoint, shape, tape):
        output_bars = tuple(part[:, :self.outputs] for part in adjoint)
        if self.analytic_decoder:
            requested = dict(zip(self.plan.keys, output_bars))
            zero = self.xp.zeros_like(output_bars[0])
            direction = self.xp.stack([requested.get(key, zero) for key in self.decoder_plan.keys])
        else:
            direction = self.derivatives.pullback(
                tuple(part.reshape((*self.shape, self.outputs)) for part in output_bars)).reshape(1, -1, self.outputs)
        if self.boundary is not None:
            direction = self.boundary.pullback(direction)
        if self.linear_grid:
            value, weight = tape
            return self._linear_gradient(value, direction[0]), (direction[0] @ weight.T).reshape(shape)
        gradients, latent = jet_pullback(direction, tape, self.decoder_plan, self.xp, input_adjoint=True)
        if self.linear_inputs is not None:
            return gradients, latent
        if self.analytic_decoder:
            return gradients, self.derivatives.pullback(tuple(part.reshape(shape) for part in latent))
        return gradients, latent[0].reshape(shape)

    def pullback(self, adjoint, tape):
        blocks, shape, decoder = tape
        gradients, direction = self._decoder_pullback(adjoint, shape, decoder)
        if self.linear_inputs is not None:
            return (*self._linear_pullback(direction, blocks), *gradients)
        gradients = [gradients]
        for index, (source, output, local, dc, spectral_cache, activation, slope) in enumerate(reversed(blocks)):
            if activation == "tanh":
                direction = direction * (1 - output * output)
            elif slope is not None:
                direction = direction * slope
            if index == len(blocks) - 1 and self.input_modes is not None:
                incoming, spectral_gradients = self.spectral.pullback_bins(direction, dc, spectral_cache)
                gradients.append((*self._linear_gradient(source, direction), *spectral_gradients))
                weight, bias = self._linear_gradient(self.inputs, direction @ local.T)
                spectral_weight, spectral_bias = self._lift_pullback(*incoming)
                gradients.append((weight + spectral_weight, bias + spectral_bias))
                return tuple(gradient for layer in reversed(gradients) for gradient in layer)
            propagated, spectral_gradients = self.spectral.pullback(direction, dc, spectral_cache)
            gradients.append((*self._linear_gradient(source, direction), *spectral_gradients))
            direction = direction @ local.T + propagated
        gradients.append(self._linear_gradient(self.inputs, direction))
        return tuple(gradient for layer in reversed(gradients) for gradient in layer)

    def _linear_pullback(self, direction, tape):
        if self.affine_basis is not None:
            return self.affine_basis.pullback(direction, tape)
        xp = self.xp
        lift, lift_bias, local, dc, cache = tape
        count = len(self.decoder_plan.keys)
        size = direction.shape[-1]
        grids = direction.reshape(-1, *self.shape[1:], size)
        coefficients = self.spectral._read(grids).reshape(count, self.shape[0], -1, size)
        bar = xp.sum(coefficients * xp.conj(self.linear_factors), axis=0)
        incoming, spectral_grads = self.spectral.bins_adjoint(bar, dc, cache)
        spectral_lift, spectral_bias = self._lift_pullback(*incoming)
        linear_grad = self.linear_inputs.reshape(-1, lift.shape[0]).T @ direction.reshape(-1, size)
        local_bias = xp.sum(direction[0], axis=0)
        return (linear_grad @ local.T + spectral_lift, local_bias @ local.T + spectral_bias,
                lift.T @ linear_grad + lift_bias[:, None] * local_bias, local_bias, *spectral_grads)

    def _lift_pullback(self, zero_mode, positive):
        # The independent positive bins carry both members of their conjugate pair.
        xp = self.xp
        modes = self.input_modes.reshape(-1, self.inputs.shape[-1])
        direction = xp.concatenate((zero_mode, 2 * positive), axis=1).reshape(-1, zero_mode.shape[-1])
        weight = xp.real(xp.conj(modes).T @ direction)
        bias = self.spectral.zero_mode_scale * xp.sum(xp.real(zero_mode), axis=(0, 1))
        return weight, bias

    def _linear_gradient(self, source, direction):
        if self._gridwise_gradient:
            # Keep the float32 contraction over spatial rows independent of the device partition.
            source = source.reshape(self.shape[0], -1, source.shape[-1])
            direction = direction.reshape(self.shape[0], -1, direction.shape[-1])
            weight = self.xp.sum(self.xp.swapaxes(source, -1, -2) @ direction, axis=0)
            return weight, self.xp.sum(direction, axis=(0, 1))
        direction = direction.reshape(-1, direction.shape[-1])
        return source.reshape(-1, source.shape[-1]).T @ direction, self.xp.sum(direction, axis=0)
