"""Fourier layers, grid differentiation, and their native parameter adjoints."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial, prod
from numbers import Integral
from typing import Literal

import numpy as np

from ._activation import activation_derivatives, bind_activations
from .constraints import BoundConstraints
from .jets import JetPlan, forward as jet_forward, pullback as jet_pullback


FourierDifferentiation = Literal["grid", "decoder"]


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
        bins = self._read(value)
        weight = real + 1j * imag
        dc = bins[:, :1] @ dc.astype(bins.dtype) if self.kind != "torch" else bins[:, :1] @ dc.to(bins.dtype)
        xp = self.xp
        positive = xp.swapaxes(xp.swapaxes(bins[:, 1:], 0, 1) @ weight, 0, 1)
        return self._write(dc, positive), (bins, weight)

    def pullback(self, direction, dc, cache):
        xp = self.xp
        bins, weight = cache
        bar = self._read(direction)
        dc_grad = xp.real(xp.einsum("bki,bko->io", xp.conj(bins[:, :1]), bar[:, :1]))
        source_modes, bar_modes = xp.swapaxes(bins[:, 1:], 0, 1), xp.swapaxes(bar[:, 1:], 0, 1)
        complex_grad = 2 * (xp.conj(xp.swapaxes(source_modes, 1, 2)) @ bar_modes)
        dc = dc.astype(bins.dtype) if self.kind != "torch" else dc.to(bins.dtype)
        positive = xp.swapaxes(bar_modes @ xp.conj(xp.swapaxes(weight, 1, 2)), 0, 1)
        source = self._write(bar[:, :1] @ dc.T, positive)
        return source, (dc_grad, xp.real(complex_grad), xp.imag(complex_grad))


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

    def forward(self, value):
        spectra, spectral_values = {}, {}
        outputs = []
        for periodic, differences in self.actions:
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
    def __init__(self, model, grid, points, plan, *, with_input_jets=True):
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
        fixed = self.derivatives.forward(fields.reshape((*self.shape, fields.shape[-1]))) if with_input_jets else ()
        self.fixed = tuple(fixed[i].reshape(len(points), -1) for i in self.requested) if with_input_jets else ()
        self.boundary = (BoundConstraints(model.hard_constraints, coordinates, self.decoder_plan, model.backend)
                         if model.hard_constraints else None)
        model.backend.evaluate(self.inputs, self.fixed)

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

    def _encode(self, parameters, retain):
        value = self.inputs @ parameters[0] + parameters[1]
        tape = []
        for index, activation in enumerate(self.activations):
            index = 2 + 5 * index
            local, bias, dc, real, imag = parameters[index:index + 5]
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

    def _decode(self, value, parameters, retain):
        if self.linear_grid:
            weight, bias = parameters
            result = (value @ weight + bias).reshape(1, -1, self.outputs)
            tape = (value, weight)
        else:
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
        if self.analytic_decoder:
            return gradients, self.derivatives.pullback(tuple(part.reshape(shape) for part in latent))
        return gradients, latent[0].reshape(shape)

    def pullback(self, adjoint, tape):
        blocks, shape, decoder = tape
        gradients, direction = self._decoder_pullback(adjoint, shape, decoder)
        gradients = [gradients]
        for source, output, local, dc, spectral_cache, activation, slope in reversed(blocks):
            if activation == "tanh":
                direction = direction * (1 - output * output)
            elif slope is not None:
                direction = direction * slope
            propagated, spectral_gradients = self.spectral.pullback(direction, dc, spectral_cache)
            gradients.append((*self._linear_gradient(source, direction), *spectral_gradients))
            direction = direction @ local.T + propagated
        gradients.append(self._linear_gradient(self.inputs, direction))
        return tuple(gradient for layer in reversed(gradients) for gradient in layer)

    def _linear_gradient(self, source, direction):
        if self._gridwise_gradient:
            # Keep the float32 contraction over spatial rows independent of the device partition.
            source = source.reshape(self.shape[0], -1, source.shape[-1])
            direction = direction.reshape(self.shape[0], -1, direction.shape[-1])
            weight = self.xp.sum(self.xp.swapaxes(source, -1, -2) @ direction, axis=0)
            return weight, self.xp.sum(direction, axis=(0, 1))
        direction = direction.reshape(-1, direction.shape[-1])
        return source.reshape(-1, source.shape[-1]).T @ direction, self.xp.sum(direction, axis=0)
