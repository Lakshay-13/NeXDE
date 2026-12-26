"""Limited-memory BFGS with guarded line searches on the solver's array runtime."""

from functools import partial
import math
from typing import NamedTuple

import numpy as np


_NUMPY_VERSION = tuple(map(int, np.__version__.split(".")[:2]))
LINE_SEARCHES = ("armijo", "strong-wolfe")
_ARMIJO = 1e-4
_WOLFE_CURVATURE = .9
_SEARCH_TRIALS = 26
# Keep the single XLA executable and its stacked history bounded for large fits.
_MAX_COMPILED_HISTORY_BYTES = 32 * 1024**2
_MAX_COMPILED_HISTORY_PAIRS = 32


def normalize_line_search(mode: str | None, optimizer: str) -> str | None:
    if mode is None:
        return "armijo" if optimizer == "lbfgs" else None
    if optimizer != "lbfgs":
        raise ValueError("line_search requires the L-BFGS optimizer")
    if not isinstance(mode, str) or mode not in LINE_SEARCHES:
        raise ValueError(f"line_search must be one of {', '.join(LINE_SEARCHES)}")
    return mode


class _Evaluation(NamedTuple):
    loss: float
    size: float
    gradient: object
    stationary_rate: float | None = None


class _Trial(NamedTuple):
    state: tuple
    evaluation: _Evaluation
    delta: object
    change: object
    curvature: float
    change_squared: float
    derivative: float


def _flatten(xp, state):
    return xp.concatenate(tuple(p.reshape(-1) for p in state))


def _unpack_trial(shapes, ends, proposal, vector):
    state = tuple(proposal[a:b].reshape(shape) for shape, a, b in zip(shapes, ends, ends[1:]))
    return state, proposal - vector


def _statistics(xp, rounded, loss, gradient, delta, previous_gradient, direction):
    flat = _flatten(xp, gradient)
    change = rounded(flat - previous_gradient)
    derivative = xp.sum(rounded(flat * direction)) if direction is not None else xp.zeros_like(loss)
    curvature = xp.sum(rounded(delta * change))
    change_squared = xp.sum(rounded(change * change))
    statistics = xp.stack((loss, xp.max(xp.abs(flat)), xp.max(xp.abs(delta)), curvature, change_squared, derivative))
    return statistics, flat, change


def _jax_direction(xp, lax, gradient, history, count):
    deltas, changes, inverse_curvatures = map(xp.stack, zip(*history))
    rounded = lax.optimization_barrier

    def dot(x, y):
        return xp.sum(rounded(x * y))

    def backward(offset, state):
        direction, coefficients = state
        i = count - 1 - offset
        coefficient = rounded(dot(deltas[i], direction) * inverse_curvatures[i])
        return direction - rounded(coefficient * changes[i]), coefficients.at[i].set(coefficient)

    def forward(i, direction):
        product = rounded(inverse_curvatures[i] * dot(changes[i], direction))
        coefficient = rounded(coefficients[i] - product)
        return direction + rounded(coefficient * deltas[i])

    direction, coefficients = lax.fori_loop(0, count, backward, (gradient, xp.zeros_like(inverse_curvatures)))
    latest = changes[count - 1]
    direction = direction / rounded(inverse_curvatures[count - 1] * dot(latest, latest))
    direction = -lax.fori_loop(0, count, forward, direction)
    return direction, dot(gradient, direction)


class LBFGS:
    def __init__(self, backend, evaluate, state, history_size, *, compiled=False, line_search="armijo"):
        self.xp = backend.xp
        self.backend = backend
        self.evaluate = evaluate
        self.shapes = tuple(p.shape for p in state)
        self.ends = (0, *map(int, np.cumsum([math.prod(shape) for shape in self.shapes])))
        self.history_size = history_size
        self.history = []
        self.line_search = line_search
        self.precision = np.finfo(backend.dtype_name)
        jax = compiled and backend.kind == "jax"
        # Keep the eager rounding points when compiling an optimizer update.
        # Fused multiply-adds can change the points and loss tested by the line search.
        rounded = backend.jax.lax.optimization_barrier if jax else lambda value: value
        self._split_trial = backend.compile(partial(_unpack_trial, self.shapes, self.ends), jax)
        self._trial_stats = backend.compile(partial(_statistics, self.xp, rounded), jax)
        history_bytes = 2 * self.ends[-1] * history_size * self.precision.dtype.itemsize
        self._compiled_direction = (
            backend.compile(partial(_jax_direction, self.xp, backend.jax.lax), True)
            if (jax and line_search == "strong-wolfe" and history_size <= _MAX_COMPILED_HISTORY_PAIRS
                and history_bytes <= _MAX_COMPILED_HISTORY_BYTES)
            else None
        )
        self._empty_pair = None
        self._native_direction = None
        if backend.kind == "numpy" and history_size <= 65536:
            from .jets import _cpu_jets
            # NumPy 1.x promotes scalar products with Python floats to float64.
            # Preserve that mixed-precision path for its float32 line search.
            if _NUMPY_VERSION >= (2, 0) or self.precision.dtype == np.float64:
                self._native_direction = getattr(_cpu_jets, "lbfgs_direction", None)

    def flatten(self, state):
        return _flatten(self.xp, state)

    def dot(self, x, y):
        return self.xp.sum(x * y)

    def _direction(self, gradient):
        if self._native_direction is not None and self.history:
            direction = gradient.copy()
            if _NUMPY_VERSION < (2, 3):
                self._native_direction(direction, tuple(self.history), np.getbufsize())
            else:
                self._native_direction(direction, tuple(self.history))
            return direction
        coefficients = []
        direction = gradient
        for delta, gradient_change, inverse_curvature in reversed(self.history):
            c = self.dot(delta, direction) * inverse_curvature
            coefficients.append(c)
            direction = direction - c * gradient_change
        if self.history:
            _, gradient_change, inverse_curvature = self.history[-1]
            direction = direction / (inverse_curvature * self.dot(gradient_change, gradient_change))
        for (delta, gradient_change, inverse_curvature), c in zip(self.history, reversed(coefficients)):
            direction = direction + delta * (c - inverse_curvature * self.dot(gradient_change, direction))
        return -direction

    def _search_direction(self, gradient):
        if self._compiled_direction is not None and self.history:
            if self._empty_pair is None:
                zero = self.xp.zeros_like(gradient)
                self._empty_pair = (zero, zero, 0.)
            count = len(self.history)
            history = tuple(self.history) + (self._empty_pair,) * (self.history_size - count)
            direction, slope = self._compiled_direction(gradient, history, count)
        else:
            direction = self._direction(gradient)
            slope = self.dot(gradient, direction)
        return direction, float(self.backend.host(slope))

    def _trial(self, vector, gradient, direction, length, *, directional=False):
        # Keep multiply and add as separate operations for the Armijo trajectory.
        proposal = vector + length * direction
        candidate, delta = self._split_trial(proposal, vector)
        if self.backend.kind == "numpy" and not np.any(delta):
            return None
        value, grad = self.evaluate(candidate)
        statistics, flat, change = self._trial_stats(value, grad, delta, gradient, direction if directional else None)
        loss, size, movement, curvature, change_squared, derivative = map(float, self.backend.host(statistics))
        if movement == 0:
            return None
        if not math.isfinite(movement) or not math.isfinite(size):
            loss = math.inf
        return _Trial(candidate, _Evaluation(loss, size, flat), delta, change, curvature, change_squared, derivative)

    def _search(self, vector, gradient, direction, loss, slope, length):
        for _ in range(_SEARCH_TRIALS):
            trial = self._trial(vector, gradient, direction, length)
            if trial is None:
                return None  # A shorter displacement also rounds back to the current point.
            trial_loss = trial.evaluation.loss
            if math.isfinite(trial_loss) and trial_loss <= loss + _ARMIJO * length * slope:
                return trial
            length *= .5
        return None

    def _wolfe_search(self, vector, gradient, direction, loss, slope, length):
        low, low_loss, low_derivative = 0., loss, slope
        high, high_loss = None, math.inf
        best = None
        for _ in range(_SEARCH_TRIALS):
            trial = self._trial(vector, gradient, direction, length, directional=True)
            if trial is None:
                if high is not None or length > self.precision.max / 2:
                    break
                length *= 2
                continue
            trial_loss, derivative = trial.evaluation.loss, trial.derivative
            armijo = math.isfinite(trial_loss) and trial_loss <= loss + _ARMIJO * length * slope
            if armijo and math.isfinite(derivative):
                if abs(derivative) <= -_WOLFE_CURVATURE * slope:
                    return trial
                if best is None or trial_loss < best.evaluation.loss:
                    best = trial
            if not armijo or not math.isfinite(derivative) or derivative >= 0 or trial_loss >= low_loss:
                high, high_loss = length, trial_loss
            else:
                low, low_loss, low_derivative = length, trial_loss, derivative
            if high is None:
                if length > self.precision.max / 2:
                    break
                length *= 2
            else:
                width = high - low
                linear = low_derivative * width
                quadratic = high_loss - low_loss - linear
                fraction = -.5 * linear / quadratic if math.isfinite(quadratic) and quadratic > 0 else .5
                length = low + min(.9, max(.1, fraction)) * width
                if not low < length < high:
                    break
        return best

    def step(self, state, lr):
        state, loss, _ = self.advance(state, lr)
        return state, loss

    def advance(self, state, lr, evaluation=None):
        """Advance one iterate and return the accepted evaluation for a continuous fit."""
        if evaluation is None:
            value, gradient = self.evaluate(state)
            gradient = self.flatten(gradient)
            loss = float(self.backend.host(value))
            size = float(self.backend.host(self.xp.max(self.xp.abs(gradient))))
            evaluation = _Evaluation(loss, size, gradient)
        loss, size, gradient, stationary_rate = evaluation
        if not math.isfinite(loss) or not math.isfinite(size):
            raise FloatingPointError("nonfinite loss or gradient before the L-BFGS update")
        precision = self.precision.eps
        if size == 0 or stationary_rate == lr:
            return state, loss, evaluation

        direction, slope = self._search_direction(gradient)
        history = self.history
        if not math.isfinite(slope) or slope >= 0:
            direction = -gradient
            slope = -float(self.backend.host(self.dot(gradient, gradient)))
            history = []
        vector = self.flatten(state)
        length = lr if history else min(lr, 1 / size)
        predicted_decrease = -length * slope
        search = self._wolfe_search if self.line_search == "strong-wolfe" else self._search
        trial = search(vector, gradient, direction, loss, slope, length)
        if trial is None and history:
            # Restart with steepest descent when the stored curvature cannot produce a usable step.
            slope = -float(self.backend.host(self.dot(gradient, gradient)))
            trial = search(vector, gradient, -gradient, loss, slope, min(lr, 1 / size))
            history = []
        if trial is not None:
            curvature = trial.curvature
            if math.isfinite(curvature) and curvature >= self.precision.tiny:
                denominator = trial.change_squared / curvature
                if self.precision.tiny <= denominator <= self.precision.max:
                    history = [*history, (trial.delta, trial.change, 1 / curvature)][-self.history_size:]
            self.history = history
            return trial.state, loss, trial.evaluation
        # Integral residuals can cancel large contributions. Near stationarity,
        # the full quasi-Newton step can predict less decrease than rounding allows.
        scale = max(1., abs(loss))
        near_stationarity = math.sqrt(precision) * scale
        if size <= near_stationarity or (size <= 4 * near_stationarity
                                         and 0 < predicted_decrease <= precision * scale):
            return state, loss, evaluation._replace(stationary_rate=lr)
        raise FloatingPointError("L-BFGS line search could not reduce the current loss")
