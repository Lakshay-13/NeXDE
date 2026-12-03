"""Limited-memory BFGS with an Armijo line search on the solver's array runtime."""

import math
from typing import NamedTuple

import numpy as np


class _Evaluation(NamedTuple):
    loss: float
    size: float
    gradient: object
    stationary_rate: float | None = None


class LBFGS:
    def __init__(self, backend, evaluate, state, history_size):
        self.xp = backend.xp
        self.backend = backend
        self.evaluate = evaluate
        self.shapes = tuple(p.shape for p in state)
        self.ends = (0, *map(int, np.cumsum([math.prod(shape) for shape in self.shapes])))
        self.history_size = history_size
        self.history = []

    def flatten(self, state):
        return self.xp.concatenate(tuple(p.reshape(-1) for p in state))

    def unflatten(self, vector):
        return tuple(vector[a:b].reshape(shape)
                     for shape, a, b in zip(self.shapes, self.ends, self.ends[1:]))

    def dot(self, x, y):
        return self.xp.sum(x * y)

    def _direction(self, gradient):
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

    def _trial_on_device(self, proposal, vector, gradient, loss, slope, length):
        candidate = self.unflatten(proposal)
        trial_value, trial_gradient = self.evaluate(candidate)
        trial_gradient = self.flatten(trial_gradient)
        delta = proposal - vector
        change = trial_gradient - gradient
        # Read the acceptance checks and curvature in one device synchronization.
        statistics = self.xp.stack((trial_value, self.xp.max(self.xp.abs(trial_gradient)),
                                    self.dot(delta, change)))
        trial_loss, trial_size, curvature = map(float, self.backend.host(statistics))
        if (math.isfinite(trial_loss) and trial_loss <= loss + 1e-4*length*slope
                and math.isfinite(trial_size)):
            return candidate, delta, change, curvature, _Evaluation(trial_loss, trial_size, trial_gradient)
        return None

    def _search(self, vector, gradient, direction, loss, slope, length):
        for _ in range(26):
            proposal = vector + length * direction
            if self.backend.kind != "numpy":
                accepted = self._trial_on_device(proposal, vector, gradient, loss, slope, length)
                if accepted is not None:
                    return accepted
                length *= .5
                continue
            candidate = self.unflatten(proposal)
            trial_value, trial_gradient = self.evaluate(candidate)
            trial_loss = float(self.backend.host(trial_value))
            if math.isfinite(trial_loss) and trial_loss <= loss + 1e-4 * length * slope:
                trial_gradient = self.flatten(trial_gradient)
                trial_size = float(self.backend.host(self.xp.max(self.xp.abs(trial_gradient))))
                if math.isfinite(trial_size):
                    delta = proposal - vector
                    change = trial_gradient - gradient
                    curvature = float(self.backend.host(self.dot(delta, change)))
                    return candidate, delta, change, curvature, _Evaluation(trial_loss, trial_size, trial_gradient)
            length *= .5
        return None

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
        precision = np.finfo(self.backend.dtype_name).eps
        if size <= precision or stationary_rate == lr:
            return state, loss, evaluation

        direction = self._direction(gradient)
        slope = float(self.backend.host(self.dot(gradient, direction)))
        history = self.history
        if not math.isfinite(slope) or slope >= 0:
            direction = -gradient
            slope = -float(self.backend.host(self.dot(gradient, gradient)))
            history = []
        vector = self.flatten(state)
        length = lr if history else min(lr, 1 / size)
        predicted_decrease = -length * slope
        trial = self._search(vector, gradient, direction, loss, slope, length)
        if trial is None and history:
            # Restart with steepest descent when the stored curvature cannot produce a usable step.
            slope = -float(self.backend.host(self.dot(gradient, gradient)))
            trial = self._search(vector, gradient, -gradient, loss, slope, min(lr, 1 / size))
            history = []
        if trial is not None:
            candidate, delta, change, curvature, accepted = trial
            if math.isfinite(curvature) and curvature >= np.finfo(self.backend.dtype_name).tiny:
                history = [*history, (delta, change, 1 / curvature)][-self.history_size:]
            self.history = history
            return candidate, loss, accepted
        # Integral residuals can cancel large contributions. Near stationarity,
        # the full quasi-Newton step can predict less decrease than rounding allows.
        scale = max(1., abs(loss))
        near_stationarity = math.sqrt(precision) * scale
        if size <= near_stationarity or (size <= 4 * near_stationarity
                                         and 0 < predicted_decrease <= precision * scale):
            # The state, objective and curvature history are unchanged.
            # The caller may reuse this no-op for the rest of a fixed-rate fit.
            return state, loss, evaluation._replace(stationary_rate=lr)
        raise FloatingPointError("L-BFGS line search could not reduce the current loss")
