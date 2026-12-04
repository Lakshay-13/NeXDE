"""Low Fourier modes on the time samples of a mesh trajectory."""

from functools import lru_cache

import numpy as np

from ._fourier import _index


def _temporal_modes(value, time_axis):
    if type(value) is not int or value < 0:
        raise ValueError("temporal_modes must be a nonnegative integer")
    if value and time_axis is None:
        raise ValueError("positive temporal_modes requires a time_axis")
    return value


@lru_cache(maxsize=64)
def _fourier_basis(times, modes):
    count = len(times)
    modes = min(modes, (count - 1) // 2)
    if count == 1:
        return np.ones((1, 1)), np.ones((1, 1))
    elapsed = np.asarray(times) - times[0]
    # Close the window with one mean sample interval, so uniform samples form a DFT grid.
    phase = (elapsed / elapsed[-1]) * ((count - 1) / count)
    uniform_phase = np.arange(count) / count
    uniform = np.allclose(phase, uniform_phase, rtol=0., atol=64*np.finfo(float).eps)
    if uniform:
        phase = uniform_phase
    gaps = np.diff(phase, append=1.)
    scale = np.sqrt((gaps + np.roll(gaps, 1)) / 2)
    while True:
        angles = 2*np.pi * phase[:, None] * np.arange(1, modes+1)
        pairs = np.stack((np.cos(angles), np.sin(angles)), axis=-1).reshape(count, 2*modes)
        synthesis = np.column_stack((np.ones(count), pairs))
        if uniform:
            analysis = synthesis.T * (np.r_[1., np.full(2*modes, 2.)] / count)[:, None]
            return analysis, synthesis
        u, singular, vt = np.linalg.svd(scale[:, None] * synthesis, full_matrices=False)
        rank = int(np.count_nonzero(singular > 1e-5*singular[0]))
        if rank == synthesis.shape[1]:
            analysis = (vt.T / singular) @ (u.T * scale)
            return analysis, synthesis
        modes = max(0, (rank-1)//2)


class _TemporalBlock:
    """Apply a shared complex channel multiplier using real sine and cosine coefficients."""

    def __init__(self, times, indices, modes, backend):
        self.xp = backend.xp
        self.frame_count = indices.shape[0]
        self.node_count = indices.shape[1]
        self.indices = _index(indices.reshape(-1), backend)
        analysis, synthesis = _fourier_basis(times, modes)
        self.analysis = backend.array(np.ascontiguousarray(analysis))
        self.synthesis = backend.array(np.ascontiguousarray(synthesis))
        self.bins = len(analysis)
        backend.evaluate(self.indices, self.analysis, self.synthesis)

    def _modes(self, value, transform):
        return (transform @ value[self.indices].reshape(self.frame_count, -1)).reshape(
            self.bins, self.node_count, value.shape[-1])

    def _rows(self, value, transform):
        return (transform @ value.reshape(self.bins, -1)).reshape(-1, value.shape[-1])

    def _merge(self, zero, cosine, sine):
        pairs = self.xp.stack((cosine, sine), axis=1).reshape(-1, *zero.shape)
        return self.xp.concatenate((zero[None], pairs), axis=0)

    def forward(self, nodes, weight):
        coefficients = self._modes(nodes, self.analysis)
        zero = coefficients[0] @ weight[0]
        if self.bins > 1:
            a, b = coefficients[1::2], coefficients[2::2]
            real, imag = weight[1:self.bins:2], weight[2:self.bins:2]
            mixed = self._merge(zero, a @ real + b @ imag, b @ real - a @ imag)
        else:
            mixed = zero[None]
        return self._rows(mixed, self.synthesis), coefficients

    def pullback(self, direction, weight, coefficients):
        xp = self.xp
        cotangent = self._modes(direction, self.synthesis.T)
        zero_gradient = coefficients[0].T @ cotangent[0]
        zero = cotangent[0] @ weight[0].T
        if self.bins > 1:
            a, b = coefficients[1::2], coefficients[2::2]
            c, s = cotangent[1::2], cotangent[2::2]
            real, imag = weight[1:self.bins:2], weight[2:self.bins:2]
            at, bt = xp.swapaxes(a, 1, 2), xp.swapaxes(b, 1, 2)
            gradient = self._merge(zero_gradient, at @ c + bt @ s, bt @ c - at @ s)
            rt, it = xp.swapaxes(real, 1, 2), xp.swapaxes(imag, 1, 2)
            source = self._merge(zero, c @ rt - s @ it, s @ rt + c @ it)
        else:
            gradient, source = zero_gradient[None], zero[None]
        if self.bins < len(weight):
            padding = xp.broadcast_to(xp.zeros_like(gradient[:1]), (len(weight)-self.bins, *gradient.shape[1:]))
            gradient = xp.concatenate((gradient, padding), axis=0)
        return self._rows(source, self.analysis.T), gradient


class _TemporalMix:
    """Mix each trajectory independently and batch trajectories with the same time grid."""

    def __init__(self, layouts, modes, backend):
        groups = {}
        for times, frames in layouts:
            rows = np.array([np.concatenate([np.arange(start, start+size) for start, size in level])
                             for level in frames])
            groups.setdefault(tuple(times), []).append(rows)
        grouped = [(times, np.concatenate(rows, axis=1)) for times, rows in groups.items()]
        self.blocks = tuple(_TemporalBlock(times, indices, modes, backend) for times, indices in grouped)
        order = np.concatenate([indices.ravel() for _, indices in grouped])
        self.restore = _index(np.argsort(order), backend)
        self.xp = backend.xp
        backend.evaluate(self.restore)

    def _restore(self, rows):
        packed = rows[0] if len(rows) == 1 else self.xp.concatenate(rows, axis=0)
        return packed[self.restore]

    def forward(self, nodes, weight):
        values, coefficients = zip(*(block.forward(nodes, weight) for block in self.blocks))
        return self._restore(values), coefficients

    def pullback(self, direction, weight, coefficients):
        rows, gradients = zip(*(block.pullback(direction, weight, bins) for block, bins in
                                zip(self.blocks, coefficients)))
        return self._restore(rows), sum(gradients)
