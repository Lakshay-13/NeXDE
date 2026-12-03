"""Diagonal Euclidean geometry and warmup statistics for Hamiltonian sampling."""


MIN_MASS_WARMUP = 20


def scale_blocks(blocks, scaling):
    return tuple(block * scale for block, scale in zip(blocks, scaling, strict=True)) if scaling else blocks


def kinetic_change(xp, final, initial, inverse_mass):
    difference = tuple((p - start) * (p + start) for p, start in zip(final, initial, strict=True))
    return .5 * sum(xp.sum(block) for block in scale_blocks(difference, inverse_mass))


def _warmup_windows(length):
    start, end, width = 75, length - 50, 25
    if end - start < width:
        start, end = (15 * length) // 100, length - length // 10
        width = end - start
    while start < end:
        stop = start + width if end - start >= 3 * width else end
        yield start, stop
        start, width = stop, 2 * width


class DiagonalMass:
    """Estimate the inverse mass from a regularized variance in each window."""

    def __init__(self, backend, start, warmup):
        self.backend = backend
        self.inverse_mass = tuple(backend.xp.ones_like(block) for block in start)
        self.momentum_scale = self.inverse_mass
        self.windows = _warmup_windows(warmup)
        self.window = next(self.windows)

    def update(self, iteration, position):
        if self.window is None or iteration < self.window[0]:
            return False
        start, stop = self.window
        count = iteration - start + 1
        xp = self.backend.xp
        if count == 1:
            self.mean = position
            self.squared = tuple(xp.zeros_like(block) for block in position)
            return False

        diff = tuple(block - mean for block, mean in zip(position, self.mean, strict=True))
        self.mean = tuple(mean + delta / count for mean, delta in zip(self.mean, diff, strict=True))
        self.squared = tuple(total + delta * (block - mean)
                             for total, delta, block, mean in zip(self.squared, diff, position, self.mean, strict=True))
        if iteration + 1 < stop:
            self.backend.evaluate(self.mean, self.squared)
            return False

        # Shrink the Welford variance toward a small positive diagonal.
        multiplier = (count / (count + 5)) / (count - 1)
        regularization = .005 / (count + 5)
        variance = tuple(multiplier * total + regularization for total in self.squared)
        self.inverse_mass = tuple(xp.where(xp.isfinite(var) & (var > 0.), var, previous)
                                  for var, previous in zip(variance, self.inverse_mass, strict=True))
        self.momentum_scale = tuple(1. / xp.sqrt(block) for block in self.inverse_mass)
        self.backend.evaluate(self.inverse_mass, self.momentum_scale)
        self.mean = self.squared = ()
        self.window = next(self.windows, None)
        return True
