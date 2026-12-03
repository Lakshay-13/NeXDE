"""Disjoint analytical training and validation controls for the same PINN losses."""

from dataclasses import dataclass
import math

import numpy as np

from pinnfit import Term, coordinate, field, sin


CASES = ("poisson1d", "poisson2d", "heat1d", "burgers1d")
ACCURACY = {"poisson1d": .02, "poisson2d": .05, "heat1d": .04, "burgers1d": .05}
LEARNING_RATE = .003
SEEDS = (2417, 3263, 4099)


@dataclass
class Workload:
    name: str
    seed: int
    points: np.ndarray
    samples: tuple
    validation: np.ndarray
    expected: np.ndarray
    terms: tuple
    required: tuple
    parameters: tuple
    widths: tuple
    target: float


def exact(name, x, xp):
    u = xp.sin(math.pi*x[:, :1])
    if name == "poisson2d":
        return u*xp.sin(math.pi*x[:, 1:2])
    if name == "heat1d":
        return u*xp.exp(-x[:, 1:2])
    if name == "burgers1d":
        return u/(1+x[:, 1:2])
    return u


def forcing(name, x, xp):
    if name.startswith("poisson"):
        return (x.shape[1]*math.pi**2)*exact(name, x, xp)
    if name == "burgers1d":
        u = exact(name, x, xp)
        t = x[:, 1:2]
        ux = math.pi*xp.cos(math.pi*x[:, :1])/(1+t)
        return -u/(1+t)+u*ux+.03*math.pi**2*u
    return 0


def residual(name, derivative, force):
    if name.startswith("poisson"):
        value = derivative((0, 0)) + force
        return value + derivative((1, 1)) if name == "poisson2d" else value
    if name == "heat1d":
        return derivative((1,)) - derivative((0, 0))/math.pi**2
    return derivative((1,)) + derivative(())*derivative((0,)) - .03*derivative((0, 0)) - force


def workload(name, seed, *, device, size=None):
    d = 1 if name == "poisson1d" else 2
    n = size or (384 if device == "cpu" else 1024)
    dtype = np.float64 if device == "cpu" else np.float32
    rng = np.random.default_rng(seed)
    xy = rng.uniform(.005, .995, size=(n, d)).astype(dtype)
    bounds = [(0, 0.), (0, 1.)]
    if name == "poisson2d":
        bounds += [(1, 0.), (1, 1.)]
    if name in ("heat1d", "burgers1d"):
        bounds += [(1, 0.)]
    u = field()
    source = forcing(name, xy, np)
    eq = residual(name, lambda axes: u.d(*axes), source)
    terms = [Term(xy, eq)]
    clouds = []
    for axis, value in bounds:
        xb = rng.random((max(8, n // 12), d)).astype(dtype)
        xb[:, axis] = value
        target = exact(name, xb, np) if name in ("heat1d", "burgers1d") and axis == 1 else np.zeros((len(xb), 1), dtype)
        clouds.append((xb, target))
        terms.append(Term(xb, u - target, 10.))
    grid_size = 257 if d == 1 else 48
    x = np.linspace(0., 1., grid_size)
    val = x[:, None] if d == 1 else np.array(np.meshgrid(x, x)).reshape(2, -1).T
    expected = exact(name, val, np)
    hidden = (32, 32) if device == "cpu" else (48, 48)
    widths = (d, *hidden, 1)
    params = []
    param_rng = np.random.default_rng(seed+70001)
    for a, b in zip(widths, widths[1:]):
        extent = math.sqrt(6/(a+b))
        params.extend((param_rng.uniform(-extent, extent, (a,b)).astype(dtype), np.zeros(b,dtype)))
    derivs = {
        "poisson1d": ((0,0),),
        "poisson2d": ((0,0),(1,1)),
        "heat1d": ((1,),(0,0)),
        "burgers1d": ((),(0,),(1,),(0,0))
    }
    return Workload(name,seed,xy,tuple(clouds),val.astype(dtype),expected,tuple(terms),derivs[name],
                    tuple(params),widths,ACCURACY[name])
