"""Analytic bundle, spherical, and inverse field cases for the matched target suite."""

import math

import numpy as np

from matched_cases import MatchedCase, _weights, make_case
from pinnfit import HardConstraint, Term, coefficient, coordinate, cos, field, spherical_laplacian


def target_case(spec, seed, device):
    name = spec["template"]
    if name not in ("bundle", "spherical", "inverse-field", "dae"):
        return make_case(spec, seed, device)
    dtype = np.float64 if device == "cpu" else np.float32
    width = 32 if device == "cpu" else 48
    rng, holdout = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)]
    count = spec["points"]
    x, y, z = (coordinate(i) for i in range(3))
    u, v = field(), field(1)
    variables, known, constraints = {}, {}, ()

    if name == "bundle":
        # One fit sees new combinations of the initial value and decay rate.
        bounds = ((.01, .45, .25), (.99, 1.35, 1.45))
        points = rng.uniform(*bounds, size=(count, 3)).astype(dtype)
        validation = holdout.uniform(*bounds, size=(389, 3)).astype(dtype)
        t, a, k = validation.astype(np.float64).T
        reference = (a*np.exp(-k*t))[:, None]
        constraints = (HardConstraint(0, y, x),)
        terms = (Term(points, u.d(0) + z*u),)
        widths = (3, width, width, 1)
    elif name == "spherical":
        r0 = .45
        bounds = ((r0+.01, .25, -math.pi/2), (1.15, math.pi-.25, math.pi/2))
        points = rng.uniform(*bounds, size=(count, 3)).astype(dtype)
        validation = holdout.uniform(*bounds, size=(421, 3)).astype(dtype)
        r, theta, _ = validation.astype(np.float64).T
        reference = ((r*r-r0*r0)*(1+.15*np.cos(theta)))[:, None]
        source = 6 + .15*cos(y)*(4 + 2*(r0*r0)/(x*x))
        constraints = (HardConstraint(0, 0, x*x-r0*r0),)
        boundaries = []
        for axis, at in ((0, bounds[1][0]), (1, bounds[0][1]), (1, bounds[1][1]),
                         (2, bounds[0][2]), (2, bounds[1][2])):
            cloud = rng.uniform(*bounds, size=(max(16, count//16), 3)).astype(dtype)
            cloud[:, axis] = at
            expected = (cloud[:, 0]**2-r0*r0)*(1+.15*np.cos(cloud[:, 1]))
            boundaries.append(Term(cloud, u-expected, 10.))
        terms = (Term(points, (spherical_laplacian(u)-source)/6), *boundaries)
        widths = (3, width, width, 1)
    else:
        points = rng.uniform(.005, .995, (count, 1)).astype(dtype)
        validation = np.linspace(.005, .995, 323, dtype=dtype)[:, None]
        t = validation[:, 0].astype(np.float64)
        widths = (1, width, width, 2)
        if name == "inverse-field":
            observed = rng.uniform(.02, .98, (64, 1)).astype(dtype)
            reference = np.column_stack((t+t*t, 1+2*t))
            variables, known = {"slope": 1.2}, {"slope": 2.}
            constraints = (HardConstraint(0, 0, x),)
            terms = (Term(points, (u.d(0)-v, v.d(0)-coefficient("slope"))),
                     Term(observed, u-observed-observed*observed, 10., "observation"),
                     Term(np.array([[0.], [1.]], dtype=dtype), v-np.array([1., 3.], dtype=dtype),
                          10., "coefficient-boundary"))
        else:
            reference = np.repeat(np.exp(-t[:, None]), 2, axis=1)
            constraints = (HardConstraint(0, 1., x), HardConstraint(1, 1., x))
            terms = (Term(points, (u.d(0)+v, v-u)),)
    weights = _weights(widths, np.random.default_rng(seed+70001), dtype)
    return MatchedCase(terms, widths, weights, variables, constraints, validation, reference, known)
