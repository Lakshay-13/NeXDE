"""Compare Metal eager jets and weights with the stepwise MLX arithmetic."""

import json
from time import perf_counter

import numpy as np

from nexde import MLP, Trainer, example, solve
from nexde.backend import Backend
from nexde._gpu_jets import gpu_activation
from nexde.jets import JetPlan, _affine_bias, hidden, hidden_pullback
from strict_activation import metal_activation


PLANS = (
    ("first", 1, ((0,),)),
    ("poisson", 1, ((0, 0),)),
    ("time_space", 2, ((1,), (0, 0))),
    ("mixed_second", 2, ((0, 0), (0, 1), (1, 1))),
    ("third", 1, ((0, 0, 0),)),
    ("beam", 1, ((0, 0, 0, 0),)),
    ("mixed_third", 2, ((0, 0, 1), (0, 1, 1))),
    ("mixed_fourth", 2, ((0, 0, 1, 1),)),
)


def difference(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    return {
        "size": int(a.size),
        "unequal": int(np.count_nonzero(a != b)),
        "unequal_bits": int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))),
        "max_absolute": float(np.max(np.abs(a.astype(np.float64) - b))),
    }


def measurements(backend):
    xp = backend.xp
    rng = np.random.default_rng(108019)
    trials = 0
    for label, dim, axes in PLANS:
        plan = JetPlan.from_derivatives(axes, dim)
        for points, width in ((7, 5), (1024, 32)):
            linear = rng.normal(size=(len(plan.keys), points, width)).astype(np.float32)
            linear[0] *= 2.3
            linear[0].flat[:7] = [0., -0., 1e-7, -1e-7, 50., -50., 16.]
            linear = backend.array(linear)
            bias = backend.array(rng.normal(size=width).astype(np.float32))
            adjoints = backend.array(rng.normal(size=linear.shape).astype(np.float32))
            biased = _affine_bias(linear, bias, xp)
            expected, activation = hidden(biased, plan, xp)
            pullback = hidden_pullback(biased, activation, adjoints, plan, xp)
            backend.evaluate(expected, pullback)
            candidates = [("primal-strict", metal_activation(xp, plan)), ("primal-default", metal_activation(xp, plan, False))]
            if not plan.chain or plan.univariate_order:
                candidates.append(("current-native", gpu_activation(xp, "metal", plan.first_count,
                                                                    plan.pairs, plan.univariate_order)))
            for method, kernel in candidates:
                start = perf_counter()
                actual = kernel.forward(linear, bias)
                reverse = kernel.pullback(linear, actual, adjoints)
                backend.evaluate(actual, reverse)
                print(json.dumps({"kind": "stencil", "plan": label, "method": method,
                                  "points": points, "width": width, "time_s": perf_counter()-start,
                                  "forward": difference(actual, expected),
                                  "pullback": difference(reverse, pullback)}), flush=True)
                trials += 1
    return trials


def replay():
    print(json.dumps({"kind": "metadata", "device": "metal", "dtype": "float32", "seed": 108019}), flush=True)
    backend = Backend("metal")
    with backend.scope():
        trials = measurements(backend)
    print(json.dumps({"kind": "complete", "trials": trials}), flush=True)


if __name__ == "__main__":
    replay()
