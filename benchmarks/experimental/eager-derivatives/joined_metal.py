"""Probe one Metal function shared by the two ordered stencil directions."""

from functools import lru_cache
import json
from time import perf_counter

import numpy as np

from nexde._gpu_jets import _launch, _ordered_activation_source, eager_metal_activation
from nexde.backend import Backend
from nexde.jets import JetPlan

from check_precision import PLANS, difference


class JoinedStencil:
    coordinate = None

    def __init__(self, xp, kernel):
        self.xp = xp
        self.kernel = kernel
        self.forward_flag, self.reverse_flag = (xp.array([flag], dtype=xp.uint32) for flag in (0, 1))

    def forward(self, linear, bias):
        values = self.xp.tanh(linear[0] + bias)
        return _launch(self.kernel, linear, values, linear, linear, self.forward_flag)

    def pullback(self, linear, activation, adjoint):
        return _launch(self.kernel, linear, linear, activation, adjoint, self.reverse_flag)


@lru_cache(maxsize=32)
def joined_activation(xp, plan):
    forward, reverse = _ordered_activation_source("metal", plan)
    tag = "_".join("x".join(map(str, axes)) for axes in plan.keys[1:])
    source = "#pragma clang fp contract(off)\nif (reverse_flag[0]) {\n" + reverse + "\n} else {\n"
    source += forward + "\n}"
    kernel = xp.fast.metal_kernel(f"nexde_joined_{tag}",
                                  ("linear", "values", "activation", "adjoint", "reverse_flag"),
                                  ("out",), source)
    return JoinedStencil(xp, kernel)


def main():
    backend = Backend("metal")
    rng = np.random.default_rng(108103)
    count = 0
    with backend.scope():
        for name, dimensions, axes in PLANS:
            plan = JetPlan.from_derivatives(axes, dimensions)
            for points, width in ((7, 5), (1024, 32)):
                shape = (len(plan.keys), points, width)
                linear = backend.array(rng.normal(size=shape).astype(np.float32))
                adjoint = backend.array(rng.normal(size=shape).astype(np.float32))
                bias = backend.array(rng.normal(size=width).astype(np.float32))
                backend.evaluate(linear, bias, adjoint)
                results = {}
                for method, factory in (("separate", eager_metal_activation), ("joined", joined_activation)):
                    started = perf_counter()
                    stencil = factory(backend.xp, plan)
                    value = stencil.forward(linear, bias)
                    gradient = stencil.pullback(linear, value, adjoint)
                    backend.evaluate(value, gradient)
                    results[method] = value, gradient, perf_counter() - started
                old, new = results["separate"], results["joined"]
                record = {"plan": name, "points": points, "width": width, "value": difference(new[0], old[0]),
                          "gradient": difference(new[1], old[1]), "joined_first_use": new[2],
                          "separate_first_use": old[2]}
                print(json.dumps(record), flush=True)
                assert record["value"]["unequal_bits"] == record["gradient"]["unequal_bits"] == 0
                count += 1
    print(json.dumps({"kind": "complete", "checks": count}), flush=True)


if __name__ == "__main__":
    main()
