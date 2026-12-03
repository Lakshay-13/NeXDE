"""Prototype MLX-native tanh values with an operation-ordered jet stencil."""

from functools import lru_cache

from nexde._gpu_jets import _activation_source, _kernel_preamble, _launch


def _sum_products(rules, left, right):
    terms = [f"({scale}.f * {left}{a}) * {right}{b}" for a, b, scale in rules]
    return "0.f + " + " + ".join(terms)


def _higher_sources(plan, platform, precompiled):
    """Emit the existing JetPlan recurrence and its transpose, in array order."""
    lane = _kernel_preamble(platform, precompiled)
    count = len(plan.keys)
    definitions = [f"const float z{i} = linear[lane + {i}*stride];" for i in range(1, count)]
    forward = [lane, *definitions, "const float h0 = values[lane];", "const float d0 = 1.f - h0*h0;"]
    for slot, rule in enumerate(plan.chain, 1):
        forward.append(f"const float h{slot} = {_sum_products(rule, 'd', 'z')};")
        if slot <= plan.last_slope:
            forward.append(f"const float d{slot} = -({_sum_products(plan.products[slot], 'h', 'h')});")
    forward.extend(f"out[lane + {slot}*stride] = h{slot};" for slot in range(count))

    reverse = [lane, *definitions, *(f"const float h{i} = activation[lane + {i}*stride];" for i in range(count)),
               "const float d0 = 1.f - h0*h0;"]
    reverse.extend(f"const float d{i} = -({_sum_products(plan.products[i], 'h', 'h')});"
                   for i in range(1, plan.last_slope+1))
    reverse.extend(f"float bh{i} = adjoint[lane + {i}*stride];" for i in range(count))
    reverse.extend(f"float bd{i} = 0.f;" for i in range(plan.last_slope+1))
    reverse.extend(f"float bz{i} = 0.f;" for i in range(1, count))
    for slot in range(count-1, 0, -1):
        if slot <= plan.last_slope:
            for a, b, scale in plan.products[slot]:
                direction = f"(-{scale}.f * bd{slot})"
                reverse.extend((f"bh{a} = bh{a} + {direction} * h{b};",
                                f"bh{b} = bh{b} + {direction} * h{a};"))
        for a, b, scale in plan.chain[slot-1]:
            direction = f"({scale}.f * bh{slot})"
            reverse.extend((f"bd{a} = bd{a} + {direction} * z{b};",
                            f"bz{b} = bz{b} + {direction} * d{a};"))
    reverse.append("out[lane] = d0 * (bh0 - (2.f * h0) * bd0);")
    reverse.extend(f"out[lane + {slot}*stride] = bz{slot};" for slot in range(1, count))
    return "\n".join(forward), "\n".join(reverse)


def sources(plan, platform, *, precompiled=False, strict=True):
    if plan.chain:
        forward, reverse = _higher_sources(plan, platform, precompiled)
    else:
        forward, reverse = _activation_source(platform, plan.first_count, plan.pairs,
                                               precompiled=precompiled)
        start = forward.index("const float h = ")
        end = forward.index(";", start)
        forward = forward[:start] + "const float h = values[lane]" + forward[end:]
    if platform == "metal" and strict:
        pragma = "#pragma clang fp contract(off)\n"
        return pragma + forward, pragma + reverse
    return forward, reverse


class PrimalTanh:
    coordinate = None

    def __init__(self, xp, direct, reverse):
        self.xp = xp
        self.direct = direct
        self.reverse = reverse

    def forward(self, linear, bias):
        values = self.xp.tanh(linear[0] + bias)
        return _launch(self.direct, linear, values)

    def pullback(self, linear, activation, adjoint):
        return _launch(self.reverse, linear, activation, adjoint)


@lru_cache(maxsize=32)
def metal_activation(xp, plan, strict=True):
    forward, reverse = sources(plan, "metal", strict=strict)
    # Include every derivative tuple so distinct plan layouts have distinct kernels.
    tag = ("strict" if strict else "contract") + "_" + "_".join(
        "".join(str(i) for i in axes) for axes in plan.keys[1:])
    bind = xp.fast.metal_kernel
    return PrimalTanh(xp, bind(f"nexde_primal_forward_{tag}", ("linear", "values"), ("out",), source=forward),
                      bind(f"nexde_primal_pullback_{tag}", ("linear", "activation", "adjoint"),
                           ("out",), source=reverse))
