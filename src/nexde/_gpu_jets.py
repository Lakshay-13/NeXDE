"""GPU kernels for tanh coordinate derivatives and their transpose."""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files


_LANES = {
    "metal": "\n    const uint lane = thread_position_in_grid.x;",
    "cuda": "\n    const unsigned int lane = blockIdx.x * blockDim.x + threadIdx.x;",
}
_LAYOUT = """
    const {index_type} width = {shape}[{width_axis}];
    const {index_type} stride = {shape}[{points_axis}] * width;
    if (lane >= stride) return;
"""
_TANH = {"metal": "metal::tanh", "cuda": "tanhf"}


def _launch(kernel, linear, *inputs, output_shape=None):
    shape = linear.shape if output_shape is None else output_shape
    points, width = shape[1:]
    return kernel(
        inputs=(linear, *inputs),
        output_shapes=(shape,),
        output_dtypes=(linear.dtype,),
        grid=(points * width, 1, 1),
        threadgroup=(128, 1, 1),
    )[0]


class _GPUActivation:
    def __init__(self, forward, transpose, coordinate=None):
        self._forward = forward
        self._transpose = transpose
        self.coordinate = coordinate

    def forward(self, linear, bias):
        return _launch(self._forward, linear, bias)

    def pullback(self, linear, activation, adjoint):
        return _launch(self._transpose, linear, activation, adjoint)


class _GPUActivationWithPrimal(_GPUActivation):
    def __init__(self, xp, forward, transpose):
        super().__init__(forward, transpose)
        self._xp = xp

    def forward(self, linear, bias):
        value = self._xp.tanh(linear[0] + bias)
        return _launch(self._forward, linear, value)


class _CoordinateMetal:
    def __init__(self, forward, transpose, slots, first_count):
        self._forward, self._transpose = forward, transpose
        self._slots, self._input_slots = slots, first_count + 1

    def forward(self, linear, weight, bias):
        return _launch(self._forward, linear, bias, weight, output_shape=(self._slots, *linear.shape))

    def pullback(self, weight, activation, adjoint):
        return _launch(self._transpose, weight, activation, adjoint,
                       output_shape=(self._input_slots, *activation.shape[1:]))


def _layout(platform, shape, points_axis):
    index_type = "uint" if platform == "metal" else "unsigned int"
    return _LANES[platform] + _LAYOUT.format(index_type=index_type, shape=shape, points_axis=points_axis,
                                            width_axis=points_axis+1)


def _kernel_preamble(platform, precompiled):
    if precompiled:
        # The portable CUDA image receives width and stride as scalar arguments.
        return _LANES[platform] + "\n    if (lane >= stride) return;\n"
    return _layout(platform, "linear_shape", 1)


def _activation_source(platform, first_count, pairs, *, precompiled=False, coordinate_axes=None, primal_input=False):
    # Each lane writes all derivative slots for one point and hidden feature.
    # The chain rules match jets.hidden and jets.hidden_pullback.
    forward_lane = reverse_lane = _kernel_preamble(platform, precompiled)
    if coordinate_axes is not None:
        forward_lane = _layout(platform, "linear_shape", 0)
        reverse_lane = _layout(platform, "activation_shape", 1)

    def affine_slot(i):
        if coordinate_axes is None:
            return f"linear[lane + {i}*stride]"
        if i <= first_count:
            return f"weight[{coordinate_axes[i-1]}*width + lane%width]"
        return "0.f"

    value = "values[lane]" if primal_input else f"{_TANH[platform]}(linear[lane] + bias[lane % width])"
    forward = [
        forward_lane,
        f"const float h = {value};",
        "const float d1 = 1.f - h*h;",
        "const float d2 = -2.f*h*d1;",
        "out[lane] = h;",
    ]
    transpose = [
        reverse_lane,
        "const float h = activation[lane];",
        "const float d1 = 1.f - h*h;",
        "const float d2 = -2.f*h*d1;",
        "const float d3 = (6.f*h*h - 2.f)*d1;",
        "float bar0 = d1*adjoint[lane];",
    ]
    for i in range(1, first_count + 1):
        slot = f"lane + {i}*stride"
        zi = affine_slot(i)
        forward.append(f"out[{slot}] = d1*{zi};")
        transpose.extend((
            f"float bar{i} = d1*adjoint[{slot}];",
            f"bar0 += d2*{zi}*adjoint[{slot}];",
        ))
    for k, (i, j) in enumerate(pairs, first_count + 1):
        slot = f"lane + {k}*stride"
        zi, zj, zk = affine_slot(i), affine_slot(j), affine_slot(k)
        forward.append(f"out[{slot}] = d1*{zk} + d2*{zi}*{zj};")
        # For i == j both terms contribute to the same first-derivative slot.
        transpose.extend((
            f"const float q{k} = adjoint[{slot}];",
            f"bar0 += q{k}*(d2*{zk} + d3*{zi}*{zj});",
            f"bar{i} += d2*{zj}*q{k};",
            f"bar{j} += d2*{zi}*q{k};",
        ))
        if coordinate_axes is None:
            transpose.append(f"out[{slot}] = d1*q{k};")
    transpose.extend(f"out[lane + {i}*stride] = bar{i};" for i in range(first_count + 1))
    return "\n".join(forward), "\n".join(transpose)


def _sum_products(rule, left, right):
    return "0.f + " + " + ".join(f"({scale}.f * {left}{a}) * {right}{b}" for a, b, scale in rule)


def _ordered_higher_source(platform, plan, precompiled):
    # Emit JetPlan's recurrence and transpose in the same operation order as jets.py.
    lane = _kernel_preamble(platform, precompiled)
    count = len(plan.keys)
    inputs = [f"const float z{i} = linear[lane + {i}*stride];" for i in range(1, count)]
    forward = [lane, *inputs, "const float h0 = values[lane];", "const float d0 = 1.f - h0*h0;"]
    for slot, rule in enumerate(plan.chain, 1):
        forward.append(f"const float h{slot} = {_sum_products(rule, 'd', 'z')};")
        if slot <= plan.last_slope:
            forward.append(f"const float d{slot} = -({_sum_products(plan.products[slot], 'h', 'h')});")
    forward.extend(f"out[lane + {slot}*stride] = h{slot};" for slot in range(count))

    reverse = [lane, *inputs, *(f"const float h{i} = activation[lane + {i}*stride];" for i in range(count)),
               "const float d0 = 1.f - h0*h0;"]
    reverse.extend(f"const float d{i} = -({_sum_products(plan.products[i], 'h', 'h')});"
                   for i in range(1, plan.last_slope + 1))
    reverse.extend(f"float bh{i} = adjoint[lane + {i}*stride];" for i in range(count))
    reverse.extend(f"float bd{i} = 0.f;" for i in range(plan.last_slope + 1))
    reverse.extend(f"float bz{i} = 0.f;" for i in range(1, count))
    for slot in range(count - 1, 0, -1):
        if slot <= plan.last_slope:
            for a, b, scale in plan.products[slot]:
                direction = f"(-{scale}.f * bd{slot})"
                reverse.extend((f"bh{a} += {direction} * h{b};", f"bh{b} += {direction} * h{a};"))
        for a, b, scale in plan.chain[slot - 1]:
            direction = f"({scale}.f * bh{slot})"
            reverse.extend((f"bd{a} += {direction} * z{b};", f"bz{b} += {direction} * d{a};"))
    reverse.append("out[lane] = d0 * (bh0 - (2.f * h0) * bd0);")
    reverse.extend(f"out[lane + {slot}*stride] = bz{slot};" for slot in range(1, count))
    return "\n".join(forward), "\n".join(reverse)


def _ordered_activation_source(platform, plan, *, precompiled=False):
    if plan.chain:
        return _ordered_higher_source(platform, plan, precompiled)
    return _activation_source(platform, plan.first_count, plan.pairs, precompiled=precompiled, primal_input=True)


@lru_cache(maxsize=32)
def eager_metal_activation(mx, plan):
    forward, transpose = _ordered_activation_source("metal", plan)
    tag = "_".join("x".join(map(str, axes)) for axes in plan.keys[1:])
    # Eager MLX rounds each array operation before the next one reads it.
    rounded = "#pragma clang fp contract(off)\n"
    direct = mx.fast.metal_kernel(f"nexde_eager_forward_{tag}", ("linear", "values"), ("out",), rounded + forward)
    reverse = mx.fast.metal_kernel(f"nexde_eager_pullback_{tag}", ("linear", "activation", "adjoint"),
                                   ("out",), rounded + transpose)
    return _GPUActivationWithPrimal(mx, direct, reverse)


def _univariate_source(platform, order, *, precompiled=False):
    lane = _kernel_preamble(platform, precompiled)
    inputs = [f"const float z{k} = linear[lane + {k}*stride];" for k in range(1, order + 1)]
    common = [*inputs, "const float z11 = z1*z1;", "const float h2 = h*h;",
              "const float d1 = 1.f - h2;", "const float d2 = -2.f*h*d1;",
              "const float d3 = (6.f*h2 - 2.f)*d1;"]
    fourth = "const float d4 = (16.f - 24.f*h2)*h*d1;"
    forward = [lane, f"const float h = {_TANH[platform]}(linear[lane] + bias[lane % width]);", *common,
               "out[lane] = h;", "out[lane + stride] = d1*z1;",
               "out[lane + 2*stride] = d1*z2 + d2*z11;",
               "out[lane + 3*stride] = d1*z3 + 3.f*d2*z1*z2 + d3*z11*z1;"]
    reverse = [lane, "const float h = activation[lane];", *common, fourth,
               *[f"const float q{k} = adjoint[lane + {k}*stride];" for k in range(order + 1)],
               "float bar0 = d1*q0 + d2*z1*q1 + (d2*z2+d3*z11)*q2 + (d2*z3+3.f*d3*z1*z2+d4*z11*z1)*q3;",
               "float bar1 = d1*q1 + 2.f*d2*z1*q2 + 3.f*(d2*z2+d3*z11)*q3;",
               "float bar2 = d1*q2 + 3.f*d2*z1*q3;", "float bar3 = d1*q3;"]
    if order == 4:
        forward.extend((fourth, "out[lane + 4*stride] = d1*z4 + d2*(4.f*z1*z3+3.f*z2*z2) + "
                                "6.f*d3*z11*z2 + d4*z11*z11;"))
        reverse.extend((
            "const float d5 = (16.f + 120.f*h2*(h2-1.f))*d1;",
            "bar0 += (d2*z4 + d3*(4.f*z1*z3+3.f*z2*z2) + 6.f*d4*z11*z2 + d5*z11*z11)*q4;",
            "bar1 += (4.f*d2*z3 + 12.f*d3*z1*z2 + 4.f*d4*z11*z1)*q4;",
            "bar2 += 6.f*(d2*z2+d3*z11)*q4;", "bar3 += 4.f*d2*z1*q4;", "const float bar4 = d1*q4;",
        ))
    reverse.extend(f"out[lane + {k}*stride] = bar{k};" for k in range(order + 1))
    return "\n".join(forward), "\n".join(reverse)


def _precompiled_cuda_kernels(mx, names, *, shared_image=False):
    launch = getattr(mx.fast, "precompiled_cuda_kernel", None)
    if launch is None:
        return None
    data = files(__package__).joinpath("data", "cuda_jets")
    images = (names[0],) * len(names) if shared_image else names
    paths = {name: data.joinpath(f"{name}.ptx") for name in images}
    if not all(path.is_file() for path in paths.values()):
        return None
    programs = {name: path.read_bytes() + b"\0" for name, path in paths.items()}

    def bind(name, program):
        def kernel(*, inputs, **arguments):
            points, width = inputs[0].shape[1:]
            return launch(name=name, compiled_source=program, inputs=inputs, scalars=(width, points * width),
                          ensure_row_contiguous=True, **arguments)

        return kernel

    return tuple(bind(name, programs[image]) for name, image in zip(names, images, strict=True))


def _precompiled_activation(mx, stencil):
    names = tuple(f"nexde_cuda_{action}_{stencil}" for action in ("forward", "pullback"))
    kernels = _precompiled_cuda_kernels(mx, names)
    return None if kernels is None else _GPUActivation(*kernels)


@lru_cache(maxsize=32)
def eager_cuda_activation(mx, plan):
    # The layout encodes the recurrence independently of the coordinate names.
    layout = plan.first_count, plan.pairs, plan.products, plan.chain, plan.last_slope
    tag = sha256(repr(layout).encode()).hexdigest()[:16]
    names = tuple(f"nexde_ordered_{action}_{tag}" for action in ("forward", "pullback"))
    kernels = _precompiled_cuda_kernels(mx, names, shared_image=True)
    return None if kernels is None else _GPUActivationWithPrimal(mx, *kernels)


@lru_cache(maxsize=32)
def _metal_coordinate_activation(mx, axes, pairs):
    first_count = len(axes)
    forward, transpose = _activation_source("metal", first_count, pairs, coordinate_axes=axes)
    tag = "_".join([*map(str, axes), "pairs", *(f"{i}_{j}" for i, j in pairs)])
    direct = mx.fast.metal_kernel(f"nexde_coordinate_forward_{tag}", ("linear", "bias", "weight"),
                                  ("out",), forward)
    reverse = mx.fast.metal_kernel(f"nexde_coordinate_reverse_{tag}", ("weight", "activation", "adjoint"),
                                   ("out",), transpose)
    return _CoordinateMetal(direct, reverse, first_count + len(pairs) + 1, first_count)


@lru_cache(maxsize=32)
def gpu_activation(mx, platform, first_count, pairs, univariate_order=0):
    stencil = (f"univariate_{univariate_order}" if univariate_order else
               "_".join([str(first_count), *(f"{i}_{j}" for i, j in pairs)]))
    if platform == "cuda":
        compiled = _precompiled_activation(mx, stencil)
        if compiled is not None:
            return compiled
    if univariate_order:
        forward, transpose = _univariate_source(platform, univariate_order)
    else:
        forward, transpose = _activation_source(platform, first_count, pairs)
    build = mx.fast.metal_kernel if platform == "metal" else mx.fast.cuda_kernel
    direct = build(
        f"pinnfit_tanh_{stencil}", ("linear", "bias"), ("out",), forward,
    )
    reverse = build(
        f"pinnfit_tanh_transpose_{stencil}", ("linear", "activation", "adjoint"), ("out",), transpose,
    )
    coordinate = None if platform != "metal" or univariate_order else (
        lambda axes: _metal_coordinate_activation(mx, axes, pairs))
    return _GPUActivation(direct, reverse, coordinate)
