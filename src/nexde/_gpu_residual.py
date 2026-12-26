"""Lower the pointwise residual tape and its transpose to CUDA C++ or Metal."""

from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import math

import numpy as np

from ._gpu_jets import _LANES
from ._native import _OPS, _equation
from ._readout import _affine_residual


def _scalar(value):
    return repr(float(np.float32(value))) + "f"


def _source(platform, rows, planes, width, coefficient_count, objectives):
    """Generate only closed-set operations and numeric literals, never equation text."""
    def fn(name, value):
        symbol = "metal::" + name if platform == "metal" else name + "f"
        return f"{symbol}({value})"

    def field_index(index):
        slot, component = divmod(index, width)
        return f"({slot * rows} + lane) * {width} + {component}"

    def power(name, n):
        return "1.f" if n == 0 else "(" + "*".join([name] * n) + ")"

    lines = [_LANES[platform], f"if (lane >= {rows}) return;", "float loss = 0.f;"]
    lines += [f"float df{i} = 0.f;" for i in range(planes * width)]
    lines += [f"float dc{i} = 0.f;" for i in range(coefficient_count)]
    for start, end, weight, samples, code, offset in objectives:
        lines.append(f"if (lane >= {start} && lane < {end}) {{")
        n = end - start
        source = lambda k: f"data[{offset + k * n} + (lane - {start})]"
        for i, (op, a, b, exponent) in enumerate(code):
            name = _OPS[op]
            x, y = f"v{a}", f"v{b}"
            if name == "field":
                value = f"jet[{field_index(a)}]"
            elif name == "coefficient":
                value = f"coeff[{a}]"
            elif name == "fixed":
                value = source(a)
            elif name in ("add", "sub", "mul", "div"):
                symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[name]
                value = f"{x} {symbol} {y}"
            elif name == "neg":
                value = f"-{x}"
            elif name == "pow":
                value = power(x, int(exponent))
            else:
                value = fn(name, x)
            lines.append(f"const float v{i} = {value};")
            lines.append(f"float d{i} = 0.f;")
        k = len(code) - 1
        scale = _scalar(weight / n) if samples is None else f"{_scalar(weight)} * {source(samples)}"
        lines.extend((f"const float scale = {scale};", f"loss += scale * (v{k} * v{k});",
                      f"d{k} = (2.f * scale) * v{k};"))
        for i in range(k, -1, -1):
            op, a, b, exponent = code[i]
            name = _OPS[op]
            x, y, z, d = f"v{a}", f"v{b}", f"v{i}", f"d{i}"
            if name == "fixed":
                continue
            if name == "field":
                lines.append(f"df{a} += {d};")
            elif name == "coefficient":
                lines.append(f"dc{a} += {d};")
            elif name in ("add", "sub"):
                lines += [f"d{a} += {d};", f"d{b} {'+' if name == 'add' else '-'}= {d};"]
            elif name == "mul":
                lines += [f"d{a} += {d} * {y};", f"d{b} += {d} * {x};"]
            elif name == "div":
                lines += [f"d{a} += {d} * (1.f / {y});", f"d{b} -= {d} * ({z} / {y});"]
            elif name == "pow":
                if exponent:
                    lines.append(f"d{a} += {d} * ({_scalar(exponent)} * {power(x, int(exponent)-1)});")
            else:
                derivative = {"neg": "-1.f", "sin": fn("cos", x), "cos": "-" + fn("sin", x),
                              "exp": z, "log": f"1.f / {x}", "tanh": f"1.f - {z} * {z}"}[name]
                lines.append(f"d{a} += {d} * ({derivative});")
        lines.append("}")
    lines.append("losses[lane] = loss;")
    lines += [f"adjoint[{field_index(i)}] = df{i};" for i in range(planes * width)]
    lines += [f"changes[{i * rows} + lane] = dc{i};" for i in range(coefficient_count)]
    return "\n".join(lines)


@lru_cache(maxsize=64)
def _compile(mx, platform, has_data, has_coeff, source):
    inputs = ["jet"]
    outputs = ["adjoint", "losses"]
    if has_data:
        inputs.append("data")
    if has_coeff:
        inputs.append("coeff")
        outputs.append("changes")
    name = "nexde_residual_" + sha256(source.encode()).hexdigest()[:20]
    build = mx.fast.metal_kernel if platform == "metal" else mx.fast.cuda_kernel
    return build(name, tuple(inputs), tuple(outputs), source)


@lru_cache(maxsize=1)
def _ptx():
    path = files(__package__).joinpath("data", "cuda_jets", "nexde_residual.ptx")
    return path.read_bytes() + b"\0" if path.is_file() else None


def _cuda(backend, rows, planes, width, coefficients, specs, data):
    """Pack short tapes for one portable kernel shared by all equations."""
    mx = backend.xp
    if (not hasattr(mx.fast, "precompiled_cuda_kernel") or any(len(s[4]) > 32 for s in specs)
            or _ptx() is None):
        return None
    headers, code, scales = [], [], []
    for start, end, weight, samples, instructions, offset in specs:
        count = end - start
        samples = -1 if samples is None else offset + samples*count
        headers.extend((start, end, len(instructions), 5*len(specs)+len(code), samples))
        scales.append(weight / count if samples < 0 else weight)
        for op, a, b, exponent in instructions:
            if _OPS[op] == "fixed":
                a = offset + a*count
            elif _OPS[op] == "field":
                a = (a // width)*rows*width + a % width
            elif _OPS[op] == "pow":
                b = int(exponent)
            code.extend((op, a, b))

    tape = mx.array(headers + code, dtype=mx.int32)
    weights = mx.array(scales, dtype=mx.float32)
    empty = mx.zeros((1,), dtype=mx.float32)
    constants = data[0] if data else empty
    backend.evaluate((tape, weights, empty))
    scalars = rows, width, planes*width, coefficients, len(specs)
    changes = (coefficients, rows) if coefficients else (1,)

    def evaluate(jet, parameters):
        result = mx.fast.precompiled_cuda_kernel(
            name="nexde_residual", compiled_source=_ptx(),
            inputs=(jet, constants, parameters if coefficients else empty, tape, weights),
            scalars=scalars, output_shapes=(jet.shape, (rows,), changes),
            output_dtypes=(jet.dtype,)*3, grid=(((rows+127)//128)*128, 1, 1),
            threadgroup=(128, 1, 1), ensure_row_contiguous=True,
        )
        return mx.sum(result[1]), result[0], mx.sum(result[2], axis=1) if coefficients else None

    return evaluate


def bind(group, backend, coefficient_count):
    """Specialize coupled nonlinear terms. Keep the existing linear routes intact."""
    rows = group.ranges[-1][1]
    planes, width = len(group.plan.keys), group.terms[0].components
    if (planes * width > 32 or coefficient_count > 16 or rows > 2**23
            or any(term.loss_function != "mse" for term in group.terms)
            or not any(any(graph.parameter_slots or not _affine_residual(graph) for graph in term.graphs)
                       for term in group.terms)):
        return None
    mx = backend.xp
    operands, specs = [], []
    offset = length = 0
    for (start, end), term in zip(group.ranges, group.terms):
        for graph, weights, scale in term.objectives:
            result = _equation(term, graph, weights, scale, start, end)
            if result is None:
                return None
            _, _, weight, weighted, code, values = result
            length += len(code)
            if (length > 128 or not math.isfinite(weight) or not 0 < weight <= np.finfo(np.float32).max
                    or any(_OPS[op] == "pow" and exponent not in range(9) for op, _, _, exponent in code)):
                return None
            samples = values.shape[0] - 1 if weighted else None
            specs.append((start, end, weight, samples, code, offset))
            if values is not None:
                offset += values.size
                operands.append(values.reshape(-1))
    data = (mx.concatenate(operands),) if operands else ()
    backend.evaluate(data)
    if backend.gpu_kernel == "cuda":
        packed = _cuda(backend, rows, planes, width, coefficient_count, specs, data)
        if packed is not None:
            return packed
    source = _source(backend.gpu_kernel, rows, planes, width, coefficient_count, specs)
    kernel = _compile(mx, backend.gpu_kernel, bool(data), bool(coefficient_count), source)

    def evaluate(jet, coefficients):
        shapes = [jet.shape, (rows,)]
        if coefficient_count:
            shapes.append((coefficient_count, rows))
        args = (jet, *data, coefficients) if coefficient_count else (jet, *data)
        result = kernel(inputs=args, output_shapes=shapes, output_dtypes=[jet.dtype]*len(shapes),
                        grid=(rows, 1, 1), threadgroup=(128, 1, 1))
        return mx.sum(result[1]), result[0], mx.sum(result[2], axis=1) if coefficient_count else None

    return evaluate
