"""Name, emit, and launch the precompiled CUDA versions of the ordered stencils."""

from functools import lru_cache
from hashlib import sha256

from strict_activation import PrimalTanh, sources


def kernel_names(plan):
    # Derivative slots depend on this layout, independent of coordinate names.
    layout = plan.first_count, plan.pairs, plan.products, plan.chain, plan.last_slope
    tag = sha256(repr(layout).encode()).hexdigest()[:16]
    return tuple(f"nexde_ordered_{action}_{tag}" for action in ("forward", "pullback"))


def cuda_source(plan):
    forward, reverse = sources(plan, "cuda", precompiled=True)
    names = kernel_names(plan)
    arguments = ("const float* values", "const float* activation, const float* adjoint")
    source = "\n".join(f'extern "C" __global__ void {name}(const float* linear, {inputs}, '
                       f'float* out, unsigned int width, unsigned int stride) {{\n{body}\n}}'
                       for name, inputs, body in zip(names, arguments, (forward, reverse), strict=True))
    return names, source


@lru_cache(maxsize=32)
def cuda_activation(xp, plan, directory):
    names = kernel_names(plan)
    path = directory / f"{names[0]}.ptx"
    if not path.is_file():
        return None
    program = path.read_bytes() + b"\0"

    def bind(name):
        def kernel(*, inputs, **options):
            _, points, width = inputs[0].shape
            return xp.fast.precompiled_cuda_kernel(
                name=name, compiled_source=program, inputs=inputs, scalars=(width, points * width),
                ensure_row_contiguous=True, **options)
        return kernel

    return PrimalTanh(xp, *map(bind, names))
