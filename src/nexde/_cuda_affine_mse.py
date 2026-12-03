"""Bind CUDA pointwise affine equations to a reusable MSE and adjoint kernel."""

from functools import cache
from importlib.resources import files

from ._pointwise_mse import affine_tables


_BLOCK_SIZE = 128


@cache
def _kernel_source():
    path = files(__package__).joinpath("data", "cuda_jets", "nexde_affine_mse.ptx")
    return path.read_bytes() + b"\0" if path.is_file() else None


class _AffineMSE:
    def __init__(self, source, backend, offsets, slopes, weights, masks):
        self.xp = backend.xp
        self.source = source
        self.inputs = (*map(backend.array, (offsets, slopes, weights)), self.xp.array(masks, dtype=self.xp.uint32))
        backend.evaluate(self.inputs)
        equations, planes, rows, components = slopes.shape
        self.scalars = rows, components, planes, equations
        self.blocks = (rows + _BLOCK_SIZE - 1) // _BLOCK_SIZE

    def __call__(self, jet):
        adjoints, losses = self.xp.fast.precompiled_cuda_kernel(
            name="nexde_affine_mse", compiled_source=self.source,
            inputs=(jet, *self.inputs), scalars=self.scalars, output_shapes=(jet.shape, (self.blocks,)),
            output_dtypes=(jet.dtype, jet.dtype), grid=(self.blocks * _BLOCK_SIZE, 1, 1),
            threadgroup=(_BLOCK_SIZE, 1, 1), ensure_row_contiguous=True,
        )
        return self.xp.sum(losses), adjoints, None


def bind_affine_mse(terms, ranges, backend):
    """Prepare bounded float32 tables for an affine, pointwise CUDA objective."""
    if not hasattr(backend.xp.fast, "precompiled_cuda_kernel"):
        return None
    source = _kernel_source()
    if source is None:
        return None
    tables = affine_tables(terms, ranges, backend)
    return None if tables is None else _AffineMSE(source, backend, *tables)
