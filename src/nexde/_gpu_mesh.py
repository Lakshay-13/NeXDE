"""Segmented mesh operations for MLX on Apple Metal."""

from functools import lru_cache
from math import prod


# MLX supplies the dimensions referenced by each Metal kernel.
_OPERATIONS = {
    "rows": (
        (("values", "float"), ("order", "int"), ("offsets", "int")),
        (("width", 0, 1, 0), ("rows", 2, 0, -1)),
        """
        if (lane >= rows * width) return;
        const unsigned int row = lane / width;
        const unsigned int column = lane % width;
        float total = 0.f;
        for (int edge = offsets[row]; edge < offsets[row + 1]; ++edge) {
            total += values[order[edge] * width + column];
        }
        out[lane] = total;
        """,
    ),
    "stencil": (
        (("values", "float"), ("neighbors", "int"), ("offsets", "int"), ("weights", "float")),
        (("width", 0, 1, 0), ("rows", 0, 0, 0), ("count", 3, 1, 0)),
        """
        const unsigned int plane = rows * width;
        if (lane >= (count + 1) * plane) return;
        if (lane < plane) {
            out[lane] = values[lane];
            return;
        }
        const unsigned int slot = lane / plane - 1;
        const unsigned int element = lane % plane;
        const unsigned int row = element / width;
        const unsigned int column = element % width;
        const float center = values[element];
        float total = 0.f;
        for (int edge = offsets[row]; edge < offsets[row + 1]; ++edge) {
            total += weights[edge * count + slot] * (values[neighbors[edge] * width + column] - center);
        }
        out[lane] = total;
        """,
    ),
    "transpose_edges": (
        (("adjoint", "float"), ("centers", "int"), ("weights", "float")),
        (("width", 0, 2, 0), ("rows", 0, 1, 0), ("count", 2, 1, 0), ("entries", 1, 0, 0)),
        """
        if (lane >= entries * width) return;
        const unsigned int edge = lane / width;
        const unsigned int item = centers[edge] * width + lane % width;
        const unsigned int stride = rows * width;
        float total = 0.f;
        for (unsigned int slot = 0; slot < count; ++slot) {
            total += weights[edge * count + slot] * adjoint[(slot + 1) * stride + item];
        }
        out[lane] = total;
        """,
    ),
    "transpose_rows": (
        (("adjoint", "float"), ("edges", "float"), ("centers", "int"), ("neighbors", "int"), ("order", "int")),
        (("width", 0, 2, 0), ("rows", 0, 1, 0)),
        """
        if (lane >= rows * width) return;
        const unsigned int row = lane / width;
        const unsigned int column = lane % width;
        float positive = 0.f, negative = 0.f;
        for (int edge = neighbors[row]; edge < neighbors[row + 1]; ++edge) {
            positive += edges[order[edge] * width + column];
        }
        for (int edge = centers[row]; edge < centers[row + 1]; ++edge) {
            negative += edges[edge * width + column];
        }
        out[lane] = (adjoint[lane] + positive) - negative;
        """,
    ),
}


@lru_cache(maxsize=4)
def mesh_kernel(xp, operation):
    arrays, scalars, body = _OPERATIONS[operation]
    dimensions = [f"const unsigned int {key} = {arrays[operand][0]}_shape[{axis}] + ({offset});"
                  for key, operand, axis, offset in scalars]
    lane = "const unsigned int lane = thread_position_in_grid.x;"
    return xp.fast.metal_kernel(f"nexde_mesh_{operation}", tuple(key for key, _ in arrays), ("out",),
                                "\n".join([lane, *dimensions, body]))


def launch_mesh_kernel(kernel, shape, *inputs):
    return kernel(inputs=inputs, output_shapes=(shape,), output_dtypes=(inputs[0].dtype,),
                  grid=(prod(shape), 1, 1), threadgroup=(128, 1, 1))[0]
