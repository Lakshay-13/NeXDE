constexpr unsigned block_size = 128;
constexpr unsigned max_equations = 4;

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

extern "C" __global__ void nexde_affine_mse(
    const float* jets, const float* offsets, const float* slopes, const float* weights, const unsigned* masks,
    float* adjoints, float* partial_losses, unsigned rows, unsigned components,
    unsigned planes, unsigned equations
) {
    const unsigned row = blockIdx.x * block_size + threadIdx.x;
    const unsigned equation_stride = planes * rows * components;
    float loss = 0.0f;

    if (row < rows) {
        float directions[max_equations] = {};
        #pragma unroll
        for (unsigned equation = 0; equation < max_equations; ++equation) {
            if (equation >= equations) {
                break;
            }
            const unsigned entry = equation * rows + row;
            float residual = offsets[entry];
            for (unsigned plane = 0; plane < planes; ++plane) {
                for (unsigned field = 0; field < components; ++field) {
                    const unsigned j = (plane * rows + row) * components + field;
                    const unsigned bit = 1u << (plane * components + field);
                    if (masks[entry] & bit) {
                        const float slope = slopes[equation * equation_stride + j];
                        residual = __fadd_rn(residual, __fmul_rn(slope, jets[j]));
                    }
                }
            }
            const float weight = weights[entry];
            loss = __fadd_rn(loss, weight * (residual * residual));
            directions[equation] = (2.0f * weight) * residual;
        }
        for (unsigned plane = 0; plane < planes; ++plane) {
            for (unsigned field = 0; field < components; ++field) {
                const unsigned j = (plane * rows + row) * components + field;
                float adjoint = 0.0f;
                #pragma unroll
                for (unsigned equation = 0; equation < max_equations; ++equation) {
                    if (equation >= equations) {
                        break;
                    }
                    const unsigned bit = 1u << (plane * components + field);
                    if (masks[equation * rows + row] & bit) {
                        const float slope = slopes[equation * equation_stride + j];
                        adjoint = __fadd_rn(adjoint, __fmul_rn(slope, directions[equation]));
                    }
                }
                adjoints[j] = adjoint;
            }
        }
    }

    __shared__ float warp_losses[block_size / 32];
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    loss = warp_sum(loss);
    if (lane == 0) {
        warp_losses[warp] = loss;
    }
    __syncthreads();
    if (warp == 0) {
        loss = warp_sum(lane < block_size / 32 ? warp_losses[lane] : 0.0f);
        if (lane == 0) {
            partial_losses[blockIdx.x] = loss;
        }
    }
}
