// One thread owns all the residual values and field/parameter adjoints for
// one site. Instructions follow nexde._native._OPS. See _gpu_residual.py.
enum Op { Fixed, Field, Coefficient, Add, Sub, Mul, Div, Neg, Pow, Sin, Cos, Exp, Log, Tanh };

__device__ float integer_power(float x, int exponent) {
    float y = 1.f;
    for (int n = 0; n < exponent; ++n) y *= x;
    return y;
}

extern "C" __global__ void nexde_residual(
    const float* jet, const float* data, const float* coeff, const int* tape, const float* weights,
    float* adjoint, float* losses, float* changes,
    unsigned rows, unsigned width, unsigned fields, unsigned coefficients, unsigned objectives
) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (unsigned k = 0; k < fields; ++k)
        adjoint[((k / width) * rows + row) * width + k % width] = 0.f;
    for (unsigned k = 0; k < coefficients; ++k) changes[k*rows+row] = 0.f;
    float loss = 0.f;
    for (unsigned term = 0; term < objectives; ++term) {
        const int* header = tape + 5*term;
        const unsigned start = header[0], end = header[1];
        if (row < start || row >= end) continue;
        const int count = header[2];
        const int* code = tape + header[3];
        const float scale = weights[term] * (header[4] < 0 ? 1.f : data[header[4]+row-start]);
        float values[32], bars[32];
        for (int i = 0; i < count; ++i) {
            const int op = code[3*i], a = code[3*i+1], b = code[3*i+2];
            float value;
            switch (op) {
            case Fixed: value = data[a+row-start]; break;
            case Field: value = jet[a+row*width]; break;
            case Coefficient: value = coeff[a]; break;
            case Add: value = values[a]+values[b]; break;
            case Sub: value = values[a]-values[b]; break;
            case Mul: value = values[a]*values[b]; break;
            case Div: value = values[a]/values[b]; break;
            case Neg: value = -values[a]; break;
            case Pow: value = integer_power(values[a], b); break;
            case Sin: value = sinf(values[a]); break;
            case Cos: value = cosf(values[a]); break;
            case Exp: value = expf(values[a]); break;
            case Log: value = logf(values[a]); break;
            case Tanh: value = tanhf(values[a]); break;
            default: return;
            }
            values[i] = value;
            bars[i] = 0.f;
        }
        float r = values[count-1];
        loss += scale * (r*r);
        bars[count-1] = (2.f*scale)*r;
        for (int i = count-1; i >= 0; --i) {
            const int op = code[3*i], a = code[3*i+1], b = code[3*i+2];
            const float d = bars[i], z = values[i];
            switch (op) {
            case Field: adjoint[a+row*width] += d; break;
            case Coefficient: changes[a*rows+row] += d; break;
            case Add: bars[a] += d; bars[b] += d; break;
            case Sub: bars[a] += d; bars[b] -= d; break;
            case Mul: bars[a] += d*values[b]; bars[b] += d*values[a]; break;
            case Div: bars[a] += d*(1.f/values[b]); bars[b] -= d*(z/values[b]); break;
            case Neg: bars[a] -= d; break;
            case Pow: if (b) bars[a] += d*(float(b)*integer_power(values[a], b-1)); break;
            case Sin: bars[a] += d*cosf(values[a]); break;
            case Cos: bars[a] -= d*sinf(values[a]); break;
            case Exp: bars[a] += d*z; break;
            case Log: bars[a] += d/values[a]; break;
            case Tanh: bars[a] += d*(1.f-z*z); break;
            }
        }
    }
    losses[row] = loss;
}
