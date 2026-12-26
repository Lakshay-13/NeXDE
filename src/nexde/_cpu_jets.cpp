#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <new>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <Availability.h>
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 130300
#define NEXDE_APPLE_GEMM
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#endif
#include <Accelerate/Accelerate.h>
#elif defined(__GLIBC__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NEXDE_GLIBC_VEC
#include <dlfcn.h>
#include <link.h>
#endif
#include <limits>

namespace {

struct Buffer {
    Py_buffer view{};

    ~Buffer() {
        if (view.obj) PyBuffer_Release(&view);
    }

    bool get(PyObject* object, bool writable = false, int layout = PyBUF_C_CONTIGUOUS) {
        const int flags = layout | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
        return PyObject_GetBuffer(object, &view, flags) == 0;
    }

    bool has_type(char format, std::size_t itemsize, std::size_t alignment) const {
        return view.format[0] == format && view.format[1] == '\0'
            && view.itemsize == static_cast<Py_ssize_t>(itemsize)
            && reinterpret_cast<std::uintptr_t>(view.buf) % alignment == 0;
    }

    bool has_int32_indices() const {
        return has_type('i', sizeof(std::int32_t), alignof(std::int32_t))
            || (sizeof(long) == sizeof(std::int32_t) && has_type('l', sizeof(long), alignof(long)));
    }

    bool has_shape(const Buffer& other) const {
        if (view.ndim != other.view.ndim) return false;
        for (int i = 0; i < view.ndim; ++i) {
            if (view.shape[i] != other.view.shape[i]) return false;
        }
        return true;
    }

    bool overlaps(const Buffer& other) const {
        const auto left = reinterpret_cast<std::uintptr_t>(view.buf);
        const auto right = reinterpret_cast<std::uintptr_t>(other.view.buf);
        return left <= right ? right - left < static_cast<std::size_t>(view.len)
                             : left - right < static_cast<std::size_t>(other.view.len);
    }

    template <class T>
    T* data() const {
        return static_cast<T*>(view.buf);
    }
};

using Pairs = std::vector<std::pair<int, int>>;

bool read_pairs(PyObject* object, int first_count, Pairs& pairs) {
    if (first_count < 1 || !PyTuple_Check(object)) return false;
    const auto count = PyTuple_GET_SIZE(object);
    if (static_cast<std::size_t>(count) > pairs.max_size()) return false;
    pairs.reserve(static_cast<std::size_t>(count));
    for (Py_ssize_t k = 0; k < count; ++k) {
        PyObject* pair = PyTuple_GET_ITEM(object, k);
        if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair) != 2) return false;
        const long a = PyLong_AsLong(PyTuple_GET_ITEM(pair, 0));
        const long b = PyLong_AsLong(PyTuple_GET_ITEM(pair, 1));
        if (PyErr_Occurred() || a < 1 || a > first_count || b < 1 || b > first_count) return false;
        pairs.emplace_back(static_cast<int>(a), static_cast<int>(b));
    }
    return true;
}

// Process one contiguous derivative plane at a time so the compiler can
// vectorize across collocation points and hidden features.
template <class T, bool Tanh>
void push(const T* __restrict linear, const T* __restrict value, T* __restrict first,
          const T* __restrict second_derivative,
          T* __restrict out, std::size_t size, std::size_t lo, std::size_t hi,
          int first_count, const Pairs& pairs) {
    if constexpr (Tanh) {
        for (std::size_t i = lo; i < hi; ++i) {
            first[i] = T(1) - value[i] * value[i];
            out[i] = value[i];
        }
    } else {
        std::copy(value + lo, value + hi, out + lo);
    }
    for (std::size_t k = 1; k <= static_cast<std::size_t>(first_count); ++k) {
        T* __restrict slot = out + k * size;
        const T* __restrict source = linear + k * size;
        for (std::size_t i = lo; i < hi; ++i) slot[i] = first[i] * source[i];
    }
    std::size_t index = static_cast<std::size_t>(first_count) + 1;
    for (const auto& [a, b] : pairs) {
        T* __restrict slot = out + index * size;
        const T* __restrict source = linear + index * size;
        const T* __restrict left = linear + a * size;
        const T* __restrict right = linear + b * size;
        for (std::size_t i = lo; i < hi; ++i) {
            const T second = Tanh ? T(-2) * value[i] * first[i] : second_derivative[i];
            slot[i] = first[i] * source[i] + second * left[i] * right[i];
        }
        ++index;
    }
}

template <class T, bool Tanh>
void pull(const T* __restrict linear, const T* __restrict value, const T* __restrict first,
          const T* __restrict second_derivative, const T* __restrict third_derivative,
          const T* __restrict adjoint, T* __restrict out, std::size_t size, std::size_t lo, std::size_t hi,
          int first_count, const Pairs& pairs) {
    for (std::size_t i = lo; i < hi; ++i) out[i] = first[i] * adjoint[i];
    for (std::size_t k = 1; k <= static_cast<std::size_t>(first_count); ++k) {
        T* __restrict slot = out + k * size;
        const T* __restrict source = linear + k * size;
        const T* __restrict bar = adjoint + k * size;
        for (std::size_t i = lo; i < hi; ++i) {
            const T second = Tanh ? T(-2) * value[i] * first[i] : second_derivative[i];
            out[i] += second * source[i] * bar[i];
            slot[i] = first[i] * bar[i];
        }
    }
    std::size_t index = static_cast<std::size_t>(first_count) + 1;
    for (const auto& [a, b] : pairs) {
        T* __restrict slot = out + index * size;
        const T* __restrict source = linear + index * size;
        const T* __restrict bar = adjoint + index * size;
        const T* __restrict left = linear + a * size;
        const T* __restrict right = linear + b * size;
        for (std::size_t i = lo; i < hi; ++i) {
            const T second = Tanh ? T(-2) * value[i] * first[i] : second_derivative[i];
            const T third = Tanh ? (T(6) * value[i] * value[i] - T(2)) * first[i] : third_derivative[i];
            out[i] += bar[i] * (second * source[i] + third * left[i] * right[i]);
            slot[i] = first[i] * bar[i];
        }
        T* left_out = out + a * size;
        T* right_out = out + b * size;
        if (a == b) {
            for (std::size_t i = lo; i < hi; ++i) {
                const T second = Tanh ? T(-2) * value[i] * first[i] : second_derivative[i];
                const T contribution = second * left[i] * bar[i];
                left_out[i] += contribution;
                left_out[i] += contribution;
            }
        } else {
            for (std::size_t i = lo; i < hi; ++i) {
                const T second = Tanh ? T(-2) * value[i] * first[i] : second_derivative[i];
                left_out[i] += second * right[i] * bar[i];
                right_out[i] += second * left[i] * bar[i];
            }
        }
        ++index;
    }
}

// Fixed stencils let the compiler vectorize the whole pullback across lanes.
// Keeping that lane's adjoints in registers avoids rereading derivative planes.
template <class T, int first_count, int... pair_slots>
void push_fixed(const T* __restrict linear, const T* __restrict value, T* __restrict first,
                T* __restrict out, std::size_t size, unsigned active=~0u) {
    constexpr std::array<int, sizeof...(pair_slots)> slots{pair_slots...};
    for (std::size_t i = 0; i < size; ++i) {
        const T h = value[i];
        const T d1 = T(1) - h*h;
        const T d2 = T(-2)*h*d1;
        first[i] = d1;
        if (active & 1u) out[i] = h;
        for (int k = 1; k <= first_count; ++k) {
            if (active & (1u<<k)) out[k*size+i] = d1*linear[k*size+i];
        }
        for (std::size_t k = 0; k < slots.size()/2; ++k) {
            if (!(active & (1u<<(first_count+1+k)))) continue;
            const auto index = (first_count+1+k)*size+i;
            out[index] = d1*linear[index] + d2*linear[slots[2*k]*size+i]*linear[slots[2*k+1]*size+i];
        }
    }
}

template <class T, int first_count, int... pair_slots, class Adjoint>
inline void pull_lane(const T* __restrict linear, const T* __restrict value, const T* __restrict first,
                      const Adjoint& adjoint, T* __restrict out, std::size_t size, std::size_t i) {
    constexpr std::array<int, sizeof...(pair_slots)> slots{pair_slots...};
    const T h = value[i];
    const T d1 = first[i];
    const T d2 = T(-2)*h*d1;
    const T d3 = (T(6)*h*h - T(2))*d1;
    T bar0 = d1*adjoint(0);
    std::array<T, first_count> first_bar;
    for (int k = 1; k <= first_count; ++k) {
        const auto index = k*size+i;
        const T bar = adjoint(k);
        bar0 += d2*linear[index]*bar;
        first_bar[k-1] = d1*bar;
    }
    for (std::size_t k = 0; k < slots.size()/2; ++k) {
        const auto index = (first_count+1+k)*size+i;
        const auto a = slots[2*k];
        const auto b = slots[2*k+1];
        const T left = linear[a*size+i];
        const T right = linear[b*size+i];
        const T bar = adjoint(first_count+1+k);
        bar0 += bar*(d2*linear[index] + d3*left*right);
        first_bar[a-1] += d2*right*bar;
        first_bar[b-1] += d2*left*bar;
        out[index] = d1*bar;
    }
    out[i] = bar0;
    for (int k = 1; k <= first_count; ++k) out[k*size+i] = first_bar[k-1];
}

template <class T, int first_count, int... pair_slots>
void pull_fixed(const T* __restrict linear, const T* __restrict value, const T* __restrict first,
                const T* __restrict adjoint, T* __restrict out, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        const auto at = [=](std::size_t k) { return adjoint[k*size+i]; };
        pull_lane<T, first_count, pair_slots...>(linear, value, first, at, out, size, i);
    }
}

template <class T, bool Tanh>
void apply_tiled_stencil(const T* linear, const T* value, T* first, const T* second, const T* third,
                         const T* adjoint, T* out, std::size_t size, int first_count, const Pairs& pairs) {
    constexpr std::size_t tile_lanes = 512;
    const auto tile = size > 16384 ? tile_lanes : size;
    for (std::size_t lo = 0; lo < size; lo += tile) {
        const auto hi = std::min(lo + tile, size);
        if (adjoint) pull<T, Tanh>(linear, value, first, second, third, adjoint, out, size, lo, hi, first_count, pairs);
        else push<T, Tanh>(linear, value, first, second, out, size, lo, hi, first_count, pairs);
    }
}

template <class T>
void apply_stencil(const T* linear, const T* value, T* first, const T* adjoint,
                   T* out, std::size_t size, int first_count, const Pairs& pairs, bool reverse) {
    const auto fixed = [=](auto stencil) {
        const auto execute = [=](auto first_size, auto... slots) {
            constexpr int count = decltype(first_size)::value;
            if (reverse) pull_fixed<T, count, decltype(slots)::value...>(linear, value, first, adjoint, out, size);
            else push_fixed<T, count, decltype(slots)::value...>(linear, value, first, out, size);
        };
        std::apply(execute, stencil);
    };
    using One = std::integral_constant<int, 1>;
    using Two = std::integral_constant<int, 2>;
    // Wider stencils and large planes benefit from contiguous, cache-sized tiles.
    const bool short_planes = size <= 32768;
    if (short_planes && first_count == 1 && pairs.empty()) {
        fixed(std::tuple{One{}});
    } else if (short_planes && first_count == 1 && pairs.size() == 1) {
        fixed(std::tuple{One{}, One{}, One{}});
    } else if (short_planes && first_count == 2 && pairs.empty()) {
        fixed(std::tuple{Two{}});
    } else if (short_planes && first_count == 2 && pairs.size() == 1 && pairs[0] == std::pair{1, 1}) {
        fixed(std::tuple{Two{}, One{}, One{}});
    } else if (short_planes && first_count == 2 && pairs.size() == 1 && pairs[0] == std::pair{1, 2}) {
        fixed(std::tuple{Two{}, One{}, Two{}});
    } else if (short_planes && first_count == 2 && pairs.size() == 1 && pairs[0] == std::pair{2, 2}) {
        fixed(std::tuple{Two{}, Two{}, Two{}});
    } else {
        apply_tiled_stencil<T, true>(linear, value, first, nullptr, nullptr, adjoint, out, size, first_count, pairs);
    }
}

template <class T>
bool run(char format, const Buffer& linear, const Buffer& value, const Buffer& first,
         const Buffer& adjoint, const Buffer& out, int first_count, const Pairs& pairs,
         bool reverse) {
    const auto compatible = [format](const Buffer& buffer) {
        return buffer.has_type(format, sizeof(T), alignof(T));
    };
    if (!compatible(linear) || !compatible(value) || !compatible(first)
            || !compatible(out) || (reverse && !compatible(adjoint))) return false;
    const auto size = static_cast<std::size_t>(value.view.len) / sizeof(T);
    Py_BEGIN_ALLOW_THREADS
    apply_stencil(linear.data<T>(), value.data<T>(), first.data<T>(), adjoint.data<T>(),
                  out.data<T>(), size, first_count, pairs, reverse);
    Py_END_ALLOW_THREADS
    return true;
}

PyObject* apply(PyObject* args, bool reverse) {
    PyObject *linear_obj, *value_obj, *first_obj, *adjoint_obj, *out_obj, *pairs_obj;
    int first_count;
    if (reverse) {
        if (!PyArg_ParseTuple(args, "OOOOOiO", &linear_obj, &value_obj, &first_obj, &adjoint_obj,
                              &out_obj, &first_count, &pairs_obj)) return nullptr;
    } else if (!PyArg_ParseTuple(args, "OOOOiO", &linear_obj, &value_obj, &first_obj,
                                 &out_obj, &first_count, &pairs_obj)) {
        return nullptr;
    }

    Pairs pairs;
    try {
        if (!read_pairs(pairs_obj, first_count, pairs)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid coordinate derivative plan");
            return nullptr;
        }
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }

    Buffer linear, value, first, adjoint, out;
    if (!linear.get(linear_obj) || !value.get(value_obj) || !first.get(first_obj, !reverse)
            || (reverse && !adjoint.get(adjoint_obj)) || !out.get(out_obj, true)) return nullptr;
    const auto slots = 1 + static_cast<std::size_t>(first_count) + pairs.size();
    if (linear.view.ndim != 3 || linear.view.shape[0] != static_cast<Py_ssize_t>(slots)
            || value.view.ndim != 2 || value.view.shape[0] != linear.view.shape[1]
            || value.view.shape[1] != linear.view.shape[2] || value.view.len == 0
            || !first.has_shape(value) || !out.has_shape(linear)
            || (reverse && !adjoint.has_shape(linear))) {
        PyErr_SetString(PyExc_ValueError, "CPU jet buffers do not match the coordinate derivative plan");
        return nullptr;
    }
    if (out.overlaps(linear) || out.overlaps(value) || out.overlaps(first)
            || (reverse ? out.overlaps(adjoint) : first.overlaps(linear) || first.overlaps(value))) {
        PyErr_SetString(PyExc_ValueError, "CPU jet output buffers must be disjoint from the other buffers");
        return nullptr;
    }
    if (!run<float>('f', linear, value, first, adjoint, out, first_count, pairs, reverse)
            && !run<double>('d', linear, value, first, adjoint, out, first_count, pairs, reverse)) {
        PyErr_SetString(PyExc_TypeError, "CPU jet buffers must have the same native, aligned float32 or float64 type");
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* push_python(PyObject*, PyObject* args) { return apply(args, false); }
PyObject* pull_python(PyObject*, PyObject* args) { return apply(args, true); }

template <class T>
bool run_activation(char format, const Buffer& linear, const std::array<Buffer, 3>& planes, const Buffer& adjoint,
                    const Buffer& out, int first_count, const Pairs& pairs, bool reverse) {
    const auto compatible = [format](const Buffer& buffer) {
        return buffer.has_type(format, sizeof(T), alignof(T));
    };
    if (!compatible(linear) || !compatible(out) || (reverse && !compatible(adjoint))) return false;
    for (const auto& plane : planes) {
        if (plane.view.obj && !compatible(plane)) return false;
    }
    const auto size = static_cast<std::size_t>(planes[0].view.len) / sizeof(T);
    Py_BEGIN_ALLOW_THREADS
    apply_tiled_stencil<T, false>(linear.data<T>(), reverse ? nullptr : planes[0].data<T>(),
                                 (reverse ? planes[0] : planes[1]).data<T>(),
                                 (reverse ? planes[1] : planes[2]).data<T>(),
                                 reverse ? planes[2].data<T>() : nullptr, adjoint.data<T>(), out.data<T>(),
                                 size, first_count, pairs);
    Py_END_ALLOW_THREADS
    return true;
}

PyObject* activation_stencil_python(PyObject*, PyObject* args) {
    PyObject *linear_obj, *planes_obj, *adjoint_obj, *out_obj, *pairs_obj;
    int first_count;
    if (!PyArg_ParseTuple(args, "OOOOiO", &linear_obj, &planes_obj, &adjoint_obj, &out_obj, &first_count,
                          &pairs_obj)) return nullptr;
    const bool reverse = adjoint_obj != Py_None;
    Pairs pairs;
    try {
        if (!read_pairs(pairs_obj, first_count, pairs)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid coordinate derivative plan");
            return nullptr;
        }
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    const int count = pairs.empty() ? 2 : 3;
    if (!PyTuple_Check(planes_obj) || PyTuple_GET_SIZE(planes_obj) != count) {
        PyErr_SetString(PyExc_ValueError, "CPU activation jet needs the derivative planes for its plan");
        return nullptr;
    }
    Buffer linear, adjoint, out;
    std::array<Buffer, 3> planes;
    if (!linear.get(linear_obj) || !out.get(out_obj, true) || (reverse && !adjoint.get(adjoint_obj))) return nullptr;
    for (int i = 0; i < count; ++i) {
        if (!planes[i].get(PyTuple_GET_ITEM(planes_obj, i))) return nullptr;
    }
    const auto& plane = planes[0];
    const auto slots = 1 + static_cast<Py_ssize_t>(first_count) + static_cast<Py_ssize_t>(pairs.size());
    if (linear.view.ndim != 3 || linear.view.shape[0] != slots || plane.view.ndim != 2 || plane.view.len == 0
            || plane.view.shape[0] != linear.view.shape[1] || plane.view.shape[1] != linear.view.shape[2]
            || !planes[1].has_shape(plane) || (count == 3 && !planes[2].has_shape(plane)) || !out.has_shape(linear)
            || (reverse && !adjoint.has_shape(linear))) {
        PyErr_SetString(PyExc_ValueError, "CPU activation jet buffers do not match the derivative plan");
        return nullptr;
    }
    if (out.overlaps(linear) || out.overlaps(plane) || out.overlaps(planes[1])
            || (count == 3 && out.overlaps(planes[2])) || (reverse && out.overlaps(adjoint))) {
        PyErr_SetString(PyExc_ValueError, "CPU activation jet output must be disjoint from the other buffers");
        return nullptr;
    }
    if (!run_activation<float>('f', linear, planes, adjoint, out, first_count, pairs, reverse)
            && !run_activation<double>('d', linear, planes, adjoint, out, first_count, pairs, reverse)) {
        PyErr_SetString(PyExc_TypeError, "CPU activation jet buffers must have the same native, aligned float type");
        return nullptr;
    }
    Py_RETURN_NONE;
}

// Univariate third and fourth spatial derivatives of tanh(z). The reverse
// pass transposes the input jet Jacobian, including the derivative in z0.
template <class T, int Order, bool Reverse>
void univariate(const T* __restrict linear, const T* __restrict value,
                const T* __restrict adjoint, T* __restrict out, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        const T h = value[i];
        const T h2 = h*h;
        const T d1 = T(1) - h2;
        const T d2 = T(-2)*h*d1;
        const T d3 = (T(6)*h2 - T(2))*d1;
        const T z1 = linear[size+i];
        const T z2 = linear[2*size+i];
        const T z3 = linear[3*size+i];
        const T z11 = z1*z1;
        const T d4 = (T(16) - T(24)*h2)*h*d1;
        if constexpr (!Reverse) {
            out[i] = h;
            out[size+i] = d1*z1;
            out[2*size+i] = d1*z2 + d2*z11;
            out[3*size+i] = d1*z3 + T(3)*d2*z1*z2 + d3*z11*z1;
            if constexpr (Order == 4) {
                const T z4 = linear[4*size+i];
                out[4*size+i] = d1*z4 + d2*(T(4)*z1*z3+T(3)*z2*z2) + T(6)*d3*z11*z2 + d4*z11*z11;
            }
        } else {
            const T q1 = adjoint[size+i];
            const T q2 = adjoint[2*size+i];
            const T q3 = adjoint[3*size+i];
            T bar0 = d1*adjoint[i] + d2*z1*q1 + (d2*z2+d3*z11)*q2
                + (d2*z3+T(3)*d3*z1*z2+d4*z11*z1)*q3;
            T bar1 = d1*q1 + T(2)*d2*z1*q2 + T(3)*(d2*z2+d3*z11)*q3;
            T bar2 = d1*q2 + T(3)*d2*z1*q3;
            T bar3 = d1*q3;
            if constexpr (Order == 4) {
                const T z4 = linear[4*size+i];
                const T q4 = adjoint[4*size+i];
                const T d5 = (T(16)+T(120)*h2*(h2-T(1)))*d1;
                bar0 += (d2*z4+d3*(T(4)*z1*z3+T(3)*z2*z2)+T(6)*d4*z11*z2+d5*z11*z11)*q4;
                bar1 += (T(4)*d2*z3+T(12)*d3*z1*z2+T(4)*d4*z11*z1)*q4;
                bar2 += T(6)*(d2*z2+d3*z11)*q4;
                bar3 += T(4)*d2*z1*q4;
                out[4*size+i] = d1*q4;
            }
            out[i] = bar0;
            out[size+i] = bar1;
            out[2*size+i] = bar2;
            out[3*size+i] = bar3;
        }
    }
}

template <class T, bool Reverse>
bool run_univariate(char format, const Buffer& linear, const Buffer& value,
                    const Buffer& adjoint, const Buffer& out) {
    const auto compatible = [format](const Buffer& buffer) {
        return buffer.has_type(format, sizeof(T), alignof(T));
    };
    if (!compatible(linear) || !compatible(value) || !compatible(out) || (Reverse && !compatible(adjoint))) {
        return false;
    }
    const auto size = static_cast<std::size_t>(value.view.len) / sizeof(T);
    Py_BEGIN_ALLOW_THREADS
    if (linear.view.shape[0] == 4) {
        univariate<T, 3, Reverse>(linear.data<T>(), value.data<T>(), adjoint.data<T>(), out.data<T>(), size);
    } else {
        univariate<T, 4, Reverse>(linear.data<T>(), value.data<T>(), adjoint.data<T>(), out.data<T>(), size);
    }
    Py_END_ALLOW_THREADS
    return true;
}

template <bool Reverse>
PyObject* univariate_python(PyObject*, PyObject* args) {
    PyObject *linear_obj, *value_obj, *adjoint_obj, *out_obj;
    if constexpr (Reverse) {
        if (!PyArg_ParseTuple(args, "OOOO", &linear_obj, &value_obj, &adjoint_obj, &out_obj)) return nullptr;
    } else {
        if (!PyArg_ParseTuple(args, "OOO", &linear_obj, &value_obj, &out_obj)) return nullptr;
    }
    Buffer linear, value, adjoint, out;
    if (!linear.get(linear_obj) || !value.get(value_obj) || (Reverse && !adjoint.get(adjoint_obj))
            || !out.get(out_obj, true)) return nullptr;
    if (linear.view.ndim != 3 || (linear.view.shape[0] != 4 && linear.view.shape[0] != 5)
            || value.view.ndim != 2 || value.view.shape[0] != linear.view.shape[1]
            || value.view.shape[1] != linear.view.shape[2] || value.view.len == 0
            || !out.has_shape(linear) || (Reverse && !adjoint.has_shape(linear))) {
        PyErr_SetString(PyExc_ValueError, "CPU univariate jets need matching third- or fourth-order buffers");
        return nullptr;
    }
    if (out.overlaps(linear) || out.overlaps(value) || (Reverse && out.overlaps(adjoint))) {
        PyErr_SetString(PyExc_ValueError, "CPU univariate jet output must be disjoint from all inputs");
        return nullptr;
    }
    if (!run_univariate<float, Reverse>('f', linear, value, adjoint, out)
            && !run_univariate<double, Reverse>('d', linear, value, adjoint, out)) {
        PyErr_SetString(PyExc_TypeError, "CPU jet buffers must have the same native, aligned float32 or float64 type");
        return nullptr;
    }
    Py_RETURN_NONE;
}

// The first affine map of the physical coordinates has constant first derivatives
// and zero higher derivatives. Carry only the weight rows for the first derivatives.
template <class T, int first_count, int... pair_slots>
void push_coordinates(T* __restrict field, const T* __restrict slopes,
                      std::size_t lanes, std::size_t width) {
    constexpr std::array<int, sizeof...(pair_slots)> slots{pair_slots...};
    for (std::size_t row = 0; row < lanes; row += width) {
        for (std::size_t col = 0; col < width; ++col) {
            const auto i = row + col;
            const T value = field[i];
            const T first = T(1) - value * value;
            const T second = T(-2) * value * first;
            for (int k = 0; k < first_count; ++k) {
                field[(k+1)*lanes+i] = first * slopes[k*width+col];
            }
            for (std::size_t k = 0; k < slots.size()/2; ++k) {
                const T left = slopes[slots[2*k]*width+col];
                const T right = slopes[slots[2*k+1]*width+col];
                field[(first_count+1+k)*lanes+i] = second * left * right;
            }
        }
    }
}

template <class T, int first_count, int... pair_slots>
void pull_coordinates(const T* __restrict value, const T* __restrict slopes,
                      const T* __restrict adjoint, T* __restrict primal_bar, T* __restrict slope_bar,
                      std::size_t lanes, std::size_t width) {
    constexpr std::array<int, sizeof...(pair_slots)> slots{pair_slots...};
    std::fill_n(slope_bar, first_count*width, T(0));
    for (std::size_t row = 0; row < lanes; row += width) {
        for (std::size_t col = 0; col < width; ++col) {
            const auto i = row + col;
            const T h = value[i];
            const T first = T(1) - h*h;
            const T second = T(-2)*h*first;
            const T third = (T(6)*h*h - T(2))*first;
            T base = first * adjoint[i];
            std::array<T, first_count> bars;
            for (int k = 0; k < first_count; ++k) {
                const T bar = adjoint[(k+1)*lanes+i];
                bars[k] = first * bar;
                base += second * slopes[k*width+col] * bar;
            }
            for (std::size_t k = 0; k < slots.size()/2; ++k) {
                const auto a = slots[2*k], b = slots[2*k+1];
                const T left = slopes[a*width+col], right = slopes[b*width+col];
                const T bar = adjoint[(first_count+1+k)*lanes+i];
                base += bar * (third * left * right);
                bars[a] += second * right * bar;
                bars[b] += second * left * bar;
            }
            primal_bar[i] = base;
            for (int k = 0; k < first_count; ++k) slope_bar[k*width+col] += bars[k];
        }
    }
}

// Canonical second-order slots for a pair of first derivative axes are xx, xy, yy.
int second_order_mask(const Pairs& pairs) {
    int mask = 0;
    for (const auto& [a, b] : pairs) {
        const int bit = a == b ? 1 << (2*(a-1)) : 2;
        if (a > b || bit <= mask) return -1;
        mask |= bit;
    }
    return mask;
}

template <class Execute>
void coordinate_stencil(int first_count, int mask, Execute execute) {
    using Zero = std::integral_constant<int, 0>;
    using One = std::integral_constant<int, 1>;
    using Two = std::integral_constant<int, 2>;
    if (first_count == 1) {
        if (mask == 0) execute(One{});
        else execute(One{}, Zero{}, Zero{});
        return;
    }
    switch (mask) {
        case 0: execute(Two{}); break;
        case 1: execute(Two{}, Zero{}, Zero{}); break;
        case 2: execute(Two{}, Zero{}, One{}); break;
        case 3: execute(Two{}, Zero{}, Zero{}, Zero{}, One{}); break;
        case 4: execute(Two{}, One{}, One{}); break;
        case 5: execute(Two{}, Zero{}, Zero{}, One{}, One{}); break;
        case 6: execute(Two{}, Zero{}, One{}, One{}, One{}); break;
        case 7: execute(Two{}, Zero{}, Zero{}, Zero{}, One{}, One{}, One{}); break;
    }
}

template <class T>
bool run_coordinates(char format, const Buffer& slopes, const Buffer& field, const Buffer& adjoint,
                     const Buffer& primal, const Buffer& slope_bar, int mask, bool reverse) {
    const auto compatible = [format](const Buffer& buffer) {
        return buffer.has_type(format, sizeof(T), alignof(T));
    };
    if (!compatible(slopes) || !compatible(field)
            || (reverse && (!compatible(adjoint) || !compatible(primal) || !compatible(slope_bar)))) return false;
    const auto width = static_cast<std::size_t>(field.view.shape[2]);
    const auto lanes = static_cast<std::size_t>(field.view.shape[1]) * width;
    const auto execute = [&](auto count, auto... slots) {
        if (reverse) {
            pull_coordinates<T, decltype(count)::value, decltype(slots)::value...>(
                field.data<T>(), slopes.data<T>(), adjoint.data<T>(), primal.data<T>(), slope_bar.data<T>(),
                lanes, width);
        } else {
            push_coordinates<T, decltype(count)::value, decltype(slots)::value...>(
                field.data<T>(), slopes.data<T>(), lanes, width);
        }
    };
    Py_BEGIN_ALLOW_THREADS
    coordinate_stencil(static_cast<int>(slopes.view.shape[0]), mask, execute);
    Py_END_ALLOW_THREADS
    return true;
}

PyObject* apply_coordinates(PyObject* args, bool reverse) {
    PyObject *slopes_obj, *field_obj, *pairs_obj, *adjoint_obj, *primal_obj, *slope_bar_obj;
    if (reverse) {
        if (!PyArg_ParseTuple(args, "OOOOOO", &slopes_obj, &field_obj, &adjoint_obj, &primal_obj,
                              &slope_bar_obj, &pairs_obj)) return nullptr;
    } else if (!PyArg_ParseTuple(args, "OOO", &slopes_obj, &field_obj, &pairs_obj)) {
        return nullptr;
    }
    Buffer slopes, field, adjoint, primal, slope_bar;
    if (!slopes.get(slopes_obj) || !field.get(field_obj, !reverse)
            || (reverse && (!adjoint.get(adjoint_obj) || !primal.get(primal_obj, true)
                            || !slope_bar.get(slope_bar_obj, true)))) return nullptr;

    Pairs pairs;
    try {
        if (slopes.view.ndim != 2 || slopes.view.shape[0] < 1 || slopes.view.shape[0] > 2
                || !read_pairs(pairs_obj, static_cast<int>(slopes.view.shape[0]), pairs)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid affine coordinate derivative plan");
            return nullptr;
        }
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    const int mask = second_order_mask(pairs);
    if (mask < 0) {
        PyErr_SetString(PyExc_ValueError, "coordinate derivative pairs must be unique and ordered");
        return nullptr;
    }
    const auto slots = 1 + slopes.view.shape[0] + static_cast<Py_ssize_t>(pairs.size());
    if (field.view.ndim != 3 || field.view.shape[0] != slots || field.view.shape[1] == 0
            || field.view.shape[2] == 0 || field.view.shape[2] != slopes.view.shape[1]
            || (reverse && (!adjoint.has_shape(field) || primal.view.ndim != 2
                            || primal.view.shape[0] != field.view.shape[1] || primal.view.shape[1] != field.view.shape[2]
                            || !slope_bar.has_shape(slopes)))) {
        PyErr_SetString(PyExc_ValueError, "CPU coordinate jet buffers do not match the derivative plan");
        return nullptr;
    }
    if ((!reverse && field.overlaps(slopes))
            || (reverse && (primal.overlaps(field) || primal.overlaps(slopes) || primal.overlaps(adjoint)
                            || slope_bar.overlaps(field) || slope_bar.overlaps(slopes) || slope_bar.overlaps(adjoint)
                            || primal.overlaps(slope_bar)))) {
        PyErr_SetString(PyExc_ValueError, "CPU coordinate jet output buffers must be disjoint");
        return nullptr;
    }
    if (!run_coordinates<float>('f', slopes, field, adjoint, primal, slope_bar, mask, reverse)
            && !run_coordinates<double>('d', slopes, field, adjoint, primal, slope_bar, mask, reverse)) {
        PyErr_SetString(PyExc_TypeError, "CPU coordinate jet buffers must have the same native, aligned float type");
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* coordinate_push_python(PyObject*, PyObject* args) { return apply_coordinates(args, false); }
PyObject* coordinate_pull_python(PyObject*, PyObject* args) { return apply_coordinates(args, true); }

template <class T, int first_count, int... pair_slots>
void pull_readout(const T* __restrict linear, const T* __restrict value, const T* __restrict first,
                  const T* __restrict adjoint, const T* __restrict weight, T* __restrict out,
                  std::size_t rows, std::size_t width, unsigned active) {
    constexpr auto slots = 1+first_count+sizeof...(pair_slots)/2;
    const auto size = rows*width;
    // Each scalar readout adjoint is shared by all hidden units in its row.
    for (std::size_t row = 0; row < rows; ++row) {
        std::array<T, slots> bars;
        for (std::size_t k = 0; k < slots; ++k) bars[k] = adjoint[k*rows+row];
        for (std::size_t col = 0; col < width; ++col) {
            const auto at = [&](std::size_t k) { return (active & (1u << k)) ? bars[k]*weight[col] : T(0); };
            pull_lane<T, first_count, pair_slots...>(linear, value, first, at, out, size, row*width+col);
        }
    }
}

template <class T>
bool run_readout(char format, const Buffer& linear, const Buffer& value, const Buffer& first,
                 const Buffer& adjoint, const Buffer& weight, const Buffer& out, int first_count,
                 int mask, unsigned active) {
    const auto compatible = [format](const Buffer& buffer) {
        return buffer.has_type(format, sizeof(T), alignof(T));
    };
    if (!compatible(linear) || !compatible(value) || !compatible(first) || !compatible(adjoint)
            || !compatible(weight) || !compatible(out)) return false;
    const auto execute = [&](auto count, auto... slots) {
        pull_readout<T, decltype(count)::value, (decltype(slots)::value+1)...>(
            linear.data<T>(), value.data<T>(), first.data<T>(), adjoint.data<T>(), weight.data<T>(),
            out.data<T>(), value.view.shape[0], value.view.shape[1], active);
    };
    Py_BEGIN_ALLOW_THREADS
    coordinate_stencil(first_count, mask, execute);
    Py_END_ALLOW_THREADS
    return true;
}

PyObject* readout_pull_python(PyObject*, PyObject* args) {
    PyObject *linear_obj, *value_obj, *first_obj, *adjoint_obj, *weight_obj, *out_obj, *pairs_obj;
    int first_count;
    unsigned active;
    if (!PyArg_ParseTuple(args, "OOOOOOiOI", &linear_obj, &value_obj, &first_obj, &adjoint_obj,
                          &weight_obj, &out_obj, &first_count, &pairs_obj, &active)) return nullptr;
    Pairs pairs;
    try {
        if (first_count > 2 || !read_pairs(pairs_obj, first_count, pairs)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid scalar readout derivative plan");
            return nullptr;
        }
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
    const int mask = second_order_mask(pairs);
    if (mask < 0) {
        PyErr_SetString(PyExc_ValueError, "scalar readout derivative pairs must be unique and ordered");
        return nullptr;
    }
    Buffer linear, value, first, adjoint, weight, out;
    if (!linear.get(linear_obj) || !value.get(value_obj) || !first.get(first_obj)
            || !adjoint.get(adjoint_obj) || !weight.get(weight_obj) || !out.get(out_obj, true)) return nullptr;
    const auto slots = 1 + first_count + static_cast<int>(pairs.size());
    if (!active || active >= (1u << slots) || linear.view.ndim != 3 || value.view.ndim != 2
            || linear.view.shape[0] != slots || value.view.shape[0] == 0 || value.view.shape[1] == 0
            || linear.view.shape[1] != value.view.shape[0] || linear.view.shape[2] != value.view.shape[1]
            || !first.has_shape(value) || !out.has_shape(linear)
            || adjoint.view.ndim != 3 || adjoint.view.shape[0] != slots
            || adjoint.view.shape[1] != value.view.shape[0] || adjoint.view.shape[2] != 1
            || weight.view.ndim != 2 || weight.view.shape[0] != value.view.shape[1] || weight.view.shape[1] != 1) {
        PyErr_SetString(PyExc_ValueError, "CPU scalar readout buffers do not match the coordinate derivative plan");
        return nullptr;
    }
    if (out.overlaps(linear) || out.overlaps(value) || out.overlaps(first) || out.overlaps(adjoint)
            || out.overlaps(weight)) {
        PyErr_SetString(PyExc_ValueError, "CPU scalar readout output must be disjoint from the inputs");
        return nullptr;
    }
    if (!run_readout<float>('f', linear, value, first, adjoint, weight, out, first_count, mask, active)
            && !run_readout<double>('d', linear, value, first, adjoint, weight, out, first_count, mask, active)) {
        PyErr_SetString(PyExc_TypeError, "CPU scalar readout buffers must have the same native, aligned float type");
        return nullptr;
    }
    Py_RETURN_NONE;
}

#ifdef NEXDE_GLIBC_VEC
// Use the system vector math ABI for double precision on compatible x86 CPUs.
// Resolve both symbols at runtime so the wheel still works without libmvec.
using Vec4d = double __attribute__((vector_size(32)));
using Unary4d = Vec4d (*)(Vec4d);
struct Trig {
    Unary4d sin, cos;
};

const Trig& vector_trig() {
    static const Trig ops = [] {
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return Trig{};
        void* lib = dlopen("libmvec.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return Trig{};
        return Trig{reinterpret_cast<Unary4d>(dlsym(lib, "_ZGVdN4v_sin")),
                    reinterpret_cast<Unary4d>(dlsym(lib, "_ZGVdN4v_cos"))};
    }();
    return ops;
}

template<bool Sine>
__attribute__((target("avx2,fma")))
void trig64(double* out, const double* x, const int* count) {
    const auto fn = Sine ? vector_trig().sin : vector_trig().cos;
    int i = 0;
    for (; i <= *count-4; i += 4) {
        Vec4d v;
        std::memcpy(&v, x+i, sizeof(v));
        v = fn(v);
        std::memcpy(out+i, &v, sizeof(v));
    }
    for (; i < *count; ++i) out[i] = Sine ? std::sin(x[i]) : std::cos(x[i]);
}
#endif

#if (defined(__APPLE__) && defined(__aarch64__)) || defined(NEXDE_GLIBC_VEC)
template <class T>
bool vector_math(void (*function)(T*, const T*, const int*), char format,
                 const Buffer& input, const Buffer& output) {
    if (!input.has_type(format, sizeof(T), alignof(T))
            || !output.has_type(format, sizeof(T), alignof(T))) return false;
    const T* source = input.data<T>();
    T* target = output.data<T>();
    auto remaining = static_cast<std::size_t>(input.view.len) / sizeof(T);
    constexpr auto max_count = static_cast<std::size_t>(std::numeric_limits<int>::max());
    Py_BEGIN_ALLOW_THREADS
    while (remaining) {
        const int count = static_cast<int>(std::min(remaining, max_count));
        function(target, source, &count);
        source += count;
        target += count;
        remaining -= count;
    }
    Py_END_ALLOW_THREADS
    return true;
}

template <auto Single, auto Double>
PyObject* unary_python(PyObject*, PyObject* args) {
    PyObject *input_obj, *output_obj;
    if (!PyArg_ParseTuple(args, "OO", &input_obj, &output_obj)) return nullptr;
    Buffer input, output;
    if (!input.get(input_obj) || !output.get(output_obj, true)) return nullptr;
    if (!output.has_shape(input)) {
        PyErr_SetString(PyExc_ValueError, "CPU unary buffers must have the same shape");
        return nullptr;
    }
    if (output.overlaps(input)) {
        PyErr_SetString(PyExc_ValueError, "CPU unary buffers must be disjoint");
        return nullptr;
    }
    if constexpr (!std::is_same_v<decltype(Single), std::nullptr_t>) {
        if (vector_math(Single, 'f', input, output)) Py_RETURN_NONE;
    }
    if (!vector_math(Double, 'd', input, output)) {
        PyErr_SetString(PyExc_TypeError, std::is_same_v<decltype(Single), std::nullptr_t>
            ? "CPU unary buffers must have the same native, aligned float64 type"
            : "CPU unary buffers must have the same native, aligned float32 or float64 type");
        return nullptr;
    }
    Py_RETURN_NONE;
}
#endif

// Normalize each contiguous feature row. Batch the exponential across rows so
// Accelerate can vectorize even for narrow field heads.
template <class T>
void softmax_rows(const T* input, T* output, std::size_t size, std::size_t width) {
    for (std::size_t i = 0; i < size; i += width) {
        const T high = *std::max_element(input+i, input+i+width);
        for (std::size_t j = 0; j < width; ++j) output[i+j] = input[i+j]-high;
    }
#if defined(__APPLE__) && defined(__aarch64__)
    std::array<T, 2048> tmp;
    for (std::size_t i = 0; i < size; i += tmp.size()) {
        const int count = static_cast<int>(std::min(size-i, tmp.size()));
        if constexpr (std::is_same_v<T, double>) vvexp(tmp.data(), output+i, &count);
        else vvexpf(tmp.data(), output+i, &count);
        std::copy_n(tmp.data(), count, output+i);
    }
#else
    for (std::size_t i = 0; i < size; ++i) output[i] = std::exp(output[i]);
#endif
    for (std::size_t i = 0; i < size; i += width) {
        T total = 0;
        for (std::size_t j = 0; j < width; ++j) total += output[i+j];
        const T scale = T(1)/total;
        for (std::size_t j = 0; j < width; ++j) output[i+j] *= scale;
    }
}

template <class T>
void softmax_gradient(const T* p, const T* g, T* output, std::size_t size, std::size_t width) {
    for (std::size_t i = 0; i < size; i += width) {
        T dot = 0;
        for (std::size_t j = 0; j < width; ++j) dot += p[i+j]*g[i+j];
        for (std::size_t j = 0; j < width; ++j) output[i+j] = p[i+j]*(g[i+j]-dot);
    }
}

template<class T>
void run_softmax(Buffer& input, Buffer& output, Buffer& adjoint, std::size_t width) {
    const auto size = input.view.len/sizeof(T);
    Py_BEGIN_ALLOW_THREADS
    if (adjoint.view.obj) {
        softmax_gradient(input.data<T>(), adjoint.data<T>(), output.data<T>(), size, width);
    } else {
        softmax_rows(input.data<T>(), output.data<T>(), size, width);
    }
    Py_END_ALLOW_THREADS
}

PyObject* softmax_python(PyObject*, PyObject* args) {
    PyObject *x, *y, *g = nullptr;
    if (!PyArg_ParseTuple(args, "OO|O", &x, &y, &g)) return nullptr;
    Buffer input, output, adjoint;
    if (!input.get(x) || !output.get(y, true) || (g && !adjoint.get(g))) return nullptr;
    if (!input.has_shape(output) || input.view.ndim < 1 || input.view.len <= 0 || input.overlaps(output)
            || (g && (!adjoint.has_shape(input) || adjoint.overlaps(output)))) {
        PyErr_SetString(PyExc_ValueError, "softmax needs matching nonempty, disjoint buffers");
        return nullptr;
    }
    const auto width = static_cast<std::size_t>(input.view.shape[input.view.ndim-1]);
    auto match = [&](char code, std::size_t size, std::size_t align) {
        return input.has_type(code, size, align) && output.has_type(code, size, align)
            && (!g || adjoint.has_type(code, size, align));
    };
    if (match('d', sizeof(double), alignof(double))) {
        run_softmax<double>(input, output, adjoint, width);
    } else if (match('f', sizeof(float), alignof(float))) {
        run_softmax<float>(input, output, adjoint, width);
    } else {
        PyErr_SetString(PyExc_TypeError, "softmax needs matching float32 or float64 arrays");
        return nullptr;
    }
    Py_RETURN_NONE;
}

inline std::int32_t read_int32_index(const char* data, Py_ssize_t index) {
    // A signed C long on Windows can have the same width as int without aliasing int.
    std::int32_t value;
    std::memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

template <class T>
bool scatter_rows(const Buffer& input, const Buffer& groups, const Buffer& output) {
    const auto rows = input.view.shape[0];
    const auto destinations = output.view.shape[0];
    const auto width = input.view.len / input.view.itemsize / rows;
    const T* __restrict values = input.data<T>();
    const auto* __restrict indices = groups.data<char>();
    T* __restrict result = output.data<T>();
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    std::fill(result, result + destinations * width, T(0));
    for (Py_ssize_t row = 0; row < rows; ++row) {
        const auto destination = read_int32_index(indices, row);
        if (destination < 0 || destination >= destinations) {
            valid = false;
            break;
        }
        auto* target = result + destination * width;
        auto* source = values + row * width;
        for (Py_ssize_t j = 0; j < width; ++j) target[j] += source[j];
    }
    Py_END_ALLOW_THREADS
    return valid;
}

PyObject* scatter_rows_python(PyObject*, PyObject* args) {
    PyObject *input_obj, *groups_obj, *output_obj;
    if (!PyArg_ParseTuple(args, "OOO", &input_obj, &groups_obj, &output_obj)) return nullptr;
    Buffer input, groups, output;
    if (!input.get(input_obj) || !groups.get(groups_obj) || !output.get(output_obj, true)) return nullptr;
    if (input.view.ndim < 1 || output.view.ndim != input.view.ndim || groups.view.ndim != 1 ||
        input.view.len < 1 || input.view.shape[0] != groups.view.shape[0] || output.view.len < 1 ||
        output.overlaps(input) || output.overlaps(groups)) {
        PyErr_SetString(PyExc_ValueError, "scatter needs nonempty, disjoint row buffers and one index per input row");
        return nullptr;
    }
    for (int d = 1; d < input.view.ndim; ++d) {
        if (input.view.shape[d] != output.view.shape[d]) {
            PyErr_SetString(PyExc_ValueError, "scatter input and output row shapes must agree");
            return nullptr;
        }
    }
    const bool f32 = input.has_type('f', sizeof(float), alignof(float))
                  && output.has_type('f', sizeof(float), alignof(float));
    const bool f64 = input.has_type('d', sizeof(double), alignof(double))
                  && output.has_type('d', sizeof(double), alignof(double));
    if (!(f32 || f64) || !groups.has_int32_indices()) {
        PyErr_SetString(PyExc_TypeError, "scatter needs float32 or float64 values and int32 indices");
        return nullptr;
    }
    if (!(f32 ? scatter_rows<float>(input, groups, output) : scatter_rows<double>(input, groups, output))) {
        PyErr_SetString(PyExc_ValueError, "scatter destination is outside the output rows");
        return nullptr;
    }
    Py_RETURN_NONE;
}

template <bool Transpose, class T>
bool edge_endpoints(const Buffer& vertices, const Buffer& edges, const Buffer& send, const Buffer& receive) {
    const auto vertex_count = vertices.view.shape[0];
    const auto edge_count = edges.view.shape[0];
    const auto width = edges.view.shape[1];
    auto* vertex_data = vertices.data<T>();
    auto* edge_data = edges.data<T>();
    const auto* first = send.data<char>();
    const auto* second = receive.data<char>();
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    if constexpr (Transpose) std::fill(vertex_data, vertex_data + vertex_count*2*width, T(0));
    for (Py_ssize_t edge = 0; edge < edge_count; ++edge) {
        const auto src = static_cast<Py_ssize_t>(read_int32_index(first, edge));
        const auto dst = static_cast<Py_ssize_t>(read_int32_index(second, edge));
        if (src < 0 || src >= vertex_count || dst < 0 || dst >= vertex_count) {
            valid = false;
            break;
        }
        auto* left = vertex_data + src*2*width;
        auto* right = vertex_data + (dst*2+1)*width;
        auto* message = edge_data + edge*width;
        for (Py_ssize_t i = 0; i < width; ++i) {
            if constexpr (Transpose) {
                left[i] += message[i];
                right[i] += message[i];
            } else {
                message[i] = (message[i] + left[i]) + right[i];
            }
        }
    }
    Py_END_ALLOW_THREADS
    return valid;
}

template <bool Transpose>
PyObject* edge_endpoints_python(PyObject*, PyObject* args) {
    PyObject *vertex_obj, *edge_obj, *send_obj, *receive_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &vertex_obj, &edge_obj, &send_obj, &receive_obj)) return nullptr;
    Buffer vertices, edges, send, receive;
    if (!vertices.get(vertex_obj, Transpose) || !edges.get(edge_obj, !Transpose) ||
        !send.get(send_obj) || !receive.get(receive_obj)) return nullptr;
    const Buffer& output = Transpose ? vertices : edges;
    const Buffer& input = Transpose ? edges : vertices;
    if (vertices.view.ndim != 2 || edges.view.ndim != 2 || send.view.ndim != 1 || receive.view.ndim != 1 ||
        vertices.view.len < 1 || edges.view.len < 1 ||
        vertices.view.shape[1] % 2 || vertices.view.shape[1]/2 != edges.view.shape[1] ||
        edges.view.shape[0] != send.view.shape[0] || !send.has_shape(receive) ||
        output.overlaps(input) || output.overlaps(send) || output.overlaps(receive)) {
        PyErr_SetString(PyExc_ValueError, "edge endpoints need disjoint buffers of matching graph row shapes");
        return nullptr;
    }
    const bool f32 = input.has_type('f', sizeof(float), alignof(float))
                  && output.has_type('f', sizeof(float), alignof(float));
    const bool f64 = input.has_type('d', sizeof(double), alignof(double))
                  && output.has_type('d', sizeof(double), alignof(double));
    if (!(f32 || f64) || !send.has_int32_indices() || !receive.has_int32_indices()) {
        PyErr_SetString(PyExc_TypeError, "edge endpoints need float32 or float64 values and int32 indices");
        return nullptr;
    }
    const bool valid = f32 ? edge_endpoints<Transpose, float>(vertices, edges, send, receive)
                           : edge_endpoints<Transpose, double>(vertices, edges, send, receive);
    if (!valid) {
        PyErr_SetString(PyExc_ValueError, "edge endpoint is outside the vertex rows");
        return nullptr;
    }
    Py_RETURN_NONE;
}

template <class T>
void scale_tanh_gradient(const Buffer& activation, const Buffer& adjoint, const Buffer& output) {
    const auto count = activation.view.len / sizeof(T);
    const auto* __restrict value = activation.data<T>();
    const auto* __restrict incoming = adjoint.data<T>();
    auto* __restrict result = output.data<T>();
    Py_BEGIN_ALLOW_THREADS
    for (std::size_t i = 0; i < count; ++i) result[i] = incoming[i] * (T(1) - value[i]*value[i]);
    Py_END_ALLOW_THREADS
}

PyObject* scale_tanh_gradient_python(PyObject*, PyObject* args) {
    PyObject *activation_obj, *adjoint_obj, *output_obj;
    if (!PyArg_ParseTuple(args, "OOO", &activation_obj, &adjoint_obj, &output_obj)) return nullptr;
    Buffer activation, adjoint, output;
    if (!activation.get(activation_obj) || !adjoint.get(adjoint_obj) || !output.get(output_obj, true)) return nullptr;
    if (!output.has_shape(activation) || !output.has_shape(adjoint) ||
        output.overlaps(activation) || output.overlaps(adjoint)) {
        PyErr_SetString(PyExc_ValueError, "activation pullback needs matching row shapes and a disjoint result");
        return nullptr;
    }
    const auto matches = [&](char kind, std::size_t bytes, std::size_t alignment) {
        return activation.has_type(kind, bytes, alignment) && adjoint.has_type(kind, bytes, alignment)
            && output.has_type(kind, bytes, alignment);
    };
    if (matches('f', sizeof(float), alignof(float))) {
        scale_tanh_gradient<float>(activation, adjoint, output);
    } else if (matches('d', sizeof(double), alignof(double))) {
        scale_tanh_gradient<double>(activation, adjoint, output);
    } else {
        PyErr_SetString(PyExc_TypeError, "activation pullback uses a common float32 or float64 type");
        return nullptr;
    }
    Py_RETURN_NONE;
}

template <bool Reverse, class T>
bool mesh_stencil(const Buffer& input, const Buffer& weights, const Buffer& offsets,
                  const Buffer& neighbors, const Buffer& output, const Buffer& scratch) {
    const auto vertices = input.view.shape[Reverse ? 1 : 0];
    const auto features = input.view.shape[Reverse ? 2 : 1];
    const auto keys = weights.view.shape[1];
    const auto size = vertices * features;
    const auto* __restrict source = input.data<T>();
    const auto* __restrict coefficients = weights.data<T>();
    const auto* split = offsets.data<char>();
    const auto* column = neighbors.data<char>();
    auto* __restrict result = output.data<T>();
    auto* __restrict outgoing = scratch.data<T>();
    const auto edges = neighbors.view.shape[0];
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    if constexpr (Reverse) {
        std::fill(result, result + size, T(0));
        std::fill(outgoing, outgoing + size, T(0));
    } else {
        std::copy(source, source + size, result);
        std::fill(result + size, result + (keys + 1) * size, T(0));
    }
    for (Py_ssize_t vertex = 0; vertex < vertices && valid; ++vertex) {
        const auto row = vertex * features;
        const auto start = read_int32_index(split, vertex);
        const auto end = read_int32_index(split, vertex + 1);
        if (start < 0 || end < start || end > edges || (!vertex && start != 0)
                || (vertex + 1 == vertices && end != edges)) {
            valid = false;
            break;
        }
        for (auto edge = start; edge < end; ++edge) {
            const auto index = read_int32_index(column, edge);
            if (index < 0 || index >= vertices) {
                valid = false;
                break;
            }
            const auto neighbor = static_cast<Py_ssize_t>(index) * features;
            const auto* row_weights = coefficients + edge * keys;
            if constexpr (Reverse) {
                for (Py_ssize_t feature = 0; feature < features; ++feature) {
                    T product = 0;
                    for (Py_ssize_t key = 0; key < keys; ++key) {
                        product += row_weights[key] * source[(key + 1) * size + row + feature];
                    }
                    outgoing[row + feature] += product;
                    result[neighbor + feature] += product;
                }
            } else {
                for (Py_ssize_t key = 0; key < keys; ++key) {
                    auto* derivative = result + (key + 1) * size + row;
                    for (Py_ssize_t feature = 0; feature < features; ++feature) {
                        derivative[feature] += row_weights[key] * (source[neighbor + feature] - source[row + feature]);
                    }
                }
            }
        }
    }
    if constexpr (Reverse) {
        for (Py_ssize_t i = 0; i < size; ++i) result[i] = (source[i] + result[i]) - outgoing[i];
    }
    Py_END_ALLOW_THREADS
    return valid;
}

template <bool Reverse>
PyObject* mesh_stencil_python(PyObject*, PyObject* args) {
    PyObject *input_obj, *weights_obj, *offsets_obj, *neighbors_obj, *output_obj, *scratch_obj;
    if (!PyArg_ParseTuple(args, Reverse ? "OOOOOO" : "OOOOO", &input_obj, &weights_obj, &offsets_obj,
                          &neighbors_obj, &output_obj, &scratch_obj)) return nullptr;
    Buffer input, weights, offsets, neighbors, output, scratch;
    if (!input.get(input_obj) || !weights.get(weights_obj) || !offsets.get(offsets_obj)
            || !neighbors.get(neighbors_obj) || !output.get(output_obj, true)) return nullptr;
    if constexpr (Reverse) {
        if (!scratch.get(scratch_obj, true)) return nullptr;
    }
    const auto& jets = Reverse ? input : output;
    const auto& field = Reverse ? output : input;
    const auto aliases_inputs = [&](const Buffer& destination) {
        return destination.overlaps(input) || destination.overlaps(weights)
               || destination.overlaps(offsets) || destination.overlaps(neighbors);
    };
    if (jets.view.ndim != 3 || field.view.ndim != 2 || weights.view.ndim != 2
            || offsets.view.ndim != 1 || neighbors.view.ndim != 1
            || field.view.len < 1 || weights.view.len < 1
            || jets.view.shape[0] - 1 != weights.view.shape[1]
            || jets.view.shape[1] != field.view.shape[0] || jets.view.shape[2] != field.view.shape[1]
            || offsets.view.shape[0] - 1 != field.view.shape[0] || weights.view.shape[0] != neighbors.view.shape[0]
            || aliases_inputs(output)
            || (Reverse && (!scratch.has_shape(output) || aliases_inputs(scratch) || scratch.overlaps(output)))) {
        PyErr_SetString(PyExc_ValueError, "mesh stencil needs matching disjoint field, derivative, and index buffers");
        return nullptr;
    }
    const auto matching = [&](char format, std::size_t size, std::size_t alignment) {
        return input.has_type(format, size, alignment) && output.has_type(format, size, alignment)
               && weights.has_type(format, size, alignment)
               && (!Reverse || scratch.has_type(format, size, alignment));
    };
    const bool f32 = matching('f', sizeof(float), alignof(float));
    const bool f64 = matching('d', sizeof(double), alignof(double));
    if ((!f32 && !f64) || !offsets.has_int32_indices() || !neighbors.has_int32_indices()) {
        PyErr_SetString(PyExc_TypeError, "mesh stencil needs common float32 or float64 values and int32 indices");
        return nullptr;
    }
    const bool valid = f32 ? mesh_stencil<Reverse, float>(input, weights, offsets, neighbors, output, scratch)
                           : mesh_stencil<Reverse, double>(input, weights, offsets, neighbors, output, scratch);
    if (!valid) {
        PyErr_SetString(PyExc_ValueError, "mesh stencil contains an invalid row offset or vertex index");
        return nullptr;
    }
    Py_RETURN_NONE;
}

template <class T>
bool run_erf(char format, const Buffer& input, const Buffer& output) {
    if (!input.has_type(format, sizeof(T), alignof(T))
            || !output.has_type(format, sizeof(T), alignof(T))) return false;
    const auto size = static_cast<std::size_t>(input.view.len) / sizeof(T);
    const auto* source = input.data<T>();
    auto* result = output.data<T>();
    Py_BEGIN_ALLOW_THREADS
    for (std::size_t i = 0; i < size; ++i) result[i] = std::erf(source[i]);
    Py_END_ALLOW_THREADS
    return true;
}

PyObject* erf_python(PyObject*, PyObject* args) {
    PyObject *input_obj, *output_obj;
    if (!PyArg_ParseTuple(args, "OO", &input_obj, &output_obj)) return nullptr;
    Buffer input, output;
    if (!input.get(input_obj) || !output.get(output_obj, true)) return nullptr;
    if (!input.has_shape(output) || input.overlaps(output)) {
        PyErr_SetString(PyExc_ValueError, "erf needs matching disjoint input and output buffers");
        return nullptr;
    }
    if (!run_erf<float>('f', input, output) && !run_erf<double>('d', input, output)) {
        PyErr_SetString(PyExc_TypeError, "erf needs matching float32 or float64 buffers");
        return nullptr;
    }
    Py_RETURN_NONE;
}

#ifdef NEXDE_APPLE_GEMM
PyObject* apple_gemm_python(PyObject*, PyObject* args) {
    PyObject *left_obj, *right_obj, *output_obj;
    if (!PyArg_ParseTuple(args, "OOO", &left_obj, &right_obj, &output_obj)) return nullptr;
    Buffer left, right, output;
    if (!left.get(left_obj, false, PyBUF_ANY_CONTIGUOUS)
            || !right.get(right_obj, false, PyBUF_ANY_CONTIGUOUS)
            || !output.get(output_obj, true)) return nullptr;
    if (left.view.ndim != 2 || right.view.ndim != 2 || output.view.ndim != 2
            || left.view.shape[1] != right.view.shape[0]
            || left.view.shape[0] != output.view.shape[0] || right.view.shape[1] != output.view.shape[1]
            || output.overlaps(left) || output.overlaps(right)) {
        PyErr_SetString(PyExc_ValueError, "Apple GEMM needs compatible matrices and a disjoint output");
        return nullptr;
    }
    const auto m = output.view.shape[0], n = output.view.shape[1], k = left.view.shape[1];
    constexpr auto limit = std::numeric_limits<int>::max();
    if (std::min({m, n, k}) <= 0 || std::max({m, n, k}) > limit) {
        PyErr_SetString(PyExc_ValueError, "Apple GEMM dimensions must be positive int32 values");
        return nullptr;
    }
    const bool f32 = left.has_type('f', sizeof(float), alignof(float))
        && right.has_type('f', sizeof(float), alignof(float)) && output.has_type('f', sizeof(float), alignof(float));
    const bool f64 = left.has_type('d', sizeof(double), alignof(double))
        && right.has_type('d', sizeof(double), alignof(double)) && output.has_type('d', sizeof(double), alignof(double));
    if (!f32 && !f64) {
        PyErr_SetString(PyExc_TypeError, "Apple GEMM needs matching float32 or float64 buffers");
        return nullptr;
    }
    const bool transpose_left = !PyBuffer_IsContiguous(&left.view, 'C');
    const bool transpose_right = !PyBuffer_IsContiguous(&right.view, 'C');
    const auto trans_a = transpose_left ? CblasTrans : CblasNoTrans;
    const auto trans_b = transpose_right ? CblasTrans : CblasNoTrans;
    const int lda = transpose_left ? m : k, ldb = transpose_right ? k : n;
    if (__builtin_available(macOS 13.3, *)) {
        Py_BEGIN_ALLOW_THREADS
        if (f32) {
            cblas_sgemm(CblasRowMajor, trans_a, trans_b, m, n, k, 1.f, left.data<float>(), lda,
                        right.data<float>(), ldb, 0.f, output.data<float>(), n);
        } else {
            cblas_dgemm(CblasRowMajor, trans_a, trans_b, m, n, k, 1., left.data<double>(), lda,
                        right.data<double>(), ldb, 0., output.data<double>(), n);
        }
        Py_END_ALLOW_THREADS
        Py_RETURN_NONE;
    }
    PyErr_SetString(PyExc_RuntimeError, "Apple GEMM requires macOS 13.3 or newer");
    return nullptr;
}

PyMethodDef apple_gemm_methods[] = {
    {"apple_gemm", apple_gemm_python, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
#endif

#include "_native_linux.hpp"
#include "_native.hpp"
#include "_lbfgs.hpp"
#include "_native_tensor.hpp"

PyMethodDef methods[] = {
    {"lbfgs_direction", native::direction_python, METH_VARARGS, nullptr},
    {"tensor_plan", native::tensor::compile_python, METH_VARARGS, nullptr},
    {"tensor_run", native::tensor::run_python, METH_VARARGS, nullptr},
    {"scratch", native::scratch_python, METH_NOARGS, nullptr},
    {"execute", native::execute_python, METH_VARARGS, nullptr},
    {"push", push_python, METH_VARARGS, nullptr},
    {"pull", pull_python, METH_VARARGS, nullptr},
    {"activation_stencil", activation_stencil_python, METH_VARARGS, nullptr},
    {"readout_pull", readout_pull_python, METH_VARARGS, nullptr},
    {"coordinate_push", coordinate_push_python, METH_VARARGS, nullptr},
    {"coordinate_pull", coordinate_pull_python, METH_VARARGS, nullptr},
    {"univariate_push", univariate_python<false>, METH_VARARGS, nullptr},
    {"univariate_pull", univariate_python<true>, METH_VARARGS, nullptr},
    {"scatter_rows", scatter_rows_python, METH_VARARGS, nullptr},
    {"add_edge_endpoints", edge_endpoints_python<false>, METH_VARARGS, nullptr},
    {"sum_edge_endpoints", edge_endpoints_python<true>, METH_VARARGS, nullptr},
    {"scale_tanh_gradient", scale_tanh_gradient_python, METH_VARARGS, nullptr},
    {"mesh_stencil_forward", mesh_stencil_python<false>, METH_VARARGS, nullptr},
    {"mesh_stencil_pullback", mesh_stencil_python<true>, METH_VARARGS, nullptr},
    {"erf", erf_python, METH_VARARGS, nullptr},
    {"softmax", softmax_python, METH_VARARGS, nullptr},
#if defined(__APPLE__) && defined(__aarch64__)
    {"tanh", unary_python<vvtanhf, vvtanh>, METH_VARARGS, nullptr},
    {"sin", unary_python<vvsinf, vvsin>, METH_VARARGS, nullptr},
    {"cos", unary_python<vvcosf, vvcos>, METH_VARARGS, nullptr},
    {"sinh", unary_python<vvsinhf, vvsinh>, METH_VARARGS, nullptr},
    {"cosh", unary_python<vvcoshf, vvcosh>, METH_VARARGS, nullptr},
    {"arctan", unary_python<vvatanf, vvatan>, METH_VARARGS, nullptr},
    {"expm1", unary_python<vvexpm1f, vvexpm1>, METH_VARARGS, nullptr},
    {"exp", unary_python<vvexpf, vvexp>, METH_VARARGS, nullptr},
#endif
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_cpu_jets", nullptr, -1, methods};

}  // namespace

PyMODINIT_FUNC PyInit__cpu_jets() {
    PyObject* result = PyModule_Create(&module);
#ifdef NEXDE_GLIBC_VEC
    static PyMethodDef trig_methods[] = {
        {"sin64", unary_python<nullptr, trig64<true>>, METH_VARARGS, nullptr},
        {"cos64", unary_python<nullptr, trig64<false>>, METH_VARARGS, nullptr},
        {nullptr, nullptr, 0, nullptr}
    };
    if (result && vector_trig().sin && vector_trig().cos && PyModule_AddFunctions(result, trig_methods) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
#endif
#ifdef NEXDE_APPLE_GEMM
    if (__builtin_available(macOS 13.3, *)) {
        if (result && PyModule_AddFunctions(result, apple_gemm_methods) < 0) {
            Py_DECREF(result);
            return nullptr;
        }
    }
#endif
    return result;
}
