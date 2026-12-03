// Experimental CUDA primitive for the NeXDE damped readout benchmark.
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/variant.h>
#include "mlx/backend/cuda/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;
namespace nb = nanobind;

namespace {
template <typename Status>
void check(Status status, const char* operation) {
  if (static_cast<int>(status) != 0) {
    throw std::runtime_error(std::string(operation) + " failed (" +
                             std::to_string(static_cast<int>(status)) + ")");
  }
}

struct Handles {
  cusolverDnHandle_t solver = nullptr;
  cublasHandle_t blas = nullptr;

  Handles() {
    check(cusolverDnCreate(&solver), "cusolverDnCreate");
    auto status = cublasCreate(&blas);
    if (status != CUBLAS_STATUS_SUCCESS) {
      cusolverDnDestroy(solver);
      check(status, "cublasCreate");
    }
  }

  ~Handles() {
    cublasDestroy(blas);
    cusolverDnDestroy(solver);
  }

  Handles(const Handles&) = delete;
  Handles& operator=(const Handles&) = delete;
};

Handles& get_handles(int ordinal) {
  thread_local std::unordered_map<int, std::unique_ptr<Handles>> handles;
  auto& entry = handles[ordinal];
  if (!entry) {
    entry = std::make_unique<Handles>();
  }
  return *entry;
}

class CudaAugmentedQR : public mx::Primitive {
 public:
  using Primitive::Primitive;

  const char* name() const override { return "CudaAugmentedQR"; }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("CUDA readout QR requires a GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    const auto& input = inputs[0];
    const auto& rhs = inputs[1];
    auto& result = outputs[0];
    auto& info = outputs[1];
    auto& encoder = mx::cu::get_command_encoder(stream());
    auto& device = encoder.device();
    device.make_current();

    int cols = input.shape(0), rows = input.shape(1);
    mx::array factor(mx::allocator::malloc(input.nbytes()), input.shape(), mx::float32);
    mx::array tau(mx::allocator::malloc(cols * sizeof(float)), {cols}, mx::float32);
    result.set_data(mx::allocator::malloc(result.nbytes()));
    info.set_data(mx::allocator::malloc(info.nbytes()));

    auto* a = mx::gpu_ptr<float>(factor);
    auto* b = mx::gpu_ptr<float>(result);
    auto* h = mx::gpu_ptr<float>(tau);
    auto* status = mx::gpu_ptr<int>(info);
    auto& handles = get_handles(device.cuda_device());
    auto cuda_stream = static_cast<cudaStream_t>(encoder.stream());
    check(cusolverDnSetStream(handles.solver, cuda_stream), "cusolverDnSetStream");
    check(cublasSetStream(handles.blas, cuda_stream), "cublasSetStream");

    int qr_size = 0, apply_size = 0;
    check(cusolverDnSgeqrf_bufferSize(handles.solver, rows, cols, a, rows, &qr_size),
          "cusolverDnSgeqrf_bufferSize");
    check(cusolverDnSormqr_bufferSize(handles.solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T,
                                     rows, 1, cols, a, rows, h, b, rows, &apply_size),
          "cusolverDnSormqr_bufferSize");
    int space = std::max(qr_size, apply_size);
    mx::array work(mx::allocator::malloc(space * sizeof(float)), {space}, mx::float32);
    auto* workspace = mx::gpu_ptr<float>(work);

    // Flush the producer graph before enqueuing the vendor calls on its stream.
    // Legacy CUDA graph child nodes reject captures containing these copies.
    encoder.commit();
    check(cudaMemcpyAsync(a, mx::gpu_ptr<float>(input), input.nbytes(),
                          cudaMemcpyDefault, cuda_stream), "copy matrix");
    check(cudaMemcpyAsync(b, mx::gpu_ptr<float>(rhs), rhs.nbytes(),
                          cudaMemcpyDefault, cuda_stream), "copy right-hand side");
    check(cusolverDnSgeqrf(handles.solver, rows, cols, a, rows, h,
                          workspace, space, status), "cusolverDnSgeqrf");
    check(cusolverDnSormqr(handles.solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, rows, 1,
                          cols, a, rows, h, b, rows, workspace, space, status + 1),
          "cusolverDnSormqr");
    check(cublasStrsv(handles.blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                      CUBLAS_DIAG_NON_UNIT, cols, a, rows, b, 1), "cublasStrsv");
    check(cudaStreamSynchronize(cuda_stream), "complete CUDA readout QR");
  }
};

std::pair<mx::array, mx::array> solve(const mx::array& transposed, const mx::array& rhs,
                                     mx::StreamOrDevice stream) {
  auto target = mx::to_stream(stream);
  if (target.device.type != mx::Device::gpu || transposed.ndim() != 2 ||
      rhs.ndim() != 1 || transposed.shape(1) != rhs.size() ||
      transposed.shape(0) == 0 || transposed.shape(0) > transposed.shape(1) ||
      transposed.dtype() != mx::float32 || rhs.dtype() != mx::float32) {
    throw std::invalid_argument("CUDA readout QR expects a tall float32 system on a GPU");
  }
  auto outputs = mx::array::make_arrays(
      {rhs.shape(), {2}}, {mx::float32, mx::int32},
      std::make_shared<CudaAugmentedQR>(target),
      {mx::contiguous(transposed, false, target), mx::contiguous(rhs, false, target)});
  return {outputs[0], outputs[1]};
}
}  // namespace

NB_MODULE(nexde_cuda_qr_trial, module) {
  using namespace nb::literals;
  module.def("solve", &solve, "transposed"_a, "rhs"_a, "stream"_a = nb::none());
}
