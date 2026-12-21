"""Array runtimes for the solver's own derivative and optimization code."""

from contextlib import contextmanager, nullcontext
import os
import shlex
import sys
from typing import TypedDict

import numpy as np

from .jets import cpu_acceleration_available


DEVICE_CHOICES = "cpu, cpu-xla, metal, mps, cuda[:index], cuda-mlx[:index], or cuda-xla[:index]"
COMPILE_CHOICES = "Compilation is available through cpu-xla, metal, cuda, cuda-mlx, and cuda-xla"
_FLOAT32_ONLY = ("metal", "mps", "cuda-mlx")
_CUDA_VENDOR_GEMM_OPTIONS = {"xla_gpu_enable_triton_gemm": False}
_CUDA_CAPTURED_ADAM_OPTIONS = {
    **_CUDA_VENDOR_GEMM_OPTIONS,
    "xla_gpu_enable_command_buffer": "FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,CONDITIONAL,WHILE",
}


def _xla_flags(env=None):
    env = os.environ if env is None else env
    flags = {}
    for flag in shlex.split(env.get("XLA_FLAGS", "")):
        name, _, value = flag.partition("=")
        flags[name] = value.casefold()
    return flags


def _configure_cuda_xla_allocator(env):
    explicit = ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR",
                "XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR")
    if env.keys().isdisjoint(explicit) and "--xla_gpu_memory_fraction_policy" not in _xla_flags(env):
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _cuda_xla_combines_affines(device):
    if device.partition(":")[0] != "cuda-xla":
        return False
    flags = _xla_flags()
    deterministic = flags.get("--xla_gpu_deterministic_ops", "false") in ("", "true", "1")
    return not deterministic and flags.get("--xla_gpu_autotune_level") != "0"


class DeviceInfo(TypedDict):
    device: str
    dtype: str
    supported_dtypes: tuple[str, ...]
    available: bool
    runtime: str | None
    native_derivatives: str | None
    message: str | None


def normalize_device(device):
    if not isinstance(device, str):
        raise ValueError("device must be a string")
    name = device.lower()
    family, separator, index = name.partition(":")
    if not separator and family in ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"):
        return name
    if family in ("cuda", "cuda-mlx", "cuda-xla") and index.isascii() and index.isdigit():
        return f"{family}:{int(index)}"
    raise ValueError(f"device must be {DEVICE_CHOICES}")


def check_precision(device, dtype):
    if dtype == "float64":
        if device in ("metal", "mps"):
            raise ValueError("Apple Metal requires float32")
        if device.partition(":")[0] == "cuda-mlx":
            raise ValueError("cuda-mlx requires float32. Use device='cuda' or 'cuda-xla' for float64.")


def _configuration(device, dtype):
    device = normalize_device(device)
    if dtype is None:
        dtype = "float64" if device in ("cpu", "cpu-xla") else "float32"
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    check_precision(device, dtype)
    return device, dtype


def device_info(device: str = "cpu", *, dtype: str | None = None) -> DeviceInfo:
    """Check a single runtime and precision without allocating a model or training."""
    device, dtype = _configuration(device, dtype)
    family = device.partition(":")[0]
    report = DeviceInfo(
        device=device, dtype=dtype,
        supported_dtypes=("float32",) if family in _FLOAT32_ONLY else ("float32", "float64"),
        available=False, runtime=None, native_derivatives=None, message=None,
    )
    try:
        backend = Backend(device, dtype)
    except (RuntimeError, OSError, ValueError) as error:
        # The device name and dtype are valid. The runtime could not open them.
        report["message"] = str(error)
    else:
        report["available"] = True
        report["runtime"] = backend.kind
        report["native_derivatives"] = ("cpu" if backend.kind == "numpy" and cpu_acceleration_available()
                                        else backend.gpu_kernel)
    return report


class Backend:
    """Use NumPy, XLA, MLX, or PyTorch array primitives on the requested device."""

    def __init__(self, device="cpu", dtype=None, *, torch_cpu=False):
        self.device, self.dtype_name = _configuration(device, dtype)
        family, _, index = self.device.partition(":")
        if family.startswith("cuda"):
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if visible is not None and visible.strip() in ("", "-1"):
                raise RuntimeError("CUDA_VISIBLE_DEVICES hides all NVIDIA devices")
        self.gpu_kernel = None
        self._cuda_vendor_gemm = False
        if self.device == "cpu" and not torch_cpu:
            self.xp = np
            self.kind = "numpy"
        elif family in ("cpu-xla", "cuda-xla"):
            platform = "cpu" if family == "cpu-xla" else "cuda"
            hint = ("Install nexde[xla] to compile CPU training" if platform == "cpu" else
                    "Install nexde[xla-cuda12] or a compatible JAX CUDA build on NVIDIA Linux")
            try:
                import jax
                import jax.numpy as jnp
            except ImportError as error:
                raise RuntimeError(hint) from error
            if platform == "cuda" or sys.platform == "linux":
                # CPU discovery can initialize the CUDA client on Linux.
                _configure_cuda_xla_allocator(os.environ)
            try:
                devices = jax.devices(platform)
            except RuntimeError as error:
                raise RuntimeError(f"JAX cannot access {platform.upper()}. {hint}") from error
            ordinal = int(index or 0)
            if ordinal >= len(devices):
                raise ValueError(f"JAX {platform.upper()} device {ordinal} does not exist")
            self.xp = jnp
            self.kind = "jax"
            self.jax = jax
            self.jax_device = devices[ordinal]
            self.pending = ()
            if platform == "cuda" and self.dtype_name == "float32":
                # This policy was verified on Blackwell compute capability 12.0.
                explicit = {"--xla_gpu_enable_triton_gemm", "--xla_gpu_enable_command_buffer",
                            "--xla_gpu_autotune_level", "--xla_gpu_deterministic_ops", "--xla_gpu_enable_cublaslt",
                            "--xla_gpu_exclude_nondeterministic_ops"}
                self._cuda_vendor_gemm = (getattr(self.jax_device, "compute_capability", None) == "12.0"
                                          and not explicit.intersection(_xla_flags()))
        elif family in ("metal", "cuda-mlx"):
            hint = ("Install nexde[metal] on Apple silicon" if family == "metal" else
                    "Install nexde[cuda12] or nexde[cuda13] on a supported NVIDIA Linux host")
            try:
                import mlx.core as mx
            except ImportError as error:
                raise RuntimeError(f"{hint}. {error}") from error
            if family == "metal":
                if not mx.metal.is_available():
                    raise RuntimeError("MLX cannot access an Apple Metal device")
                self.mlx_device = mx.gpu
                self.gpu_kernel = "metal" if hasattr(mx.fast, "metal_kernel") else None
            else:
                if not hasattr(mx, "cuda") or not mx.cuda.is_available():
                    raise RuntimeError(f"MLX cannot access an NVIDIA CUDA device. {hint}")
                ordinal = int(index or 0)
                if ordinal >= mx.device_count(mx.gpu):
                    raise ValueError(f"CUDA device {ordinal} does not exist")
                if not hasattr(mx.fast, "cuda_kernel"):
                    raise RuntimeError(f"MLX build does not provide native CUDA kernels. {hint}")
                self.mlx_device = mx.Device(mx.gpu, ordinal)
                self.gpu_kernel = "cuda"
            self.xp = mx
            self.kind = "mlx"
            self._mlx_config = getattr(getattr(mx, "config", None), "scoped_update", None)
        else:
            try:
                import torch
            except ImportError as error:
                raise RuntimeError("Install a PyTorch build for the requested GPU") from error
            if self.device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("PyTorch cannot access an Apple MPS device")
            if self.device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
                raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK to require Metal execution")
            if family == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("PyTorch cannot access an NVIDIA CUDA device")
                if index and int(index) >= torch.cuda.device_count():
                    raise ValueError(f"CUDA device {index} does not exist")
            self.xp = torch
            self.kind = "torch"
        self.dtype = getattr(self.xp, self.dtype_name)

    def array(self, value):
        if self.kind == "numpy":
            return np.asarray(value, dtype=self.dtype)
        if self.kind == "torch":
            if isinstance(value, self.xp.Tensor):
                return value.detach().to(device=self.device, dtype=self.dtype)
            if isinstance(value, np.ndarray) and not value.flags.writeable:
                value = value.copy()
            return self.xp.as_tensor(value, device=self.device, dtype=self.dtype)
        if self.kind == "jax":
            return self.xp.asarray(value, dtype=self.dtype)
        if isinstance(value, self.xp.array):
            return value.astype(self.dtype)
        return self.xp.array(value, dtype=self.dtype)

    def host(self, value):
        if self.kind == "torch":
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def evaluate(self, *arrays):
        if self.kind == "mlx":
            self.xp.eval(*arrays)
        elif self.kind == "jax":
            self.pending = arrays

    @contextmanager
    def _jax_scope(self):
        enable_x64 = getattr(self.jax, "enable_x64", None)
        if enable_x64 is None:
            from jax.experimental import enable_x64
        precision = self.jax.default_matmul_precision("highest") if self.device.startswith("cuda-xla") else nullcontext()
        with self.jax.default_device(self.jax_device), enable_x64(self.dtype_name == "float64"), precision:
            yield

    @contextmanager
    def _mlx_scope(self):
        # Keep the caller's MLX settings while using full float32 for solver operations.
        config = self._mlx_config
        precision = config(MLX_ENABLE_TF32=0) if config is not None else nullcontext()
        with self.xp.stream(self.mlx_device), precision:
            yield

    def scope(self):
        if self.kind == "mlx":
            return self._mlx_scope()
        if self.kind == "jax":
            return self._jax_scope()
        return nullcontext()

    def synchronize(self):
        if self.kind == "mlx":
            self.xp.synchronize(self.xp.default_stream(self.mlx_device))
        elif self.kind == "jax":
            self.jax.block_until_ready(self.pending)
        elif self.device == "mps":
            self.xp.mps.synchronize()
        elif self.device.startswith("cuda"):
            self.xp.cuda.synchronize(self.device)

    def compile(self, function, enabled, *, compiler_options=None):
        if not enabled:
            return function
        if self.kind == "mlx":
            return self.xp.compile(function)
        if self.kind == "jax":
            return (self.jax.jit(function, compiler_options=compiler_options) if compiler_options
                    else self.jax.jit(function))
        if self.device.startswith("cuda"):
            def fit_graph(*args, **kwargs):
                return function(*args, **kwargs)

            # Dynamo caches guards per code object. Each fixed collocation graph owns its cache.
            fit_graph.__code__ = fit_graph.__code__.replace()
            return self.xp.compile(fit_graph, fullgraph=True, dynamic=False)
        raise ValueError(COMPILE_CHOICES)
