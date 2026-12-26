"""Rebuild portable residual PTX using an existing CUDA 12.4 NVRTC library."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_cuda_activations import NVRTC


if __name__ == "__main__":
    source = (HERE / "residual.cu").read_text()
    kernel = NVRTC(Path(sys.argv[1])).compile(source, "nexde_residual", extra_options=(b"--fmad=false",))
    if b".version 8.4" not in kernel or b".target sm_75" not in kernel:
        raise RuntimeError("expected CUDA NVRTC 12.4 and target compute_75")
    (HERE.parents[1] / "src/nexde/data/cuda_jets/nexde_residual.ptx").write_bytes(kernel)
