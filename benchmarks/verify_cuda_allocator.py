"""Measure one CUDA process after CPU XLA initializes the runtime."""

import json
import os
import subprocess

from nexde import MLP, __version__, device_info


def _gpu_memory(selected):
    output = subprocess.check_output([
        "nvidia-smi", f"--id={selected}", "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    rows = (line.split(", ", 1) for line in output.splitlines())
    return sum(int(mib) for pid, mib in rows if int(pid) == os.getpid())


def main():
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selected.startswith("GPU-") or "," in selected:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to one authorized GPU UUID")
    key = "XLA_PYTHON_CLIENT_PREALLOCATE"
    before = os.environ.get(key)
    if not device_info("cpu-xla")["available"]:
        raise RuntimeError("CPU XLA is required for the initialization probe")
    cpu_policy = os.environ.get(key)
    after_cpu = _gpu_memory(selected)
    model = MLP((1, 4, 1), device="cuda-xla", seed=5)
    if model.backend.jax_device.platform != "gpu":
        raise RuntimeError("prediction must run on an NVIDIA GPU")
    predictions = model.predict([[.2], [.4]])
    print(json.dumps({"version": __version__, "before_cpu_xla": before, "after_cpu_xla": cpu_policy,
                      "after_cuda_xla": os.environ.get(key), "gpu_memory_mib_after_cpu_probe": after_cpu,
                      "gpu_memory_mib_after_small_prediction": _gpu_memory(selected),
                      "predictions": predictions.tolist()}, allow_nan=False))


if __name__ == "__main__":
    main()
