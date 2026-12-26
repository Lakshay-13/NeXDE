"""Check if shared SciPy CUDA-XLA endpoints agree with fixed compiler settings."""
import os
import sys
from unittest.mock import patch

import panel

FLAGS = "--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"


if __name__ == "__main__":
    # matched.py installs this CPU-only flag at import time.
    existing = os.environ.get("XLA_FLAGS", "")
    if sys.argv[1] != "cuda-lbfgs" or existing not in ("", "--xla_cpu_multi_thread_eigen=false"):
        raise ValueError("requires cuda-lbfgs without custom compiler settings")
    os.environ["XLA_FLAGS"] = (existing + " " + FLAGS).strip()
    with patch.object(panel, "jobs", lambda scope: panel.WORK[2:4]), \
            patch.object(panel, "arms", lambda scope, n: ["base", "candidate"]):
        panel.main()
