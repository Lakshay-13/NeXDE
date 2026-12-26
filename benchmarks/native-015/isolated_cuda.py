"""Repeat only the compiled PyTorch CUDA panel with a separate empty cache per process."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import panel

original = panel.worker


def isolated(*args):
    with TemporaryDirectory() as directory:
        env = {name: str(Path(directory)/name) for name in
               ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")}
        with patch.dict(os.environ, env):
            return original(*args)


if __name__ == "__main__":
    import sys
    if sys.argv[1] != "cuda-default":
        raise ValueError("expected the compiled CUDA panel")
    with patch.object(panel, "worker", isolated):
        panel.main()
