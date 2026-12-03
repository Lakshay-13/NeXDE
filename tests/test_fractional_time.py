"""Verify a time-dependent fractional PDE against a manufactured solution."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from nexde import device_info


EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[1]/"examples"/"fractional_time.py"))


def test_fractional_stencil_preserves_each_time_slice():
    cloud = np.array([[.1, -.64], [.4, .07], [.91, .52]])
    grid, _, _ = EXAMPLE["fractional_equation"](cloud)
    np.testing.assert_array_equal(grid.points[:len(cloud)], cloud)
    radial = grid.points[len(cloud):, 0].reshape(grid.weights.shape)
    np.testing.assert_array_equal(radial, np.broadcast_to(cloud[:, 0:1], grid.weights.shape))


@pytest.mark.parametrize("device", ["cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"])
def test_space_time_fractional_example(device):
    dtype = "float64" if device == "cpu" else "float32"
    if not device_info(device, dtype=dtype)["available"]:
        pytest.skip(f"{device} unavailable")
    report = EXAMPLE["fit_fractional_time"](device, dtype)
    assert report["device"] == device and report["dtype"] == dtype
    assert report["field_relative_l2"] < .015
    assert report["initial_max_absolute"] < 2e-7
    assert report["residual_rms"] < .05
