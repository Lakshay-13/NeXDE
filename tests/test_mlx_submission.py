"""Check intermediate MLX training graphs and public checkpoint semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

from nexde import MLP, Term, Trainer, coordinate, device_info, field, sin
from nexde.backend import Backend


def test_mlx_synchronizes_the_selected_devices_default_stream():
    device, stream = object(), object()
    synchronized = []

    def default_stream(selected):
        assert selected is device
        return stream

    def synchronize(selected):
        assert selected is stream
        synchronized.append(selected)

    backend = SimpleNamespace(kind="mlx", mlx_device=device,
                              xp=SimpleNamespace(default_stream=default_stream, synchronize=synchronize))
    Backend.synchronize(backend)
    assert synchronized == [stream]


@pytest.mark.parametrize("device", ["metal", "cuda-mlx"])
def test_mlx_queued_fit_and_resume_agree_with_synchronous_updates(device, monkeypatch, tmp_path):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    model = MLP((1, 12, 1), device=device, seed=17)
    mx = model.backend.xp
    if not hasattr(mx, "async_eval"):
        pytest.skip("MLX does not expose asynchronous evaluation")
    x, u = coordinate(0), field()
    points = np.linspace(.02, .98, 64)[:, None]
    terms = [Term(points, u.d(0, 0) + np.pi**2*sin(np.pi*x)), Term([[0.], [1.]], u, weight=5)]
    actual = Trainer(model, terms)
    submit = mx.async_eval
    submissions = []

    def spy(*arrays):
        submissions.append(len(arrays))
        submit(*arrays)

    monkeypatch.setattr(mx, "async_eval", spy)
    actual.step(report=False)
    assert not submissions
    actual.fit(17, record_every=17)
    assert submissions == [3, 3]
    checkpoint = tmp_path / "adam.npz"
    actual.save(checkpoint)
    resumed = Trainer.load(checkpoint, terms, device=device)
    after = resumed.fit(31, record_every=19)
    assert len(submissions) > 2

    monkeypatch.setattr(mx, "async_eval", None)
    expected = Trainer(MLP((1, 12, 1), device=device, seed=17), terms)
    expected.step(report=False)
    expected.fit(17, record_every=17)
    assert expected.fit(31, record_every=19) == after
    assert resumed.iteration == expected.iteration == 49
    for actual_block, expected_block in zip(resumed.model.host_parameters(), expected.model.host_parameters()):
        np.testing.assert_array_equal(actual_block, expected_block)
    for actual_block, expected_block in zip((*resumed.m, *resumed.v), (*expected.m, *expected.v)):
        np.testing.assert_array_equal(resumed.backend.host(actual_block), expected.backend.host(expected_block))
