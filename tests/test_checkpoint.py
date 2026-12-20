"""File publication and recovery on volumes without hard links."""

from concurrent.futures import ThreadPoolExecutor
import errno
import os
from threading import Barrier

import numpy as np
import pytest

from nexde import Trainer, example, load_model, solve
from nexde._checkpoint import write_new


@pytest.fixture
def no_links(monkeypatch):
    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "hard links unavailable")

    monkeypatch.setattr(os, "link", unsupported)


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs"])
def test_save_without_hard_links_preserves_state_and_resumes(no_links, tmp_path, optimizer):
    spec = example("inverse")
    options = {"optimizer": optimizer}
    if optimizer == "lbfgs":
        options["line_search"] = "strong-wolfe"
    first = solve(spec, steps=5, **options)
    path = tmp_path / "fit.npz"
    first.save(path)
    points = [[.2], [.7]]
    np.testing.assert_array_equal(load_model(path).predict(points), first(points))
    restored = Trainer.load(path, first.trainer.terms)
    saved_spec, weights, state = first.trainer._checkpoint_contents()
    loaded_spec, loaded_weights, loaded_state = restored._checkpoint_contents()
    assert loaded_spec == saved_spec
    for actual, expected in zip(loaded_weights, weights, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert state and loaded_state.keys() == state.keys()
    for name in state:
        np.testing.assert_array_equal(loaded_state[name], state[name])

    # Independent float64 fits can differ by a few ulps after further updates.
    resumed = solve(spec, steps=5, **options, resume=path)
    full = solve(spec, steps=10, **options)
    assert resumed.report["iterations"] == 10
    assert resumed.model.coefficients == pytest.approx(full.model.coefficients, rel=1e-12, abs=1e-12)
    for actual, expected in zip(resumed.model.host_parameters(), full.model.host_parameters(), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(resumed(points), full(points), rtol=1e-12, atol=1e-12)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        resumed.save(path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_repeats_without_hard_links_save_report_and_each_seed(no_links, tmp_path):
    spec = example("inverse")
    folder = tmp_path / "batch"
    options = {"seeds": [17, 4], "workers": 1}
    solve(spec, **options, steps=3).save(folder)
    assert sorted(p.name for p in folder.iterdir()) == ["repeat.json", "seed-17.npz", "seed-4.npz"]
    resumed = solve(spec, **options, steps=2, resume=folder)
    full = solve(spec, **options, steps=5)
    np.testing.assert_array_equal(resumed([[.5]]), full([[.5]]))


def test_simultaneous_saves_without_hard_links_preserve_one_writer(no_links, tmp_path):
    barrier = Barrier(2)
    path = tmp_path / "result"

    def save(data):
        def write(file):
            file.write(data)
            barrier.wait(timeout=5)

        try:
            write_new(path, write)
        except FileExistsError:
            return None
        return data

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, (b"first", b"second")))
    assert results.count(None) == 1
    assert path.read_bytes() == next(value for value in results if value is not None)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="Windows rename is already exclusive")
def test_failed_publication_leaves_no_empty_file(no_links, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_new(tmp_path / "result", lambda file: file.write(b"complete"))
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="Windows rename is already exclusive")
def test_unrelated_link_errors_are_propagated(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError, match="I/O error"):
        write_new(tmp_path / "result", lambda file: file.write(b"complete"))
    assert not list(tmp_path.iterdir())
