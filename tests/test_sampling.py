import json
from pathlib import Path
import runpy
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (Chebyshev, Ellipsoid, Hammersley, Sobol, capabilities, example, problem_schema,
                   sample_points, solver_1d, validate_problem)


def test_hammersley_strata_and_irregular_slice():
    points = sample_points([(0., 1.), (0., 1.)], 64, generator=Hammersley(), seed=9).points
    np.testing.assert_array_equal(np.sort((64*points[:, 0]).astype(int)), np.arange(64))
    assert np.unique(points[:, 1]).size == len(points)
    assert not np.array_equal(points, sample_points([(0., 1.)]*2, 64, generator="hammersley", seed=8).points)
    ellipsoid = Ellipsoid([0, 0, 0], [1, 2, 3])
    options = {"count": 25, "seed": 18, "fixed": {1: .3}}
    a = sample_points(ellipsoid, generator="hammersley", **options).points
    b = sample_points(ellipsoid, generator={"type": "hammersley"}, **options).points
    np.testing.assert_array_equal(a, b)
    assert np.all(a[:, 1] == .3) and ellipsoid.contains(a).all()
    with pytest.raises(ValueError, match="Hammersley samples interiors or coordinate slices"):
        sample_points(ellipsoid, 10, boundary=True, generator="hammersley")


def test_sobol_prefix_balance_and_seed():
    pytest.importorskip("scipy.stats.qmc")
    bounds = [(0., 1.), (-2., 2.)]
    options = {"generator": Sobol(), "seed": 66, "fixed": {1: .25}}
    a = sample_points(bounds, 16, **options).points
    b = sample_points(bounds, 13, **options).points
    np.testing.assert_array_equal(a[:13], b)
    np.testing.assert_array_equal(np.sort((a[:, 0]*16).astype(int)), np.arange(16))
    assert np.all(a[:, 1] == .25)
    ball = Ellipsoid([0, 0], [1, 1])
    c = sample_points(ball, 51, generator="sobol", seed=12).points
    np.testing.assert_array_equal(c, sample_points(ball, 51, generator={"type": "sobol"}, seed=12).points)
    assert ball.contains(c).all()


def test_sobol_missing_optional_dependency_reports_install_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    with pytest.raises(RuntimeError, match=r"Install nexde\[qmc\]"):
        sample_points([(0., 1.)], 4, generator="sobol")


def test_chebyshev_nodes_fixed_axes_and_inferred_counts():
    bounds = [(-1., 1.), (1., 3.)]
    interior = sample_points(bounds, generator=Chebyshev(3), fixed={1: 1.5}).points
    np.testing.assert_allclose(interior[:, 0], [-np.sqrt(3.)/2, 0., np.sqrt(3.)/2], atol=1e-15)
    assert np.all(interior[:, 1] == 1.5)
    closed = sample_points(bounds, generator={"type": "chebyshev", "shape": [3, 1], "endpoints": True}).points
    np.testing.assert_allclose(closed, [[-1., 2.], [0., 2.], [1., 2.]], atol=1e-15)
    with pytest.raises(ValueError, match="cover 2 unfixed axes"):
        sample_points(bounds, generator=Chebyshev(3))
    with pytest.raises(ValueError, match="coordinate slice"):
        sample_points(bounds, generator=Chebyshev((3, 2)), boundary=True)


@pytest.mark.parametrize("generator", ["hammersley", "sobol"])
def test_new_generators_fit_poisson_against_an_independent_field(generator):
    if generator == "sobol":
        pytest.importorskip("scipy.stats.qmc")
    file = Path(__file__).resolve().parents[1] / "examples" / "collocation_generators.py"
    result = runpy.run_path(str(file))["fit"](generator)
    assert result["max_absolute_error"] < 1e-5
    assert result["report"]["validation"]["sample_counts"]["interior"] == {"train": 128, "validation": 99}


@pytest.mark.parametrize("generator", ["hammersley", "sobol"])
def test_new_generators_reproduce_adaptive_resume(generator, tmp_path):
    if generator == "sobol":
        pytest.importorskip("scipy.stats.qmc")
    problem = solver_1d((0, 1), "D(u,x)-1", hard_constraints={"u": {"factor": "x"}},
                        train_generator=generator, validation_generator=Chebyshev(9),
                        training={"hidden": [6], "interior": 16, "adaptive_every": 3})
    first = problem.fit(6, seed=41)
    path = tmp_path / "partial.npz"
    first.save(path)
    restarted = problem.fit(6, seed=41, resume=path)
    full = problem.fit(12, seed=41)
    assert restarted.report["iterations"] == full.report["iterations"] == 12
    np.testing.assert_array_equal(restarted([[.1], [.8]]), full([[.1], [.8]]))


def test_cli_selects_new_sampling_methods():
    assert {"hammersley", "sobol", "chebyshev"} <= set(capabilities()["generators"])
    problem = example("coupled-heat")
    problem["train_generator"] = "hammersley"
    problem["validation_generator"] = {"type": "chebyshev", "shape": [27, 25]}
    Draft202012Validator(problem_schema()).validate(problem)
    assert validate_problem(problem)["status"] == "valid"
    request = {"problem": problem, "points": [{"x": .5, "t": .5}]}
    solved = subprocess.run([sys.executable, "-m", "nexde", "fit-predict", "-"],
                            input=json.dumps(request), text=True, capture_output=True, timeout=30, check=True)
    result = json.loads(solved.stdout)
    assert result["report"]["validation"]["target_met"]
    np.testing.assert_allclose(result["values"], [[.4872, .1193]], atol=.003)
