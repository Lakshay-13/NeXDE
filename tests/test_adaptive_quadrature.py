"""Exercise adaptive weighted residuals through public solver and tool entry points."""

import math

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (AdaptiveQuadrature, CSG, Ellipsoid, Extrusion, GaussLegendre, device_info, example, field,
                   fit_and_predict, fit_predict_schema, problem_schema, sample_points, select, solve, validate_problem)


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_cubature_finds_localized_field_on_each_available_device(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    fit = solve(example("cubature"), device=device)
    assert fit.report["device"] == device
    assert fit.report["validation"]["target_met"]
    term = fit.trainer.terms[0]
    result = fit.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert result["target_met"] and result["cells"] > 1
    assert result["points"] == len(term.points) <= 1400
    assert sum(term.sample_weights) == pytest.approx(1.)
    # Integral of the squared projection error. This uses a different rule
    # and a grid not used in training or by the error estimator.
    coords, weights = np.polynomial.legendre.leggauss(45)
    points = np.stack(np.meshgrid(*[(coords + 1)/2]*2, indexing="ij"), axis=-1).reshape(-1, 2)
    gaussian = np.exp(-150*np.square(points - [.31, .68]).sum(axis=1))
    residual = fit.predict(points)[:, 0] - gaussian
    reference = float((np.outer(weights, weights).ravel()/4) @ (residual*residual))
    assert result["mean_squared_residual"][0] == pytest.approx(reference, rel=.001)
    assert fit.report["final_training_loss"] == pytest.approx(reference, rel=.001)


def test_cubature_checkpoint_preserves_weights_partition_and_last_report(tmp_path):
    case = example("cubature")
    full = solve(case)
    part = solve(case, steps=25)
    save = tmp_path/"quadrature.npz"
    part.save(save)
    resumed = solve(case, resume=save, steps=25)
    points = np.random.default_rng(927).uniform(size=(27, 2))
    np.testing.assert_array_equal(full.predict(points), resumed.predict(points))
    np.testing.assert_array_equal(full.trainer.terms[0].points, resumed.trainer.terms[0].points)
    np.testing.assert_array_equal(full.trainer.terms[0].sample_weights, resumed.trainer.terms[0].sample_weights)
    assert resumed.report["adaptation"]["quadrature"] == full.report["adaptation"]["quadrature"]
    after = solve(case, resume=save, steps=1)
    assert after.report["adaptation"]["quadrature"]["last_refresh"]["iteration"] == 20
    with np.load(save, allow_pickle=False) as archive:
        payload = dict(archive)
    payload["sample_weights_0"][0] *= 2
    corrupt = tmp_path/"corrupt-weights.npz"
    np.savez(corrupt, **payload)
    with pytest.raises(ValueError, match="checkpoint objective differs"):
        solve(case, resume=corrupt, steps=1)


def test_cubature_initial_partition_detects_peak_between_parent_nodes():
    center, rate = .37, 850.
    scale = math.sqrt(rate)
    area = .5*math.sqrt(math.pi/rate)*(math.erf(scale*(1-center)) + math.erf(scale*center))
    moment = center*area + (math.exp(-rate*center**2) - math.exp(-rate*(1-center)**2))/(2*rate)
    slope = 12*(moment - .5*area)
    case = {"version": 1, "coordinates": {"x": [0, 1]}, "equations": "u-exp(-850*(x-.37)**2)",
            "reference": f"{area}+({slope})*(x-.5)",
            "train_generator": {"type": "gauss_legendre", "shape": [5]},
            "training": {"hidden": [], "optimizer": "lbfgs", "steps": 50, "adaptive_every": 10,
                         "adaptive_quadrature": {"max_points": 300}, "accuracy_target": .008}}
    Draft202012Validator(problem_schema()).validate(case)
    points = np.random.default_rng(1119).uniform(size=(179, 1))
    expected = area + slope*(points-.5)
    result = fit_and_predict(case, points)
    quad = result["report"]["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert quad["initial_cells"] == 4 and quad["cells"] > 4 and quad["target_met"]
    assert np.linalg.norm(np.array(result["values"])-expected) / np.linalg.norm(expected) < .008
    legacy = solve(case, adaptive_quadrature=AdaptiveQuadrature(max_points=300, min_cells=1))
    assert not legacy.report["validation"]["target_met"]


def test_cubature_budget_exhaustion_is_reported_and_json_schemas_agree():
    case = example("cubature")
    Draft202012Validator(problem_schema()).validate(case)
    config = case["training"]["adaptive_quadrature"]
    config.update(max_points=25, rtol=0., atol=1e-15)
    request = {"problem": case, "points": [{"x": .23, "y": .64}]}
    Draft202012Validator(fit_predict_schema()).validate(request)
    assert validate_problem(case)["adaptive_quadrature"]["max_points"] == 25
    answer = fit_and_predict(**request)
    region = answer["report"]["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert region["points"] == 25 and region["cells"] == 1
    assert region["target_met"] is False and math.isfinite(region["estimated_absolute_error"][0])
    case["training"].pop("adaptive_every")
    assert not Draft202012Validator(problem_schema()).is_valid(case)
    with pytest.raises(ValueError, match="requires adaptive_every"):
        validate_problem(case)


def test_adaptive_quadrature_validates_geometry_budget_loss_and_pointwise_equations():
    case = example("cubature")
    polygon = {"type": "polygon", "vertices": [[0, 0], [1, 0], [0, 1]]}
    with pytest.raises(ValueError, match="adaptive quadrature .*requires a box, ellipsoid"):
        validate_problem({**case, "geometry": polygon})
    with pytest.raises(ValueError, match="at least 25 points"):
        solve(case, adaptive_quadrature=AdaptiveQuadrature(max_points=20))
    with pytest.raises(ValueError, match="at least 50 points"):
        solve(case, adaptive_quadrature=AdaptiveQuadrature(max_points=25, min_cells=2))
    with pytest.raises(ValueError, match="an mse equation loss"):
        solve(case, loss="huber")
    with pytest.raises(ValueError, match="pointwise equations"):
        validate_problem({**case, "equations": select(field(), 0, 2)})
    with pytest.raises(ValueError, match="scalar constants"):
        validate_problem({**case, "equations": field() - [2., 1.]})


@pytest.mark.parametrize("dimensions", [2, 3, 4])
def test_mapped_gauss_weights_match_independent_shell_moments(dimensions):
    center = np.arange(dimensions) * .25 - .4
    radii = np.linspace(.4, 1.2, dimensions)
    inner = .55
    shell = CSG(Ellipsoid(center, radii), Ellipsoid(center, inner*radii), "difference")
    rule = GaussLegendre((16,) * dimensions)
    sample = sample_points(shell, generator=rule)
    assert shell.contains(sample.points).all()
    assert sample.weights.sum() == pytest.approx(1.)
    np.testing.assert_allclose(sample.weights @ sample.points, center, atol=1e-11)
    second = (1 - inner**(dimensions+2)) / ((dimensions+2)*(1 - inner**dimensions))
    np.testing.assert_allclose(sample.weights @ np.square(sample.points - center), radii*radii*second,
                               rtol=1e-11)


def test_mapped_gauss_allows_time_slices_and_validates_curved_slices():
    ellipse = Ellipsoid([.2, -.1], [.5, .75])
    domain = Extrusion(ellipse, (2, 0), [(-1, 1), (0, 2), (-1, 1)])
    sample = sample_points(domain, generator=GaussLegendre((9, 15)), fixed={1: .7})
    assert domain.contains(sample.points).all()
    np.testing.assert_array_equal(sample.points[:, 1], np.full(len(sample.points), .7))
    np.testing.assert_allclose(sample.weights @ sample.points, [-.1, .7, .2], atol=2e-12)
    with pytest.raises(ValueError, match="fix only box axes"):
        sample_points(domain, generator=GaussLegendre((7, 9)), fixed={2: .2})


def test_adaptive_cubature_normalizes_three_dimensional_volume():
    from nexde._quadrature_geometry import _quadrature_mapping
    from nexde.adaptive_quadrature import _refine_box

    center, radii = np.array([.2, -.5, 1.]), np.array([.9, .7, .5])
    region = Ellipsoid(center, radii)
    mapping = _quadrature_mapping(region)

    def integrand(points):
        x = (points[:, 0] - center[0]) / radii[0]
        return np.column_stack((np.ones(len(x)), x**4))

    rule = AdaptiveQuadrature(order=3, rtol=.002, max_points=10_000)
    batch, report = _refine_box(region.bounds, integrand, rule, mapping)
    assert region.contains(batch.points).all()
    assert report["target_met"]
    assert report["mean_squared_residual"] == pytest.approx([1., 3./35], rel=.0005)
    weighted = (batch.weights / batch.weights.sum()) @ integrand(batch.points)
    np.testing.assert_allclose(weighted, report["mean_squared_residual"], atol=1e-13, rtol=0.)


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_curved_cubature_poisson_public_example(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    case = example("ellipsoid-poisson")
    Draft202012Validator(problem_schema()).validate(case)
    fit = solve(case, device=device)
    assert fit.report["device"] == device
    assert fit.report["validation"]["target_met"]
    assert fit.report["final_training_loss"] < 2e-7
    result = fit.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert result["target_met"] and result["geometry"]["type"] == "ellipsoid"
    assert result["points"] <= 600
    angles = np.linspace(0, 2*np.pi, 79, endpoint=False)
    boundary = np.column_stack((1.25*np.cos(angles), .75*np.sin(angles)))
    np.testing.assert_allclose(fit.predict(boundary), 0., atol=8e-7)


def test_curved_cubature_shell_projection_matches_physical_loss_and_resume(tmp_path):
    inner = .45
    shell = {"type": "difference", "left": {"type": "ball", "center": [0, 0], "radius": 1.},
             "right": {"type": "ball", "center": [0, 0], "radius": inner}}
    coordinates = {"x": [-1, 1], "y": [-1, 1]}
    generator = {"type": "gauss_legendre", "shape": [6, 12]}
    # The normalized squared radius is uniform on [inner**2, 1] in two dimensions.
    mean = (1 + inner**2 + inner**4) / 3
    moment = (1 - inner**10) / (5*(1 - inner**2))
    case = {"version": 1, "coordinates": coordinates, "geometry": shell,
            "equations": "u-.3*x-(x*x+y*y)**2", "reference": f"{mean}+.3*x",
            "train_generator": generator, "validation_generator": generator,
            "training": {"hidden": [], "optimizer": "lbfgs", "steps": 20, "adaptive_every": 5,
                         "seed": 481, "accuracy_target": 3e-5,
                         "adaptive_quadrature": {"max_points": 1800, "rtol": 1e-5}}}
    full = solve(case)
    report = full.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert report["target_met"] and report["geometry"]["type"] == "ellipsoidal_shell"
    assert report["cells"] > 4 and report["points"] <= 1800
    assert full.report["validation"]["target_met"]
    assert full.report["final_training_loss"] == pytest.approx(moment - mean**2, rel=2e-5)
    assert report["mean_squared_residual"] == pytest.approx([moment - mean**2], rel=2e-5)
    part = solve(case, steps=12)
    checkpoint = tmp_path / "shell.npz"
    part.save(checkpoint)
    resumed = solve(case, resume=checkpoint, steps=8)
    np.testing.assert_array_equal(full.model.host_parameters()[0], resumed.model.host_parameters()[0])
    np.testing.assert_array_equal(full.trainer.terms[0].points, resumed.trainer.terms[0].points)
    np.testing.assert_array_equal(full.trainer.terms[0].sample_weights, resumed.trainer.terms[0].sample_weights)
    assert full.report["adaptation"] == resumed.report["adaptation"]


@pytest.mark.parametrize("direction", ("radial", "azimuth"))
def test_curved_cubature_refines_an_anisotropic_shell_peak(direction):
    inner = .45
    shell = {"type": "difference", "left": {"type": "ball", "center": [0, 0], "radius": 1.},
             "right": {"type": "ball", "center": [0, 0], "radius": inner}}
    if direction == "radial":
        center, rate = .64, 1700.
        forcing = f"exp(-{rate}*(x*x+y*y-{center})**2)"

        def radial_moment(power):
            scale = math.sqrt(power*rate)
            return math.sqrt(math.pi)*(math.erf(scale*(1-center)) -
                                       math.erf(scale*(inner**2-center))) / (2*scale*(1-inner**2))

        mean, square = radial_moment(1), radial_moment(2)
    else:
        forcing = "(y*y/(x*x+y*y))**16"
        mean, square = math.comb(32, 16)/2**32, math.comb(64, 32)/2**64
    limit = 600 if direction == "radial" else 900
    fit = solve({"version": 1, "coordinates": {"x": [-1, 1], "y": [-1, 1]}, "geometry": shell,
                 "equations": f"u-{forcing}",
                 "train_generator": {"type": "gauss_legendre", "shape": [7, 13]},
                 "reference": str(mean), "validation_generator": {"type": "gauss_legendre", "shape": [19, 23]},
                 "training": {"hidden": [], "optimizer": "lbfgs", "steps": 40, "adaptive_every": 10,
                              "seed": 108453, "adaptive_quadrature": {"max_points": limit, "rtol": .001}}})
    region = fit.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert region["target_met"] and 100 < region["points"] <= limit
    assert region["evaluations"] == (2*region["cells"] - region["initial_cells"])*(3**2 + 5**2)
    assert region["mean_squared_residual"][0] == pytest.approx(square-mean**2, rel=.001)
    assert fit.report["final_training_loss"] == pytest.approx(square-mean**2, rel=.001)
    angle = np.arange(79)*(2*np.pi/79)
    points = .8*np.column_stack((np.cos(angle), np.sin(angle)))
    np.testing.assert_allclose(fit(points), mean, rtol=.001)


def test_curved_checkpoint_rejects_a_changed_map_with_the_same_initial_rows(tmp_path):
    options = {"steps": 6, "adaptive_every": 3, "hidden": [], "interior": 4, "seed": 612,
               "adaptive_quadrature": {"max_points": 225}}
    case = {"version": 1, "coordinates": {"x": [-1, 1], "y": [-1, 1]}, "equations": "u-x*x",
            "geometry": {"type": "ball", "center": [0, 0], "radius": .75},
            "train_generator": {"type": "point_cloud", "points": [[.2, .1], [.1, .2], [-.2, .1], [0, -.2]]},
            "training": options}
    saved = tmp_path / "geometry.npz"
    solve(case).save(saved)
    with pytest.raises(ValueError, match="adaptation settings differ"):
        solve({**case, "geometry": {**case["geometry"], "radius": .65}}, resume=saved)
