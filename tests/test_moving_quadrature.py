"""Check weighted collocation and fitting on affine moving domains."""

import math

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import (Box, Ellipsoid, Extrusion, GaussLegendre, MovingGeometry, device_info,
                   example, problem_schema, sample_points, solve)


@pytest.mark.parametrize("direction", [1, -1])
def test_moving_gauss_weights_follow_volume_and_allow_exact_time_slices(direction):
    def transform(time):
        scaled = (time - 2.) / 2.
        width = 1. + scaled
        left = .5*scaled
        offset = left if direction == 1 else left + width
        return (direction*width)[:, None, None], offset[:, None]

    region = MovingGeometry(Box([(0., 1.)]), [(0., 3.), (2., 4.)], time_axis=1, transform=transform)
    rule = GaussLegendre((7, 8))
    volume = sample_points(region, generator=rule)
    assert region.contains(volume.points).all()
    assert sum(volume.weights) == pytest.approx(1.)
    # Write t=2+2s. The marginal density of s is proportional to 1+s.
    np.testing.assert_allclose(volume.weights @ volume.points, [19/18, 28/9], rtol=1e-13, atol=1e-13)
    second = 1/3 + 7/6*(5/9) + 13/12*(7/18)
    assert np.dot(volume.weights, volume.points[:, 0]**2) == pytest.approx(second, rel=1e-13)

    time = 3.1
    section = sample_points(region, generator=GaussLegendre(9), fixed={1: time})
    np.testing.assert_array_equal(section.points[:, 1], np.full(9, time))
    assert np.dot(section.weights, section.points[:, 0]) == pytest.approx(1.05, abs=1e-13)
    with pytest.raises(ValueError, match="moving time axis"):
        sample_points(region, generator=GaussLegendre(9), fixed={0: .7})


def test_gauss_time_slice_through_a_reordered_moving_ellipsoid_extrusion():
    center = np.array([.2, -.3])
    radius = np.array([.4, .5])

    def transform(time):
        matrix = np.empty((len(time), 2, 2))
        matrix[:, 0, 0] = 1. + .1*time
        matrix[:, 0, 1] = .3*time
        matrix[:, 1, 0] = .1*time
        matrix[:, 1, 1] = 1. + .3*time
        return matrix, center

    moving = MovingGeometry(Ellipsoid([0., 0.], radius), [(-1.5, 1.5), (0., 1.), (-1.5, 1.5)],
                            time_axis=1, transform=transform)
    region = Extrusion(moving, (3, 0, 2), [(0., 1.), (10., 11.), (-1.5, 1.5), (-1.5, 1.5)])
    time = .73
    batch = sample_points(region, generator=GaussLegendre((18, 9)), fixed={0: time, 1: 10.2})
    assert region.contains(batch.points).all()
    assert np.unique(batch.points[:, 0]).tolist() == [time]
    assert np.unique(batch.points[:, 1]).tolist() == [10.2]
    spatial = batch.points[:, (3, 2)]
    np.testing.assert_allclose(batch.weights @ spatial, center, atol=1e-12, rtol=0.)
    differences = spatial - center
    covariance = (differences * batch.weights[:, None]).T @ differences
    matrix = transform(np.array([time]))[0][0]
    np.testing.assert_allclose(covariance, matrix @ np.diag(radius**2 / 4.) @ matrix.T, rtol=1e-11, atol=1e-13)


def test_moving_weights_normalize_when_the_absolute_determinant_underflows():
    def transform(time):
        matrix = np.zeros((len(time), 2, 2))
        matrix[:, 0, 0] = 1e-180*(1 + time)
        matrix[:, 1, 1] = 1e-180
        return matrix, [0., 0.]

    region = MovingGeometry(Box([(-1., 1.)]*2), [(-3e-180, 3e-180), (0., 1.), (-2e-180, 2e-180)],
                            time_axis=1, transform=transform)
    batch = sample_points(region, generator=GaussLegendre((5, 8, 5)))
    assert region.contains(batch.points).all()
    assert np.dot(batch.weights, batch.points[:, 1]) == pytest.approx(5/9, rel=1e-12)


def test_moving_quadrature_rejects_singular_requested_section():
    region = MovingGeometry(Box([(-1., 1.)]), [(0., 1.), (-1., 1.)], time_axis=0,
                            transform=lambda t: ((t - .3)[:, None, None], [0.]))
    with pytest.raises(ValueError, match="invertible affine matrices"):
        sample_points(region, generator=GaussLegendre(4), fixed={0: .3})


def test_geometry_decoder_can_supply_an_existing_python_motion_parser():
    from nexde.geometry import geometry_from_dict

    def parse_motion(time, dimensions, data):
        assert (time, dimensions, data["type"]) == ("t", 1, "moving")
        return lambda values: ((1. + values)[:, None, None], [0.])

    region = geometry_from_dict({"type": "moving", "time": "t",
                                 "reference": {"type": "box", "bounds": [[0., 1.]]}},
                                ("t", "x"), [(0., 1.), (0., 2.)], parse_motion=parse_motion)
    batch = sample_points(region, generator=GaussLegendre((5, 5)))
    np.testing.assert_allclose(batch.weights @ batch.points, [5/9, 7/9], rtol=1e-13)


def test_adaptive_moving_fit_projects_onto_the_physical_measure_and_resumes(tmp_path):
    mass = math.expm1(1.)
    mean = math.expm1(4.) / (4.*mass)
    variance = math.expm1(7.) / (7.*mass) - mean**2
    case = {"version": 1, "coordinates": {"x": [-3.2, 3.2], "t": [0., 1.]},
            "geometry": {"type": "moving", "time": "t", "matrix": [["exp(t)"]],
                         "reference": {"type": "box", "bounds": [[-1., 1.]]}},
            "equations": "u-exp(3*t)", "features": "0", "reference": str(mean),
            "train_generator": {"type": "gauss_legendre", "shape": [2, 4]},
            "validation_generator": {"type": "gauss_legendre", "shape": [2, 21]},
            "training": {"steps": 18, "hidden": [], "optimizer": "lbfgs", "adaptive_every": 5, "seed": 924,
                         "accuracy_target": 2e-6, "adaptive_quadrature": {"rtol": 1e-5, "max_points": 650}}}
    full = solve(case)
    measure = full.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert measure["geometry"]["type"] == "moving"
    assert measure["target_met"]
    assert full.report["validation"]["target_met"]
    assert full.report["final_training_loss"] == pytest.approx(variance, rel=1e-5)
    assert measure["mean_squared_residual"] == pytest.approx([variance], rel=1e-5)
    np.testing.assert_allclose(full.predict([[0., .17], [.5, .92]]), mean, rtol=2e-6)
    checkpoint = tmp_path / "moving.npz"
    solve(case, steps=12).save(checkpoint)
    resumed = solve(case, resume=checkpoint, steps=6)
    for expected, actual in zip(full.model.host_parameters(), resumed.model.host_parameters()):
        np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(full.trainer.terms[0].points, resumed.trainer.terms[0].points)
    np.testing.assert_array_equal(full.trainer.terms[0].sample_weights, resumed.trainer.terms[0].sample_weights)
    assert resumed.report["adaptation"] == full.report["adaptation"]


@pytest.mark.parametrize("symbolic", [True, False])
def test_resume_checks_the_motion_when_the_initial_samples_are_unchanged(tmp_path, symbolic):
    bounds = [[0, 1], [-1.5, 1.5]]
    if symbolic:
        def motion(scale):
            return {"type": "moving", "time": "t", "matrix": [[f"{scale}+t/5"]],
                    "reference": {"type": "box", "bounds": [[-1, 1]]}}
    else:
        def motion(scale):
            return MovingGeometry(Box([(-1., 1.)]), bounds, time_axis=0,
                                  transform=lambda t: ((scale + t/5)[:, None, None], [0.]))

    case = {"version": 1, "coordinates": dict(zip(("t", "x"), bounds)), "equations": "u-x*x",
            "geometry": motion(1.), "train_generator": {"type": "point_cloud", "points": [[.3, -.2], [.7, .3]]},
            "training": {"steps": 6, "hidden": [], "interior": 2, "adaptive_every": 3,
                         "adaptive_quadrature": {"max_points": 125}}}
    saved = tmp_path / "motion.npz"
    fit = solve(case)
    fit.save(saved)
    result = solve({**case, "geometry": motion(1.)}, resume=saved, steps=1)
    assert result.report["iterations"] == 7
    with pytest.raises(ValueError, match="adaptation settings differ"):
        solve({**case, "geometry": motion(.85)}, resume=saved, steps=1)


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_moving_quadrature_heat_example_on_each_device(device):
    if not device_info(device)["available"]:
        pytest.skip(f"{device} unavailable")
    case = example("moving-quadrature")
    Draft202012Validator(problem_schema()).validate(case)
    fit = solve(case, device=device)
    assert fit.report["device"] == device
    assert fit.report["iterations"] == case["training"]["steps"]
    assert fit.report["validation"]["target_met"]
    refresh = fit.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert refresh["geometry"]["type"] == "moving" and refresh["target_met"]
    time = np.linspace(.03, .94, 83)
    start, stop = .2*time, 1 + .7*time
    x = start + .39*(stop - start)
    reference = (x - start) * (stop - x)
    np.testing.assert_allclose(fit.predict(np.column_stack((time, x)))[:, 0], reference, rtol=2e-4, atol=2e-7)
    np.testing.assert_allclose(fit.predict(np.column_stack((time, stop))), 0., atol=3e-7)
