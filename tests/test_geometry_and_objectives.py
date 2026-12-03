import math

import numpy as np
import pytest

from nexde import (Box, CSG, Ellipsoid, Extrusion, HardConstraint, Loss, MLP,
                     MovingGeometry, Polygon, SimplexMesh, Term, Trainer, caputo,
                     coefficient, coordinate, example, exp, field, fractional_laplacian,
                     linear, operation, residual_values, solve, volterra)


def test_csg_and_extrusion_boundary_normals():
    domain = CSG(Box([[-1, 1], [-1, 1]]), Ellipsoid([0., 0.], [.35, .35]), "difference")
    rng = np.random.default_rng(13)
    samples = domain.sample(200, rng)
    assert domain.contains(samples).all()
    x, normal = domain.boundary(200, rng)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.)
    assert domain.contains(x - 1e-6*normal).all()
    assert not domain.contains(x + 1e-6*normal).any()
    assert np.any(np.linalg.norm(x, axis=1) < .4)
    cylinder = Extrusion(domain, (0, 2), [[-1, 1], [0, 2], [-1, 1]])
    samples = cylinder.sample(100, rng, fixed=[(1, 0.)])
    np.testing.assert_array_equal(samples[:, 1], 0.)
    assert cylinder.contains(samples).all()
    _, normal = cylinder.boundary(100, rng)
    np.testing.assert_array_equal(normal[:, 1], 0.)
    polygon = Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])
    np.testing.assert_array_equal(polygon.contains(np.array([[.5, 1.5], [1.5, 1.5], [1, 1]])), [True, False, True])
    with pytest.raises(ValueError, match="intersect"):
        Polygon([(0, 0), (3, 2), (0, 2), (1, 0)])


@pytest.mark.parametrize("name", ["disk", "periodic", "interface", "mesh", "moving"])
def test_geometry_examples_solve_to_independent_target(name):
    result = solve(example(name))
    assert result.report["validation"]["target_met"]
    if name == "disk":
        assert result.report["validation"]["condition_rms"]["robin"][0] < .002
        assert result.report["validation"]["fixed_conditions"] == ["origin"]
    elif name == "periodic":
        assert max(result.report["validation"]["condition_rms"]["periodic"]) < .002
    elif name == "interface":
        assert max(result.report["validation"]["condition_rms"]["interface"]) < .0001
    elif name == "mesh":
        assert result.report["validation"]["condition_rms"]["robin"][0] < 1e-6
    else:
        assert result.report["validation"]["condition_rms"]["flux"][0] < 1e-6
        np.testing.assert_allclose(result([[.5, .75, .2]]), [[1.65]], atol=1e-6)


def test_tetrahedron_mesh_draws_volume_weighted_interiors_and_only_exterior_faces():
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2]]
    mesh = SimplexMesh(vertices, [[0, 1, 2, 3], [0, 2, 1, 4]])
    rng = np.random.default_rng(461)
    points = mesh.sample(600, rng, method="latin")
    assert mesh.contains(points).all()
    assert np.count_nonzero(points[:, 2] > 0) == 200
    np.testing.assert_array_equal(mesh.contains([[.25, .25, 0], [.5, .6, 0]]), [True, False])
    faces, normals = mesh.boundary(300, rng)
    assert np.all(faces[:, 2] != 0)
    assert mesh.contains(faces - 1e-6*normals).all()
    assert not mesh.contains(faces + 1e-6*normals).any()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
    with pytest.raises(ValueError, match="finite nonzero volume"):
        SimplexMesh(vertices, [[0, 0, 2, 3]])


def test_mesh_membership_spans_the_cell_tree_and_rejects_same_side_neighbors():
    triangles = np.asarray([[0, 0], [1, 0], [0, 1]]) + np.arange(20)[:, None, None]*[3, 0]
    mesh = SimplexMesh(triangles.reshape(-1, 2), np.arange(60).reshape(-1, 3))
    inside = triangles.mean(axis=1)
    outside = inside + [1, 0]
    np.testing.assert_array_equal(mesh.contains(np.concatenate((inside, outside))),
                                  np.repeat([True, False], 20))
    with pytest.raises(ValueError, match="opposite sides"):
        SimplexMesh([[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 1, 2], [0, 1, 3]])


def test_moving_geometry_spatial_normals_and_fixed_time_slice():
    def transform(time):
        theta = .5*np.pi*time
        c, s = np.cos(theta), np.sin(theta)
        matrix = np.stack((2*c, -s, 2*s, c), axis=1).reshape(-1, 2, 2)
        return matrix, np.stack((time, np.zeros_like(time)), axis=1)

    spatial = Box([[-.4, .4], [-.2, .2]])
    bounds = [[-1, 2], [0, 1], [-1, 1]]
    geometry = MovingGeometry(spatial, bounds, time_axis=1, transform=transform)
    rng = np.random.default_rng(8)
    points = geometry.sample(80, rng, fixed=[(1, .75)], method="latin")
    np.testing.assert_array_equal(points[:, 1], .75)
    assert geometry.contains(points).all()
    fixed_x = geometry.sample(20, rng, fixed=[(0, .5)])
    np.testing.assert_array_equal(fixed_x[:, 0], .5)
    assert geometry.contains(fixed_x).all()
    lateral, normals = geometry.boundary(300, rng)
    np.testing.assert_array_equal(normals[:, 1], 0)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
    assert geometry.contains(lateral - 1e-6*normals).all()
    assert not geometry.contains(lateral + 1e-6*normals).any()

    singular = MovingGeometry(spatial, bounds, time_axis=1,
                              transform=lambda time: (np.zeros((2, 2)), [0, 0]))
    with pytest.raises(ValueError, match="must be invertible"):
        singular.sample(2, rng)


def test_moving_and_mesh_problem_input_errors():
    problem = example("moving")
    problem["geometry"]["matrix"] = [["1+x", 0], [0, 1]]
    with pytest.raises(ValueError, match="unsupported syntax 'x'"):
        solve(problem)
    problem = example("mesh")
    problem["geometry"]["cells"][0][0] = 8
    with pytest.raises(ValueError, match="vertex indices in range"):
        solve(problem)


def test_transient_solution_on_a_disk_extrusion():
    problem = {
        "coordinates": {"x": [-1, 1], "t": [0, 1], "y": [-1, 1]},
        "geometry": {"type": "ball", "axes": ["x", "y"], "center": [0, 0], "radius": 1},
        "equations": ["D(u,t) - 1"],
        "conditions": [{"name": "initial", "at": {"t": "low"}, "residual": "u-x-y"}],
        "reference": ["x+t+y"],
        "training": {"hidden": [], "interior": 48, "optimizer": "lbfgs", "steps": 35, "accuracy_target": 1e-5},
    }
    result = solve(problem)
    assert result.report["validation"]["target_met"]
    np.testing.assert_allclose(result([[.1, .4, -.2]]), [[.3]], atol=1e-6)


def test_adaptive_resume_matches_continuous_fit(tmp_path):
    spec = example("inverse")
    settings = {"adaptive_every": 10, "adaptive_weights": True, "interior": 32, "sampling": "latin"}
    partial = solve(spec, steps=17, **settings)
    path = tmp_path / "adaptive.npz"
    partial.save(path)
    resumed = solve(spec, steps=13, resume=path, **settings)
    complete = solve(spec, steps=30, **settings)
    np.testing.assert_array_equal(resumed([[.15], [.77]]), complete([[.15], [.77]]))
    assert resumed.report["adaptation"] == complete.report["adaptation"]
    initial = solve(spec, steps=1, **settings)
    assert not np.array_equal(resumed.trainer.terms[0].points, initial.trainer.terms[0].points)
    assert resumed.report["adaptation"]["final_weights"]["residual"] != 1


def test_weak_poisson_quadrature_solves_manufactured_field():
    nodes, weights = np.polynomial.legendre.leggauss(12)
    nodes, weights = (nodes+1)/2, weights/2
    x, u = coordinate(0), field()
    basis = nodes*(1-nodes)
    tests = np.stack((basis, basis * nodes))
    derivatives = np.stack((1-2*nodes, 2*nodes-3*nodes*nodes))
    residual = linear(u.d(0), derivatives*weights) - linear(2*(1+x*0), tests*weights)
    model = MLP((1, 1), hard_constraints=(HardConstraint(0, 0, x*(1-x)),))
    trainer = Trainer(model, [Term(nodes[:, None], residual)], optimizer="lbfgs")
    trainer.fit(30)
    grid = np.linspace(0, 1, 60)[:, None]
    np.testing.assert_allclose(model.predict(grid), grid*(1-grid), atol=1e-7)


@pytest.mark.parametrize("form", ["volterra", "caputo"])
def test_nonlocal_equation_solves_with_disjoint_validation(form):
    x, u = coordinate(0), field()
    fit_points = np.linspace(.02, .95, 18)[:, None]
    validation = np.linspace(.03, .98, 23)[:, None]
    if form == "volterra":
        def make(points):
            grid = volterra(points, axis=0, lower=0)
            return grid.points, grid.local(u.d(0)) + grid.integral(u) - 1 - grid.local(x)**2/2
        model = MLP((1, 1))
        expected = validation
    else:
        def make(points):
            grid = caputo(points, axis=0, order=.5, lower=0)
            return grid.points, grid.integral(u) - 2/math.gamma(2.5)*grid.local(x)**1.5
        model = MLP((1, 1), hard_constraints=(HardConstraint(0, 0, x*x),))
        expected = validation**2
    trainer = Trainer(model, [Term(*make(fit_points))], optimizer="lbfgs")
    trainer.fit(18)
    np.testing.assert_allclose(model.predict(validation), expected, atol=1e-8)
    rms = np.linalg.norm(residual_values(model, *make(validation)))
    assert rms < 1e-7


def test_spatial_fractional_laplacian_refines_and_fits():
    x, u = coordinate(0), field()
    alpha = 1.5
    exact_rhs = 2**alpha * math.gamma(1+alpha/2) * math.gamma((1+alpha)/2) / math.sqrt(math.pi)
    coordinates = np.linspace(-.6, .6, 11)[:, None]
    box = Box([[-1, 1]])
    lifted = (HardConstraint(0, 0, (1-x*x)**(alpha/2)),)
    model = MLP((1, 1), hard_constraints=lifted, parameters=([[0.]], [1.]))
    errors = []
    for res in (40, 80, 160):
        grid = fractional_laplacian(coordinates, box, order=alpha, resolution=res)
        errors.append(np.linalg.norm(residual_values(model, grid.points, grid.integral(u)-exact_rhs)))
    assert errors[2] < .55 * errors[1] < .55**2 * errors[0]
    model = MLP((1, 1), hard_constraints=lifted)
    Trainer(model, [Term(grid.points, grid.integral(u)-exact_rhs)], optimizer="lbfgs").fit(12)
    validation = np.linspace(-.75, .75, 24)[:, None]
    np.testing.assert_allclose(model.predict(validation), (1-validation**2)**(alpha/2), atol=.006)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_spatial_fractional_laplacian_on_a_ball(dimensions):
    u = field()
    alpha = 1.5
    sphere = Ellipsoid(np.zeros(dimensions), np.ones(dimensions))
    factor = (1 - sum(coordinate(i)**2 for i in range(dimensions)))**(alpha/2)
    rhs = 2**alpha * math.gamma(1+alpha/2) * math.gamma((dimensions+alpha)/2) / math.gamma(dimensions/2)
    cloud = np.vstack((np.zeros(dimensions), np.ones(dimensions)*.18))
    grid = fractional_laplacian(cloud, sphere, order=alpha, resolution=160, directions=12)
    model = MLP((dimensions, 1), parameters=(np.zeros((dimensions, 1)), [1.]),
                hard_constraints=(HardConstraint(0, 0, factor),))
    evaluated = residual_values(model, grid.points, grid.integral(u))[0]
    np.testing.assert_allclose(evaluated, rhs, rtol=.04)


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_inverse_fractional_order_has_the_correct_coefficient_gradient(dimensions):
    u = field()
    raw = coefficient("raw")
    alpha = 1 + 1/(1 + exp(-raw))
    geometry = Ellipsoid(np.zeros(dimensions), np.ones(dimensions))
    cloud = np.random.default_rng(191).uniform(-.4, .4, (8, dimensions))
    factor = (1 - sum(coordinate(i)**2 for i in range(dimensions)))**.75
    grid = fractional_laplacian(cloud, geometry, order=alpha, resolution=160, directions=8)
    rhs = 2**1.5*math.gamma(1.75)*math.gamma((dimensions+1.5)/2)/math.gamma(dimensions/2)
    terms = [Term(grid.points, grid.integral(u) - rhs), Term(np.zeros((1, dimensions)), u-1, 10)]

    def trainer(value):
        model = MLP((dimensions, 1), parameters=(np.zeros((dimensions, 1)), [1.]),
                    coefficients={"raw": value}, hard_constraints=[HardConstraint(0, 0, factor)])
        return Trainer(model, terms, optimizer="lbfgs")

    initial = -.5
    fit = trainer(initial)

    def fixed_loss(value):
        order = 1+1/(1+math.exp(-value))
        fixed = fractional_laplacian(cloud, geometry, order=order, resolution=160, directions=8)
        spatial_residual = residual_values(fit.model, fixed.points, fixed.integral(u)-rhs)[0]
        return np.mean(spatial_residual**2)

    assert fit.loss() == pytest.approx(fixed_loss(initial), rel=1e-10)
    fd = (fixed_loss(initial+1e-5) - fixed_loss(initial-1e-5))/2e-5
    assert fit.loss_and_gradient()[1][-1][0] == pytest.approx(fd, rel=1e-6)
    fit.fit(20)
    learned = 1+1/(1+math.exp(-fit.model.coefficients["raw"]))
    assert learned == pytest.approx(1.5, abs=.02)
    held_out = np.random.default_rng(347).uniform(-.45, .45, (13, dimensions))
    reference = (1 - np.square(held_out).sum(axis=1, keepdims=True))**.75
    np.testing.assert_allclose(fit.model.predict(held_out), reference, atol=.012)


def test_custom_residual_and_loss_use_supplied_derivatives():
    x, u = coordinate(0), field()
    def cube(xp, values):
        return values**3
    def cube_derivative(xp, index, args, value):
        return 3*args[index]**2
    def smooth_abs(residual, xp):
        scale = xp.sqrt(1 + residual*residual)
        return xp.mean(residual*residual / (scale+1)), residual / scale / len(residual)

    points = np.linspace(.1, 1, 16)[:, None]
    model = MLP((1, 1), parameters=([[1.]], [.1]))
    residual = operation("cube", cube, cube_derivative, u) - x**3
    trainer = Trainer(model, [Term(points, residual, loss=Loss("smooth_abs", smooth_abs))], optimizer="lbfgs")
    trainer.fit(25)
    np.testing.assert_allclose(model.predict(points), points, atol=1e-7)
