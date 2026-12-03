from pathlib import Path
import runpy

import numpy as np
import pytest

from nexde import (Condition, Grid, Loss, PointCloud, RandomSampler, RepeatResult, SampleBatch, Solver,
                     field, left, normal_derivative, right, solve)


def test_explicit_solver_example_with_repeats_uses_both_python_entry_points():
    source = Path(__file__).resolve().parents[1] / "examples" / "composable_solver.py"
    solver = runpy.run_path(str(source))["make_solver"]()
    parallel = solver.fit(repeats=3, workers=2, seeds=[19, 27, 41], executor="process")
    serial = solve(solver.problem, seeds=[19, 27, 41], executor="serial")
    assert isinstance(parallel, RepeatResult) and parallel.report["workers"] == 2
    assert parallel.report["validation"]["target_met"]
    assert parallel.report["coefficient_summary"]["rate"]["mean"] == pytest.approx(2, abs=1e-6)
    np.testing.assert_array_equal(serial([[.5, .4]]), parallel([[.5, .4]]))


def test_explicit_paired_point_and_boundary_conditions_use_supplied_normals():
    def normals_at_right(request):
        y = (np.arange(request.count)+.5)/request.count
        return SampleBatch(np.column_stack((np.ones_like(y), y)), np.broadcast_to([1., 0.], (len(y), 2)))

    def loss(error, xp):
        return xp.mean(error*error), 2*error/len(error)

    u = field()
    solver = Solver(coordinates={"x": (0., 1.), "y": (0., 1.)}, equations=u.d(1)-2,
                    conditions=[
                        Condition.on_boundary(lambda s: normal_derivative(s["u"], 2) + s["u"]-2-2*s["y"],
                                              name="robin", train_generator=normals_at_right,
                                              validation_generator=normals_at_right,
                                              loss=Loss("squared", loss)),
                        Condition.between({"x": "low"}, {"x": "high"}, left(u)-right(u)+1, name="paired"),
                        Condition.at_points([[.25, .5]], u-1.25, name="anchor"),
                    ],
                    reference=lambda s: s["x"]+2*s["y"],
                    training={"hidden": [], "optimizer": "lbfgs", "accuracy_target": 1e-6})
    solution = solver.fit(30)
    assert solution.report["validation"]["target_met"]
    np.testing.assert_allclose(solution([[.14, .71], [.24, .2]]), [[1.56], [.64]], atol=1e-6)
    assert max(v[0] for v in solution.report["validation"]["condition_rms"].values()) < 1e-6


def test_custom_generator_is_used_for_adaptive_batches_and_validation():
    draws = []
    held_out = PointCloud(np.linspace(.08, .98, 12)[:, None])

    def custom(request):
        draws.append(request.count)
        return request.draw("latin")

    solver = Solver(coordinates={"t": (0., 1.)}, equations=lambda s: s["u"].d(0)-1,
                    conditions=[Condition.initial({"t": "low"}, field())],
                    train_generator=custom, validation_generator=held_out,
                    training={"hidden": [], "interior": 10, "validation": 12, "adaptive_every": 2})
    run = solver.fit(4)
    assert draws == [10, 40, 5, 40, 5]
    assert run.report["validation"]["points_per_term"] == 12
    assert run.report["adaptation"]["every"] == 2


@pytest.mark.parametrize("generator,message", [
    (Grid(3), "contain 4 points"),
    (lambda request: np.zeros((request.count, 2)), "4 finite point rows with 1 coordinates"),
    (lambda request: np.full((request.count, 1), 2.), "outside the geometry"),
])
def test_solver_reports_invalid_generator_output(generator, message):
    solver = Solver(coordinates={"x": (0., 1.)}, equations=field().d(0), train_generator=generator,
                    training={"interior": 4, "hidden": []})
    with pytest.raises(ValueError, match=message):
        solver.fit(1)


def test_condition_generators_require_correct_selection_and_normals():
    coordinates = {"x": (0., 1.)}
    u = field()
    invalid = Condition.initial({"x": "low"}, u, name="start",
                                train_generator=lambda r: np.ones((r.count, 1)))
    solver = Solver(coordinates=coordinates, equations=u.d(0)-1, conditions=[invalid])
    with pytest.raises(ValueError, match="condition 'start'.*fixed axis 0"):
        solver.fit(1)
    boundary = Condition.on_boundary(normal_derivative(u, 1), name="invalid_normal",
                                    train_generator=lambda r: SampleBatch(np.zeros((r.count, 1)),
                                                                          np.zeros((r.count, 1))))
    with pytest.raises(ValueError, match="condition 'invalid_normal'.*unit normal"):
        Solver(coordinates=coordinates, equations=u.d(0), conditions=[boundary]).fit(1)
    fixed = Condition.at_points([[0.]], u, train_generator=RandomSampler())
    with pytest.raises(ValueError, match="fixed condition locations cannot also use generators"):
        Solver(coordinates=coordinates, equations=u.d(0), conditions=[fixed])
