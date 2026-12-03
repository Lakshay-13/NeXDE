import json
import subprocess
import sys

from jsonschema import Draft202012Validator
import numpy as np
import pytest

from nexde import SampleBatch, problem_schema, solve, solver_1d


def _problem(**training):
    return {"coordinates": {"x": [0, 1]}, "equations": "D(u,x)-2", "reference": "1+2*x",
            "hard_constraints": {"u": {"lift": 1, "factor": "x"}}, "train_generator": "halton",
            "training": {"interior": 16, "validation": 16, "hidden": [], "seed": 21, **training}}


def test_target_check_reuses_weighted_holdout_and_stops_at_matching_update():
    draws = []

    def validation(request):
        draws.append(request.count)
        points = np.linspace(.02, .98, request.count)[:, None]
        return SampleBatch(points, weights=1 + points[:, 0])

    problem = {**_problem(optimizer="readout", accuracy_target=1e-6, record_every=2),
               "validation_generator": validation}
    run = solve(problem, steps=20, stop_on_target=True)
    assert draws == [16]
    assert run.report["steps"] == run.report["iterations"] == run.report["updates"] == 2
    assert run.report["requested_steps"] == 20 and run.report["stopped_on_target"] is True
    assert run.report["validation"]["target_met"] is True
    assert [update for update, _ in run.history] == [2]
    prefix = solve(problem, steps=2)
    assert prefix.report["validation"] == run.report["validation"]
    points = [[.13], [.41], [.76]]
    np.testing.assert_array_equal(run(points), prefix(points))
    np.testing.assert_allclose(run(points), [[1.26], [1.82], [2.52]], atol=2e-7)
    final_check = solve(problem, steps=2, stop_on_target=True)
    assert final_check.report["validation"]["target_met"] is True
    assert final_check.report["stopped_on_target"] is False


@pytest.mark.parametrize("adaptive_every", [2, 3])
def test_target_checkpoint_resumes_across_adaptive_boundaries(tmp_path, adaptive_every):
    solver = solver_1d((0, 1), "D(u,x)-2", reference="1+2*x", train_generator="halton",
                       training={"adaptive_every": adaptive_every, "accuracy_target": 10.,
                                 "hidden": [], "interior": 16, "seed": 21, "record_every": 2})
    stopped = solver.fit(12, stop_on_target=True)
    assert stopped.report["updates"] == 2
    checkpoint = tmp_path / "target.npz"
    stopped.save(checkpoint)
    resumed = solver.fit(5, resume=checkpoint)
    uninterrupted = solver.fit(7)
    np.testing.assert_array_equal(resumed([[.13], [.76]]), uninterrupted([[.13], [.76]]))
    assert resumed.report["iterations"] == uninterrupted.report["iterations"] == 7
    assert resumed.report["final_training_loss"] == uninterrupted.report["final_training_loss"]


def test_target_miss_and_schema_errors_are_visible_in_the_cli():
    problem = _problem(accuracy_target=1e-14)
    cli = [sys.executable, "-m", "nexde", "solve", "-", "--steps", "3", "--record-every", "2", "--stop-on-target"]
    run = subprocess.run(cli, input=json.dumps(problem), capture_output=True, text=True, timeout=30)
    report = json.loads(run.stdout)
    assert run.returncode == 3
    assert report["updates"] == report["requested_steps"] == 3
    assert report["validation"]["target_met"] is False and report["stopped_on_target"] is False
    completed = subprocess.run([*cli, "--optimizer", "readout", "--accuracy-target", "1e-6"],
                               input=json.dumps(problem), capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(completed.stdout)["updates"] == 2
    validator = Draft202012Validator(problem_schema())
    assert validator.is_valid(_problem(accuracy_target=1e-6, stop_on_target=True))
    bad = _problem(stop_on_target=True)
    assert not validator.is_valid(bad)
    with pytest.raises(ValueError, match="requires an accuracy_target"):
        solve(bad)
    with pytest.raises(ValueError, match="must be a boolean"):
        solve(problem, stop_on_target=1)
    without_reference = {key: value for key, value in problem.items() if key != "reference"}
    with pytest.raises(ValueError, match="independent reference"):
        solve(without_reference, stop_on_target=True)


def test_trainer_callback_receives_recorded_updates_and_can_end_training():
    trainer = solve(_problem(), steps=1).trainer
    seen = []

    def callback(iteration, loss):
        seen.append((iteration, loss))
        return iteration == 5

    history = trainer.fit(20, record_every=2, callback=callback)
    assert seen == history
    assert [iteration for iteration, _ in history] == [3, 5]
    assert trainer.iteration == 5
