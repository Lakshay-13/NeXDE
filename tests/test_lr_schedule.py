"""Check scheduled rates against explicitly stepped optimizers and saved state."""

import json

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from nexde import device_info, fit_and_predict, fit_predict_schema, problem_schema, solve
from nexde.cli import main


def _problem(**training):
    return {"coordinates": {"x": [0, 1]}, "equations": "D(u,x)-2", "reference": "1+2*x",
            "hard_constraints": {"u": {"lift": 1, "factor": "x"}}, "train_generator": "halton",
            "training": {"interior": 16, "validation": 16, "hidden": [], "seed": 21, **training}}


@pytest.mark.parametrize("device", ("cpu", "cpu-xla", "metal", "mps", "cuda", "cuda-mlx", "cuda-xla"))
def test_adam_rate_changes_inside_a_batch_match_manual_updates(device, tmp_path):
    info = device_info(device)
    if not info["available"]:
        pytest.skip(info["message"])
    stages = [[4, .031], [9, .07], [41, .013]]
    problem = _problem(device=device, lr=.052, record_every=60)
    direct = solve(problem, steps=60, lr_schedule=stages)
    first = solve(problem, steps=6, lr_schedule=stages)
    path = tmp_path / "scheduled.npz"
    first.save(path)
    resumed = solve(problem, steps=54, resume=path)
    manual = solve(problem, steps=1).trainer
    for stop, rate in [(4, .052), (9, .031), (41, .07), (60, .013)]:
        manual.lr = rate
        while manual.iteration < stop:
            manual.step(report=False)
    points = [[.14], [.33], [.76]]
    tolerance = 1e-12 if info["device"] in ("cpu", "cpu-xla") else 4e-6
    np.testing.assert_allclose(direct(points), manual.model.predict(points), rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(direct(points), resumed(points), rtol=tolerance, atol=tolerance)
    assert direct.report["device"] == device
    assert first.report["next_lr"] == .031
    assert resumed.report["lr_schedule"] == stages
    assert resumed.trainer.current_lr == .013
    assert resumed.report["iterations"] == 60


@pytest.mark.parametrize("optimizer", ("lbfgs", "readout"))
def test_line_search_and_readout_apply_the_current_scheduled_step(optimizer):
    problem = _problem(optimizer=optimizer, lr=.2)
    scheduled = solve(problem, steps=2, lr_schedule=[(1, .4)])
    manual = solve(problem, steps=1).trainer
    manual.lr = .4
    manual.step()
    np.testing.assert_allclose(scheduled([[.31], [.73]]), manual.model.predict([[.31], [.73]]),
                               rtol=1e-12, atol=1e-12)
    assert scheduled.report["next_lr"] == .4


def test_resume_can_replace_or_clear_a_saved_schedule(tmp_path):
    problem = _problem(lr=.05)
    first = solve(problem, steps=4, lr_schedule=[(0, .03), (5, .005)])
    checkpoint = tmp_path / "schedule.npz"
    first.save(checkpoint)
    cleared = solve(problem, steps=4, resume=checkpoint, lr_schedule=[])
    replaced = solve(problem, steps=4, resume=checkpoint, lr_schedule=[(4, .01)])
    assert cleared.trainer.current_lr == .05
    assert cleared.trainer.lr_schedule == ()
    assert replaced.trainer.current_lr == .01
    points = [[.2], [.5]]
    manual = solve(problem, steps=4, lr=.03).trainer
    manual.lr = .05
    manual.fit(4)
    np.testing.assert_array_equal(cleared(points), manual.model.predict(points))
    assert not np.allclose(cleared(points), replaced(points))
    old_checkpoint = tmp_path / "constant.npz"
    cleared.save(old_checkpoint)
    old_resumed = solve(problem, steps=1, resume=old_checkpoint)
    assert old_resumed.trainer.lr_schedule == ()


@pytest.mark.parametrize("schedule", ("0,0.03", [[0]], [[0, .03, 7]], [[False, .03]], [[-1, .03]],
                                     [[0, True]], [[0, float("inf")]], [[0, 0]], [[0, 10**400]],
                                     [[4, .03], [4, .02]], [[12, .03], [4, .02]]))
def test_invalid_learning_rate_schedules_fail_with_specific_errors(schedule):
    with pytest.raises(ValueError, match="lr_schedule"):
        solve(_problem(lr_schedule=schedule), steps=1)


def test_json_cli_and_python_tool_share_the_schedule_setting(tmp_path, capsys):
    stages = [[0, .05], [120, .02], [260, .005]]
    problem = _problem(steps=450, lr_schedule=stages)
    validator = Draft202012Validator(problem_schema())
    validator.validate(problem)
    assert not validator.is_valid(_problem(lr_schedule=[[0, .05, 1]]))
    request = {"problem": problem, "points": [[.18], [.83]]}
    Draft202012Validator(fit_predict_schema()).validate(request)
    result = fit_and_predict(**request)
    assert result["report"]["lr_schedule"] == stages
    np.testing.assert_allclose(result["values"], [[1.36], [2.66]], atol=1e-5, rtol=0)
    definition = tmp_path / "problem.json"
    definition.write_text(json.dumps(problem))
    assert main(["solve", str(definition), "--steps", "7", "--lr-schedule", "[[0,0.03],[7,0.01]]"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["lr_schedule"] == [[0, .03], [7, .01]]
    assert report["next_lr"] == .01
    with pytest.raises(SystemExit, match="2"):
        main(["solve", str(definition), "--lr-schedule", "not-json"])
    assert json.loads(capsys.readouterr().out)["status"] == "error"
