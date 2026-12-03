"""Check transfer learning through the public Python and command-line interfaces."""

import json

import numpy as np
import pytest

from nexde import MLP, Trainer, example, solve, solver_1d
from nexde.cli import main


def solvers():
    old = solver_1d((0, 1), "u-(1+2*x)", reference="1+2*x",
                    training={"hidden": [], "optimizer": "lbfgs", "steps": 20})
    new = solver_1d((0, 1), ["u-rate-2.1*x", "rate-1.2"], coefficients={"rate": .25},
                    reference="1.2+2.1*x", training={"hidden": [], "lr": .002})
    return old, new


def test_warm_start_loads_only_weights_and_uses_the_new_optimizer_and_objective(tmp_path):
    old, new = solvers()
    base = old.fit()
    points = np.linspace(.04, .96, 27)[:, None]
    before = base.predict(points)
    checkpoint = tmp_path/"base.npz"
    base.save(checkpoint)
    actual = new.fit(7, warm_start=checkpoint)
    expected = MLP((1, 1), parameters=base.model.host_parameters(), coefficients={"rate": .25})
    manual = Trainer(expected, actual.trainer.terms, lr=.002)
    manual.fit(7)
    np.testing.assert_array_equal(actual.predict(points), expected.predict(points))
    assert actual.report["coefficients"] == expected.coefficients
    assert actual.report["iterations"] == 7
    assert actual.report["initialization"] == "pretrained-weights"
    separate = new.fit(7, warm_start=base)
    np.testing.assert_array_equal(actual.predict(points), separate.predict(points))
    np.testing.assert_array_equal(base.predict(points), before)
    continuation = tmp_path/"transfer.npz"
    actual.save(continuation)
    resumed = new.fit(5, resume=continuation)
    direct = new.fit(12, warm_start=base.model)
    np.testing.assert_array_equal(resumed.predict(points), direct.predict(points))


def test_warm_start_runs_in_seeded_worker_processes():
    old, new = solvers()
    base = old.fit()
    kwargs = {"warm_start": base, "seeds": [11, 19], "workers": 2}
    parallel = new.fit(4, executor="process", **kwargs)
    serial = new.fit(4, executor="serial", **kwargs)
    np.testing.assert_array_equal(parallel([[.23], [.6]]), serial([[.23], [.6]]))
    assert [run.report["iterations"] for run in parallel.runs] == [4, 4]


def test_warm_start_validates_architecture_and_restores_operator_shapes():
    old, new = solvers()
    with pytest.raises(ValueError, match="warm-start architecture"):
        new.fit(1, warm_start=MLP((1, 4, 1)))
    with pytest.raises(ValueError, match="either a warm start or checkpoint resume"):
        new.fit(1, resume="unused.npz", warm_start=old.fit())
    case = example("operator")
    base = solve(case, steps=3)
    transfer = solve(case, warm_start=base, steps=1)
    assert transfer.report["iterations"] == 1
    assert transfer.report["operator"] == base.report["operator"]
    with pytest.raises(ValueError, match="warm-start architecture"):
        solve(case, warm_start=MLP((1, 1)), steps=1)


def test_cli_warm_start_uses_json_report(tmp_path, capsys):
    old, _ = solvers()
    checkpoint = tmp_path/"source.npz"
    old.fit().save(checkpoint)
    problem = tmp_path/"target.json"
    problem.write_text(json.dumps({"coordinates": {"x": [0, 1]}, "equations": "u-(1.2+2.1*x)",
                                  "training": {"hidden": []}}))
    assert main(["solve", str(problem), "--warm-start", str(checkpoint), "--steps", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["initialization"] == "pretrained-weights" and report["iterations"] == 2
