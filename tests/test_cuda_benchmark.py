import json
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest


RUNNER = Path(__file__).resolve().parents[1] / "benchmarks" / "run_native_cuda.py"
COLD_RUNNER = RUNNER.parent / "experimental" / "cuda-affine-mse" / "replay_public_eager.py"
CASES = ("poisson1d", "poisson2d", "heat1d", "burgers1d")
SEEDS = (45263, 45281, 45289)
TIMES = {"pinnfit-cuda-mlx": .6, "pinnfit": 1.2, "pinnfit-cuda-compiled": .8,
         "deepxde": 1.5, "neurodiffeq": 1.6}


@pytest.mark.parametrize(("condition", "exit_code"), [("pass", 0), ("inaccurate", 1), ("incomplete", 1)])
def test_cuda_summary_requires_a_complete_accuracy_qualified_roster(tmp_path, condition, exit_code):
    rows = [{"kind": "result", "case": case, "seed": seed, "method": method,
             "initial_loss_error": 2e-7, "initial_gradient_error": 3e-7,
             "final_relative_l2": .01, "total_s": TIMES[method]}
            for case, seed, method in product(CASES, SEEDS, TIMES)]
    rows.append({"kind": "complete", "rows": len(rows)})
    if condition == "inaccurate":
        rows[0]["final_relative_l2"] = .03
    elif condition == "incomplete":
        rows.pop(0)
    path = tmp_path / "cuda.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    run = subprocess.run([sys.executable, str(RUNNER), "--summarize", str(path)],
                         text=True, capture_output=True, timeout=20)
    assert run.returncode == exit_code, run.stderr
    if condition == "incomplete":
        assert "expected 60 unique results" in run.stderr
        return
    summary = json.loads(run.stdout)
    fastest = summary["comparisons"]["fastest"]
    assert fastest["median_ratio"] == pytest.approx(.75)
    assert fastest["accuracy_pairs"] == (12 if condition == "pass" else 11)
    assert summary["gate"] == (condition == "pass")


@pytest.mark.parametrize("condition", ["complete", "duplicate_pair", "missing_pair",
                                       "missing_validation", "worse_loss"])
def test_cold_cuda_scores_equal_optimizer_budgets_separately_from_targets(tmp_path, condition):
    case, seed = "inverse-diffusion", 80311
    candidates = ("affine-eager", "nexde-cuda-xla")
    stock = "stock-compiled"
    controls = ("jax-jet-ad-cuda", "mlx-ad-lbfgs-direct")
    rows = [{"kind": "metadata", "cases": [case], "seeds": [seed], "candidates": candidates,
             "stock": stock, "primary": candidates[0], "controls": {case: controls}, "frozen_run": True}]
    for method in (*candidates, stock, *controls):
        row = {"kind": "result", "case": case, "seed": seed, "method": method, "steps": 1500,
               "dtype": "float32", "final_loss": .001}
        if method in (candidates[0], stock):
            row.update(steps=220, readout_first_s=.5)
        elif method == controls[1]:
            row["steps"] = 150
        row["observed_updates"] = row["steps"]
        row["validation"] = [{"updates": row["steps"]}]
        if condition == "missing_validation" and method == controls[0]:
            del row["validation"]
        if condition == "worse_loss" and method == candidates[1]:
            row["final_loss"] = .002
        rows.append(row)
    for method, control in product((*candidates, stock), controls):
        speed = .7 if control == controls[0] else 1.2
        rows.append({"kind": "pair", "case": case, "seed": seed, "candidate": method, "comparator": control,
                     "initial_matched": True, "qualified": True, "target_qualified": True,
                     "comparator_within_accuracy": True, "total_ratio": speed,
                     "warm_ratio": speed, "target_ratio": speed})
    if condition == "duplicate_pair":
        rows.append(rows[-1])
    elif condition == "missing_pair":
        rows.pop()
    rows.append({"kind": "complete", "trials": 5, "errors": 0})
    path = tmp_path / "cold.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    run = subprocess.run([sys.executable, str(COLD_RUNNER), "--summary", str(path)],
                         text=True, capture_output=True, timeout=20)
    if condition in ("duplicate_pair", "missing_pair"):
        assert run.returncode != 0
        assert "missing, unexpected, or duplicate external pairs" in run.stderr
        return

    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    eager, xla = (result["summary"][method] for method in candidates)
    assert eager["fixed_total"]["qualified"] == eager["warm"]["qualified"] == 0
    assert not eager["fixed_total"]["passes_15_percent"]
    expected = .7 if condition == "complete" else None
    assert xla["fixed_total"]["median_ratio"] == xla["warm"]["median_ratio"] == expected
    assert eager["target"]["median_ratio"] == xla["target"]["median_ratio"] == 1.2
    assert {entry["clock"] for entry in result["missing_comparisons"] if entry["method"] == candidates[0]} == {
        "fixed_total", "warm"}


@pytest.mark.parametrize("inverse_adam", [False, True])
def test_cold_cuda_inverse_worker_uses_the_requested_optimizer_budget(tmp_path, monkeypatch, inverse_adam):
    monkeypatch.syspath_prepend(str(RUNNER.parent))
    spec = spec_from_file_location("cold_cuda_replay", COLD_RUNNER.with_name("replay_wheels.py"))
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    method, case = "affine-eager", "inverse-field"
    steps = replay._steps(method, case, inverse_adam)
    command = [str(COLD_RUNNER), "--method", method, "--case", case]
    if steps is not None:
        command += ["--dev-steps", str(steps)]
    monkeypatch.setattr(sys, "argv", command)
    monkeypatch.setenv("MLX_PTX_CACHE_DIR", str(tmp_path))
    eager_enabled = []
    monkeypatch.setattr(replay, "_enable_eager", lambda: eager_enabled.append(True))
    monkeypatch.setattr(replay, "scheduled_worker", lambda: sys.argv[2])

    assert replay.worker() == ("nexde" if inverse_adam else replay.READOUT_METHOD)
    assert steps == (None if inverse_adam else 220)
    assert eager_enabled == [True]
