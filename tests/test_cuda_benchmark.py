import json
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest


RUNNER = Path(__file__).resolve().parents[1] / "benchmarks" / "run_native_cuda.py"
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
