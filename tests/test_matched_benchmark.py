import json
from pathlib import Path
import subprocess
import sys

import pytest


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def _fixture():
    manifest = json.loads((BENCHMARKS / "matched_suite.json").read_text())
    templates = {"poisson1d", "poisson2d", "heat1d", "burgers1d"}
    records = [{"kind": "metadata", "platform": "cpu", "frozen_run": True}]
    for item in manifest["cases"]:
        methods = ["pinnfit", "pinnfit-xla", "jax-jvp", "jax-jet-ad"]
        if item["template"] in templates:
            methods += ["deepxde", "neurodiffeq"]
        for seed in manifest["seeds"]:
            for method in methods:
                total = .65 if method == "pinnfit" else 1 if method == "jax-jvp" else 1.5
                error = {"kappa": .01} if item["template"] == "inverse" else {}
                records.append({
                    "kind": "result", "status": "ok", "case": item["name"], "seed": seed, "method": method,
                    "steps": manifest["steps"], "initial_loss_difference": 0, "initial_gradient_difference": 0,
                    "total_s": total, "warm_s": .6 * total, "host_peak_rss_bytes": 1024,
                    "device_peak_allocated_bytes": None,
                    "validation": [{"field_relative_l2": .01,
                                    "field_relative_by_component": [.01, .01] if item["template"] == "system" else [.01],
                                    "coefficient_relative_error": error}],
                })
    records.append({"kind": "complete"})
    return records


@pytest.mark.parametrize("condition", ["pass", "relative_error", "missing"])
def test_scoring_requires_the_frozen_roster_and_comparable_field_accuracy(tmp_path, condition):
    rows = _fixture()
    if condition == "relative_error":
        candidate = next(r for r in rows if r.get("case") == "damped-oscillator" and r.get("method") == "pinnfit")
        candidate["validation"][0]["field_relative_by_component"][-1] = .018
    elif condition == "missing":
        rows.pop(2)
    raw = tmp_path / "suite.jsonl"
    raw.write_text("\n".join(json.dumps(r) for r in rows))
    response = subprocess.run([sys.executable, str(BENCHMARKS / "summarize_matched.py"), str(raw)],
                              check=True, capture_output=True, text=True, timeout=30)
    result = json.loads(response.stdout)
    assert result["gates_met"] is (condition == "pass")
    assert result["completed_roster"] is (condition != "missing")
    assert result["planned_pairs"] == 30
    assert result["accuracy_pairs"] == (29 if condition == "relative_error" else 30)
    assert result["upper_total_ratio"] == pytest.approx(.65)
