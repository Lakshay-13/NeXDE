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


@pytest.mark.parametrize("mismatch", [None, "updates", "final_loss"])
def test_report_accepts_scoped_direct_results_and_requires_comparable_updates_and_loss(tmp_path, mismatch):
    manifest = json.loads((BENCHMARKS / "nexde_compare.json").read_text())
    steps, seed = manifest["steps"], manifest["seeds"][1]
    metadata = {"kind": "metadata", "frozen_run": False, "require_observed_updates": True,
                "library": "deepxde", "cases": ["poisson2d"], "seeds": [seed]}
    metrics = {"kind": "result", "status": "ok", "case": "poisson2d", "seed": seed,
               "dtype": "float64", "steps": steps, "observed_updates": steps, "final_loss": .02,
               "total_s": 2., "warm_s": 1., "host_peak_rss_bytes": 1024,
               "device_peak_allocated_bytes": None, "time_to_target": None,
               "validation": [{"updates": steps, "field_relative_l2": .01}]}
    candidate = {**metrics, "method": "nexde"}
    if mismatch == "updates":
        candidate["observed_updates"] -= 1
    elif mismatch == "final_loss":
        candidate["final_loss"] = .04
    control = {**metrics, "method": "deepxde", "total_s": 4., "warm_s": 2.5}
    pair = {"kind": "pair", "case": "poisson2d", "seed": seed, "qualified": True}
    complete = {"kind": "complete", "trials": 2, "errors": 0}
    raw = tmp_path / "direct.jsonl"
    raw.write_text("\n".join(map(json.dumps, (metadata, candidate, control, pair, complete))))
    command = [sys.executable, str(BENCHMARKS / "summarize_nexde.py"), str(raw)]
    response = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    result, = json.loads(response.stdout)["published"]
    qualified = mismatch is None
    assert result["planned"] == 1 and result["qualified"] == int(qualified)
    assert result["total_ratio"] == (.5 if qualified else None)
    assert result["warm_ratio"] == (.4 if qualified else None)
    detail, = result["paired_seeds"]
    assert detail["seed"] == seed and detail["qualified"] is qualified
    assert detail["observed_updates"] == [candidate["observed_updates"], steps]
    assert detail["final_loss"] == [candidate["final_loss"], control["final_loss"]]

    metadata["library"] = None
    raw.write_text("\n".join(map(json.dumps, (metadata, candidate, control, pair, complete))))
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert rejected.returncode == 1
    assert "requires a full frozen run or a counted direct comparison" in rejected.stderr
