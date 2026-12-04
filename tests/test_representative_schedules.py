"""Check that a staged inverse result cannot replace an original Adam score."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
DRIVER = BENCHMARKS / "compare_representative_schedules.py"


def fixture():
    manifest = json.loads((BENCHMARKS / "target_suite.json").read_text())
    config = json.loads((BENCHMARKS / "nexde_compare.json").read_text())
    seed_list = config["seeds"]
    references = manifest["platforms"]["cuda"]["references"]
    inverse = ("inverse-diffusion", "inverse-field")
    cases = [item["name"] for item in manifest["cases"]]
    rows = [{
        "kind": "metadata", "device": "cuda", "frozen_run": True, "seeds": seed_list, "cases": cases,
        "staged_schedule": {"cases": list(inverse), "adam_updates": 200, "readout_updates": 20,
                            "metal_compile": False, "other_cases": "original primary Adam route"},
    }]
    for case in cases:
        methods = ["nexde", "nexde-cuda-torch"]
        if case in inverse:
            methods.append("nexde-readout")
        times = {method: 1. for method in references}
        times.update({"nexde": .65, "nexde-cuda-torch": .92, "nexde-readout": .75})
        for seed in seed_list:
            for method in (*methods, *references):
                total = times[method]
                steps = 220 if method == "nexde-readout" else config["steps"]
                rows.append({
                    "kind": "result", "case": case, "seed": seed, "method": method, "status": "ok",
                    "steps": steps, "observed_updates": steps, "dtype": "float32",
                    "total_s": total, "warm_s": .6*total, "time_to_target": {"elapsed_s": .8*total},
                    "validation": [{"field_relative_l2": .01, "updates": steps}], "final_loss": .001,
                    "host_peak_rss_bytes": 2000, "device_peak_allocated_bytes": 1000,
                })
            for method in methods:
                for ref in references:
                    qualified = (case, method, seed) != ("inverse-diffusion", "nexde", seed_list[-1])
                    rows.append({
                        "kind": "pair", "case": case, "seed": seed, "candidate": method, "comparator": ref,
                        "initial_matched": True, "comparator_within_accuracy": True,
                        "qualified": qualified, "target_qualified": True,
                        "total_ratio": times[method], "warm_ratio": times[method], "target_ratio": times[method],
                    })
    rows.append({"kind": "complete", "errors": 0})
    return rows


@pytest.mark.parametrize("different_schedule", (False, True))
def test_representative_scores_preserve_the_original_adam_failure(tmp_path, different_schedule):
    rows = fixture()
    if different_schedule:
        rows[0]["staged_schedule"]["cases"] = ["inverse-diffusion"]
    raw = tmp_path / "representative.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    score = subprocess.run([sys.executable, str(DRIVER), "--summary", str(raw)],
                           text=True, capture_output=True, timeout=30)
    if different_schedule:
        assert score.returncode != 0
        assert "different staged schedule" in score.stderr
        return
    assert score.returncode == 0, score.stderr
    result = json.loads(score.stdout)
    original = result["original_adam"]["summary"]["fixed_total"]
    staged = result["staged_inverse"]["summary"]["fixed_total"]
    assert original["qualified"] == 38
    assert original["passes_15_percent"] is False
    assert staged["qualified"] == 33
    assert staged["passes_15_percent"] is False
    assert result["staged_inverse"]["summary"]["target"]["qualified"] == 39
    for case in ("inverse-diffusion", "inverse-field"):
        methods = [r["method"] for r in result["staged_inverse"]["pairs"] if r["case"] == case]
        assert methods[:3] == ["nexde-readout"] * 3


@pytest.mark.parametrize("require_observed", (False, True))
def test_equal_update_score_requires_matched_loss_and_completed_updates(tmp_path, require_observed):
    rows = fixture()
    if require_observed:
        rows[0]["require_observed_updates"] = True
    seeds = rows[0]["seeds"]
    refs = json.loads((BENCHMARKS / "target_suite.json").read_text())["platforms"]["cuda"]["references"]
    for row in rows:
        if row.get("seed") != seeds[0]:
            continue
        if row.get("method") in refs and row["case"] == "poisson2d-8192":
            del row["observed_updates"]
        if row.get("method") != "nexde":
            continue
        if row["case"] == "clamped-beam":
            row["final_loss"] = .001051
        elif row["case"] == "heat1d-8192":
            row["validation"][-1]["updates"] -= 1
        elif row["case"] == "caputo":
            row["final_loss"] = .001049
        elif row["case"] == "condition-bundle":
            row["observed_updates"] = row["steps"] - 1
        elif row["case"] == "inverse-field":
            del row["observed_updates"]
    raw = tmp_path / "equal-updates.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    score = subprocess.run([sys.executable, str(DRIVER), "--summary", str(raw)],
                           check=True, text=True, capture_output=True, timeout=30)
    result = json.loads(score.stdout)["original_adam"]
    expected = 33 if require_observed else 35
    assert result["summary"]["fixed_total"]["qualified"] == expected
    assert result["summary"]["warm"]["qualified"] == expected
    assert result["summary"]["target"]["qualified"] == 39
    pairs = {r["case"]: r for r in result["pairs"] if r["method"] == "nexde" and r["seed"] == seeds[0]}
    assert not pairs["clamped-beam"]["fixed_total"]["matched_final_loss"]
    assert not pairs["clamped-beam"]["fixed_total"]["qualifies"]
    assert "fixed_total" not in pairs["heat1d-8192"]
    assert "fixed_total" not in pairs["condition-bundle"]
    assert ("fixed_total" in pairs["inverse-field"]) is not require_observed
    assert ("fixed_total" in pairs["poisson2d-8192"]) is not require_observed
    assert pairs["caputo"]["fixed_total"]["matched_final_loss"]
    assert pairs["caputo"]["fixed_total"]["qualifies"]
