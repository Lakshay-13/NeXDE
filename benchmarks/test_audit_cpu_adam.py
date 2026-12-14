import json
from copy import deepcopy

import pytest

from audit_cpu_adam import BENCHMARKS, DATA, audit, check_trial


def test_reconstructs_the_published_cpu_result():
    result = audit()
    assert result["qualified_pairs"] == 42
    assert set(result["wins"].values()) == {42}
    assert result["max_relative_final_loss_difference"] == pytest.approx(0.0019770088)
    linux = result["linux_poisson2d_8192"]
    assert linux["nexde"]["warm_s"] > linux["nexde-xla"]["warm_s"]
    assert linux["nexde"]["host_peak_rss_bytes"] < linux["nexde-xla"]["host_peak_rss_bytes"]


@pytest.mark.parametrize("change", [{"observed_updates": 1499}, {"warm_s": 0.5}, {"host_peak_rss_bytes": 0}])
def test_rejects_changed_counts_or_resource_measurements(change):
    path = DATA / "published-dev64-three-seed/deepxde.jsonl"
    trial = next(row for row in map(json.loads, path.read_text().splitlines()) if row["kind"] == "result")
    plan = json.loads((BENCHMARKS / "matched_suite.json").read_text())
    case = next(row for row in plan["cases"] if row["name"] == trial["case"])
    check_trial(trial, 1500, case)
    with pytest.raises(ValueError):
        check_trial({**deepcopy(trial), **change}, 1500, case)


def test_readme_contains_audited_cpu_time_and_memory():
    readme = (BENCHMARKS.parent / "README.md").read_text()
    mib = 2 ** 20
    for row in audit()["direct"]:
        a, b = row["nexde"], row["control"]
        expected = (f"| {a['total_s']:.3f} / {b['total_s']:.3f} | {a['warm_s']:.3f} / {b['warm_s']:.3f} | "
                    f"{a['host_peak_rss_bytes'] / mib:.1f} / {b['host_peak_rss_bytes'] / mib:.1f} |")
        assert expected in readme
