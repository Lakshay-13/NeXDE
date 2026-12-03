"""Verify checkpoint continuity between two installed curved quadrature releases."""

import argparse
import json
from pathlib import Path

import nexde
import numpy as np

from compare_curved_refinement import problem


def snapshot(fit, points):
    term = fit.trainer.terms[0]
    return {"predictions": fit.predict(points), "points": term.points, "weights": term.sample_weights}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["previous", "candidate"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw = problem("annulus-peak", "adaptive", 111, "fixed-work")
    theta = 2*np.pi*np.arange(79)/79
    points = .8*np.column_stack((np.cos(theta), np.sin(theta)))
    saved = args.directory/"previous.npz"
    expected = args.directory/"before-next-refresh.npz"
    if args.mode == "previous":
        assert nexde.__version__ == "0.9.4.dev25"
        fit = nexde.solve(raw, steps=12)
        fit.save(saved)
        np.savez(expected, **snapshot(nexde.solve(raw, resume=saved, steps=5), points))
        return

    assert nexde.__version__ == "0.9.4.dev26"
    full = nexde.solve(raw, resume=saved, steps=20)
    part = nexde.solve(raw, resume=saved, steps=5)
    previous = snapshot(part, points)
    with np.load(expected, allow_pickle=False) as archive:
        for name, values in previous.items():
            np.testing.assert_array_equal(archive[name], values)
    next_checkpoint = args.directory/"candidate.npz"
    part.save(next_checkpoint)
    resumed = nexde.solve(raw, resume=next_checkpoint, steps=15)
    later = snapshot(resumed, points)
    for name, values in snapshot(full, points).items():
        np.testing.assert_array_equal(later[name], values)
    report = resumed.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    assert report["target_met"] and report["points"] <= 600
    print(json.dumps({"baseline": "0.9.4.dev25", "candidate": nexde.__version__,
                      "device": "cpu", "dtype": "float64",
                      "before_next_refresh": {"equal_predictions": len(points),
                                              "identical_points_and_weights": len(previous["points"])},
                      "continued": {"equal_predictions": len(points),
                                    "identical_points_and_weights": len(later["points"]),
                                    "target_met": report["target_met"]}}, indent=2))


if __name__ == "__main__":
    main()
