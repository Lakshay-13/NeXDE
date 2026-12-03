"""Fit independent seeded models from Python and aggregate their predictions."""

import json

from nexde import RepeatResult, example, solve


def repeat_inverse() -> RepeatResult:
    fits = solve(example("inverse"), steps=800, repeats=4, workers=2, seeds=[19, 27, 41, 53])
    assert isinstance(fits, RepeatResult)
    return fits


if __name__ == "__main__":
    fits = repeat_inverse()
    print(json.dumps({"report": fits.report, "predictions": fits.predict([[.25], [.5]]).tolist()},
                     allow_nan=False))
