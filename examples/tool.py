"""Use nexde as a Python tool with a JSON-compatible return value."""

import json

from nexde import example, fit_and_predict, fit_predict_schema as input_schema


if __name__ == "__main__":
    print(json.dumps(fit_and_predict(example("inverse"), [{"x": .25}, {"x": .5}]), allow_nan=False))
