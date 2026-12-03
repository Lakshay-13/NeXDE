"""Check the installed Fourier model's mixed periodic partials and residual path."""

import argparse
import json

import numpy as np

from nexde import FourierOperator, Term, Trainer, field, residual_values


def run(device, dtype):
    nx, ny = shape = (12, 13)
    coordinates = {"x": (0, 2*np.pi), "y": (0, 4*np.pi)}
    model = FourierOperator(coordinates, shape, ("f",), modes=1, width=1, layers=1, periodic=True,
                            activation="identity", positional_encoding=False, device=device, dtype=dtype)
    parameters = [np.zeros_like(weight) for weight in model.host_parameters()]
    for block in (0, 2, len(parameters)-2):
        parameters[block][0, 0] = 1.
    backend = model.backend
    with backend.scope():
        model.parameters = tuple(backend.array(weight) for weight in parameters)
        backend.evaluate(model.parameters)
    x, y = np.meshgrid(2*np.pi*np.arange(nx)/nx, 4*np.pi*np.arange(ny)/ny, indexing="ij")
    analytic = np.sin(2*x+1.5*y)[None, ..., None]
    second_key, fourth_key = (0, 1), (0, 0, 1, 1)
    derivatives = model.derivatives(analytic, (second_key, fourth_key))
    error_second = float(np.max(np.abs(derivatives[second_key] + 3*analytic)))
    error_fourth = float(np.max(np.abs(derivatives[fourth_key] - 9*analytic)))
    u, f = field(0), field(1)
    residual = u.d(0, 1) + 3*f
    points = model.training_points(analytic)
    residual_error = float(np.max(np.abs(residual_values(model, points, residual)[0])))
    trainer = Trainer(model, (Term(points, residual),))
    training_loss = trainer.loss()
    assert derivatives[second_key].dtype.name == dtype
    limits = (3e-11, 1e-9) if dtype == "float64" else (3e-5, 6e-4)
    assert max(error_second, residual_error) < limits[0], (device, error_second, residual_error)
    assert error_fourth < limits[1], (device, error_fourth)
    assert training_loss < limits[0]**2, (device, training_loss)
    return {"device": backend.device, "dtype": dtype, "shape": shape, "mixed_second_max_error": error_second,
            "mixed_fourth_max_error": error_fourth, "residual_max_error": residual_error, "training_loss": training_loss}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.dtype), allow_nan=False))
