"""Verify an installed mesh model's training, storage and analytic derivatives."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from nexde import MeshData, MeshOperator, __version__, device_info, load_model, residual_values, field


HERE = Path(__file__).resolve().parent


def verify(example_root, device, dtype, compile):
    sys.path.insert(0, str(example_root / "examples"))
    from mesh_operator import fit_mesh
    sys.path.insert(0, str(example_root / "tests"))
    from test_mesh_operator import tetrahedra, triangles

    mesh2 = triangles(7, 8, 2093)
    mesh3 = tetrahedra(5)
    errors = dict()
    float32 = dtype == "float32"
    threshold = 6e-4 if float32 else 1e-10
    with tempfile.TemporaryDirectory() as temp:
        for axes, mesh, partials in ((("x", "y"), mesh2, {(0, 1): 2., (1, 1): 6.}),
                                     (("x", "y", "z"), mesh3, {(0, 1): 2., (1, 1): 6., (0, 2): -1.})):
            checkpoint = Path(temp) / f"graph-{len(axes)}.npz"
            x, y, *extra = mesh.vertices.T
            z = extra[0] if extra else 0.
            source = 1 + 2*x*y + 3*y*y - x*z
            data = MeshData(mesh, {"f": source})
            base = MeshOperator(axes, ("f",), width=1, layers=1, activation="identity", positional_encoding=False)
            weights = [np.zeros_like(p) for p in base.host_parameters()]
            weights[0][0, 0] = weights[-2][0, 0] = 1.
            model = MeshOperator(axes, ("f",), width=1, layers=1, activation="identity",
                                 positional_encoding=False, parameters=weights, device=device, dtype=dtype)
            model.save(checkpoint)
            reopened = load_model(checkpoint, device=device, dtype=dtype)
            np.testing.assert_array_equal(reopened.predict(data), model.predict(data))
            np.testing.assert_allclose(reopened.predict(data)[:, 0], source, atol=threshold, rtol=0.)
            values = reopened.derivatives(data, partials)
            for key, exact in partials.items():
                error = float(np.abs(values[key] - exact).max())
                if error > threshold:
                    raise AssertionError(f"incorrect derivative {axes} {key}: {error} > {threshold}")
                errors[f"{len(axes)}:{key}"] = error
            residual, = residual_values(reopened, data, field().d(1, 0)-2.)
            np.testing.assert_allclose(residual, 0, atol=threshold, rtol=0.)
    report = fit_mesh(device, dtype, compile=compile)
    if report["device"] != device or report["dtype"] != dtype or report["compile"] != compile:
        raise RuntimeError(f"the requested route or precision was changed: {report}")
    return dict(version=__version__, device_info=device_info(device, dtype=dtype),
                polynomial_max_errors=errors, polynomial_absolute_tolerance=threshold, training=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example_root", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    options = parser.parse_args()
    print(json.dumps(verify(options.example_root, options.device, options.dtype, options.compile), allow_nan=False))


if __name__ == "__main__":
    main()
