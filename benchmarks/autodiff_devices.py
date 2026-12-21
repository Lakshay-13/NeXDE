"""Small installed-wheel correctness and continuation check on a real selected device."""
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

import nexde as nx


class Net(nx.Module):
    def __init__(self):
        self.a = nx.Linear(2, 6)
        self.b = nx.Linear(6, 1)

    def forward(self, x):
        return self.b(self.a(x).tanh()) + .1*x[:, :1].sin()


def run(device, backend, precision):
    points = np.array([[.1, .2], [.3, .4], [.8, .3]])
    solver = nx.solver_2d((0, 1), (0, 1), "D(u,x,y)+u", model=Net,
                          additional_loss=lambda c: (c.fields["u"] - c.coords["x"].sin()).square().mean(),
                          training=dict(interior=48, seed=7, validation=32))
    options = dict(backend=backend, device=device, dtype=precision)
    cpu = solver.fit(6, backend="native", dtype="float64")
    with TemporaryDirectory() as folder:
        path = Path(folder)/"resume.npz"
        first = solver.fit(3, **options)
        first.save(path)
        full = solver.fit(6, **options)
        split = solver.fit(3, resume=path, **options)
        assert full.report["device"] == device and full.report["backend"] == backend
        assert full.report["dtype"] == precision and split.report["resumed_from_iteration"] == 3
        assert not np.allclose(first(points), full(points))
        tol = 3e-5 if precision == "float32" else 1e-10
        for a, b in zip(full.model.host_parameters(), split.model.host_parameters(), strict=True):
            np.testing.assert_allclose(a, b, atol=tol, rtol=tol)
        keys = [(), (0,), (1,), (0, 1)]
        values = split.model.derivatives(points, keys)
        reference = cpu.model.derivatives(points, keys)
        for key in keys:
            np.testing.assert_allclose(values[key], reference[key], atol=tol, rtol=tol)
        worst = max(float(np.max(abs(values[k]-reference[k]))) for k in keys)
        print(nx.__version__, device, backend, precision, "max field/partial difference", worst, flush=True)


if __name__ == "__main__":
    for target in sys.argv[1:]:
        run(*target.split("/"))
