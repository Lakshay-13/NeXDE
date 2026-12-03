"""Check unsigned cells and equivalent signed graphs through the minimum NumPy wheel."""

from importlib.metadata import version
import json

import numpy as np

from nexde import MeshData, SimplexMesh, mesh_operator_solver


coords = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [.47, .54]])
cells = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
forcing = .5 + coords @ [.7, -.2]
signed = MeshData(SimplexMesh(coords, cells), {"f": forcing}, {"u": forcing})
unsigned = MeshData(SimplexMesh(coords, cells.astype(np.uint64)), {"f": forcing}, {"u": forcing})
solver = mesh_operator_solver(("x", "y"), ("f",), "u-f", width=6, layers=2,
                              activation="identity")
fit = solver.fit(unsigned, 80, optimizer="lbfgs", seed=124, validation=signed, accuracy_target=0.0001)
if not fit.report["validation"]["target_met"]:
    raise AssertionError(fit.report["validation"])
a, b = fit.predict((signed, unsigned))
np.testing.assert_array_equal(a, b)
print(json.dumps(dict(status="passed", version=version("nexde"), numpy=version("numpy"),
                      index_dtype=str(unsigned.mesh.cells.dtype), signed_unsigned_max_delta=float(abs(a-b).max()),
                      held_out=fit.report["validation"])))
