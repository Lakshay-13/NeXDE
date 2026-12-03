"""Verify checkpoint migration from separately installed pinned legacy wheels."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from compare_nexde import verify_wheel
from nexde import MLP, __version__, solve


WEIGHTS = """
from importlib.metadata import version
from pathlib import Path
import sys
import numpy as np
from pinnrun import MLP

assert version('pinnrun') == '0.1.6'
root = Path(sys.argv[1])
model = MLP((1, 9, 7, 1), seed=131)
model.save(root/'weights.npz')
points = np.linspace(.03, .97, 33)[:, None]
np.save(root/'weight-predictions.npy', model.predict(points), allow_pickle=False)
"""


OPTIMIZER = """
from importlib.metadata import version
import json
from pathlib import Path
import sys
import numpy as np
from pinnfit import example, solve

assert version('pinnfit') == '0.6.0'
root = Path(sys.argv[1])
problem = example('poisson')
problem['training']['seed'] = 197
(root/'problem.json').write_text(json.dumps(problem))
solve(problem, steps=11).save(root/'optimizer.npz')
points = np.linspace(.025, .975, 29)[:, None]
expected = solve(problem, steps=24).predict(points)
np.save(root/'resumed-predictions.npy', expected, allow_pickle=False)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--pinnrun-python", type=Path, required=True)
    parser.add_argument("--pinnfit-python", type=Path, required=True)
    args = parser.parse_args()
    checksum = verify_wheel(args.wheel)
    with TemporaryDirectory(prefix="nexde-migration-") as scratch:
        root = Path(scratch)
        for python, scenario in ((args.pinnrun_python, WEIGHTS), (args.pinnfit_python, OPTIMIZER)):
            subprocess.run([str(python.absolute()), "-c", scenario, str(root)], check=True, timeout=90)
        model = MLP.load(root/"weights.npz")
        converted = model.predict(np.linspace(.03, .97, 33)[:, None])
        expected = np.load(root/"weight-predictions.npy", allow_pickle=False)
        np.testing.assert_allclose(converted, expected, rtol=2e-12, atol=1e-13)
        problem = json.loads((root/"problem.json").read_text())
        resumed = solve(problem, resume=root/"optimizer.npz", steps=13)
        field = resumed.predict(np.linspace(.025, .975, 29)[:, None])
        direct = np.load(root/"resumed-predictions.npy", allow_pickle=False)
        np.testing.assert_allclose(field, direct, rtol=2e-12, atol=1e-13)
        assert resumed.report["iterations"] == 24
    for module in ("pinnrun", "pinnfit"):
        result = subprocess.run([sys.executable, "-m", module, "--version"], text=True, capture_output=True,
                                check=True, timeout=20)
        assert json.loads(result.stdout) == {"name": "nexde", "version": __version__}
    print(json.dumps({"wheel_sha256": checksum, "nexde": __version__, "status": "passed",
                      "weights_from": "pinnrun 0.1.6", "weight_rows": len(converted),
                      "weight_max_delta": float(np.max(np.abs(converted-expected))),
                      "optimizer_from": "pinnfit 0.6.0", "optimizer_iterations": resumed.report["iterations"],
                      "resumed_rows": len(field), "resumed_max_delta": float(np.max(np.abs(field-direct)))},
                     allow_nan=False))


if __name__ == "__main__":
    main()
