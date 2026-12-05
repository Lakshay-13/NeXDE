"""Compare public import startup from two installed NeXDE wheels."""

import argparse
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter

from compare_nexde import _versions, emit, verify_wheel


CASES = {
    "namespace": "import nexde",
    "trainer": "from nexde import MLP, Term, Trainer, coordinate, field",
    "problem": "from nexde import Solver, Condition, Grid",
    "legacy": "from pinnfit import MLP, Term, Trainer, coordinate, field",
    "agent-tools": "from nexde import capabilities; result = capabilities()",
}
REPETITIONS = 24
HERE = Path(__file__).resolve().parent


def verify_baseline(python, wheel):
    source = ("import json, sys; from pathlib import Path; from compare_nexde import verify_wheel, _versions; "
              "print(json.dumps({'sha256': verify_wheel(Path(sys.argv[1])), "
              "'versions': _versions(('nexde', 'numpy', 'mlx'))}))")
    return json.loads(subprocess.check_output([python, "-c", source, str(wheel)], text=True, cwd=HERE, timeout=20))


def trial(python, script):
    start = perf_counter()
    output = subprocess.check_output([python, "-c", script], text=True, timeout=15)
    return {"total_s": perf_counter() - start, **json.loads(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--baseline-wheel", required=True, type=Path)
    parser.add_argument("--baseline-python", required=True)
    args = parser.parse_args()
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    baseline_python = os.path.abspath(args.baseline_python)
    baseline = verify_baseline(baseline_python, args.baseline_wheel.absolute())
    candidate = {"sha256": verify_wheel(args.wheel), "versions": _versions(("nexde", "numpy", "mlx"))}
    if any(candidate["versions"][name] != baseline["versions"][name] for name in ("numpy", "mlx")):
        raise ValueError("both installs need identical NumPy and MLX versions")
    pythons = {"candidate": sys.executable, "baseline": baseline_python}
    emit({"kind": "metadata", "cases": list(CASES), "repetitions": REPETITIONS,
          "candidate": {"wheel": args.wheel.name, **candidate},
          "baseline": {"wheel": args.baseline_wheel.name, **baseline}})
    for index in range(REPETITIONS):
        for label, instructions in CASES.items():
            order = list(pythons)
            Random(index + len(label)).shuffle(order)
            source = ("import json, sys\nfrom time import perf_counter\n"
                      f"start = perf_counter()\n{instructions}\nelapsed = perf_counter() - start\n"
                      "print(json.dumps({'import_s': elapsed, "
                      "'modules': sum(name.startswith('nexde.') for name in sys.modules)}))")
            for route in order:
                emit({"kind": "result", "case": label, "route": route, "run": index,
                      **trial(pythons[route], source)})
    emit({"kind": "complete", "processes": len(pythons)*len(CASES)*REPETITIONS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
