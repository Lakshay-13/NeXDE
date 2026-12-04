"""Run the 39-pair installed CUDA XLA replay against frozen independent controls."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
sys.path.insert(0, str(STARTUP))
import replay as startup  # noqa: E402


PRIOR = "nexde-dev42"
EXTERNAL = (*startup.INSTALLED_CONTROLS[1:], "mlx-ad")


def worker():
    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    if method == PRIOR:
        sys.argv[index] = startup.PRIOR
    elif method == "mlx-ad":
        with TemporaryDirectory(prefix="nexde-installed-mlx-ptx-") as cache:
            os.environ["MLX_PTX_CACHE_DIR"] = cache
            return startup.effort.matched.main()
    return startup.work()


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--reference-wheel", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    effort = startup.effort
    bench = effort.matched
    manifest = json.loads((bench.HERE / "target_suite.json").read_text())
    frozen = json.loads(bench.FROZEN.read_text())
    sources = (Path(effort.__file__), STARTUP / "replay.py", HERE / "INSTALLED_PLAN.md",
               startup.EFFORT / "shared_control.py")
    effort.__file__ = __file__
    effort.CASES = tuple((case["name"], seed) for case in manifest["cases"] for seed in frozen["seeds"])
    effort.CANDIDATES, effort.CONTROLS = ("xla-default",), (PRIOR, *EXTERNAL)
    effort.METHODS = (*effort.CANDIDATES, *effort.CONTROLS)
    os.environ["NEXDE_RECORD_ADAM_DISPATCH"] = "1"
    script = "from compare_nexde import verify_wheel; from pathlib import Path; import sys; verify_wheel(Path(sys.argv[1]))"
    subprocess.run([args.reference_python, "-c", script, str(args.reference_wheel)], check=True, timeout=30)
    prior_hash = sha256(args.reference_wheel.read_bytes()).hexdigest()
    original_trial, emit = bench._trial, bench.emit

    def trial(settings, method, case, seed, gradient):
        python = args.reference_python if method == PRIOR else None
        return original_trial(settings, method, case, seed, gradient, python=python)

    def record(row):
        if row["kind"] == "metadata":
            row.update(device="cuda", seeds=frozen["seeds"], frozen_run=True,
                       cases=[case["name"] for case in manifest["cases"]],
                       reference_wheel=args.reference_wheel.name, reference_sha256=prior_hash)
            row["versions"].update(bench._versions(("mlx", "pinnx")))
            row["inputs_sha256"].update({path.parent.name + "/" + path.name: sha256(path.read_bytes()).hexdigest()
                                         for path in sources})
        emit(row)

    bench._trial, bench.emit = trial, record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
