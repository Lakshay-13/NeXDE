"""Same-wheel CPU control on three additional seeds. Run with the installed 0.15.0 wheel."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from panel import CASES, CFG, FULL, WORK, adam, lb, np

SEEDS = (92911, 92917, 92923)


def run_child(args):
    # Only intercept the benchmark's constructor argument. The installed solver,
    # derivative kernels, optimizers and frozen scoring routines are unchanged.
    from unittest.mock import patch
    import matched_adapters
    import nexde as nx

    selected = []
    trainer = nx.Trainer

    def configure(*a, **kw):
        kw["compile"] = None if args.engine == "cpp" else False
        fit = trainer(*a, **kw)
        selected.append(fit.execution_engine)
        if selected != [args.engine]:
            raise RuntimeError(f"unexpected executor {selected}")
        return fit

    args.device, args.method, args.smoke, args.dev_steps = "cpu", "nexde", False, None
    if args.budget == 1500:
        with patch.object(matched_adapters, "Trainer", configure):
            adam._worker(args, CFG, CASES[args.case])
    else:
        with patch.object(nx, "Trainer", configure):
            plan = json.loads((lb.PLAN if args.budget == 150 else FULL).read_text())
            lb.emit(lb.worker(args, plan))
    if selected != [args.engine]:
        raise RuntimeError("missing engine check")


def run(args):
    import nexde
    if nexde.__version__ != "0.15.0":
        raise ValueError("requires 0.15.0")
    signature = adam.verify_wheel(args.wheel)
    with args.output.open("x") as out:
        for i, (name, count) in enumerate(WORK[:4]):
            for j, seed in enumerate(SEEDS):
                methods = ["cpp", "numpy"]
                if (i+j) % 2:
                    methods.reverse()
                for method in methods:
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp)/"initial.npy"
                        cmd = [sys.executable, __file__, "--case", name, "--budget", str(count),
                               "--seed", str(seed), "--engine", method, "--gradient", str(path)]
                        start = time.perf_counter()
                        child = subprocess.run([*cmd, "--started", str(start)], text=True,
                                               stdout=subprocess.PIPE, timeout=300, check=True)
                        elapsed = time.perf_counter()-start
                        row = dict(json.loads(child.stdout), process_wall_s=elapsed, device="cpu",
                                   budget=count, case=name, seed=seed, method=method, wheel_sha256=signature,
                                   gradient=np.load(path, allow_pickle=False).tolist())
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
                        print(method, name, count, seed, elapsed, row["final_loss"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", choices=("cpp", "numpy"))
    parser.add_argument("--case")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gradient", type=Path)
    parser.add_argument("--started", type=float)
    args = parser.parse_args()
    if args.engine:
        run_child(args)
    else:
        run(args)
