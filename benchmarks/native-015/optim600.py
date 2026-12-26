"""Additional Optim.jl control for Poisson, with the 600-update evaluation cap."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import sys

from panel import CASES, CFG, FULL, WORK
import compare_neuralpde_lbfgs as runner


def main(folder):
    folder.mkdir()
    plan = json.loads(FULL.read_text())
    extra = json.loads(runner.JULIA_PLAN.read_text())
    options = extra["optimizer_options"]
    options.update(iterations=plan["iteration_cap"], f_calls_limit=plan["scipy"]["maxfun"],
                   g_calls_limit=plan["scipy"]["maxfun"])
    options_path = folder/"options.json"
    options_path.write_text(json.dumps(extra, indent=2))
    runner.JULIA_PLAN = options_path
    args = SimpleNamespace(julia=os.environ["JULIA"], project=os.environ["LBFGS_PROJECT"],
                           smoke=False, timeout=600)
    name = next(case for case, count in WORK if count == 600)
    for seed in CFG["seeds"]:
        start = time.perf_counter()
        with TemporaryDirectory() as work:
            row, direction = runner.julia_trial(args, dict(os.environ), CASES[name], seed, Path(work), plan)
        result = {**row, "process_wall_s": time.perf_counter()-start, "seed": seed, "kind": "result",
                  "case": name, "method": "neuralpde", "device": "cpu", "budget": 600,
                  "settings_sha256": hashlib.sha256(options_path.read_bytes()).hexdigest(),
                  "gradient": None if direction is None else direction.tolist()}
        (folder/f"{seed}.json").write_text(json.dumps(result, allow_nan=False))
        runner.audit_julia(result, plan)
        print(seed, row["status"], row.get("accepted_iterations"), row.get("final_loss"), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).absolute())
