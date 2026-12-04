"""Replay the frozen multiscale mesh comparison with two installed XLA wheels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
from compare import _pair, emit


def wheel_info(python, wheel, env):
    script = """
from pathlib import Path
import json
import sys

sys.path.insert(0, sys.argv[1])
from compare import _versions, verify_wheel

dependencies = ("nexde", "numpy", "jax", "jaxlib", "jax-cuda12-pjrt", "jax-cuda12-plugin",
                "jax-cuda13-pjrt", "jax-cuda13-plugin")
wheel = Path(sys.argv[2])
print(json.dumps({"name": wheel.name, "sha256": verify_wheel(wheel), "versions": _versions(dependencies)}))
"""
    run = subprocess.run([python, "-c", script, str(HERE), str(wheel)], env=env, text=True,
                         capture_output=True, check=True, timeout=30)
    return json.loads(run.stdout)


def trial(args, env, arm, method, python, seed, gradient, case):
    child_env = env.copy()
    if args.device == "cuda":
        child_env["CUDA_CACHE_DISABLE"] = "1"
    command = [python, str(HERE / "compare.py"), "--worker", "--device", args.device, "--seed", str(seed),
               "--method", method, "--gradient", str(gradient)]
    if args.smoke:
        command.append("--smoke")
    started = perf_counter()
    try:
        run = subprocess.run([*command, "--started", repr(started)], env=child_env, text=True,
                             capture_output=True, timeout=args.timeout)
        if run.returncode:
            raise RuntimeError(run.stderr[-4000:])
        outcome = json.loads(run.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        outcome = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": case, "method": arm, "seed": seed,
            "process_wall_s": perf_counter()-started, **outcome}


def replay(args, plan):
    import numpy as np

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    devices = {"cpu": "cpu-xla", "cuda": "cuda-xla"}
    gpu = None
    if args.device == "cuda":
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if not visible or "," in visible:
            raise ValueError("select one CUDA device in CUDA_VISIBLE_DEVICES")
        gpu = subprocess.check_output(["nvidia-smi", "-i", visible, "--query-gpu=name,driver_version,memory.total",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
    current = wheel_info(sys.executable, args.wheel, env)
    reference = wheel_info(args.reference_python, args.reference_wheel, env)
    if reference["versions"]["nexde"] != "0.9.4.dev54" or current["versions"]["nexde"] != "0.9.4.dev55":
        raise ValueError("supply the dev54 reference and dev55 candidate wheels")
    if any(current["versions"][name] != expected for name, expected in reference["versions"].items()
           if name != "nexde"):
        raise ValueError("the candidate and reference must use the same numerical runtime versions")

    arms = {"dev55": ("nexde-xla", sys.executable), "dev54": ("nexde-xla", args.reference_python),
            "jax": ("jax", args.reference_python)}
    seeds = plan["seeds"][:1] if args.smoke else plan["seeds"]
    spec = plan["case"]
    sources = [Path(__file__), HERE/"compare.py", HERE/"plan.json", HERE/"PLAN.md", HERE/"XLA_REPLAY_PLAN.md",
               *(HERE.parent/name for name in ("compare_graph.py", "mesh_workload.py")),
               *(BENCHMARKS/name for name in ("compare_nexde.py", "matched.py", "matched_adapters.py",
                                               "matched_targets.py", "summarize_matched.py"))]
    emit({"kind": "metadata", "device": args.device, "route": devices[args.device], "system": platform.platform(),
          "gpu": gpu, "case": spec, "seeds": seeds, "frozen_run": not args.smoke,
          "wheels": {"dev55": current, "dev54": reference},
          "inputs_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in sources}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-mesh-xla-") as directory:
        for seed in seeds:
            order = list(arms)
            random.Random(seed).shuffle(order)
            rows, directions = {}, {}
            for arm in order:
                method, python = arms[arm]
                label = Path(directory)/f"{seed}-{arm}.npy"
                row = rows[arm] = trial(args, env, arm, method, python, seed, label, spec["name"])
                emit(row)
                if row["status"] == "ok":
                    directions[arm] = np.load(label, allow_pickle=False)
                else:
                    errors += 1
            for reference_arm in ("dev54", "jax"):
                emit(_pair(rows["dev55"], rows[reference_arm], directions, spec, plan, require_observed=True))
    emit({"kind": "complete", "trials": len(seeds)*len(arms), "errors": errors})
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--reference-python", required=True)
    parser.add_argument("--reference-wheel", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--timeout", type=float, default=300)
    return replay(parser.parse_args(), json.loads((HERE/"plan.json").read_text()))


if __name__ == "__main__":
    raise SystemExit(main())
