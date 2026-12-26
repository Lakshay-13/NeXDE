"""Execute installed-wheel pairs using the frozen 0.14.2 benchmark workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import compare_cpu_lbfgs as lb
import compare_nexde as adam

os.environ.update(dict.fromkeys(lb.THREADS, "1"))
os.environ.update(JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  PYTORCH_ENABLE_MPS_FALLBACK="0", JULIA_NUM_THREADS="1")

import numpy as np

CFG = json.loads(adam.FROZEN.read_text())
CASES = {s["name"]: s for s in json.loads((HERE/"matched_suite.json").read_text())["cases"]}
PRIMARY = CFG["published_cases"]
FULL = lb.PLAN.with_name("poisson-600-plan.json")
WORK = (("poisson2d", 1500), ("heat1d-large", 1500), ("poisson2d", 600),
        ("heat1d-large", 150), ("poisson2d", 150))


def jobs(scope):
    if scope == "diagnostic":
        return [(key, 1500) for key in CASES if key not in PRIMARY]
    if scope in ("metal", "cuda"):
        return [(key, 1500) for key in [*PRIMARY, "burgers1d", "inverse-diffusion", "damped-oscillator",
                                         "clamped-beam", "caputo"]]
    if scope == "cuda-lbfgs":
        return WORK[2:]
    return WORK


def arms(scope, steps):
    if scope == "controls":
        names = ["nexde-xla", *CFG["published_controls"], "neuralpde", "jax-jvp", "jax-jet-ad"]
        if steps != 1500:
            names.extend(["nexde-xla-native", "deepxde-native"])
        return names
    if scope == "cuda-controls":
        return [*CFG["published_controls"], "mlx-ad", "mlx-jet-ad"] if steps == 1500 else [
            *CFG["published_controls"], "jax-jvp", "jax-jet-ad", "deepxde-native"]
    if scope == "metal-controls":
        return list(CFG["published_controls"])[:-1] if steps == 1500 else []
    if scope == "cuda-default":
        return ["base-default", "nexde-cuda-torch"] if steps == 1500 else []
    if scope == "linux-xla":
        return ["nexde-xla", "jax-jvp", "jax-jet-ad"]
    return ["base", "candidate"] if steps == 1500 else [
        "base", "candidate", "base-native", "candidate-native"]


def runtime(config, label):
    return config.get(label, config.get(label.split("-")[0], config["base"]))


def environment(item):
    env = os.environ.copy()
    if "path" in item:
        env["PYTHONPATH"] = item["path"]
    return env


def check(config, labels):
    result = {}
    for label in sorted(labels - {"neuralpde"}):
        item = runtime(config, label)
        package, version = CFG["published_controls"].get(label, ("nexde", item["version"]))
        script = """
import sys,json,platform
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from compare_nexde import verify_wheel,_versions
from importlib.metadata import version
import nexde as nx
if version(sys.argv[2]) != sys.argv[3] or nx.__version__ != sys.argv[4]:
    raise RuntimeError("unexpected installation")
assert nx.jets.cpu_acceleration_available()
info=dict(python=platform.python_version(),versions=_versions(
    [sys.argv[2],"nexde","numpy","torch","scipy","mlx","jax","jaxlib"]))
if sys.argv[5]:
    wheel=Path(sys.argv[5])
    info.update(wheel=wheel.name,sha256=verify_wheel(wheel))
print(json.dumps(info))
"""
        out = subprocess.check_output([item["python"], "-c", script, str(HERE), package, version,
                                      item["version"], item.get("wheel", "")], env=environment(item), timeout=90)
        result[label] = json.loads(out)
    return result


def worker(args, config, label, name, seed, steps, directory):
    item = runtime(config, label)
    method = {"base": "nexde", "candidate": "nexde", "base-default": "nexde-cuda-torch",
              "base-native": "nexde-native", "candidate-native": "nexde-native"}.get(label, label)
    record = dict(case=name, seed=seed, method=label, device=args.device, budget=steps, kind="result")
    start = time.perf_counter()
    direction = None
    try:
        if label == "neuralpde":
            args.julia = os.environ["JULIA"]
            if steps == 1500:
                from compare_neuralpde import neuralpde_trial
                args.project = os.environ["JULIA_PROJECT"]
                row, direction = neuralpde_trial(args, CASES[name], seed, steps, directory)
            else:
                from compare_neuralpde_lbfgs import julia_trial
                args.project = os.environ["LBFGS_PROJECT"]
                args.smoke = False
                plan = json.loads((lb.PLAN if steps == 150 else FULL).read_text())
                row, direction = julia_trial(args, dict(os.environ), CASES[name], seed, directory, plan)
        else:
            path = directory / "initial.npy"
            cmd = [item["python"]]
            if steps == 1500:
                cmd += [str(HERE/"compare_nexde.py"), "--device", args.device]
            elif args.device == "cuda":
                cmd += [str(HERE/"compare_cuda_lbfgs.py"), "--panel", "primary" if steps == 150 else "poisson-600"]
            else:
                cmd += ["-c", "import sys;from pathlib import Path;sys.path.insert(0,sys.argv.pop(1));"
                        "import compare_cpu_lbfgs as b;b.PLAN=Path(sys.argv.pop(1));sys.exit(b.main())",
                        str(HERE), str(lb.PLAN if steps == 150 else FULL)]
            cmd += ["--worker", "--method", method, "--case", name, "--gradient", str(path), "--seed", str(seed)]
            env = environment(item)
            start = time.perf_counter()
            run = subprocess.run([*cmd, "--started", str(start)], env=env, capture_output=True,
                                 text=True, timeout=args.timeout)
            wall = time.perf_counter()-start
            if run.returncode:
                raise RuntimeError(f"exit {run.returncode} {run.stderr[-2600:]}")
            row = json.loads(run.stdout)
            direction = np.load(path, allow_pickle=False)
            row["process_wall_s"] = wall
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        row = {"status": "error", "reason": str(exc)}
    row.setdefault("process_wall_s", time.perf_counter()-start)
    if direction is not None:
        row["gradient"] = np.asarray(direction, dtype=np.float64).tolist()
    return {**row, **record}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["core", "controls", "diagnostic", "metal", "cuda",
                                         "cuda-lbfgs", "cuda-default", "metal-controls", "cuda-controls", "linux-xla"])
    parser.add_argument("config", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.device = args.scope.split("-")[0] if args.scope.startswith(("metal", "cuda")) else "cpu"
    config = json.loads(args.config.read_text())
    work = jobs(args.scope)
    environments = check(config, {name for _, steps in work for name in arms(args.scope, steps)})
    args.directory.mkdir(exist_ok=args.resume)
    metadata = dict(scope=args.scope, machine=platform.platform(), threads=1, device=args.device,
                    versions=environments, work=work, seeds=CFG["seeds"],
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            [*HERE.glob("*.py"), *HERE.glob("*.json"), Path(__file__), lb.PLAN, FULL]})
    meta = args.directory/"metadata.json"
    data = json.dumps(metadata, sort_keys=True, indent=2)
    if meta.exists() and data != meta.read_text():
        raise RuntimeError("inputs changed since this run")
    meta.write_text(data)
    for index, (name, steps) in enumerate(work):
        for j, seed in enumerate(CFG["seeds"]):
            methods = arms(args.scope, steps)
            if not methods:
                continue
            start = (index+j) % len(methods)
            for label in methods[start:]+methods[:start]:
                dest = args.directory/f"{name}-{steps}-{seed}-{label}.json"
                if args.resume and dest.exists():
                    continue
                with tempfile.TemporaryDirectory() as folder:
                    row = worker(args, config, label, name, seed, steps, Path(folder))
                row["utc_finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(dest)
                print(dest.name, row["status"], round(row["process_wall_s"], 4),
                      row.get("final_loss", str(row.get("reason", ""))[-90:]), flush=True)


if __name__ == "__main__":
    main()
