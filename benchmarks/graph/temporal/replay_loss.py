"""Replay CUDA temporal mesh loss evaluation across installed wheels."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from compare import HERE, _pair, _versions, emit, host_peak, verify_wheel, worker, within_target


def identify(python, wheel):
    program = """
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from compare import _versions, verify_wheel
names = ("nexde", "numpy", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin")
print(json.dumps({"file":Path(sys.argv[2]).name,"sha256":verify_wheel(Path(sys.argv[2])),"versions":_versions(names)}))
"""
    return json.loads(subprocess.check_output([python, "-c", program, str(HERE), str(wheel)], text=True))


def configure_control(method):
    from nexde import MeshOperator, Trainer

    fallback = Trainer.loss
    prepare = Trainer._compile_steps

    def steps(self):
        prepare(self)
        if method == "jax-value" and type(self.model) is MeshOperator:
            def loss_value(parameters, coefficients, weights=None):
                return sum(group.loss(parameters, coefficients, weights) for group in self.groups)
            self.value_graph = self.backend.compile(loss_value, True)

    def loss(self):
        if type(self.model) is not MeshOperator:
            return fallback(self)
        state = self.model
        with self.backend.scope():
            if method == "jax-inspect":
                value, _ = self._gradient_arrays()
            else:
                value = self.value_graph(state.parameters, state._coefficients, *self._weight_inputs)
            scalar = float(self.backend.host(value))
        if not math.isfinite(scalar):
            raise FloatingPointError("nonfinite objective")
        return scalar

    Trainer._compile_steps, Trainer.loss = steps, loss


def public_fit(args, plan):
    from nexde import mesh_operator_solver
    from temporal_mesh import case

    problem, meshes, _, moved, _ = case(args.dimensions, 3)
    fitter = mesh_operator_solver(**problem)
    fit = fitter.fit(meshes, plan["steps"], validation=moved, device="cuda-xla", dtype="float32", compile=True,
                     optimizer="adam", seed=args.seed, lr_schedule=tuple(map(tuple, plan["learning_rates"])),
                     record_every=50, accuracy_target=plan["target"], stop_on_target=False)
    elapsed = perf_counter() - args.started
    report = fit.report
    if report["device"] != "cuda-xla" or report["dtype"] != "float32" or not report["compile"]:
        raise RuntimeError("the fit changed the requested CUDA route, dtype, or compilation mode")
    check = report["validation"]
    device_memory = fit.model.backend.jax_device.memory_stats().get("peak_bytes_in_use")
    emit({"status":"ok", "device":"cuda", "dtype":"float32", "steps":plan["steps"], "observed_updates":report["steps"],
          "initial_loss":report["initial_training_loss"],"final_loss":report["final_training_loss"],
          "total_s":elapsed,"solver_s":report["time_seconds"]["total"],"fit_s":report["time_seconds"]["fit"],
          "prepare_s":report["time_seconds"]["prepare"],
          "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": device_memory,
          "validation":[{"field_relative_l2":check["relative_l2_error"],
                         "field_relative_by_component":[row["relative_l2_error"] for row in check["fields"].values()],
                         "coefficient_relative_error":{},"updates":report["steps"]}]})


def public_comparison(candidate, control, plan):
    record = {"kind":"public_pair","case":candidate["case"],"seed":candidate["seed"],"qualified":False}
    if candidate["status"]!="ok" or control["status"]!="ok":
        return record
    loss_delta = abs(candidate["final_loss"]-control["final_loss"])
    loss_limit = max(plan["final_loss_absolute_tolerance"]["float32"],
                     plan["final_loss_relative_tolerance"]*control["final_loss"])
    a, b = candidate["validation"][-1], control["validation"][-1]
    spec = {"field_error":plan["target"]}
    accuracy = (within_target(a,spec) and within_target(b,spec) and
                all(left <= plan["paired_relative_error_multiplier"]*right + plan["paired_relative_error_floor"]
                    for left,right in zip(a["field_relative_by_component"],b["field_relative_by_component"],strict=True)))
    initial = abs(candidate["initial_loss"]/control["initial_loss"]-1)
    count = all(row["observed_updates"]==plan["steps"] for row in (candidate,control))
    return {**record,"qualified":bool(count and accuracy and initial<=2e-5 and loss_delta<=loss_limit),
            "same_updates":count,"initial_loss_relative_delta":initial,"final_loss_absolute_delta":loss_delta,
            "total_ratio":candidate["total_s"]/control["total_s"],"fit_ratio":candidate["fit_s"]/control["fit_s"]}


def trial(python, args, arm, dim, seed, gradient):
    method, public = arm
    started = perf_counter()
    command = [python,__file__,"--worker","--method",method,"--dimensions",str(dim),"--seed",str(seed),
               "--gradient",str(gradient),"--started",repr(started)]
    if public:
        command.append("--public")
    try:
        proc = subprocess.run(command,capture_output=True,text=True,timeout=args.timeout)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-5000:])
        result = json.loads(proc.stdout)
    except (ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
        result = {"status":"error","reason":str(error)}
    return {"kind":"public_result" if public else "result","case":f"temporal-{dim}d","seed":seed,
            "device":"cuda","process_wall_s":perf_counter()-started,**result}


def replay(args, plan):
    import numpy as np

    selected = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not selected or "," in selected:
        raise ValueError("select one NVIDIA CUDA device in CUDA_VISIBLE_DEVICES")
    gpu = subprocess.check_output(["nvidia-smi","-i",selected,"--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader"],text=True,timeout=10).strip()
    current, previous = identify(sys.executable,args.wheel), identify(args.reference_python,args.reference_wheel)
    if (current["versions"]["nexde"],previous["versions"]["nexde"]) != ("0.9.4.dev58","0.9.4.dev57"):
        raise ValueError("supply the dev58 candidate and dev57 reference wheel")
    if any(current["versions"][key]!=value for key,value in previous["versions"].items() if key!="nexde"):
        raise ValueError("the two installations need matching numerical runtimes")
    stages = {"dev57":(args.reference_python,"native",False),"dev58":(sys.executable,"native",False),
              "jax-inspect":(sys.executable,"jax-inspect",False),"jax-value":(sys.executable,"jax-value",False),
              "public-dev57":(args.reference_python,"native",True),"public-dev58":(sys.executable,"native",True)}
    sources = (Path(__file__),HERE/"LOSS_REPLAY.md",HERE/"PLAN.md",HERE/"plan.json",HERE/"compare.py",
               HERE.parents[2]/"examples/temporal_mesh.py",HERE.parents[2]/"examples/equivariant_mesh.py",
               HERE.parents[2]/"examples/mesh_operator.py",HERE.parents[1]/"compare_nexde.py",
               HERE.parents[1]/"matched_targets.py")
    emit({"kind":"metadata","device":"cuda","gpu":gpu,"system":platform.platform(),"seeds":plan["seeds"],
          "steps":plan["steps"],"wheels":{"dev57":previous,"dev58":current},
          "inputs_sha256":{path.name:sha256(path.read_bytes()).hexdigest() for path in sources}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-loss-replay-") as directory:
        for dim in plan["dimensions"]:
            for seed in plan["seeds"]:
                order = list(stages)
                random.Random(seed+dim).shuffle(order)
                rows, directions = {}, {}
                for arm in order:
                    python, method, public = stages[arm]
                    gradient = Path(directory)/f"{dim}-{seed}-{arm}.npy"
                    row = rows[arm] = {**trial(python,args,(method,public),dim,seed,gradient),"method":arm}
                    emit(row)
                    if row["status"] != "ok":
                        errors += 1
                    elif not public:
                        directions[arm] = np.load(gradient,allow_pickle=False)
                for control in ("dev57","jax-inspect","jax-value"):
                    emit(_pair(rows["dev58"],rows[control],directions,{"field_error":plan["target"]},plan,
                               require_observed=True))
                emit(public_comparison(rows["public-dev58"],rows["public-dev57"],plan))
    emit({"kind":"complete","trials":len(stages)*len(plan["dimensions"])*len(plan["seeds"]),"errors":errors})
    return bool(errors)


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",
                      BLIS_NUM_THREADS="1",JAX_ENABLE_COMPILATION_CACHE="false",XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      MLX_ENABLE_TF32="0",NVIDIA_TF32_OVERRIDE="0",CUDA_CACHE_DISABLE="1",
                      JAX_DEFAULT_MATMUL_PRECISION="highest")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel",type=Path)
    cli.add_argument("--reference-wheel",type=Path)
    cli.add_argument("--reference-python",type=Path)
    cli.add_argument("--timeout",type=float,default=180)
    cli.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    cli.add_argument("--public",action="store_true",help=argparse.SUPPRESS)
    cli.add_argument("--dimensions",type=int,help=argparse.SUPPRESS)
    cli.add_argument("--seed",type=int,help=argparse.SUPPRESS)
    cli.add_argument("--method",choices=("native","jax-inspect","jax-value"),help=argparse.SUPPRESS)
    cli.add_argument("--gradient",type=Path,help=argparse.SUPPRESS)
    cli.add_argument("--started",type=float,help=argparse.SUPPRESS)
    args = cli.parse_args()
    plan = json.loads((HERE/"plan.json").read_text())
    if args.worker:
        if args.public:
            public_fit(args,plan)
        else:
            if args.method != "native":
                configure_control(args.method)
                args.method = "autodiff"
            args.device, args.smoke = "cuda", False
            worker(args,plan)
        return 0
    if not (args.wheel and args.reference_wheel and args.reference_python):
        cli.error("supply both wheels and the reference Python path")
    os.environ.pop("PYTHONPATH", None)
    return replay(args,plan)


if __name__ == "__main__":
    raise SystemExit(main())
