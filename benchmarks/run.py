"""Synchronized matched training benchmarks with independently known solutions."""

import argparse
import importlib.metadata
import json
import os
import platform
from time import perf_counter, process_time

# Apply the same CPU thread policy to every timed implementation.
for _var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var]="1"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
os.environ["DDE_BACKEND"]="pytorch"

import numpy as np

from adapters import build
from cases import ACCURACY, CASES, SEEDS, workload


CORE = ("pinnfit", "deepxde", "neurodiffeq", "pina", "torchphysics", "torch")
METHODS = {"cpu": (*CORE, "jax-jit", "jax-forward", "pinnfit-xla"), "metal": (*CORE, "mlx-ad","mlx-jet-ad"),
           "cuda": (*CORE, "pinnfit-cuda-compiled")}
DISTRIBUTIONS = ("pinnfit","numpy","torch","deepxde","neurodiffeq","pina-mathlab","torchphysics","jax","mlx","nvidia-physicsnemo")
VALIDATE_EVERY = 100
STEPS = 1500
LEARNING_RATE_REDUCTIONS = {1000: .00075, 1300: .0002}


def emit(row):
    print(json.dumps(row,allow_nan=False), flush=True)


def metadata(device, methods):
    versions = {}
    for name in DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"kind":"metadata","device":device,"machine":platform.machine(),
            "os":platform.platform(),"python":platform.python_version(),"versions":versions,"methods":methods,
            "cpu_threads":1,"cpu_count_available":os.cpu_count(),
            "accuracy_targets":ACCURACY,"learning_rate_after_steps":LEARNING_RATE_REDUCTIONS}


def difference(actual, expected):
    losses = abs(actual[0]-expected[0])/max(abs(expected[0]), 1e-300)
    a = np.concatenate([x.ravel() for x in actual[1]]).astype(np.float64)
    b = np.concatenate([x.ravel() for x in expected[1]]).astype(np.float64)
    return losses, float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def trial(method, case, device, expected, steps):
    start = perf_counter()
    instance = build(method,case,device)
    instance.synchronize()
    setup = perf_counter()-start
    error = difference(instance.initial(),expected)
    limits = (1e-10, 2e-9) if case.points.dtype==np.float64 else (1e-5,3e-5)
    if any(x>lim for x,lim in zip(error,limits)):
        raise RuntimeError(f"initial loss and gradient mismatch {error!r} versus {limits!r}")
    checks = []
    wall, cpu = 0., 0.
    compile_step = None
    current = 0
    while current < steps:
        if current in LEARNING_RATE_REDUCTIONS:
            instance.set_learning_rate(LEARNING_RATE_REDUCTIONS[current])
        until = 1 if current == 0 else min(steps, ((current//VALIDATE_EVERY)+1)*VALIDATE_EVERY)
        start = perf_counter()
        start_cpu = process_time()
        for _ in range(current, until):
            instance.step()
        instance.synchronize()
        delta = perf_counter()-start
        cpu += process_time()-start_cpu
        wall += delta
        if current==0:
            compile_step=delta
        current = until
        if current%VALIDATE_EVERY == 0 or current==steps:
            solution = instance.predict(case.validation).astype(np.float64)
            normal = np.linalg.norm(case.expected)
            relative = float(np.linalg.norm(solution-case.expected)/normal)
            if not np.isfinite(relative):
                raise RuntimeError("nonfinite independent solution check")
            checks.append({"step":current,"relative_l2":relative,"seconds":wall,"cold_seconds":wall+setup})
    found=next((x for x in checks if x["relative_l2"]<=case.target),None)
    return {"kind":"result","status":"ok","method":method,"case":case.name,"seed":case.seed,
            "dimensions":case.widths[0],"widths":case.widths,"interior":len(case.points),
            "boundary":sum(len(x) for x,_ in case.samples),"dtype":str(case.points.dtype),
            "device":device,"steps":steps,"target":case.target,"setup_s":setup,
            "first_step_s":compile_step,"wall_s":wall,"cpu_s":cpu,"cold_s":wall+setup,
            "warm_s":wall-compile_step,"final_relative_l2":checks[-1]["relative_l2"],
            "time_to_target_s":found["cold_seconds"] if found else None,
            "step_to_target":found["step"] if found else None,
            "initial_loss_relative_difference":error[0],"initial_gradient_relative_difference":error[1],
            "checks":checks}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=METHODS,default="cpu")
    parser.add_argument("--cases",nargs="+",choices=CASES,default=CASES)
    parser.add_argument("--methods",nargs="+")
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--steps",type=int,default=STEPS)
    parser.add_argument("--points",type=int)
    args=parser.parse_args()
    methods=args.methods or METHODS[args.device]
    if args.steps<1 or args.points is not None and args.points<1:
        parser.error("positive steps and point count required")
    allowed=set(sum(METHODS.values(),())) | {"pinnfit-eager", "physicsnemo"}
    if any(m not in allowed for m in methods):
        parser.error(f"methods must be among {sorted(allowed)}")
    if args.device=="metal" and any(m.startswith("jax-") for m in methods):
        parser.error("use mlx-ad for the compiled run on Metal")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device=="metal" and not torch.backends.mps.is_available():
        raise RuntimeError("the Metal benchmark needs an Apple GPU")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("the CUDA benchmark needs an NVIDIA GPU")
    # Preload the compared libraries once. Report any missing comparison and retain the rest.
    emit(metadata(args.device,methods))
    preload={}
    for method in methods:
        try:
            start=perf_counter()
            it=build(method,workload("poisson1d",1,device=args.device,size=8),args.device)
            it.synchronize()
            preload[method]=None
            emit({"kind":"preload","method":method,"status":"ok","seconds":perf_counter()-start})
        except Exception as error:  # Keep each failed method visible in the JSONL.
            preload[method]=f"{type(error).__name__}: {error}"
            emit({"kind":"preload","method":method,"status":"error","message":preload[method]})
    errors=0
    for seed in args.seeds:
        for number, name in enumerate(args.cases):
            case=workload(name,seed,device=args.device,size=args.points)
            base=build("pinnfit",case,args.device).initial()
            order=list(methods)
            np.random.default_rng(seed+number*11711).shuffle(order)
            for method in order:
                if preload[method] is not None:
                    errors+=1
                    continue
                try:
                    emit(trial(method,case,args.device,base,args.steps))
                except Exception as error:
                    errors+=1
                    emit({"kind":"result","status":"error","method":method,"device":args.device,"case":name,
                          "seed":seed,"message":f"{type(error).__name__}: {error}"})
    emit({"kind":"complete","errors":errors,"seeds":args.seeds,"cases":args.cases})
    return int(errors > 0)


if __name__=="__main__":
    raise SystemExit(main())
