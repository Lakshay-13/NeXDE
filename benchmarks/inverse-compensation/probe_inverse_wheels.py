"""Compare the scalar-gradient experiment using the installed inverse workload."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("driver",type=Path)
    parser.add_argument("release_python")
    parser.add_argument("release_wheel",type=Path)
    parser.add_argument("candidate_python")
    parser.add_argument("candidate_wheel",type=Path)
    args=parser.parse_args()
    source=args.driver.parent
    sys.path.insert(0,str(source))
    from compare_nexde import _pair
    from importlib.metadata import version
    cfg=json.loads((source/"nexde_compare.json").read_text())
    workload=json.loads((source/"target_suite.json").read_text())
    specs={row["name"]:row for row in workload["cases"]}
    cases=("inverse-diffusion","inverse-field")
    seeds=(90517,90539,90551)
    environments=(("reference",args.release_python,args.release_wheel,"nexde"),
                  ("compensated",args.candidate_python,args.candidate_wheel,"nexde"),
                  ("mlx-ad",args.release_python,args.release_wheel,"mlx-ad"))
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","NVIDIA_TF32_OVERRIDE":"0",
         "MLX_ENABLE_TF32":"0","XLA_PYTHON_CLIENT_PREALLOCATE":"false","CUDA_CACHE_DISABLE":"1",
         "JAX_ENABLE_COMPILATION_CACHE":"0","PYTORCH_ENABLE_MPS_FALLBACK":"0"}
    env.pop("PYTHONPATH",None)
    hashes={}
    for arm,py,wheel,_ in environments[:2]:
        code="import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from compare_nexde import verify_wheel; print(verify_wheel(Path(sys.argv[2])))"
        hashes[arm]=subprocess.check_output([py,"-c",code,str(source),str(wheel)],env=env,text=True,timeout=30).strip()
    print(json.dumps({"kind":"metadata","device":"cuda-mlx","dtype":"float32","cases":cases,"seeds":seeds,
                      "mlx":version("mlx"),"wheel_sha256":hashes,"driver_sha256":sha256(args.driver.read_bytes()).hexdigest()}),flush=True)
    errors=0
    for number,case in enumerate(cases):
        for seed in seeds:
            methods=list(environments)
            random.Random(seed+number).shuffle(methods)
            trials,directions={},{}
            with TemporaryDirectory(prefix="nexde-inverse-precision-") as directory:
                for arm,py,_,method in methods:
                    grad=Path(directory)/f"{arm}.npy"
                    cmd=[py,str(args.driver),"--worker","--device","cuda","--case",case,
                         "--seed",str(seed),"--method",method,"--gradient",str(grad)]
                    start=perf_counter()
                    try:
                        result=subprocess.run([*cmd,"--started",repr(start)],env=env,text=True,capture_output=True,timeout=90)
                        if result.returncode:
                            raise RuntimeError(result.stderr[-3000:])
                        trial=json.loads(result.stdout)
                        directions[arm]=np.load(grad,allow_pickle=False)
                    except (RuntimeError,ValueError,subprocess.TimeoutExpired) as error:
                        trial={"status":"error","error":str(error)}
                        errors+=1
                    trial.update(arm=arm,method=arm,kind="trial",case=case,seed=seed,device="cuda")
                    trials[arm]=trial
                    print(json.dumps(trial,allow_nan=False),flush=True)
                for arm in ("reference","compensated"):
                    pair=_pair(trials[arm],trials["mlx-ad"],directions,specs[case],cfg)
                    print(json.dumps(pair,allow_nan=False),flush=True)
    print(json.dumps({"kind":"complete","errors":errors}),flush=True)
    return int(bool(errors))


if __name__=="__main__":
    raise SystemExit(main())
