"""Isolate the cost of one versus two latent second-derivative inverse FFTs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


def main():
    source, wheel, output = map(Path, sys.argv[1:])
    originals = source.read_text()
    old = """            laplace = self.backend.array(-(kx[:,None]**2+ky[None,:]**2))[None,...,None]
            d2 = (xp.fft.irfftn(spectrum*laplace, axes=(1,2), s=(n,m)),)
"""
    new = """            symbols = (self.backend.array(-kx**2)[None,:,None,None],
                       self.backend.array(-ky**2)[None,None,:,None])
            d2 = tuple(xp.fft.irfftn(spectrum*factor, axes=(1,2), s=(n,m)) for factor in symbols)
"""
    assert originals.count(old)==1, "the frozen reference code changed"
    split = output.with_name("split_reference.py")
    split.write_text(originals.replace(old,new))
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", MLX_ENABLE_TF32="0")
    with output.open("w") as stream:
        def emit(value):
            print(json.dumps(value),file=stream,flush=True)

        emit(dict(kind="metadata",side=32,rows=4096,seeds=[108557,108563],steps=1500,
                  base_sha256=sha256(source.read_bytes()).hexdigest(),
                  split_sha256=sha256(split.read_bytes()).hexdigest(),wheel_sha256=sha256(wheel.read_bytes()).hexdigest()))
        for device, method in (("cpu-xla","jax"),("metal","mlx")):
            for i,seed in enumerate((108557,108563)):
                arms=(("combined",source),("split",split))
                rows,gradients={},{}
                for label, entry in (arms if i==0 else tuple(reversed(arms))):
                    path=output.with_name(f"{device}-{label}.npy")
                    cmd=[sys.executable,str(entry),"--worker","--device",device,"--side","32","--seed",str(seed),
                         "--method",method,"--gradient",str(path),"--steps","1500"]
                    started=perf_counter()
                    result=subprocess.run([*cmd,"--started",repr(started)],capture_output=True,text=True,
                                          timeout=120,check=True)
                    r=json.loads(result.stdout)
                    rows[label]=r
                    gradients[label]=np.load(path,allow_pickle=False)
                    assert r["observed_updates"]==1500
                    emit(dict(kind="result",branch=label,device=device,**r))
                a,b=rows["split"],rows["combined"]
                ga,gb=gradients["split"],gradients["combined"]
                emit(dict(kind="pair",device=device,seed=seed,gradient_delta=float(np.linalg.norm(ga-gb)/np.linalg.norm(gb)),
                          total_ratio=a["total_s"]/b["total_s"],warm_ratio=a["warm_s"]/b["warm_s"],
                          final_loss_delta=abs(a["final_loss"]/b["final_loss"]-1)))
        emit(dict(kind="complete",trials=8))

if __name__=="__main__":
    main()
