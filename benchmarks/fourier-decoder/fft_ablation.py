"""Compare individual and batched periodic decoder transforms on the same wheel."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from nexde import _fourier
from compare import CANDIDATE, SIDES, STEPS, compare, worker


class BatchedPeriodic(_fourier.GridDerivatives):
    def __init__(self, grid, keys, backend, *, shared_spectrum=False):
        super().__init__(grid, keys, backend, shared_spectrum=shared_spectrum)
        self.batch = shared_spectrum and len(self.transforms) > 1

    def forward(self, value):
        if not self.batch:
            return super().forward(value)
        fft = next(iter(self.transforms.values()))[1]
        spectrum = fft.forward(value)
        weighted = self.xp.stack([spectrum*factor for _,_,factor in self.transforms.values()])
        packed = weighted.reshape((-1,*spectrum.shape[1:]))
        latent = fft.inverse(packed).reshape((len(self.transforms), *value.shape))
        periodic_values = dict(zip(self.transforms, latent, strict=True))
        results = []
        for periodic, differences in self.actions:
            part = periodic_values[periodic] if periodic else value
            for difference in differences:
                part = difference.apply(part)
            results.append(part)
        return tuple(results)

    def pullback(self, adjoints):
        if not self.batch:
            return super().pullback(adjoints)
        total = 0
        periodic_bars = {}
        for part, (periodic, differences) in zip(adjoints, self.actions, strict=True):
            for difference in reversed(differences):
                part = difference.apply(part, adjoint=True)
            if periodic:
                periodic_bars[periodic] = periodic_bars.get(periodic, 0) + part
            else:
                total += part
        fft = next(iter(self.transforms.values()))[1]
        weights = self.xp.stack([periodic_bars[key] for key in self.transforms])
        transformed = fft.forward(weights.reshape((-1,*weights.shape[2:])))
        transforms = transformed.reshape((len(self.transforms), weights.shape[1], *transformed.shape[1:]))
        weighted = sum(part*self.xp.conj(factor)
                       for part,(_,_,factor) in zip(transforms, self.transforms.values(), strict=True))
        return total + fft.inverse(weighted)


def launch(args):
    print(json.dumps({"kind": "metadata", "seed": 108449, "sides": SIDES, "steps": STEPS,
                      "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}),flush=True)
    with TemporaryDirectory(prefix="nexde-fft-ablation-") as directory:
        for device in ("cpu","cpu-xla","metal"):
            for index, side in enumerate(SIDES):
                names = ("basic","batched") if index%2==0 else ("batched","basic")
                rows, gradients = {}, {}
                for name in names:
                    path = Path(directory,f"{name}.npy")
                    command = [sys.executable,__file__,"--worker","--branch",name,"--device",device,
                               "--side",str(side),"--seed","108449","--gradient",str(path)]
                    started = perf_counter()
                    completed = subprocess.run([*command,"--started",repr(started)],check=True,text=True,
                                               capture_output=True,timeout=130)
                    result = json.loads(completed.stdout)
                    print(json.dumps({"kind":"result","branch":name,"device":device,**result}),flush=True)
                    rows[name] = result
                    gradients[name] = np.load(path,allow_pickle=False)
                outcomes = compare(rows["batched"],{**rows["basic"],"method":"basic"},
                                   {CANDIDATE:gradients["batched"], "basic":gradients["basic"]})
                print(json.dumps({"device":device,**outcomes}),flush=True)
    print(json.dumps({"kind":"complete","trials":12}),flush=True)


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", MLX_ENABLE_TF32="0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--branch")
    parser.add_argument("--side",type=int)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--device")
    parser.add_argument("--gradient",type=Path)
    parser.add_argument("--started",type=float)
    args = parser.parse_args()
    if args.worker:
        if args.branch=="batched":
            _fourier.GridDerivatives = BatchedPeriodic
        args.steps, args.method = STEPS, CANDIDATE
        return worker(args)
    return launch(args)


if __name__ == "__main__":
    main()
