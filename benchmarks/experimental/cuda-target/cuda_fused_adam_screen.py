"""Measure a native full-float32 CUDA Adam update on an installed wheel."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from compare_nexde import FROZEN, HERE, _pair, _trial, emit, verify_wheel


CASES = ("poisson1d", "heat1d-4096", "inverse-diffusion", "caputo", "condition-bundle", "index1-dae")
SEEDS = (99881, 99889, 99901)
METHODS = ("stock", "native-adam-fma", "native-adam-rounded")


def worker():
    import compare_nexde as matched
    import numpy as np
    from nexde import Trainer

    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    sys.argv[index] = "nexde"
    files = Path(__file__).with_name("fused-adam")
    compile_steps = Trainer._compile_steps

    def compile_update(self):
        compile_steps(self)
        if self.optimizer != "adam" or self.backend.device != "cuda-mlx" or not self.compiled:
            return
        backend = self.backend
        xp = backend.xp
        params = self.model._state()
        count = len(params)
        path = files / f"adam_{count}_fmad_{str(method == 'native-adam-fma').lower()}.cubin"
        if not path.is_file():
            raise ValueError("this prototype expects six or seven optimizer buffers")
        program = path.read_bytes()
        if not program.startswith(b"\x7fELF"):
            raise ValueError("invalid optimizer binary")
        cuts = np.cumsum([p.size for p in params], dtype=np.int32)
        beta1, beta2 = self.betas
        with backend.scope():
            ends = xp.array(cuts)
            hyperparameters = backend.array((beta1, beta2, 1-beta1, 1-beta2, self.epsilon))
            backend.evaluate(ends, hyperparameters)
        threads = int(cuts[-1])
        shapes = tuple(p.shape for p in params)*3
        dtype = (backend.dtype,)*len(shapes)

        def train(params, old_m, old_v, corrections, weights=None):
            loss, grad = self._loss_and_gradient(params, weights)
            output = xp.fast.precompiled_cuda_kernel(
                name=f"nexde_fused_adam_{count}", compiled_source=program,
                inputs=(*params, *old_m, *old_v, *grad, corrections, ends, hyperparameters), scalars=(),
                output_shapes=shapes, output_dtypes=dtype, grid=(threads, 1, 1),
                threadgroup=(256, 1, 1), ensure_row_contiguous=True)
            return tuple(output[:count]), tuple(output[count:2*count]), tuple(output[2*count:]), loss

        self._training_step = backend.compile(train, True)

    if method != "stock":
        Trainer._compile_steps = compile_update
    return matched.main()


def run(args):
    import compare_nexde as matched
    import numpy as np

    target = HERE / "target_suite.json"
    cases = {case["name"]: case for case in json.loads(target.read_text())["cases"]}
    cfg = json.loads(FROZEN.read_text())
    sources = (Path(__file__), Path(matched.__file__), FROZEN, target,
               HERE / "target_cases.py", HERE / "matched_adapters.py")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True, timeout=10).strip()
    bins = sorted(Path(__file__).with_name("fused-adam").glob("*.cubin"))
    assert len(bins) == 4
    emit({"kind": "metadata", "cubin_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in bins}, "nexde": version("nexde"), "mlx": version("mlx"), "gpu": gpu,
          "wheel_sha256": verify_wheel(args.wheel), "cases": CASES, "seeds": SEEDS, "methods": METHODS,
          "selection": {"all_accuracy_pairs": True, "minimum_pooled_target_saving": .03,
                        "maximum_pooled_warm_ratio": .85},
          "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}})
    params = SimpleNamespace(device="cuda", dev_steps=None, timeout=args.timeout)
    matched.__file__ = str(Path(__file__).resolve())
    errors = trials = 0
    for case_index, case in enumerate(CASES):
        for seed_index, seed in enumerate(SEEDS):
            pivot = (case_index + seed_index) % len(METHODS)
            methods = METHODS[pivot:] + METHODS[:pivot]
            if seed_index % 2:
                methods = methods[::-1]
            with TemporaryDirectory(prefix="nexde-inspection-") as folder:
                rows, gradients = {}, {}
                for method in methods:
                    path = Path(folder, method + ".npy")
                    row = _trial(params, method, case, seed, path)
                    rows[method] = row
                    if row["status"] == "ok":
                        gradients[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    emit(row)
                    trials += 1
                if len(gradients) == len(METHODS):
                    for method in METHODS[1:]:
                        emit(_pair(rows[method], rows["stock"], gradients, cases[case], cfg))
    emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.)
    sys.exit(run(parser.parse_args()))
