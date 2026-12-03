"""Compare freshly installed CUDA wheels with empty per-process PTX caches."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import compare_nexde as matched
from compare_representative_schedules import GPU_DRIVER, READOUT_CASES, READOUT_METHOD
from compare_representative_schedules import REFINEMENT, Run, WARMUP, worker as scheduled_worker


DEVELOPMENT_CASES = ("poisson1d", "heat1d-4096", "inverse-diffusion", "index1-dae")
DEVELOPMENT_SEEDS = (106871,)
CANDIDATES = ("affine-compiled", "affine-eager", "nexde-cuda-xla")
STOCK = "stock-compiled"
MLX = ("mlx-ad", "mlx-jet-ad", "mlx-ad-direct", "mlx-jet-ad-direct")
XLA = ("jax-jvp-cuda", "jax-jet-ad-cuda", "pinnx")
INVERSE_CONTROLS = {"mlx-ad-lbfgs-direct": "mlx-ad", "mlx-jet-ad-lbfgs-direct": "mlx-jet-ad"}
PUBLISHED_TEMPLATES = {"poisson1d", "poisson2d", "heat1d"}
PUBLISHED = ("deepxde", "neurodiffeq")


def _enable_eager():
    from nexde import Trainer

    original = Trainer._compile_steps

    def steps(trainer):
        backend = trainer.backend
        if trainer.optimizer != "adam" or backend.gpu_kernel != "cuda":
            return original(trainer)
        backend.compile = lambda function, enabled: function
        try:
            return original(trainer)
        finally:
            del backend.compile

    Trainer._compile_steps = steps


def _configure_independent_controls():
    import matched_adapters
    from nexde._lbfgs import LBFGS

    class LBFGSControl(matched_adapters.ArrayAD):
        def __init__(self, case, dtype, method):
            super().__init__(case, "cuda", method, dtype)
            self.lbfgs = LBFGS(self.backend, self._vg, self.params, 10)

        def fit(self, steps, rate):
            evaluation = None
            with self.backend.scope():
                for _ in range(steps):
                    self.params, _, evaluation = self.lbfgs.advance(self.params, 1., evaluation)
                self.backend.evaluate(self.params)

    original = matched._arm

    def build(method, case, device, dtype, controls, rates):
        if method in INVERSE_CONTROLS:
            control = LBFGSControl(case, dtype, INVERSE_CONTROLS[method])
            return control, control.xp.get_peak_memory
        if method in XLA[:2]:
            backend_type = matched_adapters.Backend
            matched_adapters.Backend = lambda _, precision: backend_type("cuda-xla", precision)
            try:
                control = matched_adapters.ArrayAD(case, "cpu", method.removesuffix("-cuda"), dtype)
            finally:
                matched_adapters.Backend = backend_type
            gpu = control.backend.jax_device
            if gpu.platform != "gpu" or any(value.devices() != {gpu} for value in control.params):
                raise RuntimeError("the JAX control must run on CUDA")
            return control, lambda: gpu.memory_stats().get("peak_bytes_in_use")
        return original(method, case, device, dtype, controls, rates)

    matched._arm = build


def worker():
    argument = sys.argv.index("--method") + 1
    method = sys.argv[argument]
    case = sys.argv[sys.argv.index("--case") + 1]
    cache = Path(os.environ["MLX_PTX_CACHE_DIR"])
    if any(cache.iterdir()):
        raise RuntimeError("the timing worker must start with an empty MLX PTX directory")
    os.environ.pop("MLX_USE_CUDA_GRAPHS", None)
    if method in (STOCK, *CANDIDATES[:2]) or method.endswith("-direct"):
        os.environ["MLX_USE_CUDA_GRAPHS"] = "0"

    emit = matched.emit

    def collect(row):
        emit({**row, "generated_mlx_ptx": sum(1 for _ in cache.rglob("*.ptx"))})

    matched.emit = collect
    if method == CANDIDATES[2]:
        from compare_cuda_xla import _worker as xla_worker

        return xla_worker()
    if method in (STOCK, *CANDIDATES[:2]):
        if method == "affine-eager":
            _enable_eager()
        steps = int(sys.argv[sys.argv.index("--dev-steps") + 1]) if "--dev-steps" in sys.argv else None
        staged = case in READOUT_CASES and steps == WARMUP + REFINEMENT
        sys.argv[argument] = READOUT_METHOD if staged else "nexde"
        return scheduled_worker()
    if method in (*XLA[:2], *INVERSE_CONTROLS):
        _configure_independent_controls()
    else:
        sys.argv[argument] = method.removesuffix("-direct")
    return matched.main()


def _roster(case):
    methods = MLX + XLA
    if case["template"] in PUBLISHED_TEMPLATES:
        methods += PUBLISHED
    if case["name"] in READOUT_CASES:
        methods += tuple(INVERSE_CONTROLS)
    return methods


def _steps(method, name, inverse_adam=False):
    if method in INVERSE_CONTROLS:
        return 150
    if not inverse_adam and name in READOUT_CASES and method in (STOCK, *CANDIDATES[:2]):
        return WARMUP + REFINEMENT
    return None


def run(args):
    import numpy as np

    target = matched.HERE / "target_suite.json"
    plan = json.loads(matched.FROZEN.read_text())
    versions = {key: version(key) for key in ("pinnx", "deepxde", "neurodiffeq")}
    for method in versions:
        expected = plan["published_controls"][method][1]
        if versions[method] != expected:
            raise RuntimeError(f"{method} must match the frozen version {expected}")
    specs = {case["name"]: case for case in json.loads(target.read_text())["cases"]}
    seeds, names = (tuple(plan["seeds"]), tuple(specs)) if args.frozen else (DEVELOPMENT_SEEDS, DEVELOPMENT_CASES)
    if args.inverse_adam:
        names = tuple(name for name in names if name in READOUT_CASES)
    source = Path(__file__).resolve()
    paired_wheels = matched.HERE / "experimental/joint-readout/compare_cache_wheels.py"
    tools = runpy.run_path(str(paired_wheels))
    reference, candidate = args.reference, args.candidate
    environments = {label: tools["verify"](*files) for label, files in (("stock", reference), ("candidate", candidate))}
    old, new = environments.values()
    if old["python"] != new["python"] or any(old["versions"][k] != new["versions"][k]
                                             for k in old["versions"] if k != "nexde"):
        raise RuntimeError("the wheel arms must share the same Python and dependencies")
    sources = (source, target, matched.FROZEN, paired_wheels, GPU_DRIVER, Path(matched.__file__),
               *(matched.HERE / name for name in ("compare_cuda_xla.py", "compare_representative_schedules.py",
                                                  "experimental/joint-readout/compare.py", "target_cases.py",
                                                  "matched_cases.py", "matched_adapters.py", "pinnx_control.py")))
    matched.emit({"kind": "metadata", "frozen_run": args.frozen and not args.inverse_adam,
                  "inverse_adam_only": args.inverse_adam, "device": "cuda",
                  "gpu": runpy.run_path(str(GPU_DRIVER))["physical_gpu"](), "cases": names, "seeds": seeds,
                  "environments": environments, "candidates": CANDIDATES, "stock": STOCK,
                  "primary": args.primary,
                  "controls": {name: _roster(specs[name]) for name in names}, "mlx_ptx_cache": "isolated",
                  "versions": versions,
                  "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}})
    matched.__file__ = str(source)
    errors = count = 0
    for i, name in enumerate(names):
        controls = _roster(specs[name])
        methods = (*CANDIDATES, STOCK, *controls)
        for j, seed in enumerate(seeds):
            offset = (i + j) % len(methods)
            order = methods[offset:] + methods[:offset]
            with TemporaryDirectory(prefix="nexde-cuda-cold-fit-") as tmp:
                data, gradients = {}, {}
                for method in order:
                    python, wheel = candidate if method in CANDIDATES else reference
                    cache = Path(tmp) / (method + "-ptx")
                    cache.mkdir()
                    os.environ["MLX_PTX_CACHE_DIR"] = str(cache)
                    request = Run("cuda", wheel, args.timeout, dev_steps=_steps(method, name, args.inverse_adam))
                    file = Path(tmp) / (method + ".npy")
                    row = tools["installed_trial"](python, request, method, name, seed, file)
                    if row["status"] == "ok":
                        gradients[method] = np.load(file, allow_pickle=False)
                    else:
                        errors += 1
                    data[method] = row
                    count += 1
                    matched.emit(row)
                for method in (*CANDIDATES, STOCK):
                    others = (*controls, STOCK) if method != STOCK else controls
                    for reference_method in others:
                        matched.emit(matched._pair(data[method], data[reference_method], gradients, specs[name], plan))
    matched.emit({"kind": "complete", "trials": count, "errors": errors})
    return int(bool(errors))


def _optimizer_budget(trial):
    if trial["method"] in INVERSE_CONTROLS:
        return (("lbfgs", trial["steps"]),)
    if "readout_first_s" in trial:
        return (("adam", WARMUP), ("readout", trial["steps"] - WARMUP))
    return (("adam", trial["steps"]),)


def summarize(path):
    from summarize_matched import _matched_final_loss, _same_updates
    from summarize_targets import _suite

    frozen = json.loads(matched.FROZEN.read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    metadata, completion = rows[0], rows[-1]
    if metadata["kind"] != "metadata" or completion["kind"] != "complete":
        raise ValueError("the replay must have completed")
    methods = (*metadata["candidates"], metadata["stock"])
    trials = {(r["case"], r["seed"], r["method"]):r for r in rows if r["kind"] == "result"}
    if len(trials) != completion["trials"]:
        raise ValueError("the replay contains missing or duplicate trials")
    names, seeds = metadata["cases"], metadata["seeds"]
    expected_trials = {(name, seed, method) for name in names for seed in seeds
                       for method in (*methods, *metadata["controls"][name])}
    if set(trials) != expected_trials:
        raise ValueError("the replay does not contain the full declared workload and control roster")
    external_pairs = [row for row in rows if row["kind"] == "pair" and row["comparator"] != metadata["stock"]]
    pairs = {(row["case"], row["seed"], row["candidate"], row["comparator"]): row for row in external_pairs}
    expected_pairs = {(name, seed, method, control) for name in names for seed in seeds
                      for method in methods for control in metadata["controls"][name]}
    if len(external_pairs) != len(pairs) or set(pairs) != expected_pairs:
        raise ValueError("the replay has missing, unexpected, or duplicate external pairs")
    expected = len(names) * len(seeds)
    summary, per_case, missing = {}, [], []
    for method in methods:
        summary[method] = {}
        for clock, ratio in (("fixed_total", "total_ratio"), ("warm", "warm_ratio"), ("target", "target_ratio")):
            groups = []
            for name in names:
                details = []
                for seed in seeds:
                    eligible = []
                    candidate = trials[name, seed, method]
                    for control in metadata["controls"][name]:
                        pair = pairs[name, seed, method, control]
                        reference = trials[name, seed, control]
                        if not pair.get("initial_matched") or pair.get(ratio) is None:
                            continue
                        if clock == "target":
                            if pair["target_qualified"]:
                                eligible.append(pair)
                        elif (pair["comparator_within_accuracy"] and _same_updates(candidate, reference)
                              and _optimizer_budget(candidate) == _optimizer_budget(reference)):
                            eligible.append(pair)
                    if not eligible:
                        details.append({})
                        reason = "no shared target" if clock == "target" else "no eligible equal-budget control"
                        missing.append({"case": name, "seed": seed, "method": method, "clock": clock, "reason": reason})
                        continue
                    # A common numerator makes the largest ratio the fastest eligible reference.
                    best = max(eligible, key=lambda r: r[ratio])
                    reference = trials[name, seed, best["comparator"]]
                    matched_loss = _matched_final_loss(candidate, reference, frozen)
                    qualify = clock == "target" or (best["qualified"] and matched_loss)
                    result = {"ratio": best[ratio], "qualifies": qualify, "comparator": best["comparator"],
                              "matched_final_loss": matched_loss}
                    details.append({clock: result, "fixed_qualified": True} if qualify else {})
                    per_case.append({"case": name, "seed": seed, "method": method, "clock": clock, **result})
                groups.append(details)
            full = metadata["frozen_run"] and completion["errors"] == 0
            summary[method][clock] = _suite(groups, expected, clock, full, .85)
    print(json.dumps({"frozen": metadata["frozen_run"], "primary": metadata["primary"],
                      "summary": summary, "per_case": per_case, "missing_comparisons": missing}, indent=2))
    return 0


def main():
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      TORCHINDUCTOR_FORCE_DISABLE_CACHES="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "reference"):
        parser.add_argument(f"--{name}", type=Path, nargs=2, metavar=("PYTHON", "WHEEL"))
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--inverse-adam", action="store_true",
                        help="repeat only the frozen inverse cases with the common Adam budget")
    parser.add_argument("--primary", choices=CANDIDATES)
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    if args.summary is not None:
        return summarize(args.summary)
    if args.timeout <= 0 or not (args.candidate and args.reference) or any(
            not value.is_absolute() for value in (*args.candidate, *args.reference)):
        parser.error("supply both absolute wheel and interpreter paths and a positive timeout")
    if args.frozen and args.primary is None:
        parser.error("select the primary fitted route before the frozen replay")
    if args.inverse_adam and not args.frozen:
        parser.error("--inverse-adam requires --frozen")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
