"""Development replay for reverse-mode stencils derived from tanh output jets."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_nexde as bench


HERE = Path(__file__).resolve()
MANIFEST = bench.HERE / "target_suite.json"
CONFIG = bench.FROZEN
SEEDS = (108593, 108607)
CASES = {"cpu": ("poisson2d-4096", "poisson2d-8192", "heat1d-8192", "clamped-beam", "caputo"),
         "metal": ("caputo", "condition-bundle", "clamped-beam", "poisson2d-8192", "heat1d-8192")}
BASE = {"cpu": "nexde-xla", "metal": "nexde"}
PROBE = {"cpu": "xla-output", "metal": "metal-output"}


@lru_cache(maxsize=32)
def rules(keys):
    from nexde.jets import _product_rules
    forward, backward = _product_rules(keys)
    output_products = [tuple(Counter((min(a,b), max(a,b)) for a,b,c in rule for _ in range(c)).items())
                       for rule in forward]
    return output_products, backward


@dataclass(frozen=True)
class _Field:
    values: object


def _jax_output():
    import nexde.jets as jets
    fwd, rev = jets.hidden, jets.hidden_pullback

    def hidden(stack, plan, xp, name="tanh", *, retain=True):
        values, tape = fwd(stack, plan, xp, name, retain=retain)
        if retain and name == "tanh" and xp is not np and plan.first_count:
            tape = _Field(values)
        return values, tape

    def pullback(stack, activation, adjoint, plan, xp):
        if not isinstance(activation, _Field):
            return rev(stack, activation, adjoint, plan, xp)
        values = activation.values
        terms, transpose = rules(plan.keys)
        slopes = (1-values[0]*values[0], *(-sum(c*values[a]*values[b] for (a,b),c in parts)
                                          for parts in terms[1:]))
        return xp.stack([sum(c*adjoint[o]*slopes[b] for o,b,c in parts) for parts in transpose], axis=0)

    jets.hidden, jets.hidden_pullback = hidden, pullback


class _MetalOutput:
    def __init__(self, original, adjoint):
        self.original, self.adjoint, self.coordinate = original, adjoint, original.coordinate

    def forward(self, linear, bias):
        return self.original.forward(linear, bias)

    def pullback(self, linear, activation, adjoint):
        from nexde._gpu_jets import _launch
        return _launch(self.adjoint, activation, adjoint)


def _metal_output(fit):
    from nexde._gpu_jets import _layout

    count = 0
    for group in fit.trainer.groups:
        old = getattr(group, "accelerator", None)
        if old is None:
            continue
        keys = group.plan.keys
        products, transpose = rules(keys)
        lines = [_layout("metal", "activation_shape", 1)]
        lines.extend(f"const float h{i} = activation[lane + {i}*stride];" for i in range(len(keys)))
        lines.append("const float s0 = 1.f - h0*h0;")
        for i, parts in enumerate(products[1:], 1):
            source = " + ".join(f"{c}.f*h{a}*h{b}" for (a,b),c in parts)
            lines.append(f"const float s{i} = -({source});")
        lines.extend(f"const float q{i} = adjoint[lane + {i}*stride];" for i in range(len(keys)))
        for i, parts in enumerate(transpose):
            source = " + ".join(f"{c}.f*s{b}*q{o}" for o,b,c in parts)
            lines.append(f"out[lane + {i}*stride] = {source};")
        tag = "_".join("x".join(map(str, axes)) for axes in keys[1:])
        kernel = fit.backend.xp.fast.metal_kernel(f"nexde_output_jets_{tag}",
                                                ("activation", "adjoint"), ("out",), "\n".join(lines))
        group.accelerator = _MetalOutput(old, kernel)
        count += 1
    if not count:
        raise RuntimeError("the configured workload never selected a compiled Metal stencil")


def worker(args, config, spec):
    if args.method == PROBE[args.device]:
        original = bench._arm

        def arm(method, case, device, dtype, controls, rates):
            if device == "cpu":
                _jax_output()
            fitted, peak = original(BASE[device], case, device, dtype, controls, rates)
            if device == "metal":
                _metal_output(fitted)
            return fitted, peak

        bench._arm = arm
    bench._worker(args, config, spec)


def roster(device, case):
    base = (BASE[device], PROBE[device])
    if device == "cpu":
        return (*base, "nexde", "jax-jvp", "jax-jet-ad")
    return (*base, "mlx-ad-eager" if case == "clamped-beam" else "mlx-ad", "mlx-jet-ad")


def replay(args, config, cases):
    selected = CASES[args.device] if args.case is None else (args.case,)
    seeds = SEEDS if args.seed is None else (args.seed,)
    bench.__file__ = str(HERE)
    bench.emit({"kind": "metadata", "device": args.device, "cases": selected, "seeds": seeds,
                "steps": config["steps"], "controls": {case: roster(args.device,case) for case in selected},
                "platform": platform.platform(), "load_average": os.getloadavg(),
                "wheel_sha256": bench.verify_wheel(args.wheel),
                "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (HERE,MANIFEST,CONFIG)},
                "versions": bench._versions(("nexde","mlx","numpy","jax","jaxlib","cloudpickle"))})
    errors = total = 0
    with TemporaryDirectory(prefix="nexde-output-pycache-") as cache, TemporaryDirectory(prefix="nexde-output-trials-") as paths:
        os.environ["PYTHONPYCACHEPREFIX"] = cache
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        for i, case in enumerate(selected):
            methods = roster(args.device, case)
            for j, seed in enumerate(seeds):
                shift = (i+j) % len(methods)
                rotation = methods[shift:] + methods[:shift]
                results, gradients = {}, {}
                for name in rotation if j % 2 == 0 else rotation[::-1]:
                    path = Path(paths)/f"{case}-{name}-{seed}.npy"
                    row = bench._trial(args, name, case, seed, path)
                    bench.emit(row)
                    results[name] = row
                    if row["status"] == "ok":
                        gradients[name] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    total += 1
                for contender in methods[:2]:
                    for control in methods:
                        if contender == control or (contender == methods[0] and control == methods[1]):
                            continue
                        bench.emit(bench._pair(results[contender], results[control], gradients, cases[case], config))
        if any(Path(cache).iterdir()):
            raise RuntimeError("the screen populated its empty Python bytecode cache")
    bench.emit({"kind": "complete", "trials": total, "errors": errors})
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--device", choices=CASES, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--case")
    parser.add_argument("--method")
    parser.add_argument("--gradient", type=Path)
    parser.add_argument("--started", type=float)
    parser.add_argument("--timeout", type=float, default=180.)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    args.dev_steps = None
    config = json.loads(CONFIG.read_text())
    cases = {case["name"]:case for case in json.loads(MANIFEST.read_text())["cases"]}
    if args.worker:
        worker(args, config, cases[args.case])
        return 0
    return replay(args, config, cases)


if __name__ == "__main__":
    raise SystemExit(main())
