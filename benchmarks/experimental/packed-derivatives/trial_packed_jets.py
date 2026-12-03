"""Explore shared dense matrix products across CUDA XLA derivative groups."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_cuda_xla as cuda
import compare_nexde as matched


PACKED = "nexde-packed-xla"
ORIGINAL = "nexde-cuda-xla"
CASES = ("poisson2d-4096", "heat1d-4096", "inverse-diffusion")
SEEDS = (91591, 91609)
METHODS = (PACKED, ORIGINAL, "nexde", "pinnx")


def pack(arrays, xp):
    return xp.concatenate([x.reshape(-1, x.shape[-1]) for x in arrays], axis=0)


def unpack(matrix, references):
    start = 0
    for ref in references:
        count = ref.size // ref.shape[-1]
        yield matrix[start:start+count].reshape((*ref.shape[:-1], matrix.shape[-1]))
        start += count


def first_jet(value, weight, bias, plan, xp):
    value = value + bias
    slopes = [xp.broadcast_to(weight[axes[0]], value.shape) for axes in plan.keys[1:plan.first_count+1]]
    return xp.stack((value, *slopes, *(xp.zeros_like(value) for _ in plan.keys[plan.first_count+1:])))


def initial_weight_gradient(inputs, adjoints, plans, xp):
    gradient = pack(inputs, xp).T @ xp.concatenate([a[0] for a in adjoints], axis=0)
    parts = [[] for _ in range(gradient.shape[0])]
    for adjoint, plan in zip(adjoints, plans):
        for k, (axis,) in enumerate(plan.keys[1:plan.first_count+1], 1):
            parts[axis].append(xp.sum(adjoint[k], axis=0))
    return xp.stack([row + sum(additions) if additions else row for row, additions in zip(gradient, parts)])


def shared_loss_and_gradient(trainer, parameters, weights=None):
    from nexde.jets import hidden, hidden_pullback

    coefficients = None
    if trainer.model.coefficient_names:
        parameters, coefficients = parameters[:-1], parameters[-1]
    xp = trainer.backend.xp
    groups = trainer.groups
    plans = tuple(group.plan for group in groups)
    stacks = tuple(group.stack for group in groups)
    tape = []
    for i in range(0, len(parameters), 2):
        weight, bias = parameters[i:i+2]
        last = i+2 == len(parameters)
        packed = pack(stacks, xp)
        projected = tuple(unpack(packed @ weight, stacks))
        if stacks[0].ndim == 2:
            linear = tuple(first_jet(value, weight, bias, plan, xp) for value, plan in zip(projected, plans))
        else:
            linear = tuple(xp.concatenate(((entry[0]+bias)[None], entry[1:]), axis=0) for entry in projected)
        if last:
            tape.append((stacks, packed, linear, None, weight))
            stacks = linear
        else:
            activations = tuple(hidden(entry, plan, xp) for entry, plan in zip(linear, plans))
            tape.append((stacks, packed, linear, tuple(a[1] for a in activations), weight))
            stacks = tuple(a[0] for a in activations)

    loss, coefficient_bar = 0, 0
    adjoints = []
    for group, stack in zip(groups, stacks):
        parts = tuple(term.loss_and_adjoint(stack[:, start:stop], coefficients,
                                           None if weights is None else weights[term.weight_index])
                      for term, (start, stop) in zip(group.terms, group.ranges))
        values, bars, coefficient_bars = zip(*parts)
        loss = loss + sum(values)
        if coefficients is not None:
            coefficient_bar = coefficient_bar + sum(coefficient_bars)
        adjoints.append(bars[0] if len(bars) == 1 else xp.concatenate(bars, axis=1))

    gradients = []
    for i in range(len(tape)-1, -1, -1):
        inputs, packed, linear, activations, weight = tape[i]
        if activations is not None:
            adjoints = tuple(hidden_pullback(item, activation, adjoint, plan, xp)
                              for item, activation, adjoint, plan in zip(linear, activations, adjoints, plans))
        gb = xp.sum(xp.concatenate([x[0] for x in adjoints], axis=0), axis=0)
        if inputs[0].ndim == 2:
            gw = initial_weight_gradient(inputs, adjoints, plans, xp)
        else:
            bars = pack(adjoints, xp)
            gw = packed.T @ bars
            if i:
                adjoints = tuple(unpack(bars @ weight.T, inputs))
        gradients.extend((gb, gw))
    gradients = tuple(reversed(gradients))
    return loss, gradients if coefficients is None else (*gradients, coefficient_bar)


def worker():
    index = sys.argv.index("--method")+1
    if sys.argv[index] == PACKED:
        from nexde import MLP, Trainer
        from nexde.solver import _TermGroup

        original = Trainer._loss_and_gradient

        def evaluate(trainer, parameters, weights=None):
            groups = trainer.groups
            if (type(trainer.model) is MLP and trainer.backend.device.startswith("cuda-xla")
                    and len(groups) > 1
                    and all(type(group) is _TermGroup and group.operator is None and not group.shared_points
                            for group in groups) and len({group.stack.ndim for group in groups}) == 1):
                return shared_loss_and_gradient(trainer, parameters, weights)
            return original(trainer, parameters, weights)

        Trainer._loss_and_gradient = evaluate
        sys.argv[index] = ORIGINAL
    return cuda._worker()


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    args.device, args.timeout, args.dev_steps = "cuda", 150, None
    target = matched.HERE / "target_suite.json"
    specs = {row["name"]: row for row in json.loads(target.read_text())["cases"]}
    config = json.loads(matched.FROZEN.read_text())
    matched.emit({"kind": "metadata", "cases": CASES, "seeds": SEEDS, "methods": METHODS,
                  "frozen_run": False, "scope": "shared dense GEMMs across CUDA XLA term groups",
                  "wheel_sha256": matched.verify_wheel(args.wheel),
                  "versions": matched._versions(("nexde", "jax", "jaxlib", "mlx", "numpy", "pinnx")),
                  "inputs_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                    for f in (Path(__file__), Path(matched.__file__), Path(cuda.__file__),
                                              matched.FROZEN, target)}})
    matched.__file__ = __file__
    count = errors = 0
    with TemporaryDirectory(prefix="nexde-xla-jet-packing-") as temporary:
        for i, case in enumerate(CASES):
            for j, seed in enumerate(SEEDS):
                offset = (i+j) % len(METHODS)
                order = METHODS[offset:] + METHODS[:offset]
                if j % 2:
                    order = order[::-1]
                rows, directions = {}, {}
                for method in order:
                    path = Path(temporary)/(method + ".npy")
                    rows[method] = row = matched._trial(args, method, case, seed, path)
                    matched.emit(row)
                    count += 1
                    if row["status"] == "ok":
                        directions[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                for control in METHODS[1:]:
                    matched.emit(matched._pair(rows[PACKED], rows[control], directions, specs[case], config))
    matched.emit({"kind": "complete", "trials": count, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
