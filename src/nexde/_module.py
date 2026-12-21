"""Lower pointwise Modules to reusable coordinate and parameter derivative programs."""
from __future__ import annotations

from functools import lru_cache, partial
from math import prod

import numpy as np

from .autograd import (Tensor, _apply, _BINARY_OPS, _constant, _jvp, _NORMALIZE, _order, _Program,
                       _REDUCTIONS, _reverse, _tracing, _UNARY_OPS)
from .jets import forward, pullback
from .nn import Module
from .solver import _FieldModel


def _trace(module, x, params, outputs):
    with _tracing():
        y = module(x)
    if not isinstance(y, Tensor) or y.shape != (len(x), outputs):
        raise ValueError(f"forward must return a Tensor with shape (points, {outputs})")
    slots = {t: i for i, t in enumerate((x, *params))}
    records = []
    rows = {x}
    order = _order((y,))
    if not set(params).issubset(order):
        raise ValueError("forward must use every registered parameter")
    for t in order:
        if t in slots:
            continue
        args, op, attr = t._args, t._op, t._attr
        if op is None:
            if t.requires_grad:
                raise ValueError("store trainable leaves as Parameter attributes of the Module")
            attr = t._value.tolist()
        if any(a in rows for a in args):
            rows.add(t)
            if (not t.shape or t.shape[0] != len(x) or
                    op == "matmul" and (args[1] in rows or args[0].ndim != 2 or args[1].ndim != 2) or
                    op in _REDUCTIONS | {"flip"} and 0 in attr or
                    op in _NORMALIZE | {"cat", "cumsum"} and attr == 0 or
                    op == "transpose" and attr[0] != 0 or
                    op == "slice" and attr[0] != slice(None) or
                    op == "broadcast" and len(attr) != args[0].ndim or
                    op in _BINARY_OPS - {"matmul"} | {"where"} and any(
                        a.ndim != t.ndim if a in rows else a.ndim == t.ndim and a.shape[0] != 1 for a in args)):
                raise ValueError("forward must act independently on each point, preserving the batch axis")
            if op in ("reshape", "broadcast"):
                attr = (-1, *t.shape[1:])
        elif op == "reshape":
            attr = t.shape
        if op == "slice":
            attr = [([s.start, s.stop, s.step] if isinstance(s, slice) else None if s is None else int(s))
                    for s in attr]
        elif isinstance(attr, tuple):
            attr = list(attr)
        slots[t] = len(slots)
        records.append([op, attr, [slots[a] for a in args]])
    if y not in rows:
        raise ValueError("forward must depend on the point coordinates")
    return records


def _replay(graph, x, params, *, torch=None):
    # Checkpoint metadata is data only. Never dispatch a stored opcode by arbitrary name.
    values = [x, *params]
    if not isinstance(graph, list) or not 0 < len(graph) <= 10000:
        raise ValueError("invalid module graph length")
    for op, attr, indices in graph:
        if not all(type(i) is int and 0 <= i < len(values) for i in indices):
            raise ValueError("invalid module graph reference")
        args = [values[i] for i in indices]
        if op is None and not args:
            values.append(_constant(attr, x.dtype) if torch is None else x.new_tensor(attr))
            continue
        if op == "slice":
            attr = tuple(slice(*s) if isinstance(s, list) else s for s in attr)
        elif op in _REDUCTIONS | {"reshape", "broadcast", "transpose", "flip"}:
            attr = tuple(attr)
            if op in ("reshape", "broadcast") and attr and attr[0] == -1:
                attr = (len(x), *attr[1:])
            if op == "broadcast" and prod(attr) > 2**27:
                raise ValueError("module broadcast exceeds supported size")
        elif op == "pow":
            attr = float(attr)
        elif op in _NORMALIZE | {"cat", "cumsum"}:
            attr = int(attr)
        elif op not in _UNARY_OPS | _BINARY_OPS | {"where"}:
            raise ValueError(f"unknown module operation {op!r}")
        if torch is None:
            values.append(_apply(op, *args, attr=attr))
        else:
            from .autograd import _kernel
            values.append(_kernel(op, attr, torch)(*args))
    return values[-1]


def module_definition(module, features, outputs, feature_map):
    if not isinstance(module, Module):
        raise TypeError("model must be a NeXDE Module or a factory returning one")
    named = dict(module.named_parameters())
    if not named:
        raise ValueError("a trainable module needs at least one Parameter")
    x = Tensor(np.ones((3, features)))
    graph = _trace(module, x, tuple(named.values()), outputs)
    initial = tuple(p.numpy() for p in named.values())
    architecture = dict(graph=graph, inputs=features, outputs=outputs, names=list(named),
                        shapes=[list(p.shape) for p in initial])
    return ModuleModel, architecture, dict(**architecture, initial=initial, feature_map=feature_map)


class ModuleModel(_FieldModel):
    _custom_module = _has_hidden = True
    activations = ()

    def __init__(self, *, graph, inputs, outputs, names, shapes, feature_map, initial=None,
                 device="cpu", dtype=None, seed=0, parameters=None, coefficients=None, hard_constraints=()):
        self.feature_map = feature_map
        self.input_dimensions = inputs if feature_map is None else feature_map.dimensions
        self.output_dimensions = outputs
        self._spec = dict(graph=graph, inputs=inputs, outputs=outputs, names=names, shapes=shapes)
        if not names or len(names) != len(shapes) or len(set(names)) != len(names):
            raise ValueError("invalid module parameter metadata")
        self._initialize((), device, dtype, seed, initial if parameters is None else parameters,
                         coefficients, hard_constraints, extras=tuple(map(tuple, shapes)))
        self._dense = _dense_path(self._spec) if self.backend.kind == "numpy" else None
        self._programs = lru_cache(maxsize=8)(partial(_lower, self._spec, backend=self.backend))

    def state_dict(self):
        return dict(zip(self._spec["names"], self.host_parameters(), strict=True))

    def _architecture(self):
        return self._spec

    def _checkpoint_spec(self):
        return {"format": "nexde-module-1", **self._architecture(), **self._checkpoint_data()}

    @classmethod
    def _from_checkpoint(cls, file, spec, device, dtype):
        try:
            kwargs = cls._restore_kwargs(file, spec, device, dtype, len(spec["names"]), "feature_map")
            model = cls(**{k: spec[k] for k in ("graph", "inputs", "outputs", "names", "shapes")}, **kwargs)
            if not 0 < spec["inputs"] <= 65536:
                raise ValueError("invalid feature count")
            x = Tensor(np.ones((3, spec["inputs"])))
            with _tracing():
                y = _replay(spec["graph"], x, tuple(Tensor(p) for p in kwargs["parameters"]))
            if y.shape != (3, spec["outputs"]):
                raise ValueError("invalid output shape")
            return model
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            raise ValueError("invalid NeXDE module checkpoint") from exc

    def _bind_jets(self, points, plan, kernel_platform, components):
        if self._dense is not None:
            return _DenseBound(self._dense, points, plan, self.backend)
        return _Bound(points, self._programs(tuple(points.shape), plan.keys, True), self.backend.xp)

    def _predict_jets(self, parameters, stack, plan):
        if self._dense is not None:
            return _DenseBound(self._dense, stack, plan, self.backend).forward(parameters, retain=False)[0]
        programs = self._programs(tuple(stack.shape), plan.keys, False)
        return _Bound(stack, programs, self.backend.xp).forward(parameters, retain=False)[0]


@_tracing()
def _lower(spec, shape, keys, training, backend):
    # With a feature map, inputs already contain raw derivatives for each multi-index.
    featured = len(shape) == 3
    coords = {key: Tensor(np.ones(shape[-2:])) for key in (keys if featured else ((),))}
    params = tuple(Tensor(np.ones(s)) for s in spec["shapes"])
    inputs = (*coords.values(), *params)
    fields = {(): _replay(spec["graph"], coords[()], params)}
    for key in keys[1:]:
        axis = key[-1]
        if featured:
            directions = {node: coords[k] for lower, node in coords.items()
                          if (k := tuple(sorted((*lower, axis)))) in coords}
        else:
            row = np.zeros((1, shape[-1]))
            row[0, axis] = 1.
            directions = {coords[()]: _constant(row, row.dtype).broadcast_to(shape)}
        fields[key] = _jvp(fields[key[:-1]], directions)
    values = tuple(fields.values())
    shared, reverse = (), None
    if training:
        seeds = tuple(Tensor(np.ones(y.shape)) for y in values)
        bars = _reverse(values, params, seeds)
        primal = set(_order(values))
        shared = tuple(t for t in _order(bars) if t in primal and (t._args or t.requires_grad))
        reverse = _Program((*shared, *seeds), bars, backend)
    return _Program(inputs, (*values, *shared), backend), reverse, len(keys)


class _Bound:
    def __init__(self, points, programs, xp):
        self.evaluate, self.reverse, self.count = programs
        self.xp = xp
        self.inputs = (points,) if points.ndim == 2 else tuple(points[i] for i in range(self.count))

    def forward(self, parameters, *, retain=True):
        arrays = self.evaluate(*self.inputs, *parameters)
        return self.xp.stack(arrays[:self.count], axis=0), arrays[self.count:] if retain else None

    def pullback(self, adjoint, tape):
        return self.reverse(*tape, *(adjoint[i] for i in range(self.count)))


@_tracing()
def _dense_path(spec):
    """Recognize a dense tanh chain, optionally plus a fixed function of the inputs."""
    shapes = spec["shapes"]
    if not shapes or len(shapes) % 2:
        return None
    width = spec["inputs"]
    for a, b in zip(shapes[::2], shapes[1::2]):
        if len(a) != 2 or a[0] != width or b != [a[1]]:
            return None
        width = a[1]
    if width != spec["outputs"]:
        return None
    x = Tensor(np.ones((2, spec["inputs"])))
    params = tuple(Tensor(np.ones(s)) for s in shapes)
    root = _replay(spec["graph"], x, params)
    skip = None
    if root._op == "add":
        for i, branch in enumerate(root._args):
            used = set(_order((branch,)))
            if x in used and not used.intersection(params) and branch.shape == root.shape:
                skip = _trace(lambda _: branch if branch is not x else x*1., x, (), spec["outputs"])
                root = root._args[1-i]
                break
    for i in reversed(range(0, len(params), 2)):
        if root._op != "add" or root._args[1] is not params[i+1]:
            return None
        product = root._args[0]
        if product._op != "matmul" or product._args[1] is not params[i]:
            return None
        root = product._args[0]
        if i:
            if root._op != "tanh":
                return None
            root = root._args[0]
    return (skip,) if root is x else None


class _DenseBound:
    """Reuse the MLP derivative kernels and precompute the parameter-free residual branch."""

    def __init__(self, path, points, plan, backend):
        self.points, self.plan = points, plan
        self.fixed = None
        if path[0] is not None:
            spec = {"shapes": [], "graph": path[0]}
            programs = _lower(spec, points.shape, plan.keys, False, backend)
            self.fixed = _Bound(points, programs, np).forward((), retain=False)[0]

    def forward(self, parameters, *, retain=True):
        y, tape = forward(parameters, self.points, self.plan, np, retain=retain)
        if self.fixed is not None:
            y = y + self.fixed
        return y, tape

    def pullback(self, adjoint, tape):
        return pullback(adjoint, tape, self.plan, np)
