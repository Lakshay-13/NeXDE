"""Lower bound, pointwise equations into the native dense training program."""

import sys

import numpy as np

from . import jets


# Matches the checked instruction set in _native.hpp. Constants include precomputed
# coordinate expressions, boundary values and the lift/factors of hard constraints.
_OPS = ("fixed", "field", "coefficient", "add", "sub", "mul", "div", "neg",
        "pow", "sin", "cos", "exp", "log", "tanh")


def _equation(term, graph, samples, scale, start, stop):
    if (graph.result_shape or graph.maps or graph.tensors or
            any(node.op == "custom" for node, _ in graph.nodes)):
        return None
    code, constants, slots = [], [], []
    xp = graph.xp

    def emit(op, left=0, right=0, exponent=0.):
        code.append((_OPS.index(op), left, right, float(exponent)))
        return len(code) - 1

    def constant(value):
        constants.append(xp.broadcast_to(value, (stop - start,)))
        return emit("fixed", len(constants) - 1)

    def field(k, component):
        return emit("field", k * term.components + component)

    def constrained(k, component):
        transform = term.transform
        item = None if transform is None else transform.constraints.get(component)
        if item is None or k not in item[2]:
            return field(k, component)
        lift, factor, _ = item
        value = constant(lift[k])
        for a, b, multiplier in transform.rules[k]:
            factor_slot = constant(multiplier * factor[a])
            part = emit("mul", factor_slot, field(b, component))
            value = emit("add", value, part)
        return value

    for i, (node, args) in enumerate(graph.nodes):
        if graph.fixed[i] is not None:
            slot = constant(graph.fixed[i])
        elif graph.slots[i] is not None:
            slot = constrained(*graph.slots[i])
        elif i in graph.parameter_slots:
            slot = emit("coefficient", graph.parameter_slots[i])
        elif node.op in _OPS:
            slot = emit(node.op, *(slots[j] for j in args), exponent=node.value if node.op == "pow" else 0.)
        else:
            return None
        slots.append(slot)
    if slots[graph.root] != len(code) - 1 or len(code) > 512:
        return None
    dtype = term.stack.dtype
    if samples is not None:
        constants.append(samples)
    if xp is np:
        data = (np.ascontiguousarray(constants, dtype=dtype) if constants
                else np.empty((0, stop - start), dtype=dtype))
    else:
        data = xp.stack(constants) if constants else None
    return start, stop, float(term.weight * scale), samples is not None, tuple(code), data


def lower_groups(groups):
    programs = []
    for group in groups:
        plan = group.plan
        if (group.stack.ndim != 2 or group.operator is not None or group.shared_points
                or (plan.chain and not plan.univariate_order) or len(plan.keys) > 64):
            return None
        axes = tuple(int(key[0]) for key in plan.keys[1:1 + plan.first_count])
        objectives = []
        for (start, stop), term in zip(group.ranges, group.terms):
            if (term.loss_function != "mse" or np.result_type(term.stack.dtype, term.weight) != term.stack.dtype
                    or not np.isfinite(term.weight) or term.weight > np.finfo(term.stack.dtype).max):
                return None
            for graph, weights, scale in term.objectives:
                result = _equation(term, graph, weights, scale, start, stop)
                if result is None:
                    return None
                objectives.append(result)
        programs.append((np.require(group.stack, requirements=["C", "A"]), axes,
                         plan.pairs, plan.univariate_order, tuple(objectives)))
    return tuple(programs)


class NativeProgram:
    """An immutable recipe with call-local workspace and no cached model state."""

    def __init__(self, model, groups, extension, ordered):
        self.widths = model.widths
        self.coefficients = len(model.coefficient_names)
        self.groups = groups
        self.run = extension
        self.scratch = jets._cpu_jets.scratch()
        self.dtype = np.dtype(model.backend.dtype_name)
        self.match_numpy = ordered and sys.platform.startswith("linux")
        self.shapes = tuple(a.shape for a in model._state())
        self.ends = np.cumsum([a.size for a in model._state()])
        self.slices = tuple(slice(a, b) for a, b in zip((0, *self.ends[:-1]), self.ends))
        self.empty = np.empty((0, 2), dtype=self.dtype)

    def _numpy_tanh(self, data):
        return np.tanh(np.frombuffer(data, dtype=self.dtype))

    def unpack(self, vector):
        return tuple(vector[part].reshape(shape) for part, shape in zip(self.slices, self.shapes))

    def _pack(self, vector, parameters):
        if len(parameters) != len(self.shapes):
            raise ValueError("native parameter count changed")
        for out, shape, a in zip(self.slices, self.shapes, parameters):
            if a.shape != shape or a.dtype != self.dtype:
                raise ValueError("native parameter shape or dtype changed")
            vector[out] = a.reshape(-1)

    def evaluate(self, parameters):
        state = np.empty((2, self.ends[-1]), dtype=self.dtype)
        self._pack(state[0], parameters)
        loss, _ = self.run(self.widths, self.coefficients, self.groups, state, self.empty, .9, .999, 1.e-8, self.scratch,
                           self._numpy_tanh if self.match_numpy else None)
        return self.dtype.type(loss), self.unpack(state[1])

    def adam(self, trainer, count):
        state = np.empty((4, self.ends[-1]), dtype=self.dtype)
        for array, source in zip(state, (trainer.model._state(), trainer.m, trainer.v)):
            self._pack(array, source)
        corrections = np.asarray(tuple(trainer._adam_corrections(count)), dtype=self.dtype)
        loss, completed = self.run(self.widths, self.coefficients, self.groups, state,
                                   corrections, *trainer.betas, trainer.epsilon, self.scratch)
        trainer._set_adam_state(tuple(self.unpack(a) for a in state[:3]))
        trainer.iteration += completed
        if completed != count:
            raise FloatingPointError(f"nonfinite loss at iteration {trainer.iteration + 1}")
        return loss


def bind(trainer):
    from .solver import MLP, _TermGroup

    model = trainer.model
    execute = getattr(jets._cpu_jets, "execute", None)
    if (execute is None or trainer.backend.device != "cpu" or trainer.backend.kind != "numpy"
            or trainer.optimizer not in ("adam", "lbfgs") or trainer._dynamic_weights
            or type(model) is not MLP or model.feature_map is not None or not model._has_hidden
            or model.adaptive_activation is not None or any(a != "tanh" for a in model.activations)
            or len(model.widths) > 64 or max(model.widths) > 4096
            or any(type(group) is not _TermGroup for group in trainer.groups)):
        return None
    groups = lower_groups(trainer.groups)
    return None if groups is None else NativeProgram(model, groups, execute, trainer.optimizer == "lbfgs")
