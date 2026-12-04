"""Confirm the narrow structural options with new seeds before promotion."""

from nexde import Trainer
from nexde.backend import Backend

from loop_schedule import STATIC_SCAN, install_schedule
import operator_contraction


def uses_small_quadrature(trainer):
    if len(trainer.groups) != 1 or len(trainer.terms) != 1:
        return False
    group, = trainer.groups
    if (len(group.plan.keys) != 1 or group.stack.ndim != 2 or group.stack.shape[0] > 4096
            or len(group.terms[0].graphs) != 1):
        return False
    graph, = group.terms[0].graphs
    return any(node.op == "quadrature" for node, _ in graph.nodes)


def install_guarded(mark):
    original_contract = operator_contraction.contract_group

    def elliptic(group, backend):
        candidate = original_contract(group, backend)
        return candidate if candidate is not None and not candidate.plan.drift else None

    operator_contraction.contract_group = elliptic
    operator_contraction.install_contraction(lambda old, new: mark("second-order-without-drift"))
    original_steps = Trainer._compile_steps

    def compile_steps(trainer):
        if not uses_small_quadrature(trainer):
            return original_steps(trainer)
        ordinary = Backend.compile
        install_schedule(STATIC_SCAN, lambda: mark("small-quadrature-scan"))
        try:
            return original_steps(trainer)
        finally:
            Backend.compile = ordinary

    Trainer._compile_steps = compile_steps
