"""Test a Metal affine kernel and a packed XLA scalar readout against external controls."""

import numpy as np

import warm_probe as probe


METAL_AFFINE = """
    const uint row = thread_position_in_grid.x;
    const uint rows = jet_shape[1];
    const uint fields = jet_shape[2];
    const uint equation_stride = SLOTS * rows;
    float directions[EQUATIONS] = {};
    float loss = 0.0f;
    for (uint eq = 0; eq < EQUATIONS; ++eq) {
        const uint entry = eq * rows + row;
        float residual = offsets[entry];
        const uint mask = masks[entry];
        for (uint slot = 0; slot < SLOTS; ++slot) {
            if ((mask & (1u << slot)) != 0) {
                const uint j = (slot / fields * rows + row) * fields + slot % fields;
                residual = residual + slopes[eq * equation_stride + j] * jet[j];
            }
        }
        const float weight = weights[entry];
        loss = loss + weight * (residual * residual);
        directions[eq] = (2.0f * weight) * residual;
    }
    for (uint slot = 0; slot < SLOTS; ++slot) {
        const uint j = (slot / fields * rows + row) * fields + slot % fields;
        float value = 0.0f;
        for (uint eq = 0; eq < EQUATIONS; ++eq) {
            if ((masks[eq * rows + row] & (1u << slot)) != 0) {
                value = value + slopes[eq * equation_stride + j] * directions[eq];
            }
        }
        adjoints[j] = value;
    }
    losses[row] = loss;
"""


def bind_metal(group, backend):
    from nexde._cuda_affine_mse import _bind_term, _MAX_TABLE_ENTRIES
    from nexde._readout import _affine_residual

    xp = backend.xp
    terms, ranges = group.terms, group.ranges
    rows, planes, fields = ranges[-1][1], len(group.plan.keys), terms[0].components
    equations = max(len(term.graphs) for term in terms)
    if equations > 4 or planes * fields > 32 or equations * rows * planes * fields > _MAX_TABLE_ENTRIES:
        return None
    for term, (a, b) in zip(terms, ranges):
        if term.loss_function != "mse" or any(
                graph.row_counts[graph.root] != b-a or graph.maps or graph.tensors or graph.parameter_slots
                or not _affine_residual(graph)
                or any(active and node.op == "pow" and node.value == 0
                       for active, (node, _) in zip(graph.active, graph.nodes))
                for graph in term.graphs):
            return None
    tables = [_bind_term(term, backend, (planes, b-a, fields), equations) for term, (a,b) in zip(terms, ranges)]
    offsets, slopes, weights, masks = (np.concatenate([table[i] for table in tables], axis=axis)
                                       for i, axis in enumerate((1, 2, 1, 1)))
    if not all(np.isfinite(table).all() for table in (offsets, slopes, weights)):
        return None
    inputs = (*map(backend.array, (offsets, slopes, weights)), xp.array(masks, dtype=xp.uint32))
    backend.evaluate(inputs)
    kernel = xp.fast.metal_kernel("nexde_benchmark_affine",
                                  ("jet", "offsets", "slopes", "weights", "masks"),
                                  ("adjoints", "losses"), source=METAL_AFFINE)

    def loss(jet):
        adjoints, losses = kernel(
            inputs=(jet, *inputs), template=[("SLOTS", planes * fields), ("EQUATIONS", equations)],
            grid=(rows, 1, 1), threadgroup=(min(rows, 128), 1, 1), output_shapes=(jet.shape, (rows,)),
            output_dtypes=(jet.dtype, jet.dtype))
        return xp.sum(losses), adjoints, None

    return loss


def _pack_readout(fit):
    from nexde.jets import grouped_forward, grouped_pullback

    trainer = fit.trainer
    xp = trainer.backend.xp
    original = trainer._loss_and_gradient
    if (trainer.model.coefficient_names or trainer._adaptive_activation is not None
            or any(group.operator is not None or group.shared_points for group in trainer.groups)):
        raise ValueError("pilot applies to coefficient-free dense MLPs")

    def gradient(parameters, weights=None):
        if weights is not None:
            return original(parameters, weights)
        plans = tuple(group.plan for group in trainer.groups)
        points = tuple(group.stack for group in trainer.groups)
        slots = tuple(group.output_slots for group in trainer.groups)
        jets, tape = grouped_forward(parameters, points, plans, xp, output_slots=slots)
        values, cotangents, _ = zip(*(group.loss_and_adjoint(jet, None, None)
                                     for group, jet in zip(trainer.groups, jets)))
        return sum(values), grouped_pullback(cotangents, tape, plans, xp, output_slots=slots)

    trainer._loss_and_gradient = gradient


original_worker = probe._worker


def worker(args, cfg, spec):
    if args.method in ("metal-affine-kernel", "packed-readout"):
        original = probe.matched._arm

        def arm(method, case, device, dtype, controls, rates):
            route = "nexde-xla" if device == "cpu" else "nexde"
            fit, peak = original(route, case, device, dtype, controls, rates)
            if method == "packed-readout":
                _pack_readout(fit)
            else:
                with fit.backend.scope():
                    for group in fit.trainer.groups:
                        group.affine_mse = bind_metal(group, fit.backend)
                if not any(group.affine_mse is not None for group in fit.trainer.groups):
                    raise RuntimeError("no affine group was bound")
            return fit, peak

        probe.matched._arm = arm
    original_worker(args, cfg, spec)


if __name__ == "__main__":
    probe.CASES = {
        "cpu": ("poisson2d-4096", "poisson2d-8192", "heat1d-8192", "clamped-beam"),
        "metal": ("poisson2d-4096", "heat1d-8192", "clamped-beam", "damped-oscillator"),
    }
    probe.METHODS = {
        "cpu": ("nexde-xla", "packed-readout", "jax-jvp"),
        "metal": ("nexde", "metal-affine-kernel", "mlx-ad", "mlx-jet-ad"),
    }
    probe.SEED = 107123
    probe.__file__ = __file__
    probe._worker = worker
    raise SystemExit(probe.main())
