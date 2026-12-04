"""Test a shared reduction for coordinate-affine weight and bias gradients."""

import inspect
import sys

import compact_probe


CANDIDATE = "xla-coordinate-reduce-capture"
CASES = ("clamped-beam", "caputo", "condition-bundle", "poisson2d-8192", "heat1d-8192", "index1-dae")


def coordinate_gradient(points, adjoint, plan, xp):
    dimensions = points.shape[1]
    values = adjoint[0]
    columns = xp.concatenate((points, xp.ones_like(points[:, :1])), axis=1).T
    products = columns[..., None] * values[None, ...]
    reductions = xp.sum(xp.concatenate((products, adjoint[1:plan.first_count + 1])), axis=1)
    derivative_slots = {axis: dimensions + slot for slot, (axis,) in enumerate(plan.keys[1:plan.first_count + 1], 1)}
    weight = xp.stack([reductions[axis] + reductions[derivative_slots[axis]]
                       if axis in derivative_slots else reductions[axis] for axis in range(dimensions)])
    return weight, reductions[dimensions]


def install():
    import nexde.jets as jets
    import nexde.solver as solver

    source = inspect.getsource(jets.pullback)
    old = """        bias_gradient = xp.sum(adjoint[0], axis=0)
        weight_gradient = (_coordinate_weight_gradient(layer_input, adjoint, plan, xp)
                           if layer_input.ndim == 2 else layer_input.reshape(-1, weight.shape[0]).T @ flat)
"""
    new = """        if layer_input.ndim == 2 and layer_input.shape[1] <= 4:
            weight_gradient, bias_gradient = coordinate_gradient(layer_input, adjoint, plan, xp)
        else:
            bias_gradient = xp.sum(adjoint[0], axis=0)
            weight_gradient = (_coordinate_weight_gradient(layer_input, adjoint, plan, xp)
                               if layer_input.ndim == 2 else layer_input.reshape(-1, weight.shape[0]).T @ flat)
"""
    if source.count(old) != 1:
        raise RuntimeError("installed pullback differs from the frozen source")
    scope = {**vars(jets), "coordinate_gradient": coordinate_gradient}
    exec(compile(source.replace(old, new), "<coordinate_probe>", "exec"), scope)
    jets.pullback = solver.pullback = scope["pullback"]


def main():
    if "--worker" in sys.argv:
        slot = sys.argv.index("--method") + 1
        if sys.argv[slot] == CANDIDATE:
            install()
            sys.argv[slot] = "xla-dynamic-capture"
        return compact_probe.worker()

    compact_probe.__file__ = __file__
    compact_probe.DEVELOPMENT_CASES = CASES
    compact_probe.DEVELOPMENT_SEED = 108319
    compact_probe.CAPTURE_METHODS = ("xla-current", "xla-dynamic-capture", CANDIDATE,
                                     "jax-jet-ad-cuda", "jax-jet-ad-cuda-capture")
    return compact_probe.main()


if __name__ == "__main__":
    raise SystemExit(main())
