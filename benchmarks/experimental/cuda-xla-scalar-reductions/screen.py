"""Measure scalar residual reductions through the installed CUDA solver."""

from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
PROJECTION = HERE.parent / "cuda-xla-readout-projection"
sys.path[:0] = [str(STARTUP), str(PROJECTION)]
import replay as startup  # noqa: E402


PLAN = tuple((name, seed) for name in ("clamped-beam", "condition-bundle") for seed in (156127, 156133))
PLAN += (("caputo", 156127), ("heat1d-4096", 156127), ("inverse-diffusion", 80329))
CANDIDATES = ("xla-default", "xla-narrow", "xla-affine", "xla-narrow-affine", "xla-narrow-affine-transpose")
CONTROLS = ("jax-fused-default", "jax-shared-fused-vendor", "jax-shared-fused-vendor-untuned")


def install(method):
    from nexde import Trainer, jets
    from nexde._pointwise_mse import affine_tables
    from projection import transposed_tanh

    original_bind = Trainer._bind_terms
    original_loss = Trainer._loss_and_gradient
    ordinary_pullback = jets._higher_pullback
    use_narrow = "narrow" in method
    use_affine = "affine" in method
    use_transpose = "transpose" in method
    active = False
    order = None

    def bind_terms(trainer, terms):
        nonlocal active, order
        original_bind(trainer, terms)
        if (not trainer._cuda_xla_adam or not trainer.model._prefers_cuda_vendor_gemm()
                or trainer.model.output_dimensions != 1 or trainer.model.coefficient_names
                or trainer._dynamic_weights or len(trainer.groups) != 1 or len(trainer.terms) != 1):
            return
        group, = trainer.groups
        degree = len(group.plan.keys[-1])
        if (group.stack.ndim != 2 or group.stack.shape[1] > 4 or len(group.terms[0].graphs) != 1
                or group.plan.first_count != 1 or not 1 <= degree <= 4
                or not 512 <= group.stack.shape[0] <= 4096):
            return
        backend = trainer.backend
        with backend.scope():
            tables = affine_tables(group.terms, group.ranges, backend)
            if tables is None:
                return
            if use_affine:
                offsets, slopes, mass, _ = tables
                offset, slope, weight = (backend.array(x) for x in (offsets[0], slopes[0, :, :, 0], mass[0]))
                xp = group.xp

                def loss(jet):
                    residual = offset + xp.sum(slope * jet[..., 0], axis=0)
                    direction = 2 * (weight * residual)
                    return xp.sum(weight * residual**2), (slope * direction)[..., None], None

                group.affine_mse = loss
        if use_narrow:
            trainer._grouped_affines = trainer._narrow_grouped_products = True
        active = True
        order = degree

    def loss_and_gradient(trainer, parameters, weights=None):
        if not use_transpose or order != 4:
            return original_loss(trainer, parameters, weights)

        def pullback(stack, activation, adjoint, plan, xp):
            return transposed_tanh(activation, adjoint, plan.keys, xp)

        jets._higher_pullback = pullback
        try:
            return original_loss(trainer, parameters, weights)
        finally:
            jets._higher_pullback = ordinary_pullback

    Trainer._bind_terms = bind_terms
    if use_transpose:
        Trainer._loss_and_gradient = loss_and_gradient
    emit = startup.effort.matched.emit
    startup.effort.matched.emit = lambda row: emit({**row, "scalar_reductions_active": active,
                                                   "univariate_order": order})


def main():
    if "--worker" in sys.argv:
        position = sys.argv.index("--method") + 1
        method = sys.argv[position]
        if method in CANDIDATES[1:]:
            install(method)
            sys.argv[position] = "xla-default"
        return startup.work()

    effort = startup.effort
    effort.__file__ = __file__
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = PLAN, CANDIDATES, CONTROLS
    effort.METHODS = (*CANDIDATES, *CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            files = (HERE / "PLAN.md", STARTUP / "replay.py", PROJECTION / "projection.py",
                     startup.EFFORT / "shared_control.py")
            row["inputs_sha256"].update({f"{p.parent.name}/{p.name}": sha256(p.read_bytes()).hexdigest()
                                          for p in files})
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
