"""Compare affine projection and the direct tanh transpose on CUDA XLA."""

from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
sys.path.insert(0, str(STARTUP))
import replay as startup  # noqa: E402


PLAN = tuple((name, seed) for name in ("clamped-beam", "caputo", "condition-bundle") for seed in (146197, 146199))
PLAN += (("heat1d-4096", 146197), ("inverse-diffusion", 80329))
CANDIDATES = ("xla-default", "xla-project", "xla-transpose", "xla-project-transpose")
CONTROLS = ("jax-fused-default", "jax-shared-fused-vendor", "jax-shared-fused-vendor-untuned")


def install_candidacy(method):
    from nexde import jets
    from projection import install_projection, transposed_tanh

    routes = {"readout_projected": False, "transposed_tanh_orders": []}
    matched = startup.effort.matched
    emit = matched.emit
    matched.emit = lambda row: emit({**row, **routes})
    if "project" in method:
        def mark_projection():
            routes["readout_projected"] = True
        install_projection(lambda trainer: trainer._cuda_xla_adam, mark_projection)

    if "transpose" in method:
        original_pullback = jets._higher_pullback

        def pullback(stack, activation, adjoint, plan, xp):
            order = plan.univariate_order
            if not order:
                return original_pullback(stack, activation, adjoint, plan, xp)
            if order not in routes["transposed_tanh_orders"]:
                routes["transposed_tanh_orders"].append(order)
            return transposed_tanh(activation, adjoint, plan.keys, xp)

        jets._higher_pullback = pullback


def main():
    if "--worker" in sys.argv:
        index = sys.argv.index("--method") + 1
        method = sys.argv[index]
        if method in CANDIDATES[1:]:
            install_candidacy(method)
            sys.argv[index] = "xla-default"
        return startup.work()

    effort = startup.effort
    sources = (Path(effort.__file__), HERE / "projection.py", HERE / "PLAN.md", STARTUP / "replay.py",
               startup.EFFORT / "shared_control.py")
    effort.__file__ = __file__
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = PLAN, CANDIDATES, CONTROLS
    effort.METHODS = (*CANDIDATES, *CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            row["inputs_sha256"].update({p.parent.name + "/" + p.name: sha256(p.read_bytes()).hexdigest()
                                         for p in sources})
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
