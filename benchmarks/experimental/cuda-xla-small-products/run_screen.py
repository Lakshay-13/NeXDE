"""Run the CUDA narrow-product and guarded-variant development screen."""

from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
LOOP = HERE.parent / "cuda-xla-loop-schedule"
OPERATOR = HERE.parent / "cuda-xla-contracted-operator"
sys.path[:0] = [str(STARTUP), str(LOOP), str(OPERATOR)]
import replay as startup  # noqa: E402


PLAN = tuple((case, seed) for case in ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192",
                                       "caputo", "clamped-beam", "condition-bundle")
             for seed in (155009, 155017))
PLAN += (("inverse-diffusion", 80329),)
CANDIDATES = ("xla-default", "xla-narrow-products", "xla-guarded")
CONTROLS = ("jax-fused-default", "jax-shared-fused-vendor", "jax-shared-fused-vendor-untuned")


def worker():
    position = sys.argv.index("--method") + 1
    method = sys.argv[position]
    if method in CANDIDATES[1:]:
        matched = startup.effort.matched
        selected = None
        emit = matched.emit

        def mark(route):
            nonlocal selected
            selected = route

        if method == "xla-narrow-products":
            from small_products import install_small_products

            install_small_products(lambda: mark("narrow-affine-products"))
        else:
            from guarded_variants import install_guarded

            install_guarded(mark)
        matched.emit = lambda row: emit({**row, "experiment_route": selected})
        sys.argv[position] = CANDIDATES[0]
    return startup.work()


def main():
    if "--worker" in sys.argv:
        return worker()
    effort = startup.effort
    sources = (Path(effort.__file__), HERE / "PLAN.md", HERE / "small_products.py", HERE / "guarded_variants.py",
               STARTUP / "replay.py", LOOP / "loop_schedule.py", OPERATOR / "operator_contraction.py",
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
