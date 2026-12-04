"""Score the installed CUDA wheel against the unchanged representative roster."""

from functools import wraps
from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cuda-xla-coupled"))
import installed  # noqa: E402


LARGE_CASES = {"poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192"}


def main():
    installed.PRIOR = "nexde-dev46"
    installed.__file__ = __file__
    if "--score" in sys.argv:
        sys.argv.remove("--score")
        import score_installed

        return score_installed.main()

    effort = installed.startup.effort
    matched = effort.matched
    emit = matched.emit
    plan = HERE / "INSTALLED_PLAN.md"
    focused = "--focus-large" in sys.argv
    if focused:
        sys.argv.remove("--focus-large")
        run = effort.run

        def run_large(settings):
            effort.CASES = tuple(pair for pair in effort.CASES if pair[0] in LARGE_CASES)
            effort.CONTROLS = (installed.PRIOR, "jax-fused-default", "jax-shared-fused-vendor",
                               "jax-shared-fused-vendor-untuned")
            effort.METHODS = (*effort.CANDIDATES, *effort.CONTROLS)
            return run(settings)

        effort.run = run_large
    position = sys.argv.index("--method") + 1 if "--worker" in sys.argv else None
    method = None if position is None else sys.argv[position]
    if method in ("xla-default", installed.PRIOR):
        from nexde import Trainer

        bind_terms = Trainer._bind_terms
        used_narrow_products = False

        @wraps(bind_terms)
        def bind(trainer, terms):
            nonlocal used_narrow_products
            bind_terms(trainer, terms)
            used_narrow_products = getattr(trainer, "_narrow_grouped_products", False)

        Trainer._bind_terms = bind
        matched.emit = lambda row: emit({**row, "narrow_grouped_products": used_narrow_products})
    elif position is None:
        def record(row):
            if row["kind"] == "metadata":
                row["inputs_sha256"]["cuda-xla-small-products/INSTALLED_PLAN.md"] = sha256(plan.read_bytes()).hexdigest()
                if focused:
                    row.update(frozen_run=False, scope="installed-large-pde",
                               cases=list(dict.fromkeys(case for case, _ in row["plan"])))
            emit(row)

        matched.emit = record
    return installed.main()


if __name__ == "__main__":
    raise SystemExit(main())
