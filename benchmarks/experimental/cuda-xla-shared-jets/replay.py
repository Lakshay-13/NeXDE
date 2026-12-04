"""Screen shared derivative plans against the installed CUDA route and JAX."""

from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
sys.path.insert(0, str(STARTUP))
import replay as startup  # noqa: E402


PLAN = tuple((name, seed) for name in ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192")
             for seed in (146207, 146209))
PLAN += (("inverse-diffusion", 80329), ("poisson1d", 146207))
CANDIDATES = ("xla-default", "xla-shared-derivatives")
CONTROLS = ("jax-fused-default", "jax-shared-fused-vendor", "jax-shared-fused-vendor-untuned")


def worker():
    position = sys.argv.index("--method") + 1
    if sys.argv[position] == CANDIDATES[1]:
        from shared_jets import install_shared_plan

        matched = startup.effort.matched
        routes = {"shared_derivatives": False}
        emit = matched.emit

        def mark(result):
            routes.update(shared_derivatives=True, ordinary_jet_rows=result.ordinary_rows,
                          combined_jet_rows=result.combined_rows)

        matched.emit = lambda row: emit({**row, **routes})
        install_shared_plan(mark)
        sys.argv[position] = CANDIDATES[0]
    return startup.work()


def main():
    if "--worker" in sys.argv:
        return worker()
    effort = startup.effort
    sources = (Path(effort.__file__), HERE / "PLAN.md", HERE / "shared_jets.py", STARTUP / "replay.py",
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
