"""Run the CUDA operator-contraction development plan."""

from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
sys.path.insert(0, str(STARTUP))
import replay as startup  # noqa: E402


PLAN = tuple((case, seed) for case in ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192")
             for seed in (154019, 154027))
PLAN += (("poisson1d", 154019), ("inverse-diffusion", 80329), ("condition-bundle", 154019))
CANDIDATES = ("xla-default", "xla-contracted-operator")
CONTROLS = ("jax-fused-default", "jax-shared-fused-vendor", "jax-shared-fused-vendor-untuned")


def worker():
    position = sys.argv.index("--method") + 1
    if sys.argv[position] == CANDIDATES[1]:
        from operator_contraction import install_contraction

        matched = startup.effort.matched
        routes = {"contracted": False}
        emit = matched.emit

        def mark(original, new):
            routes.update(contracted=True, original_planes=len(original.plan.keys),
                          contracted_planes=len(new.plan.keys))

        matched.emit = lambda row: emit({**row, **routes})
        install_contraction(mark)
        sys.argv[position] = CANDIDATES[0]
    return startup.work()


def main():
    if "--worker" in sys.argv:
        return worker()
    effort = startup.effort
    sources = (Path(effort.__file__), HERE / "PLAN.md", HERE / "operator_contraction.py", STARTUP / "replay.py",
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
