"""Run the paired CUDA scheduling development plan using an installed wheel."""

from hashlib import sha256
from pathlib import Path
import sys

from loop_schedule import PAIRED_LOOP, STATIC_SCAN, install_schedule


HERE = Path(__file__).resolve().parent
STARTUP = HERE.parent / "cuda-xla-startup"
sys.path.insert(0, str(STARTUP))
import replay as startup  # noqa: E402


PLAN = tuple((case, seed) for case in ("poisson1d", "poisson2d-8192", "heat1d-4096", "heat1d-8192",
                                       "clamped-beam", "caputo", "condition-bundle")
             for seed in (153019, 153023))
PLAN += (("inverse-diffusion", 80329),)
CANDIDATES = ("xla-default", STATIC_SCAN, PAIRED_LOOP)
CONTROLS = ("jax-fused-default", "jax-shared-fused-vendor", "jax-shared-fused-vendor-untuned")


def worker():
    position = sys.argv.index("--method") + 1
    method = sys.argv[position]
    if method in (STATIC_SCAN, PAIRED_LOOP):
        matched = startup.effort.matched
        active = False
        emit = matched.emit

        def mark():
            nonlocal active
            active = True

        matched.emit = lambda row: emit({**row, "loop_schedule_active": active})
        install_schedule(method, mark)
        sys.argv[position] = "xla-default"
    return startup.work()


def main():
    if "--worker" in sys.argv:
        return worker()
    effort = startup.effort
    sources = (Path(effort.__file__), HERE / "PLAN.md", HERE / "loop_schedule.py", STARTUP / "replay.py",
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
