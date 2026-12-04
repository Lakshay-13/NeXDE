"""Isolate early loss inspection from the CUDA optimizer compiler."""

from hashlib import sha256
from pathlib import Path
import sys

from static import PLAN, VENDOR, screen


HERE = Path(__file__).resolve().parent
POLICIES = {
    "xla-inspection-vendor": ("_loss_and_gradient", True, VENDOR),
    "xla-inspection-eager": ("_loss_and_gradient", False, {}),
    "xla-loop-vendor": ("full_block", True, VENDOR),
}


def apply_policy(function_name, compile_selected, options):
    from nexde.backend import Backend

    original = Backend.compile

    def compile_graph(backend, function, enabled, *, compiler_options=None):
        if enabled and backend.device.startswith("cuda-xla") and getattr(function, "__name__", None) == function_name:
            enabled = compile_selected
            compiler_options = {**(compiler_options or {}), **options}
        return original(backend, function, enabled, compiler_options=compiler_options)

    Backend.compile = compile_graph


def main():
    if "--worker" in sys.argv:
        index = sys.argv.index("--method") + 1
        method = sys.argv[index]
        if method in POLICIES:
            apply_policy(*POLICIES[method])
            sys.argv[index] = "xla-default"
        return screen.startup.work()

    effort = screen.startup.effort
    sources = (Path(effort.__file__), HERE / "replay.py", HERE / "static.py", HERE / "INSPECTION_PLAN.md",
               screen.STARTUP / "replay.py", screen.startup.EFFORT / "shared_control.py")
    effort.__file__ = __file__
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = PLAN, ("xla-default", *POLICIES), screen.CONTROLS
    effort.METHODS = (*effort.CANDIDATES, *effort.CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            row["compiler_options_by_stage"] = POLICIES
            row["inputs_sha256"].update({f.parent.name + "/" + f.name: sha256(f.read_bytes()).hexdigest()
                                         for f in sources})
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
