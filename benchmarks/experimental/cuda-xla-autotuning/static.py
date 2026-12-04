"""Test vendor GEMM with NeXDE's original static full optimizer block."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("nexde_cuda_autotune_replay", HERE / "replay.py")
screen = module_from_spec(spec)
spec.loader.exec_module(screen)
VENDOR = {"xla_gpu_enable_triton_gemm": False, **screen.LIMITS}
CAPTURE = {"xla_gpu_enable_command_buffer": screen.startup.effort.compact_probe.COMMANDS}
POLICIES = {
    "xla-static-vendor": (VENDOR, None),
    "xla-static-vendor-capture": ({**VENDOR, **CAPTURE}, None),
    "xla-static-vendor-untuned": ({**VENDOR, "xla_gpu_autotune_level": 0}, None),
    "xla-captured-vendor": screen.POLICIES["xla-captured-vendor"],
}
PLAN = (("inverse-diffusion", 80329), ("inverse-field", 146183),
        ("index1-dae", 146183), ("damped-oscillator", 146183))


def main():
    if "--worker" in sys.argv:
        index = sys.argv.index("--method") + 1
        method = sys.argv[index]
        if method in POLICIES:
            screen.apply_policy(*POLICIES[method])
            sys.argv[index] = "xla-default"
        return screen.startup.work()
    effort = screen.startup.effort
    sources = (Path(effort.__file__), HERE / "replay.py", HERE / "STATIC_PLAN.md",
               screen.STARTUP / "replay.py", screen.startup.EFFORT / "shared_control.py")
    effort.__file__ = __file__
    effort.CASES, effort.CANDIDATES, effort.CONTROLS = PLAN, ("xla-default", *POLICIES), screen.CONTROLS
    effort.METHODS = (*effort.CANDIDATES, *effort.CONTROLS)
    emit = effort.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            row["optimizer_compiler_options"] = POLICIES
            row["inputs_sha256"].update({f.parent.name + "/" + f.name: sha256(f.read_bytes()).hexdigest()
                                         for f in sources})
        emit(row)

    effort.matched.emit = record
    return effort.main()


if __name__ == "__main__":
    raise SystemExit(main())
