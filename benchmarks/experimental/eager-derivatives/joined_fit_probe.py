"""Check whether sharing the ordered Metal function lowers process-fresh fit time."""

from hashlib import sha256
import os
from pathlib import Path
import sys

from installed_metal import _state_hashes
from joined_metal import joined_activation


HERE = Path(__file__).resolve().parent
BENCHMARKS = Path(os.environ["NEXDE_BENCHMARKS"]).resolve()
sys.path.insert(0, str(BENCHMARKS / "experimental/apple-warm-fit"))
import warm_probe as probe


def worker(args, cfg, spec):
    import matched_adapters
    import nexde.solver

    original, previous_emit = probe.matched._arm, probe.matched.emit
    trainer = matched_adapters.Trainer
    tested = None

    def arm(method, case, device, dtype, controls, rates):
        nonlocal tested

        def eager(*args, **options):
            return trainer(*args, **{**options, "compile": False})

        matched_adapters.Trainer = eager
        if method == "joined-eager":
            nexde.solver.eager_metal_activation = joined_activation
        try:
            tested, peak = original("nexde", case, device, dtype, controls, rates)
            return tested, peak
        finally:
            matched_adapters.Trainer = trainer

    def emit(row):
        previous_emit({**row, "state_sha256": _state_hashes(tested.trainer)})

    probe.matched._arm, probe.matched.emit = arm, emit
    probe.matched._worker(args, cfg, spec)


def main():
    probe.CASES = {"metal": ("poisson1d", "poisson2d-4096", "heat1d-8192", "clamped-beam", "inverse-diffusion")}
    probe.METHODS = {"metal": ("dev24-eager", "joined-eager")}
    probe.SEED = 108107
    probe.__file__ = __file__
    probe._worker = worker
    original = probe.matched.emit

    def emit(row):
        if row.get("kind") == "metadata":
            row["sources"]["joined_metal.py"] = sha256((HERE / "joined_metal.py").read_bytes()).hexdigest()
        original(row)

    probe.matched.emit = emit
    return probe.main()


if __name__ == "__main__":
    raise SystemExit(main())
