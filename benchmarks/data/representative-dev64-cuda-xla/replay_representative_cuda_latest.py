"""Replay the installed NVIDIA suite against controls frozen before measurement."""

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
BENCHMARKS = ROOT / "source" / "benchmarks"
EXPERIMENTS = BENCHMARKS / "experimental"
sys.path[:0] = [str(EXPERIMENTS / "cuda-xla-coupled"), str(EXPERIMENTS / "cuda-xla-state"), str(BENCHMARKS)]
import installed


def main():
    plan = json.loads((ROOT / "representative-cuda-plan.json").read_text())
    controls = tuple(plan["controls"])
    if not controls or controls != tuple(c for c in installed.EXTERNAL if c in controls):
        raise ValueError("The frozen plan must list unique benchmark controls in their original order.")
    installed.PRIOR = plan["previous_method"]
    installed.EXTERNAL = controls
    installed.__file__ = __file__
    if "--score" in sys.argv:
        sys.argv.remove("--score")
        import score_installed

        return score_installed.main()
    return installed.main()


if __name__ == "__main__":
    raise SystemExit(main())

