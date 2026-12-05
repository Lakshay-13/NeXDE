"""Use the established installed CUDA roster with dev62 as the prior wheel."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
BENCHMARKS = ROOT/"source"/"benchmarks"
EXPERIMENTS = BENCHMARKS/"experimental"
sys.path[:0] = [str(EXPERIMENTS/"cuda-xla-coupled"), str(EXPERIMENTS/"cuda-xla-state"), str(BENCHMARKS)]
import installed


def main():
    installed.PRIOR = "nexde-dev62"
    installed.__file__ = __file__
    if "--score" in sys.argv:
        sys.argv.remove("--score")
        import score_installed

        return score_installed.main()
    return installed.main()


if __name__ == "__main__":
    raise SystemExit(main())
