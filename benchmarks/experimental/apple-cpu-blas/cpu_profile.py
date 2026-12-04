"""Attribute stock native CPU fit time by solver function."""

import cProfile
from importlib.metadata import version
import json
from pathlib import Path
import pstats
import sys
from time import perf_counter


BENCHMARKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCHMARKS))
from matched_adapters import PublicFit  # noqa: E402
from target_cases import target_case  # noqa: E402


CASES = ("poisson1d", "heat1d-4096", "inverse-diffusion", "clamped-beam", "caputo", "condition-bundle",
         "spherical-shell", "inverse-field", "index1-dae")
OPERATIONS = {"update", "_affine_product", "_coordinate_affine", "_coordinate_hidden", "loss_and_gradient",
              "_loss_and_gradient", "pullback", "forward", "_evaluate", "_sparse_readout", "training_step",
              "_advance", "_scalar_readout_pullback"}


def main():
    specs = {case["name"]: case for case in json.loads((BENCHMARKS / "target_suite.json").read_text())["cases"]}
    for name in CASES:
        runner = PublicFit(target_case(specs[name], 146081, "cpu"), "cpu", "pinnfit", "float64")
        runner.fit(20, .002)
        profile = cProfile.Profile()
        start = perf_counter()
        profile.enable()
        runner.fit(280, .002)
        profile.disable()
        total = perf_counter() - start
        table = []
        for (file, _, function), (calls, _, own, cumulative, _) in pstats.Stats(profile).stats.items():
            if function in OPERATIONS:
                table.append({"file": Path(file).name, "name": function, "calls": calls,
                              "own_s": own, "total_s": cumulative})
        print(json.dumps({"case": name, "wheel": version("nexde"), "numpy": version("numpy"), "steps": 280,
                          "seconds": total, "table": table}), flush=True)


if __name__ == "__main__":
    main()
