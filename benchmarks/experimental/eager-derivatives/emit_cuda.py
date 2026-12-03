"""Generate portable CUDA source for the tested and representative jet layouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from nexde import MLP, Trainer
from nexde.jets import JetPlan
from nexde.solver import _TermGroup

from check_precision import PLANS
from cuda_stencils import cuda_source
from target_cases import target_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    layouts = {}

    def register(label, plan):
        if len(plan.keys) <= 1 or len(plan.keys) > 16:
            return
        names, source = cuda_source(plan)
        source_path = args.output / f"{names[0]}.cu"
        if names[0] in layouts:
            assert source_path.read_text() == source
        else:
            source_path.write_text(source)
            layouts[names[0]] = {
                "names": names, "source": source_path.name,
                "source_sha256": sha256(source_path.read_bytes()).hexdigest(),
                "plane_count": len(plan.keys), "uses": [],
            }
        usages = layouts[names[0]]["uses"]
        if label not in usages:
            usages.append(label)

    for label, dims, axes in PLANS:
        register(label, JetPlan.from_derivatives(axes, dims))
    for spec in json.loads(args.manifest.read_text())["cases"]:
        case = target_case(spec, 108043, "cpu")
        trainer = Trainer(MLP(case.widths, parameters=case.weights, coefficients=case.coefficients,
                              hard_constraints=case.hard_constraints),
                          case.terms, compile=False)
        for group in trainer.groups:
            if type(group) is _TermGroup:
                register(spec["name"], group.plan)
    (args.output / "layouts.json").write_text(json.dumps(layouts, indent=2) + "\n")
    print(f"{len(layouts)} CUDA source files")


if __name__ == "__main__":
    main()
