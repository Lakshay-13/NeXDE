"""Share live modules with the earlier package names."""

from importlib import import_module
import sys


def alias_modules(package, namespace):
    for name in ("backend", "builders", "constraints", "expression", "formulation", "geometry", "jets",
                 "losses", "mesh", "nonlocal_ops", "prediction", "problem", "repeats", "sampling", "solver"):
        module = import_module(f"nexde.{name}")
        namespace[name] = module
        sys.modules[f"{package}.{name}"] = module
    native = sys.modules.get("nexde._cpu_jets")
    if native is not None:
        namespace["_cpu_jets"] = native
        sys.modules[f"{package}._cpu_jets"] = native
