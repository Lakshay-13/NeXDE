# Migrate from pinnrun or pinnfit

Uninstall the previous distribution from your target Python environment before installing NeXDE. Keep the original environment or wheel if you need to rerun an old experiment.

```sh
python -m pip uninstall pinnrun pinnfit
python -m pip install .
```

Use `from nexde import solve` in new code. The `pinnrun` and `pinnfit` import paths and `python -m` launchers still load the corresponding NeXDE API and CLI.

Use `nexde predict old.npz points.json` or `nexde.load_model("old.npz")` to evaluate a legacy checkpoint. Resume optimizer state with the problem used to create that checkpoint. The newer bundled examples can use a different sampling or constraint definition.

```sh
nexde solve original-problem.json --resume old.npz --steps 25 --checkpoint resumed.npz
```

The installed-wheel migration verifier checks exact predictions and resumed optimizer results against original `pinnrun 0.1.6` and `pinnfit 0.6.0` installations. [Migration verifier](../benchmarks/verify_migration.py)
