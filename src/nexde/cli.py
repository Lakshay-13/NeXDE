"""Call the same solver API from a terminal or an automated tool."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

from ._activation import ADAPTIVE_ACTIVATIONS
from ._checkpoint import checkpoint_info
from ._version import __version__
from .backend import DEVICE_CHOICES, device_info
from .problem import EXAMPLES, Problem, example, problem_schema, solve, validate_problem
from .repeats import EXECUTORS
from ._lbfgs import LINE_SEARCHES
from .solver import OPTIMIZERS, MeshOperator, load_model
from .tooling import (_mesh_json_values, _mesh_request, capabilities, fit_and_predict, fit_grid_and_predict,
                      fit_grid_predict_schema, fit_mesh_and_predict, fit_mesh_predict_schema,
                      fit_predict_schema, sample_and_predict, sample_predict_schema)


def _json(value):
    print(json.dumps(value, allow_nan=False))


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        _json({"version": 1, "status": "error", "error_type": "ArgumentError", "message": message})
        raise SystemExit(2)


def _read_json(path):
    if path == "-":
        return json.load(sys.stdin)
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def _training_arguments(parser):
    parser.add_argument("--device", help=DEVICE_CHOICES)
    parser.add_argument("--devices", type=int, nargs="+", help="local XLA device ordinals sharing one fit")
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--accuracy-target", type=float, help="held-out relative L2 threshold")
    parser.add_argument("--record-every", type=int, help="updates between reports and stopping checks")
    parser.add_argument("--stop-on-target", action=argparse.BooleanOptionalAction, default=None,
                        help="stop when the held-out field reaches the accuracy target")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", help="explicit seeds in repeat order")
    parser.add_argument("--repeats", type=int, help="number of independent fits")
    parser.add_argument("--workers", type=int, help="maximum parallel repeat workers")
    parser.add_argument("--executor", choices=EXECUTORS, help="repeat executor")
    parser.add_argument("--optimizer", choices=OPTIMIZERS)
    parser.add_argument("--line-search", choices=LINE_SEARCHES, help="L-BFGS line search")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-schedule", type=json.loads, help="JSON array of [completed updates, rate] pairs")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--activation", help="shared built-in activation or an 'expr:' expression in z")
    parser.add_argument("--adaptive-activation", choices=ADAPTIVE_ACTIVATIONS,
                        help="train one shared scale or a separate scale in each hidden layer")
    parser.add_argument("--adaptive-every", type=int, help="updates between adaptive changes")
    parser.add_argument("--adaptive-weights", choices=("residual", "gradient", "minimax", "softadapt", "relobralo"),
                        help="adaptive loss weighting")
    parser.add_argument("--adaptive-rate", type=float, help="minimax weight update rate")
    parser.add_argument("--adaptive-sampling", action=argparse.BooleanOptionalAction, default=None,
                        help="refresh collocation at each adaptive interval")
    parser.add_argument("--checkpoint", type=Path, help="save a new checkpoint file or per-seed directory")
    starting = parser.add_mutually_exclusive_group()
    starting.add_argument("--resume", type=Path, help="continue from a checkpoint file or per-seed directory")
    starting.add_argument("--transfer", type=Path, help="solve a new affine target with frozen features in one CPU step")
    starting.add_argument("--warm-start", type=Path, help="reuse network weights with a fresh optimizer")


def main(argv=None):
    parser = _Parser(prog="nexde", description="NeXDE physics-informed neural solvers for differential equations.")
    parser.add_argument("--version", action="version", version=json.dumps({"name": "nexde", "version": __version__}))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schema", help="print the version 1 input JSON Schema")
    commands.add_parser("capabilities", help="list packaged workflows and public tool options")
    commands.add_parser("fit-predict-schema", help="print the fit/predict tool JSON Schema")
    fit_predict = commands.add_parser("fit-predict", help="fit a problem and evaluate named or ordered points")
    fit_predict.add_argument("request", help="path to request JSON, or - for stdin")
    commands.add_parser("fit-grid-predict-schema", help="print the Fourier operator tool JSON Schema")
    fit_grid = commands.add_parser("fit-grid-predict", help="fit and evaluate a Fourier operator on full grids")
    fit_grid.add_argument("request", help="path to request JSON, or - for stdin")
    commands.add_parser("fit-mesh-predict-schema", help="print the mesh graph operator tool JSON Schema")
    fit_mesh = commands.add_parser("fit-mesh-predict", help="fit and evaluate an operator on unstructured meshes")
    fit_mesh.add_argument("request", help="path to request JSON, or - for stdin")
    commands.add_parser("sample-predict-schema", help="print the Bayesian prediction tool JSON Schema")
    sample_predict = commands.add_parser("sample-predict", help="sample field and coefficient uncertainty")
    sample_predict.add_argument("request", help="path to request JSON, or - for stdin")
    describe = commands.add_parser("example", help="print a runnable example problem")
    describe.add_argument("name", choices=EXAMPLES)
    prime = commands.add_parser("precompile", help="prepare a private JAX cache with a disposable fit")
    source = prime.add_mutually_exclusive_group()
    source.add_argument("name", nargs="?", choices=EXAMPLES)
    source.add_argument("--problem", help="path to problem JSON, or - for stdin")
    prime.add_argument("--device", default="cpu-xla", help="cpu-xla or cuda-xla[:index]")
    prime.add_argument("--cache-dir", type=Path, help="trusted private JAX_COMPILATION_CACHE_DIR")
    prime.add_argument("--dtype", choices=("float32", "float64"))
    prime.add_argument("--seed", type=int)
    prime.add_argument("--steps", type=int, default=1)
    probe = commands.add_parser("device-info", help="check a device and dtype without training")
    probe.add_argument("--device", default="cpu", help=DEVICE_CHOICES)
    probe.add_argument("--dtype", choices=("float32", "float64"))
    validate = commands.add_parser("validate", help="check the problem without allocating a device or training")
    validate.add_argument("problem", help="path to problem JSON, or - for stdin")
    train = commands.add_parser("solve", help="train a problem and print its validation report")
    train.add_argument("problem", help="path to problem JSON, or - for stdin")
    _training_arguments(train)
    demo = commands.add_parser("demo", help="solve a packaged problem")
    demo.add_argument("name", choices=EXAMPLES)
    _training_arguments(demo)
    inspect = commands.add_parser("checkpoint-info", help="inspect saved training and optimizer metadata")
    inspect.add_argument("checkpoint", type=Path)
    predict = commands.add_parser("predict", help="evaluate a saved model on points or input function grids")
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("points", help="path to JSON points or input function grids, or - for stdin")
    predict.add_argument("--device", default="cpu", help=DEVICE_CHOICES)
    predict.add_argument("--dtype", choices=("float32", "float64"))
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            _json(problem_schema())
            return 0
        if args.command == "capabilities":
            _json(capabilities())
            return 0
        if args.command == "fit-predict-schema":
            _json(fit_predict_schema())
            return 0
        if args.command == "fit-grid-predict-schema":
            _json(fit_grid_predict_schema())
            return 0
        if args.command == "fit-mesh-predict-schema":
            _json(fit_mesh_predict_schema())
            return 0
        fits = {"fit-predict": fit_and_predict, "fit-grid-predict": fit_grid_and_predict,
                "fit-mesh-predict": fit_mesh_and_predict}
        if args.command in fits:
            request = _read_json(args.request)
            if not isinstance(request, dict):
                raise ValueError(f"{args.command} requires a JSON request object")
            result = fits[args.command](**request)
            _json(result)
            return 3 if result["report"]["validation"]["target_met"] is False else 0
        if args.command == "sample-predict-schema":
            _json(sample_predict_schema())
            return 0
        if args.command == "sample-predict":
            request = _read_json(args.request)
            if not isinstance(request, dict):
                raise ValueError("sample-predict requires a JSON request object")
            _json(sample_and_predict(**request))
            return 0
        if args.command == "example":
            _json(example(args.name))
            return 0
        if args.command == "precompile":
            from ._precompile import precompile
            spec = _read_json(args.problem) if args.problem is not None else args.name or "poisson"
            _json(precompile(spec, device=args.device, cache_dir=args.cache_dir, dtype=args.dtype,
                             seed=args.seed, steps=args.steps))
            return 0
        if args.command == "device-info":
            _json({"version": 1, "status": "completed", **device_info(args.device, dtype=args.dtype)})
            return 0
        if args.command == "checkpoint-info":
            _json(checkpoint_info(args.checkpoint))
            return 0
        if args.command == "predict":
            model = load_model(args.checkpoint, device=args.device, dtype=args.dtype)
            data = _read_json(args.points)
            values = (_mesh_json_values(model.predict(_mesh_request(data))) if isinstance(model, MeshOperator)
                      else model.predict(data).tolist())
            _json({"version": 1, "status": "completed", "device": args.device, "values": values})
            return 0
        definition = example(args.name) if args.command == "demo" else _read_json(args.problem)
        if args.command == "validate":
            _json(validate_problem(definition))
            return 0
        problem = Problem.from_dict(definition)
        if args.checkpoint is not None:
            if args.checkpoint.exists():
                raise FileExistsError(f"checkpoint already exists: {args.checkpoint}")
            if not args.checkpoint.parent.is_dir():
                raise FileNotFoundError(f"no checkpoint directory: {args.checkpoint.parent}")
        names = ("device", "devices", "dtype", "steps", "seed", "compile", "optimizer", "line_search", "lr", "lr_schedule", "seeds",
                 "repeats", "workers",
                 "executor", "activation", "adaptive_activation", "adaptive_every", "adaptive_weights", "adaptive_sampling",
                 "adaptive_rate", "accuracy_target", "record_every", "stop_on_target")
        overrides = {key: getattr(args, key) for key in names if getattr(args, key) is not None}
        result = solve(problem, resume=args.resume, warm_start=args.warm_start, transfer=args.transfer, **overrides)
        report = result.report.copy()
        if args.checkpoint is not None:
            result.save(args.checkpoint)
            report["checkpoint"] = str(args.checkpoint.resolve())
        _json(report)
        return 3 if report["validation"]["target_met"] is False else 0
    except (OSError, ValueError, SyntaxError, TypeError, RuntimeError, ArithmeticError, BadZipFile) as error:
        _json({"version": 1, "status": "error", "error_type": type(error).__name__, "message": str(error)})
        return 2


if __name__ == "__main__":
    sys.exit(main())
