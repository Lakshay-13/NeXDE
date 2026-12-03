"""Pair unit and diagonal NUTS on a conditioned inverse ODE with an exact posterior."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))


def exact_posterior(raw):
    import numpy as np

    observation, = raw["problem"]["observations"]
    slopes = np.asarray(observation["points"], dtype=np.float64).reshape(-1)
    observations = np.asarray(observation["values"]["u"], dtype=np.float64)
    settings = raw["sampling"]
    physics_sigma = settings["noise"]["residual"]
    observation_sigma = settings["noise"][observation["name"]]
    network_mean, network_std = settings["network_prior"]
    coefficient_mean, coefficient_std = settings["coefficient_priors"]["k"]
    physics_rows = raw["problem"]["training"]["interior"]
    physics = np.sqrt(physics_rows) * np.array([[1., 0., -1.]]) / physics_sigma
    values = np.stack((slopes, np.ones_like(slopes), np.zeros_like(slopes)), axis=1) / observation_sigma
    prior_std = np.array([network_std, network_std, coefficient_std])
    prior_mean = np.array([network_mean, network_mean, coefficient_mean])
    design = np.vstack((physics, values, np.diag(1 / prior_std)))
    target = np.r_[0., observations / observation_sigma, prior_mean / prior_std]
    covariance = np.linalg.inv(design.T @ design)
    return covariance @ (design.T @ target), covariance


def worker(args, protocol, raw):
    started = args.started
    import numpy as np

    from nexde import sample_posterior, solve

    metal = None
    if args.device == "metal":
        import mlx.core as metal

        metal.reset_peak_memory()
    fit = solve(raw["problem"], device=args.device)
    if fit.trainer.backend.device != args.device:
        raise RuntimeError(f"requested {args.device}, used {fit.trainer.backend.device}")
    fit.trainer.backend.synchronize()
    fit_elapsed = perf_counter() - started
    settings = {**raw["sampling"], **protocol["sampler"], "seed": args.seed, "adapt_mass": args.adapt_mass}
    posterior = sample_posterior(fit, **settings)
    fit.trainer.backend.synchronize()
    sample_elapsed = perf_counter() - started - fit_elapsed

    reference, covariance = exact_posterior(raw)
    expected_std = np.sqrt(covariance.diagonal())
    queries = np.asarray([[row["x"]] for row in raw["points"]], dtype=np.float64)
    query = np.column_stack((queries[:, 0], np.ones(len(queries)), np.zeros(len(queries))))
    field_reference = query @ reference
    field_std = np.sqrt(np.diag(query @ covariance @ query.T))
    samples = np.stack([block.reshape(-1) for block in posterior.samples], axis=1).astype(np.float64)
    fields = posterior.predict(queries)[..., 0].reshape(-1, len(queries)).astype(np.float64)
    mean = np.r_[samples.mean(axis=0), fields.mean(axis=0)]
    std = np.r_[samples.std(axis=0), fields.std(axis=0)]
    reference_mean = np.r_[reference, field_reference]
    reference_std = np.r_[expected_std, field_std]
    errors = {
        "maximum_standardized_mean_error": float(np.max(np.abs(mean - reference_mean) / reference_std)),
        "maximum_relative_standard_deviation_error": float(np.max(np.abs(std / reference_std - 1))),
        "maximum_scaled_parameter_covariance_error": float(np.max(
            np.abs(np.cov(samples, rowvar=False) - covariance) / np.outer(expected_std, expected_std))),
    }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "kind": "trial", "status": "ok", "device": args.device, "dtype": fit.trainer.backend.dtype_name,
        "seed": args.seed, "metric": "diagonal" if args.adapt_mass else "unit",
        "setup_and_fit_s": fit_elapsed, "sampling_s": sample_elapsed, "total_s": perf_counter() - started,
        "qualified": all(value <= protocol["accuracy"][name] for name, value in errors.items()),
        "errors": errors, "mean": mean.tolist(), "std": std.tolist(), "reference_mean": reference_mean.tolist(),
        "reference_std": reference_std.tolist(), "training_loss": fit.report["final_training_loss"],
        "acceptance_rate": posterior.acceptance_rate, "step_sizes": posterior.step_sizes,
        "mean_trajectory_steps": float(posterior.trajectory_steps.mean()),
        "divergences": int(posterior.divergences.sum()), "depth_limit_hits": int(posterior.depth_limit_hits.sum()),
        "host_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "device_peak_allocated_bytes": metal.get_peak_memory() if metal is not None else None,
    }
    print(json.dumps(result, allow_nan=False), flush=True)


def replay(args, protocol, raw_input):
    from compare_nexde import verify_wheel

    seeds = (protocol["development_seed"],) if args.pilot else tuple(protocol["paired_seeds"])
    devices = (args.device,) if args.device else tuple(protocol["devices"])
    print(json.dumps({
        "kind": "metadata", "devices": devices, "seeds": seeds, "pilot": args.pilot,
        "wheel_sha256": verify_wheel(args.wheel), "nexde": version("nexde"), "numpy": version("numpy"),
        "mlx": version("mlx") if "metal" in devices else None, "platform": platform.platform(),
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                          for path in (Path(__file__).resolve(), HERE / "protocol.json", raw_input)},
    }), flush=True)
    counts, results = {}, []
    for device_index, device in enumerate(devices):
        pairs = []
        for index, seed in enumerate(seeds):
            order = (False, True) if (device_index + index) % 2 == 0 else (True, False)
            pair = {}
            for adaptive in order:
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--device", device,
                           "--seed", str(seed), "--started", repr(perf_counter())]
                if adaptive:
                    command.append("--adapt-mass")
                try:
                    process = subprocess.run(command, text=True, capture_output=True, timeout=args.timeout, check=True)
                    row = json.loads(process.stdout)
                except (subprocess.SubprocessError, json.JSONDecodeError) as error:
                    stderr = getattr(error, "stderr", None) or ""
                    if isinstance(stderr, bytes):
                        stderr = stderr.decode(errors="replace")
                    row = {"kind": "trial", "status": "error", "device": device, "seed": seed,
                           "metric": "diagonal" if adaptive else "unit", "qualified": False,
                           "reason": str(error), "stderr": stderr[-1000:]}
                print(json.dumps(row, allow_nan=False), flush=True)
                pair[adaptive] = row
                results.append(row)
            a, b = pair[True], pair[False]
            checked = a["qualified"] and b["qualified"]
            item = {"kind": "pair", "device": device, "seed": seed, "qualified": checked}
            if a["status"] == b["status"] == "ok":
                item.update(total_ratio=a["total_s"] / b["total_s"], sampling_ratio=a["sampling_s"] / b["sampling_s"],
                            trajectory_ratio=a["mean_trajectory_steps"] / b["mean_trajectory_steps"])
            print(json.dumps(item, allow_nan=False), flush=True)
            if checked:
                pairs.append(item)
        ratios = {key: median(row[key] for row in pairs) if pairs else None
                  for key in ("total_ratio", "sampling_ratio", "trajectory_ratio")}
        counts[device] = {"qualified": len(pairs), "planned": len(seeds), **ratios}
    failures = sum(row["status"] == "error" for row in results)
    print(json.dumps({"kind": "complete", "trials": len(results), "failures": failures, "results": counts}), flush=True)
    return int(failures > 0)


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MLX_ENABLE_TF32="0",
                      NVIDIA_TF32_OVERRIDE="0", JAX_ENABLE_COMPILATION_CACHE="false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--device", choices=("cpu", "metal"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--timeout", type=float, default=100.)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--adapt-mass", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    protocol = json.loads((HERE / "protocol.json").read_text())
    raw_input = ROOT / protocol["case"]
    raw = json.loads(raw_input.read_text())
    if args.worker:
        worker(args, protocol, raw)
        return 0
    if args.wheel is None or not args.wheel.is_absolute() or args.timeout <= 0:
        parser.error("supply an absolute --wheel path and positive timeout")
    return replay(args, protocol, raw_input)


if __name__ == "__main__":
    raise SystemExit(main())
