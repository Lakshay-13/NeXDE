"""Compare samples with the closed-form target of the matched Bayesian ODE."""
import argparse
import json
from pathlib import Path

import numpy as np


def reference(spec):
    times = np.array(spec["times"])
    low, high, spacing = (spec[key] for key in ("t0", "t1", "physics_spacing"))
    grid = np.arange(low, high + spacing * 1e-8, spacing)
    physics_times = np.r_[grid, times]
    equation = np.column_stack((2 * physics_times - low, np.ones_like(physics_times), -np.ones_like(physics_times)))
    measurements = np.column_stack((times * (times - low), times - low, np.zeros_like(times)))
    sigma = np.r_[np.repeat(spec["physics_sigma"], len(physics_times)),
                  np.repeat(spec["observation_sigma"], len(times)),
                  [spec["network_prior"][1]] * 2 + [spec["coefficient_prior"][1]]]
    system = np.vstack((equation, measurements, np.eye(3))) / sigma[:, None]
    target = np.r_[np.zeros_like(physics_times), np.array(spec["observations"]) - spec["initial_field"],
                   [spec["network_prior"][0]] * 2 + [spec["coefficient_prior"][0]]] / sigma
    covariance = np.linalg.inv(system.T @ system)
    mean = covariance @ system.T @ target
    time = np.array(spec["query"])
    report_matrix = np.vstack(([0, 0, 1], np.column_stack((time * (time - low), time - low, np.zeros_like(time)))))
    shifts = np.r_[0., np.repeat(spec["initial_field"], len(time))]
    return report_matrix @ mean + shifts, np.sqrt(np.diag(report_matrix @ covariance @ report_matrix.T))


def assess(engine, spec):
    true_mean, true_sd = reference(spec)
    values = np.vstack((engine["coefficient"], engine["fields"]))
    means, sd = values.mean(axis=1), values.std(axis=1)
    mean_error = abs(means - true_mean) / true_sd
    std_error = abs(sd / true_sd - 1)
    return {"solve_s": engine["solve_s"], "retained": engine["retained"], "warmup": engine["warmup"],
            "mean": means.tolist(), "standard_deviation": sd.tolist(),
            "analytic_mean": true_mean.tolist(), "analytic_standard_deviation": true_sd.tolist(),
            "mean_error_in_standard_deviations": mean_error.tolist(), "std_relative_error": std_error.tolist(),
            "acceptance": engine["acceptance"],
            "qualified": bool(np.all(mean_error <= .15) and np.all(std_error <= .15))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("engine_output", type=Path, nargs="+")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    for path in args.engine_output:
        data = json.loads(path.read_text())
        records = {"single": data} if "first" not in data else data
        print(json.dumps({"path": path.name, "checks": {label: assess(engine, spec)
                        for label, engine in records.items()}}, allow_nan=False))


if __name__ == "__main__":
    main()
