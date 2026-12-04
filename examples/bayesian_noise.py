"""Infer an ODE's coefficient and measurement noise with a numerical posterior reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from nexde import InverseGammaNoise, sample_posterior, solve


def reference(request):
    # For the affine field u(x) = a*x + b, the ODE term and parameter priors
    # give a joint Gaussian on (a, b, k). Integrate over the log noise scale.
    data = request["problem"]["observations"][0]
    x, y = np.ravel(data["points"]), np.asarray(data["values"]["u"])
    sampling = request["sampling"]
    network_mean, network_std = sampling["network_prior"]
    k_mean, k_std = sampling["coefficient_priors"]["k"]
    physics_rows = request["problem"]["training"]["interior"]
    contrast = np.array([1., 0., -1.])
    precision = np.diag([network_std**-2, network_std**-2, k_std**-2])
    cov = np.linalg.inv(precision + physics_rows * np.outer(contrast, contrast) / sampling["noise"]["residual"]**2)
    mean = cov @ precision @ [network_mean, network_mean, k_mean]
    design = np.column_stack((x, np.ones(len(x)), np.zeros(len(x))))
    spectrum, basis = np.linalg.eigh(design @ cov @ design.T)
    projected_data = basis.T @ (y - design @ mean)
    queries = np.ravel(request["points"])
    query_design = np.column_stack((queries, np.ones(len(queries)), np.zeros(len(queries))))
    report = np.vstack(([0., 0., 1.], query_design))
    cross_covariance = report @ cov @ design.T @ basis

    log_sigma = np.linspace(-6., 2., 2049)
    sigma = np.exp(log_sigma)
    variance = sigma[:, None]**2 + spectrum.clip(0.)
    prior = sampling["noise"]["measurements"]["inverse_gamma"]
    log_weights = (-.5 * np.sum(np.log(variance) + projected_data**2 / variance, axis=1)
                   - 2 * prior["shape"] * log_sigma - prior["scale"] / sigma**2)
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    means = report @ mean + (projected_data / variance) @ cross_covariance.T
    conditional_variance = np.diag(report @ cov @ report.T) - (1 / variance) @ (cross_covariance**2).T
    means = np.column_stack((sigma, means))
    second_moments = means**2 + np.column_stack((np.zeros(len(sigma)), conditional_variance))
    summary = weights @ means
    return summary, np.sqrt(weights @ second_moments - summary**2)


def run(device="cpu", method="nuts", *, compile=None):
    request = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    expected_mean, expected_std = reference(request)
    fit = solve(request["problem"], device=device, compile=compile)
    settings = request["sampling"]
    settings["method"] = method
    settings["noise"]["measurements"] = InverseGammaNoise(**settings["noise"]["measurements"]["inverse_gamma"])
    posterior = sample_posterior(fit, **settings)
    predicted = posterior.predict(request["points"])[..., 0]
    noise = posterior.noise_samples["measurements"]
    samples = np.concatenate((noise[..., None], posterior.coefficient_samples["k"][..., None], predicted), axis=-1)
    mean, std = samples.mean(axis=(0, 1)), samples.std(axis=(0, 1))
    np.testing.assert_array_less(np.abs(mean - expected_mean) / expected_std, .26)
    np.testing.assert_allclose(std, expected_std, rtol=.21)
    assert min(posterior.acceptance_rate) > .55
    return {"device": device, "dtype": fit.trainer.backend.dtype_name, "method": method,
            "variables": ["measurement_noise", "k", "u(0.17)", "u(0.68)"],
            "mean": mean.tolist(), "std": std.tolist(), "reference_mean": expected_mean.tolist(),
            "reference_std": expected_std.tolist(), "acceptance_rates": posterior.acceptance_rate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", choices=("hmc", "nuts"), default="nuts")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.method, compile=args.compile)))
