"""Recover a slope and its uncertainty from a noisy inverse ODE."""

import argparse
import json

import numpy as np

from nexde import MLP, Term, Trainer, coefficient, field, sample_posterior


def run(device, method="hmc", adapt_mass=False, correlated=False, *, compile=None):
    x = np.array([0., .2, .55, .9, 1.])
    y = np.array([.80, 1.43, 1.68, 2.77, 2.69])
    physics_sigma, observation_sigma = .3, .25
    correlation = np.exp(-np.abs(x[:, None] - x) / .35)
    noise_covariance = observation_sigma**2 * correlation
    observation_noise = noise_covariance if correlated else observation_sigma
    u = field()
    model = MLP((1, 1), device=device, seed=9, coefficients={"k": .5})
    trainer = Trainer(model, [
        Term(x[:, None], u.d(0) - coefficient("k"), len(x) / physics_sigma**2, "physics"),
        Term(x[:, None], u - y, len(y) / observation_sigma**2, "observations"),
    ], optimizer="lbfgs", compile=compile)
    trainer.fit(18)
    draws, warmup = (480, 160) if method == "nuts" else (320, 100)
    if adapt_mass == "dense":
        draws, warmup = 600, 240
    posterior = sample_posterior(trainer, draws=draws, warmup=warmup, chains=2, step_size=.055, method=method,
                                 network_prior=(0., 2.), coefficient_priors={"k": (.2, 1.5)}, seed=27471,
                                 adapt_mass=adapt_mass,
                                 noise={"physics": physics_sigma, "observations": observation_noise})

    # The linear inverse problem has a closed-form Gaussian posterior.
    physics = np.broadcast_to([1., 0., -1.], (len(x), 3)) / physics_sigma
    observations = np.column_stack((x, np.ones(len(x)), np.zeros(len(x))))
    precision_observations = (np.linalg.solve(noise_covariance, observations) if correlated
                              else observations / observation_sigma**2)
    prior_precision = np.diag([.25, .25, 1/1.5**2])
    covariance = np.linalg.inv(physics.T @ physics + observations.T @ precision_observations + prior_precision)
    mean = covariance @ (precision_observations.T @ y + [0., 0., .2/1.5**2])
    k = posterior.coefficient_samples["k"]
    points = np.array([[.17], [.68]])
    fields = posterior.predict(points)[..., 0].reshape(-1, len(points))
    query = np.column_stack((points[:, 0], np.ones(len(points)), np.zeros(len(points))))
    field_std = np.sqrt(np.diag(query @ covariance @ query.T))
    np.testing.assert_allclose(k.mean(), mean[2], atol=.08, rtol=0)
    np.testing.assert_allclose(k.std(), np.sqrt(covariance[2, 2]), rtol=.2)
    np.testing.assert_allclose(fields.mean(axis=0), query @ mean, atol=.05, rtol=0)
    np.testing.assert_allclose(fields.std(axis=0), field_std, rtol=.2)
    result = {"device": device, "dtype": trainer.backend.dtype_name, "method": method, "adapt_mass": adapt_mass,
            "correlated": correlated,
            "coefficient_mean": float(k.mean()), "reference_mean": float(mean[2]),
            "coefficient_std": float(k.std()), "reference_std": float(np.sqrt(covariance[2, 2])),
            "central_90_percent_interval": np.quantile(k, [.05, .95]).tolist(),
            "acceptance_rates": posterior.acceptance_rate, "field_mean": fields.mean(axis=0).tolist(),
            "reference_field_mean": (query @ mean).tolist(), "field_std": fields.std(axis=0).tolist(),
            "reference_field_std": field_std.tolist()}
    if method == "nuts":
        result.update(mean_trajectory_steps=posterior.trajectory_steps.mean(axis=1).tolist(),
                      divergences=posterior.divergences.sum(axis=1).tolist(),
                      depth_limit_hits=posterior.depth_limit_hits.sum(axis=1).tolist())
    if adapt_mass == "dense":
        metric = posterior.inverse_mass_dense
        assert np.all(np.linalg.eigvalsh(metric) > 0)
        mass_correlation = metric[:, 0, 2] / np.sqrt(metric[:, 0, 0] * metric[:, 2, 2])
        assert np.all(mass_correlation > .5)
        result["slope_coefficient_metric_correlation"] = mass_correlation.tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", choices=("hmc", "nuts"), default="hmc")
    metric = parser.add_mutually_exclusive_group()
    metric.add_argument("--adapt-mass", action="store_true")
    metric.add_argument("--dense-mass", action="store_const", const="dense", dest="adapt_mass")
    parser.add_argument("--correlated", action="store_true")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.method, args.adapt_mass, args.correlated, compile=args.compile)))
