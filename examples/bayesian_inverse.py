"""Recover a slope and its uncertainty from a noisy inverse ODE."""

import argparse
import json

import numpy as np

from nexde import MLP, Term, Trainer, coefficient, field, sample_posterior


def run(device, method="hmc", adapt_mass=False):
    x = np.array([0., .2, .55, .9, 1.])
    y = np.array([.80, 1.43, 1.68, 2.77, 2.69])
    physics_sigma, observation_sigma = .3, .25
    u = field()
    model = MLP((1, 1), device=device, seed=9, coefficients={"k": .5})
    trainer = Trainer(model, [
        Term(x[:, None], u.d(0) - coefficient("k"), len(x) / physics_sigma**2, "physics"),
        Term(x[:, None], u - y, len(y) / observation_sigma**2, "observations"),
    ], optimizer="lbfgs")
    trainer.fit(18)
    draws, warmup = (480, 160) if method == "nuts" else (320, 100)
    posterior = sample_posterior(trainer, draws=draws, warmup=warmup, chains=2, step_size=.055, method=method,
                                 network_prior=(0., 2.), coefficient_priors={"k": (.2, 1.5)}, seed=27471,
                                 adapt_mass=adapt_mass,
                                 noise={"physics": physics_sigma, "observations": observation_sigma})

    # The linear inverse problem has a closed-form Gaussian posterior.
    physics = np.broadcast_to([1., 0., -1.], (len(x), 3)) / physics_sigma
    observations = np.column_stack((x, np.ones(len(x)), np.zeros(len(x)))) / observation_sigma
    design = np.vstack((physics, observations, np.diag([.5, .5, 1/1.5])))
    target = np.r_[np.zeros(len(x)), y / observation_sigma, 0., 0., .2/1.5]
    covariance = np.linalg.inv(design.T @ design)
    mean = covariance @ design.T @ target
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
            "coefficient_mean": float(k.mean()), "reference_mean": float(mean[2]),
            "coefficient_std": float(k.std()), "reference_std": float(np.sqrt(covariance[2, 2])),
            "central_90_percent_interval": np.quantile(k, [.05, .95]).tolist(),
            "acceptance_rates": posterior.acceptance_rate, "field_std": fields.std(axis=0).tolist(),
            "reference_field_std": field_std.tolist()}
    if method == "nuts":
        result.update(mean_trajectory_steps=posterior.trajectory_steps.mean(axis=1).tolist(),
                      divergences=posterior.divergences.sum(axis=1).tolist(),
                      depth_limit_hits=posterior.depth_limit_hits.sum(axis=1).tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", choices=("hmc", "nuts"), default="hmc")
    parser.add_argument("--adapt-mass", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.method, args.adapt_mass)))
