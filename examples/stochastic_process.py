"""Verify a coupled stochastic family through the public Python API."""

import argparse
import json

import numpy as np

from nexde import sde_solver


def run(device="cpu"):
    solver = sde_solver(
        (0., 1.), (0., 0.), lambda s: ((.2, 0.), (.15*s["u"], .1)),
        fields=("u", "v"), initial=("u0", .5), parameters={"u0": (.8, 1.2)},
        modes=1, train_generator="halton",
        training={"optimizer": "lbfgs", "hidden": [20, 20], "steps": 320, "interior": 300, "seed": 23},
    )
    fit = solver.fit(device=device)
    times = np.linspace(0., 1., 17)
    noise = solver.sample_noise(8, seed=44)
    predictions = solver.predict_paths(fit, times, noise, parameters={"u0": 1.1})
    drivers = (2*np.sqrt(2)/np.pi) * np.sin(np.pi*times[None, :, None]/2) * noise[:, None, :]
    w, z = np.moveaxis(drivers, -1, 0)
    reference = np.stack((1.1 + .2*w, .5 + .165*w + .015*(w*w - times) + .1*z), axis=-1)
    relative = float(np.linalg.norm(predictions-reference) / np.linalg.norm(reference))
    if relative >= .012:
        raise RuntimeError(f"independent SDE path error {relative:.4%} exceeded 1.2%")
    mean, variance = solver.moments(fit, times, noise, parameters={"u0": 1.1})
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "path_relative_l2": relative,
            "independent_paths": len(noise), "final_mean": mean[-1].tolist(), "final_variance": variance[-1].tolist(),
            "final_training_loss": fit.report["final_training_loss"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device)))
