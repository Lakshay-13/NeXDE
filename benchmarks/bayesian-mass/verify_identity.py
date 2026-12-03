"""Check unit-metric chains across the prior and current installed wheels."""
from pathlib import Path
import argparse

import numpy as np

from nexde import MLP, Term, Trainer, coefficient, coordinate, device_info, field, sample_posterior


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    cli = parser.parse_args()
    values = {}
    for device in ("cpu", "cpu-xla", "metal", "mps"):
        if not device_info(device)["available"]:
            continue
        model = MLP((1, 1), device=device, seed=311, coefficients={"k": .5})
        x = np.array([[-1.], [-.25], [0.], [.5], [1.]])
        derivative = Term(x, field().d(0)-coefficient("k"), weight=22.)
        observations = Term(x, field()-.7*coordinate(0)+.16, weight=55.)
        trainer = Trainer(model, (derivative, observations))
        for method in ("hmc", "nuts"):
            extra = {"leapfrog_steps": 5} if method == "hmc" else {"max_tree_depth": 5}
            posterior = sample_posterior(trainer, draws=38, warmup=33, chains=2, step_size=.055,
                                         method=method, target_acceptance=.8, seed=58121, **extra)
            label = f"{device}_{method}"
            for index, block in enumerate(posterior.samples):
                values[f"{label}_block_{index}"] = block
            values[f"{label}_steps"] = np.asarray(posterior.step_sizes)
            values[f"{label}_acceptance"] = np.asarray(posterior.acceptance_rate)
            if method == "nuts":
                values[f"{label}_trajectory"] = posterior.trajectory_steps
    np.savez(cli.out, **values)


if __name__ == "__main__":
    main()
