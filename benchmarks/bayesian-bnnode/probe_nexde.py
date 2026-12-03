"""Run NeXDE's native HMC on the matched Bayesian inverse ODE."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from nexde import HardConstraint, MLP, Term, Trainer, __version__, coefficient, coordinate, field, sample_posterior


def run(spec, seed, device):
    start = perf_counter()
    points = np.asarray(spec["times"], dtype=np.float64)
    low, high, spacing = (spec[key] for key in ("t0", "t1", "physics_spacing"))
    physics = np.r_[np.arange(low, high + spacing * 1e-8, spacing), points]
    weight, bias = spec["initial_parameters"]
    model = MLP((1, 1), device=device, dtype="float64", parameters=([[weight]], [bias]),
                coefficients={"k": spec["coefficient_prior"][0]},
                hard_constraints=(HardConstraint(0, spec["initial_field"], coordinate(0) - low),))
    u = field()
    trainer = Trainer(model, (Term(physics[:, None], u.d(0) - coefficient("k"), name="physics"),
                              Term(points[:, None], u - np.array(spec["observations"]), name="observed")))
    warmup = spec["transitions"] // 10
    fit = sample_posterior(trainer, draws=spec["transitions"] - warmup, warmup=warmup, chains=1,
                           leapfrog_steps=spec["leapfrog_steps"], seed=seed,
                           network_prior=spec["network_prior"], coefficient_priors={"k": spec["coefficient_prior"]},
                           noise={"physics": spec["physics_sigma"], "observed": spec["observation_sigma"]},
                           target_acceptance=spec["target_acceptance"])
    predictions = fit.predict(np.array(spec["query"])[:, None])[0, :, :, 0]
    elapsed = perf_counter() - start
    coefficients, = fit.coefficient_samples.values()
    return {"nexde": __version__, "solve_s": elapsed, "seed": seed, "retained": coefficients.shape[1],
            "warmup": warmup, "coefficient": coefficients[0].tolist(), "fields": predictions.T.tolist(),
            "acceptance": fit.acceptance_rate[0], "step_size": fit.step_sizes[0], "device": device}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("warm_seed", type=int, nargs="?")
    parser.add_argument("--device", choices=("cpu", "cpu-xla"), default="cpu")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    result = run(spec, args.seed, args.device)
    if args.warm_seed is not None:
        result = {"first": result, "warm": run(spec, args.warm_seed, args.device)}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
