"""Fit an affine field to a localized forcing with adaptive volume quadrature."""

import argparse
import json
import math

import numpy as np

from nexde import example, solve


def radial_moment(power):
    # Squared radius is uniform on this interval under normalized annulus area.
    low, high = .45**2, 1.
    scale = math.sqrt(power*1700)
    area = math.erf(scale*(high-.64)) - math.erf(scale*(low-.64))
    return math.sqrt(math.pi)*area / (2*scale*(high-low))


def run(device="cpu"):
    fit = solve(example("adaptive-readout"), device=device)
    mean = radial_moment(1)
    expected_loss = radial_moment(2) - mean*mean
    theta = np.linspace(0., 2*np.pi, 121, endpoint=False)
    points = .8*np.column_stack((np.cos(theta), np.sin(theta)))
    relative_l2 = float(np.linalg.norm(fit(points)[:, 0] - mean) / (math.sqrt(len(points))*mean))
    loss = fit.report["final_training_loss"]
    region = fit.report["adaptation"]["quadrature"]["last_refresh"]["regions"]["residual"]
    if relative_l2 > .001 or abs(loss/expected_loss-1) > .001 or not region["target_met"]:
        raise RuntimeError(f"independent projection check failed with {relative_l2=}, {loss=}")
    return {"device": fit.report["device"], "dtype": fit.report["dtype"], "relative_l2_error": relative_l2,
            "loss": loss, "analytic_loss": expected_loss, "nodes": region["points"], **fit.report["readout"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
