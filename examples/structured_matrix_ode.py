"""Fit a complex two-column isometry using a batched matrix residual."""

import argparse
import json

import numpy as np

from nexde import field, solver_1d, tensor, tensor_operation


OFFSETS = (.17, -.11, .29, .04)
SLOPES = (.41, .22, -.31, .28)
FIELDS = ("a", "b", "c", "d")


def isometry(a, b, c, d):
    """Return [I; z] (I + z* z)^(-1/2) for z = (a+ib, c+id)."""
    norm = (1 + a*a + b*b + c*c + d*d)**.5
    scale = 1 / (norm * (1 + norm))
    off_real = -scale * (a*c + b*d)
    off_imag = -scale * (a*d - b*c)
    return tensor([
        [(1 - scale*(a*a + b*b), 0), (off_real, off_imag)],
        [(off_real, -off_imag), (1 - scale*(c*c + d*d), 0)],
        [(a/norm, b/norm), (c/norm, d/norm)],
    ])


def jump(xp, matrices):
    a, b, c = (matrices[:, i] for i in range(3))
    return xp.stack((.4*b - .2*c, -.3*a + .15*c, .17*a + .24*b), axis=1)


def balance(xp, values, directions, target, target_directions):
    return directions - target_directions + jump(xp, values - target)


def balance_pullback(xp, _args, _value, bar):
    a, b, c = (bar[:, i] for i in range(3))
    state = xp.stack((-.3*b + .17*c, .4*a + .24*c, -.2*a + .15*b), axis=1)
    return state, bar, -state, -bar


def equations(symbols):
    head = isometry(*(symbols[name] for name in FIELDS))
    exact = isometry(*(left + slope*symbols["t"] for left, slope in zip(OFFSETS, SLOPES, strict=True)))
    return tensor_operation("isometry-jump-v1", balance, balance_pullback,
                            head, head.d(0), exact, exact.d(0), shape=head.shape,
                            pushforward=lambda xp, _args, _value, tangents: balance(xp, *tangents))


def build_solver():
    return solver_1d(
        (0, 1), coordinate="t", fields=FIELDS, equations=equations, train_generator="halton",
        hard_constraints={name: {"lift": left, "factor": "t"} for name, left in zip(FIELDS, OFFSETS, strict=True)},
        reference=[f"{left} + ({slope})*t" for left, slope in zip(OFFSETS, SLOPES, strict=True)],
        training={"hidden": [], "interior": 36, "validation": 44, "seed": 672,
                  "optimizer": "lbfgs", "steps": 95, "accuracy_target": 1e-5,
                  "stop_on_target": True, "record_every": 5},
    )


def exact_isometry(t):
    components = np.array(OFFSETS) + t[:, None]*np.array(SLOPES)
    z = components[:, ::2] + 1j*components[:, 1::2]
    raw = np.concatenate((np.broadcast_to(np.eye(2), (len(t), 2, 2)), z[:, None, :]), axis=1)
    gram = raw.conj().swapaxes(-1, -2) @ raw
    eigenvalues, basis = np.linalg.eigh(gram)
    root_inverse = (basis / np.sqrt(eigenvalues[:, None, :])) @ basis.conj().swapaxes(-1, -2)
    return raw @ root_inverse


def run_example(device="cpu"):
    fit = build_solver().fit(device=device)
    head = isometry(*(field(i) for i in range(len(FIELDS))))
    t = np.random.default_rng(403).uniform(.03, .97, 53)
    planes = head.evaluate(fit, t[:, None])
    jets = head.d(0).evaluate(fit, t[:, None])
    values = planes[..., 0] + 1j*planes[..., 1]
    directions = jets[..., 0] + 1j*jets[..., 1]
    truth = exact_isometry(t)
    h = .00002
    reference_direction = (exact_isometry(t+h) - exact_isometry(t-h)) / (2*h)
    gram_error = float(np.max(np.abs(values.conj().swapaxes(-1, -2) @ values - np.eye(2))))
    field_error = float(np.linalg.norm(values-truth) / np.linalg.norm(truth))
    residual_rms = float(np.sqrt(np.mean(np.abs(balance(np, values, directions, truth, reference_direction))**2)))
    if not fit.report["validation"]["target_met"] or max(gram_error, field_error, residual_rms) > 1e-5:
        raise RuntimeError(f"matrix fit exceeded tolerance with Gram error {gram_error:.3g}, "
                           f"field error {field_error:.3g}, and residual RMS {residual_rms:.3g}")
    return {"gram_max_error": gram_error, "field_relative_l2": field_error,
            "residual_rms": residual_rms, "report": fit.report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run_example(args.device), allow_nan=False))
