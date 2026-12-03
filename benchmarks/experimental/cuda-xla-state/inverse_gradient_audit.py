"""Compare compiled float32 inverse-fit gradients at identical parameter states."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

from compare_nexde import FROZEN, HERE, emit, verify_wheel
from matched_adapters import ArrayAD, PublicFit
from target_cases import target_case


CLOCKS = (0, 1, 10, 100, 500, 1000, 1300, 1500)


def host_state(fit):
    state = fit.model._state() if isinstance(fit, PublicFit) else fit.params
    with fit.backend.scope():
        fit.backend.evaluate(state)
        return tuple(np.array(fit.backend.host(value), copy=True) for value in state)


def compiled_gradient(fit, host_parameters):
    backend, xp = fit.backend, fit.backend.xp
    with backend.scope():
        parameters = tuple(backend.array(value) for value in host_parameters)
        zero = tuple(xp.zeros_like(value) for value in parameters)
        correction = backend.array((.03, math.sqrt(.001)))
        if isinstance(fit, PublicFit):
            _, moments, _, _ = fit.trainer._training_step(parameters, zero, zero, correction)
        else:
            _, moments, _ = fit._step(parameters, zero, zero, correction)
        backend.evaluate(moments)
        return tuple(backend.host(value).astype(np.float64) / .1 for value in moments)


def oracle_gradient(fit, host_parameters):
    backend = fit.backend
    with backend.scope():
        parameters = tuple(backend.array(value) for value in host_parameters)
        loss, gradient = fit._vg(parameters)
        backend.evaluate(loss, gradient)
        return float(backend.host(loss)), tuple(backend.host(value) for value in gradient)


def compare_gradients(native, autodiff, oracle, params):
    loss, reference = oracle_gradient(oracle, params)
    exact = np.concatenate([part.ravel() for part in reference])
    deltas = {}
    for name, arm in (("cuda-mlx", native), ("mlx-ad", autodiff)):
        approximate = compiled_gradient(arm, params)
        flattened = np.concatenate([part.ravel() for part in approximate])
        deltas[name] = {
            "relative_gradient_error": float(np.linalg.norm(flattened - exact) / np.linalg.norm(exact)),
            "coefficient_gradient": float(approximate[-1][0]),
            "coefficient_gradient_error": float(approximate[-1][0] - reference[-1][0]),
        }
    coefficient = float(params[-1][0])
    h = .001
    gradient_plus = oracle_gradient(oracle, (*params[:-1], np.array([coefficient + h])))[1][-1][0]
    gradient_minus = oracle_gradient(oracle, (*params[:-1], np.array([coefficient - h])))[1][-1][0]
    curvature = float((gradient_plus - gradient_minus) / (2 * h))
    assert curvature > 0
    return {
        "loss_oracle": loss, "coefficient_gradient_oracle": float(reference[-1][0]),
        "current_coefficient": coefficient, "coefficient_conditional_optimum": coefficient - float(reference[-1][0])/curvature,
        "coefficient_curvature": curvature, "gradient_errors": deltas,
    }


def run_case(spec, seed, cfg):
    case = target_case(spec, seed, "cuda")
    native = PublicFit(case, "cuda", "pinnfit", "float32")
    autodiff = ArrayAD(case, "cuda", "mlx-ad", "float32")
    oracle = ArrayAD(case, "cpu", "jax-jvp", "float64")
    assert native.backend.device == autodiff.backend.device == "cuda-mlx"
    assert native.backend.dtype_name == autodiff.backend.dtype_name == "float32"
    assert oracle.backend.device == "cpu-xla" and oracle.backend.dtype_name == "float64"
    models = {"cuda-mlx": native, "mlx-ad": autodiff, "cpu-xla-float64": oracle}
    ((name, truth),) = case.coefficient_reference.items()
    rates = dict(cfg["learning_rates"])
    cursor, rate = 0, None
    for step in CLOCKS:
        while cursor < step:
            rate = rates.get(cursor, rate)
            block = cfg["batch_updates"]
            updates = min(step - cursor, block - cursor % block)
            for arm in models.values():
                arm.fit(updates, rate)
            cursor += updates
        native_state = host_state(native)
        ad_state = host_state(autodiff)
        comparison = {}
        for arm_name, arm in models.items():
            values, coefficients = arm.prediction(case.validation)
            field_error = np.linalg.norm(values.astype("float64") - case.reference) / np.linalg.norm(case.reference)
            comparison[arm_name] = {
                "field_relative_l2": float(field_error),
                "coefficient_relative_error": abs(coefficients[name] / truth - 1),
                "coefficient_signed_relative_error": coefficients[name] / truth - 1,
            }
        delta = np.concatenate([(a.astype("float64")-b).ravel() for a,b in zip(native_state, ad_state, strict=True)])
        emit({"kind":"snapshot", "case":spec["name"], "seed":seed, "updates":step,
              "max_native_vs_ad_parameter_delta":float(np.max(np.abs(delta))),
              "comparison":comparison,
              "same_state_native":compare_gradients(native, autodiff, oracle, native_state),
              "same_state_autodiff":compare_gradients(native, autodiff, oracle, ad_state)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--case", choices=("inverse-diffusion", "inverse-field"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    suite_file = HERE / "target_suite.json"
    config = json.loads(FROZEN.read_text())
    spec = next(spec for spec in json.loads(suite_file.read_text())["cases"] if spec["name"] == args.case)
    files = (Path(__file__), FROZEN, suite_file, HERE/"matched_adapters.py", HERE/"target_cases.py", HERE/"matched_cases.py")
    emit({"kind":"metadata", "purpose":"precision audit; arm interleaving precludes performance comparison",
          "case":args.case, "seed":args.seed, "wheel_sha256":verify_wheel(args.wheel), "updates":CLOCKS,
          "versions":{name:version(name) for name in ("nexde","numpy","mlx","jax","jaxlib")},
          "inputs_sha256":{file.name:sha256(file.read_bytes()).hexdigest() for file in files}})
    run_case(spec,args.seed,config)
    emit({"kind":"complete", "case":args.case, "seed":args.seed})


if __name__ == "__main__":
    main()
