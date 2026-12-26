"""Run write under 0.14.2 and read under 0.15.x, using separate installed wheels."""

import argparse
import json
from pathlib import Path

import numpy as np
import nexde as nx


def snapshot(trainer):
    metadata, arrays, slots = trainer._checkpoint_contents()
    return json.loads(json.dumps(metadata, allow_nan=False)), {
        **{f"p{i}": x.copy() for i, x in enumerate(arrays)}, **{k: v.copy() for k, v in slots.items()}}


def same_state(a, b):
    ma, va = snapshot(a)
    mb, vb = snapshot(b)
    assert ma == mb and va.keys() == vb.keys()
    for k in va:
        assert va[k].dtype == vb[k].dtype
        np.testing.assert_array_equal(va[k], vb[k])


def replay(directory, device, optimizer, write):
    dtype = "float64" if device in ("cpu", "cpu-xla", "cuda-xla") else "float32"
    u, v, a = nx.field(), nx.field(1), nx.coefficient("a")
    x = np.random.default_rng(950).uniform(.1, .9, (161, 2)).astype(dtype)
    terms = [nx.Term(x, (u.d(0, 1) + a * v - .5, v.d(1) + u * v - .25)),
             nx.Term(x[:4], (u - .2, v + .1))]
    path = directory/f"{device}-{optimizer}.npz"
    if write:
        model = nx.MLP((2, 12, 8, 2), seed=451, coefficients={"a": .9}, dtype=dtype, device=device)
        fit = nx.Trainer(model, terms, optimizer=optimizer)
        old = snapshot(fit)[1]
        fit.fit(7)
        spec, arrays = snapshot(fit)
        assert any(np.any(arrays[k] != val) for k, val in old.items() if k.startswith("p"))
        fit.save(path)
        path.with_suffix(".json").write_text(json.dumps(spec, allow_nan=False))
        np.savez(path.with_suffix(".expected.npz"), **arrays)
        fit.fit(1)
        np.savez(path.with_suffix(".next.npz"), **snapshot(fit)[1])
        return

    fit = nx.Trainer.load(path, terms, device=device)
    spec, loaded = snapshot(fit)
    assert fit.iteration == 7 and fit.optimizer == optimizer and fit.backend.device == device
    assert spec == json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".expected.npz"), allow_pickle=False) as expected:
        assert expected.keys() == loaded.keys()
        for key in loaded:
            assert expected[key].dtype == loaded[key].dtype
            np.testing.assert_array_equal(expected[key], loaded[key])
    fit.fit(1)
    # The first step must agree with continuing the original trainer, including optimizer slots.
    after = snapshot(fit)[1]
    with np.load(path.with_suffix(".next.npz"), allow_pickle=False) as expected:
        assert expected.keys() == after.keys()
        tolerance = 3e-5 if dtype == "float32" else 1e-11
        for key in after:
            np.testing.assert_allclose(expected[key], after[key], atol=tolerance, rtol=tolerance)
        difference = max(float(np.max(np.abs(after[k]-expected[k]))) for k in after)
    saved = path.with_suffix(".resumed.npz")
    fit.save(saved)
    restored = nx.Trainer.load(saved, terms, device=device)
    same_state(fit, restored)
    fit.fit(3)
    restored.fit(3)
    same_state(fit, restored)
    return dict(optimizer=optimizer, route=device, engine=fit.execution_engine,
                dtype=dtype, state_arrays=len(loaded), exact_at_load=True, next_max_difference=difference,
                final_iteration=fit.iteration, exact_after_replay=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "read"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("devices", nargs="+")
    parser.add_argument("--expected-version", default="0.15.0", choices=("0.15.0", "0.15.1"))
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True)
    write = args.action == "write"
    assert nx.__version__ == ("0.14.2" if write else args.expected_version)
    for route in args.devices:
        for opt in ("adam", "lbfgs"):
            result = replay(args.folder, route, opt, write)
            if result:
                print(json.dumps(result), flush=True)
