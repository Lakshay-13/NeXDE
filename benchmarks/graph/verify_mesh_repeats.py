"""Check ragged mesh predictions through serial and parallel library-level repeats."""

import argparse
import json
from pathlib import Path

import numpy as np

from nexde import __version__, fit_mesh_and_predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--executor", choices=("process", "ray"), default="process")
    options = parser.parse_args()
    request = json.loads(options.request.read_text())
    training = dict(request.pop("training"), repeats=2, seeds=[882, 883], workers=2,
                    device=options.device, dtype=options.dtype)
    serial = fit_mesh_and_predict(**request, training=dict(training, executor="serial"))
    parallel = fit_mesh_and_predict(**request, training=dict(training, executor=options.executor))
    shapes = [np.shape(mesh) for mesh in serial["values"]]
    if shapes != [(2, 4, 1), (2, 3, 1)]:
        raise AssertionError(f"incorrect ragged fit shape: {shapes}")
    delta = max(float(np.max(abs(np.asarray(a)-np.asarray(b))))
                for a, b in zip(serial["values"], parallel["values"]))
    executor = parallel["report"]["executor"]
    workers = parallel["report"]["workers"]
    if (not serial["report"]["validation"]["target_met"] or not parallel["report"]["validation"]["target_met"]
            or workers != 2 or executor != options.executor or delta > 2e-5):
        raise AssertionError(f"repeated {options.device} fit failed: {workers=}, {executor=}, {delta=}")
    print(json.dumps(dict(status="passed", version=__version__, device=options.device, dtype=options.dtype,
                          executor=executor, workers=workers, shapes=shapes, seeds=training["seeds"], max_delta=delta,
                          serial=serial["report"], parallel=parallel["report"]), allow_nan=False))


if __name__ == "__main__":
    main()
