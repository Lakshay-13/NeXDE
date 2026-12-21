"""Exercise a mixed derivative, its parameter gradient and resumed training on real devices."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

import nexde as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tests"))
from test_tensor_ops import Head


def check(device):
    solver = nx.solver_2d((0, 1), (0, 1), "D(u,x,y)+u-1", model=Head,
                          additional_loss=lambda c: c.derivative("u", "x").softplus().mean(),
                          training={"interior": 12, "seed": 31, "device": device, "dtype": "float32"})
    points = [[.2, .7], [.4, .1]]
    with tempfile.TemporaryDirectory() as d:
        partial = solver.fit(1)
        assert partial.report["device"] == device
        path = Path(d)/"head.npz"
        partial.save(path)
        resumed = solver.fit(1, resume=path)
        sol = solver.fit(2)
        np.testing.assert_allclose(resumed(points), sol(points), atol=2e-6)
        values = np.r_[sol.report["final_training_loss"], sol(points).ravel()]
        row = dict(device=device, dtype=sol.report["dtype"], loss=float(values[0]),
                   predictions=values[1:].tolist(), resume_error=float(np.max(np.abs(resumed(points)-sol(points)))))
        if device.split(":")[0] in ("cpu", "mps", "cuda"):
            loss = nx.torch_loss(lambda u: torch.special.i0(u).mean(), "u", key="i0")
            more = nx.solver_1d((0, 1), "D(u,x)+u", additional_loss=loss).fit(2, device=device, dtype="float32")
            row["torch_loss"] = more.report["final_training_loss"]
        return values, row


if __name__ == "__main__":
    records = []
    for device in ["cpu", *sys.argv[1:]]:
        values, row = check(device)
        if not records:
            reference = values
        np.testing.assert_allclose(values, reference, rtol=2e-4, atol=2e-5)
        if "torch_loss" in row and records:
            np.testing.assert_allclose(row["torch_loss"], records[0]["torch_loss"], rtol=2e-4, atol=2e-5)
        records.append(row)
        print(row, file=sys.stderr, flush=True)
    print(json.dumps(dict(nexde=nx.__version__, torch=torch.__version__, records=records), indent=2, allow_nan=False))
