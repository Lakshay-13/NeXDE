"""Train a PyTorch field on the NeXDE objective. Install nexde[torch] first."""
import numpy as np
import torch

import nexde as nx


def network():
    return torch.nn.Sequential(torch.nn.Linear(1, 12), torch.nn.Tanh(), torch.nn.Linear(12, 1))


def run():
    solver = nx.solver_1d(
        (0, 1), "D(u,x)+u", model=network, backend="auto",
        conditions=[nx.Condition.initial({"x": 0}, "u-1", weight=10)],
        additional_loss=lambda c: .1*(c.fields["u"]-c.derivative("u", "x", "x")).square().mean(),
        training={"interior": 32, "optimizer": "lbfgs", "seed": 7},
    )
    fit = solver.fit(100)
    assert fit.report["backend"] == "torch"
    trained = network().double()
    trained.load_state_dict(fit.model.state_dict())
    x = np.linspace(0., 1., 101)[:, None]
    with torch.no_grad():
        prediction = trained(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(prediction, fit(x), atol=1e-12)
    error = np.abs(prediction - np.exp(-x))
    assert error.max() < .002
    return float(error.max())


if __name__ == "__main__":
    print("Maximum error", run())
