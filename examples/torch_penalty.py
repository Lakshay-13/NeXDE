"""Use one PyTorch operation in a native NeXDE fit. Requires nexde[torch]."""
import math

import torch

import nexde as nx


def robust(u, ux, x):
    data = torch.nn.functional.smooth_l1_loss(u, torch.exp(-x), beta=.1)
    return data + .01*ux.square().mean()


if __name__ == "__main__":
    penalty = nx.torch_loss(robust, "u", ("u", "x"), "x", key="robust-v1")
    solver = nx.solver_1d((0, 1), "D(u,x)+u", additional_loss=penalty,
                          conditions=[nx.Condition.initial({"x": 0}, "u-1")])
    fit = solver.fit(150, seed=7)
    estimate = float(fit([[.5]])[0, 0])
    assert abs(estimate - math.exp(-.5)) < .05
    print("u(0.5)", estimate, "reference", math.exp(-.5))
