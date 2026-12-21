"""Fit observed exponential decay with a differentiable derivative penalty."""
import numpy as np

import nexde as nx


def penalties(ctx: nx.LossContext) -> nx.Tensor:
    # For exponential decay, u'' = u. The condition is imposed only in the extra loss.
    return .1 * ((ctx.derivative("u", "x", "x") - ctx.fields["u"])**2).mean()


def run():
    x = np.linspace(0., 1., 101)
    solver = nx.solver_1d(
        (0, 1), "D(u,x)+u",
        conditions=[nx.Condition.initial({"x": 0}, "u-1", weight=10)],
        observations=[nx.Observation(points=[[.25], [.75]], values={"u": np.exp([-.25, -.75])}, weight=5)],
        additional_loss=penalties,
        training={"hidden": [12], "optimizer": "lbfgs", "seed": 19, "interior": 32},
    )
    fit = solver.fit(80)
    error = np.abs(fit(x[:, None])[:, 0]-np.exp(-x))
    assert error.max() < .002
    return float(error.max())


if __name__ == "__main__":
    print("Maximum error", run())
