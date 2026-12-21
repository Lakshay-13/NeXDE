"""Use two independent residual networks to fit a coupled harmonic oscillator."""
import numpy as np

import nexde as nx


class Skip(nx.Module):
    def __init__(self):
        self.input = nx.Linear(1, 8)
        self.hidden = nx.Linear(8, 8)
        self.output = nx.Linear(8, 1)

    def forward(self, x):
        h = self.input(x).tanh()
        return self.output(h + self.hidden(h).tanh())


def run():
    solver = nx.solver_1d(
        (0, 1), ["D(u,x)-v", "D(v,x)+u"], fields=["u", "v"],
        models={"u": Skip, "v": Skip},
        conditions=[nx.Condition.initial({"x": 0}, ["u", "v-1"], weight=5)],
        training={"seed": 7, "optimizer": "lbfgs", "interior": 32},
    )
    fit = solver.fit(150)
    x = np.linspace(0, 1, 101)
    error = np.abs(fit(x[:, None]) - np.column_stack((np.sin(x), np.cos(x))))
    assert error.max() < .002
    return float(error.max())


if __name__ == "__main__":
    print("Maximum error", run())
