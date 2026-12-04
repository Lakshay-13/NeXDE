"""Independent autodiff controls and public pinnfit training adapters."""

from collections import defaultdict
import math

import numpy as np

from adapters import build as build_external
from pinnfit import MLP, Trainer
from pinnfit.backend import Backend
from pinnfit.constraints import BoundConstraints
from pinnfit.expression import EquationGraph
from pinnfit.jets import JetPlan, forward, initial_jet


class PublicFit:
    def __init__(self, case, device, method, dtype):
        route = {"cpu": "cpu", "metal": "metal", "cuda": "cuda-mlx"}[device]
        if method == "pinnfit-xla":
            route = "cpu-xla"
        elif method == "pinnfit-torch-compiled":
            route = "cuda"
        self.model = MLP(case.widths, device=route, dtype=dtype, parameters=case.weights,
                         coefficients=case.coefficients, hard_constraints=case.hard_constraints)
        self.backend = self.model.backend
        self.trainer = Trainer(self.model, case.terms, compile=True if route == "cuda" else None)

    def initial(self):
        return self.trainer.loss_and_gradient()

    def fit(self, steps, rate):
        self.trainer.lr = rate
        self.trainer.fit(steps, record_every=steps)

    @property
    def completed_updates(self):
        return self.trainer.iteration

    def prediction(self, x):
        return self.model.predict(x), self.model.coefficients

    def synchronize(self):
        self.backend.synchronize()


class PublishedFit:
    def __init__(self, case, device, method):
        self.solver = build_external(method, case.external, device)

    def initial(self):
        return self.solver.initial()

    def fit(self, steps, rate):
        self.solver.set_learning_rate(rate)
        for _ in range(steps):
            self.solver.step()

    @property
    def completed_updates(self):
        counts = {self.solver.optim.state[p]["step"].item() for p in self.solver.parameters}
        if len(counts) != 1:
            raise RuntimeError("published Adam did not report the same update count for every parameter")
        count = counts.pop()
        if count != int(count):
            raise RuntimeError("published Adam reported a noninteger update count")
        return int(count)

    def prediction(self, x):
        return self.solver.predict(x), {}

    def synchronize(self):
        self.solver.synchronize()


def _expression(graph, xp, points, fields, coefficients, fixed):
    values = []
    operations = {"add": lambda a, b: a+b, "sub": lambda a, b: a-b,
                  "mul": lambda a, b: a*b, "div": lambda a, b: a/b, "neg": lambda a: -a}
    for i, (node, args) in enumerate(graph.nodes):
        if node.op == "field":
            value = fields[node.value]
        elif node.op == "coefficient":
            value = coefficients[node.value]
        elif node.op == "coordinate":
            value = points[..., node.value]
        elif node.op == "constant":
            value = fixed[i]
        elif node.op == "select":
            value = values[args[0]][slice(*node.value)]
        elif node.op == "quadrature":
            matrix = fixed[i]
            value = xp.sum(matrix * values[args[0]].reshape(matrix.shape), axis=1)
        elif node.op == "pow":
            value = values[args[0]]**node.value
        elif node.op in operations:
            value = operations[node.op](*(values[a] for a in args))
        else:
            value = getattr(xp, node.op)(values[args[0]])
        values.append(value)
    return values[graph.root]


def _bind(graph, backend):
    values = {}
    for i, (node, _) in enumerate(graph.nodes):
        if node.op == "constant":
            value = backend.array(node.value)
            values[i] = value.reshape(-1) if value.ndim == 2 and value.shape[1] == 1 else value
        elif node.op == "quadrature":
            values[i] = backend.array(node.value)
    backend.evaluate(tuple(values.values()))
    return values


class ArrayAD:
    def __init__(self, case, device, method, dtype):
        self.backend = Backend({"cpu": "cpu-xla", "metal": "metal", "cuda": "cuda-mlx"}[device], dtype)
        self.xp = self.backend.xp
        xp = self.xp
        jax = self.backend.jax if device == "cpu" else None
        autodiff = jax if jax is not None else xp
        self.iteration = 0
        self.coefficient_names = tuple(case.coefficients)
        self.parameter_count = len(case.weights)
        with self.backend.scope():
            self.params = tuple(self.backend.array(p) for p in case.weights)
            if case.coefficients:
                self.params += (self.backend.array(list(case.coefficients.values())),)
            self.m = tuple(xp.zeros_like(p) for p in self.params)
            self.v = tuple(xp.zeros_like(p) for p in self.params)
            transforms = []
            for item in case.hard_constraints:
                lift, factor = EquationGraph(item.lift), EquationGraph(item.factor)
                transforms.append((item.component, lift, _bind(lift, self.backend),
                                   factor, _bind(factor, self.backend)))
            directions = tuple(self.backend.array(d) for d in np.eye(case.widths[0]))

            def network(params, points):
                values = points
                for i in range(0, self.parameter_count, 2):
                    values = values @ params[i] + params[i+1]
                    if i+2 < self.parameter_count:
                        values = xp.tanh(values)
                if not transforms:
                    return values
                transformed = [values[..., i] for i in range(values.shape[-1])]
                for i, lift, lift_fixed, factor, factor_fixed in transforms:
                    transformed[i] = (_expression(lift, xp, points, {}, {}, lift_fixed)
                                      + _expression(factor, xp, points, {}, {}, factor_fixed)*transformed[i])
                return xp.stack(transformed, axis=-1)

            self.network = network
            grouped = defaultdict(list)
            for term in case.terms:
                equations = term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,)
                graphs = tuple(EquationGraph(expr) for expr in equations)
                required = {key for graph in graphs for key in graph.fields}
                plan = JetPlan.from_derivatives((axes for _, axes in required), case.widths[0])
                grouped[plan].append((term, graphs, required))

            groups = []
            for plan, selections in grouped.items():
                points = self.backend.array(np.concatenate([term.points for term, _, _ in selections]))
                specs = []
                start = 0
                for term, graphs, required in selections:
                    end = start + len(term.points)
                    specs.append((start, end, term.weight, tuple((g, _bind(g, self.backend)) for g in graphs)))
                    start = end
                members = sorted(set().union(*(keys for _, _, keys in selections)))
                if method.endswith("-jet-ad"):
                    jet = initial_jet(points, plan, xp)
                    transform = BoundConstraints(case.hard_constraints, points, plan, self.backend) if transforms else None

                    def evaluate(params, jet=jet, plan=plan, members=members, transform=transform):
                        values, _ = forward(params[:self.parameter_count], jet, plan, xp, retain=False)
                        if transform is not None:
                            values = transform.forward(values)
                        return tuple(values[plan.keys.index(axes), :, component] for component, axes in members)
                elif method == "mlx-jvp-1d":
                    if device == "cpu" or case.widths[0] != 1 or any(axes not in ((), (0,)) for _, axes in members):
                        raise ValueError("the compiled MLX JVP control requires first-order terms in one coordinate")
                    ones = xp.ones_like(points)

                    def evaluate(params, points=points, ones=ones, members=members):
                        (values,), (tangents,) = xp.jvp(lambda x: network(params, x), (points,), (ones,))
                        return tuple((tangents if axes else values)[:, component] for component, axes in members)
                else:
                    derivatives = {}

                    def derivative(component, axes):
                        key = component, axes
                        if key in derivatives:
                            return derivatives[key]
                        if not axes:
                            def calc(p, x):
                                return network(p, x)[component]
                        else:
                            previous = derivative(component, axes[:-1])
                            axis = axes[-1]
                            if method == "jax-jvp":
                                def calc(p, x):
                                    return jax.jvp(lambda z: previous(p, z), (x,), (directions[axis],))[1]
                            else:
                                partial = autodiff.grad(previous, argnums=1)
                                def calc(p, x):
                                    return partial(p, x)[axis]
                        derivatives[key] = calc
                        return calc

                    directions_for_group = tuple(derivative(*key) for key in members)

                    def local(p, x, functions=directions_for_group):
                        return tuple(fn(p, x) for fn in functions)

                    batch = autodiff.vmap(local, in_axes=(None, 0))

                    def evaluate(params, batch=batch, points=points):
                        return batch(params, points)

                groups.append((points, specs, members, evaluate))
                self.backend.evaluate(points)

            def loss(params):
                phys = dict(zip(self.coefficient_names, params[-1])) if self.coefficient_names else {}
                total = 0
                for points, specs, members, evaluate in groups:
                    fields = evaluate(params)
                    for a, b, weight, graphs in specs:
                        values = {key: v[a:b] for key, v in zip(members, fields)}
                        for graph, fixed in graphs:
                            residual = _expression(graph, xp, points[a:b], values, phys, fixed)
                            total = total + weight*xp.mean(residual*residual)
                return total

            vg = autodiff.value_and_grad(loss)
            compiled = method != "mlx-ad-eager"
            self._vg = self.backend.compile(vg, compiled)

            def step(params, m, v, correction):
                _, grad = vg(params)
                m = tuple(.9*m0 + (1-.9)*g for m0, g in zip(m, grad))
                v = tuple(.999*v0 + (1-.999)*(g*g) for v0, g in zip(v, grad))
                p = tuple(x-correction[0]*a/(xp.sqrt(b)/correction[1]+1e-8)
                          for x, a, b in zip(params, m, v))
                return p, m, v

            if jax is not None:
                def repeat(state, corrections):
                    def advance(carry, correction):
                        current, count = carry
                        return (step(*current, correction), count + 1), None

                    return jax.lax.scan(advance, (state, 0), corrections)[0]

                self._repeat = self.backend.compile(repeat, True)
            else:
                self._step = self.backend.compile(step, compiled)
                self._repeat = None
            self.backend.evaluate(self.params, self.m, self.v)

    def initial(self):
        with self.backend.scope():
            value, grad = self._vg(self.params)
            self.backend.evaluate(value, grad)
            return float(self.backend.host(value)), tuple(self.backend.host(g) for g in grad)

    def fit(self, steps, rate):
        t = self.iteration
        corrections = [(rate/(1-.9**i), math.sqrt(1-.999**i)) for i in range(t+1, t+steps+1)]
        completed = 0
        with self.backend.scope():
            state = self.params, self.m, self.v
            if self._repeat is not None:
                state, observed = self._repeat(state, self.backend.array(corrections))
                completed = int(self.backend.host(observed))
            else:
                for completed, row in enumerate(corrections, 1):
                    state = self._step(*state, self.backend.array(row))
                    if completed % 8 == 0:
                        self.backend.evaluate(state)
            self.params, self.m, self.v = state
            self.backend.evaluate(*state)
        self.iteration += completed

    @property
    def completed_updates(self):
        return self.iteration or None

    def prediction(self, x):
        with self.backend.scope():
            y = self.backend.host(self.network(self.params, self.backend.array(x)))
            k = dict(zip(self.coefficient_names, map(float, self.backend.host(self.params[-1]))))
            return y, k

    def synchronize(self):
        self.backend.synchronize()


def build(method, case, device, dtype):
    if method.startswith("pinnfit"):
        return PublicFit(case, device, method, dtype)
    if method in ("deepxde", "neurodiffeq"):
        return PublishedFit(case, device, method)
    return ArrayAD(case, device, method, dtype)


def allowed(method, spec, setting):
    if method in setting.get("method_exclusions", {}).get(spec["name"], ()):
        return False
    only = setting.get("method_only_cases", {})
    if method in only and spec["name"] not in only[method]:
        return False
    return method not in ("deepxde", "neurodiffeq") or spec["template"] in (
        "poisson1d", "poisson2d", "heat1d", "burgers1d")
