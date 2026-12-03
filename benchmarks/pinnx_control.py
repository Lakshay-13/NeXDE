"""Published PINNx FNN, derivatives, Trainer, and Adam on exactly matched clouds."""

from collections import defaultdict

import numpy as np

from matched_adapters import _expression
from pinnfit.expression import EquationGraph


class PINNxFit:
    def __init__(self, case, device, dtype, rates):
        import braintools
        import brainstate
        import jax
        import jax.numpy as jnp
        import pinnx

        platform = {"cpu": "cpu", "cuda": "cuda"}[device]
        jax.config.update("jax_platforms", platform)
        jax.config.update("jax_enable_x64", dtype == "float64")
        jax.config.update("jax_default_matmul_precision", "highest")
        kinds = {item.platform for item in jax.devices()}
        if kinds != ({"cpu"} if device == "cpu" else {"gpu"}):
            raise RuntimeError(f"PINNx requires the requested {platform} device, got {kinds}")
        self.jax, self.jnp, self.dtype = jax, jnp, dtype
        float_type = getattr(jnp, dtype)

        def bind(graph):
            fixed = {}
            for i, (node, _) in enumerate(graph.nodes):
                if node.op in ("constant", "quadrature"):
                    value = jnp.asarray(node.value, dtype=float_type)
                    if node.op == "constant" and value.ndim == 2 and value.shape[1] == 1:
                        value = value.reshape(-1)
                    fixed[i] = value
            return graph, fixed

        constraints = [(item.component, bind(EquationGraph(item.lift)), bind(EquationGraph(item.factor)))
                       for item in case.hard_constraints]

        def transform(points, output):
            values = [output[..., i] for i in range(case.widths[-1])]
            for component, lift, factor in constraints:
                a = _expression(lift[0], jnp, points, {}, {}, lift[1])
                b = _expression(factor[0], jnp, points, {}, {}, factor[1])
                values[component] = a + b * values[component]
            return jnp.stack(values, axis=-1)

        net = pinnx.nn.FNN(case.widths, "tanh", output_transform=transform if constraints else None)
        parameter_order = []
        for i, layer in enumerate(net.layers):
            layer.weight.value = {name: jnp.asarray(case.weights[2*i+j], dtype=float_type)
                                  for j, name in enumerate(("weight", "bias"))}
            parameter_order.extend(((layer.weight, "weight"), (layer.weight, "bias")))
        variables = {name: brainstate.ParamState(jnp.asarray(value, dtype=float_type))
                     for name, value in case.coefficients.items()}
        self.variables = variables
        coordinate_names = tuple(f"x{i}" for i in range(case.widths[0]))
        field_names = tuple(f"u{i}" for i in range(case.widths[-1]))

        def named(inputs):
            predictions = net(jnp.stack([inputs[name] for name in coordinate_names], axis=-1))
            return {name: predictions[..., i] for i, name in enumerate(field_names)}

        grouped = defaultdict(list)
        for term in case.terms:
            residuals = term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,)
            graphs = tuple(EquationGraph(residual) for residual in residuals)
            requested = tuple(sorted({key for graph in graphs for key in graph.fields}))
            if term.paired or term.normals is not None or term.sample_weights is not None or term.loss != "mse":
                raise ValueError("the PINNx matched adapter expects pointwise MSE terms without normal metadata")
            grouped[requested].append((term, tuple(bind(graph) for graph in graphs)))

        points, groups = [], []
        for requested, terms in grouped.items():
            point_group, specs = [], []
            start = 0
            for term, residuals in terms:
                stop = start + len(term.points)
                point_group.append(term.points)
                specs.append((slice(start, stop), term.weight, residuals))
                start = stop
            points.append(jnp.asarray(np.concatenate(point_group), dtype=float_type))
            groups.append((requested, specs))
        self.points = tuple(points)

        class MatchedPINNxProblem(pinnx.problem.Problem):
            def train_next_batch(self, batch_size=None):
                return tuple(points), None, {}

            def test(self):
                return self.train_next_batch()

            def losses(self, inputs, outputs, targets, **kwargs):
                losses = []
                phys = {name: state.value for name, state in variables.items()}
                for x, y, (requested, specs) in zip(inputs, outputs, groups):
                    columns = {name: x[:, i] for i, name in enumerate(coordinate_names)}
                    partials = {}
                    for component, axes in requested:
                        if axes:
                            names = tuple(coordinate_names[i] for i in axes)
                            name = field_names[component]
                            value = pinnx.grad.gradient(named, columns, name, *names, order=len(axes))[name]
                            for axis in names:
                                value = value[axis]
                        else:
                            value = y[:, component]
                        partials[component, axes] = value
                    for rows, weight, residuals in specs:
                        values = {key: value[rows] for key, value in partials.items()}
                        for graph, fixed in residuals:
                            residual = _expression(graph, jnp, x[rows], values, phys, fixed)
                            losses.append(weight * jnp.mean(residual * residual))
                return losses

        class BatchedFNN(pinnx.nn.NN):
            def __init__(self, network):
                super().__init__()
                self.network = network

            def update(self, clouds):
                return tuple(self.network(cloud) for cloud in clouds)

        problem = MatchedPINNxProblem(BatchedFNN(net))
        schedule = braintools.optim.PiecewiseConstantSchedule(
            base_lr=rates[0][1], boundaries=[step for step, _ in rates[1:]], values=[rate for _, rate in rates])
        trainer = pinnx.Trainer(problem, external_trainable_variables=list(variables.values()))
        self.trainer = trainer.compile(braintools.optim.Adam(schedule))
        self.schedule, self.iteration = schedule, 0
        state_keys = {id(state): key for key, state in trainer.params.items()}
        self.parameter_order = tuple((state_keys[id(state)], name) for state, name in parameter_order)
        self.coefficient_keys = tuple(state_keys[id(state)] for state in variables.values())

        @brainstate.transform.jit
        def initial(x):
            def objective():
                return sum(problem.losses(x, problem.approximator(x), None))

            return brainstate.transform.grad(objective, grad_states=trainer.params, return_value=True)()

        @brainstate.transform.jit
        def advance(indices, x):
            brainstate.transform.for_loop(lambda _: trainer.fn_train_step(x, None), indices)

        self._initial, self._advance = initial, advance
        self._predict = brainstate.transform.jit(net)

    def initial(self):
        gradients, loss = self._initial(self.points)
        ordered = [np.asarray(gradients[key][name]) for key, name in self.parameter_order]
        if self.coefficient_keys:
            ordered.append(np.array([np.asarray(gradients[key]) for key in self.coefficient_keys]))
        return float(loss), tuple(ordered)

    def fit(self, steps, rate):
        self.schedule.step(self.iteration)
        if not np.isclose(self.schedule.get_last_lr()[0], rate, rtol=1e-6):
            raise RuntimeError("PINNx and the matched Adam schedule disagree")
        self._advance(self.jnp.arange(steps), self.points)
        self.iteration += steps

    @property
    def completed_updates(self):
        from optax import ScaleByAdamState

        states = self.trainer.optimizer.opt_state.value
        adam = [state for state in states if isinstance(state, ScaleByAdamState)]
        if len(adam) != 1:
            raise RuntimeError("PINNx did not expose a single Adam update counter")
        return int(adam[0].count)

    def prediction(self, points):
        result = np.asarray(self._predict(self.jnp.asarray(points, dtype=self.dtype)))
        return result, {name: float(state.value) for name, state in self.variables.items()}

    def synchronize(self):
        self.jax.block_until_ready(tuple(state.value for state in self.trainer.params.values()))
