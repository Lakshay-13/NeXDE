"""Paired installed-wheel graph benchmark with a common mesh loss and held-out fields."""

import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import resource
import signal
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PUBLISHED = {"physicsnemo": ("nvidia-physicsnemo", "2.3.0"), "pina": ("pina-mathlab", "0.3.2.post2611")}
ENTRY = float(os.environ.get("NEXDE_GRAPH_START", perf_counter()))


def emit(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify_wheel(path):
    import nexde

    root = Path(nexde.__file__).resolve().parent.parent
    with ZipFile(path) as wheel:
        for name in ("_version.py", "_lbfgs.py", "_meshgraph.py", "mesh_operator.py", "solver.py"):
            member = "nexde/" + name
            if wheel.read(member) != (root / member).read_bytes():
                raise RuntimeError(f"installed source differs from wheel at {member}")
    return nexde.__version__


class Case:
    def __init__(self, spec):
        import numpy as np
        from mesh_workload import sample
        from nexde.losses import normalized_weights
        from nexde.mesh import _pack_mesh_data
        from nexde.mesh_operator import _boundary_data

        self.width = spec["width"]
        self.layers = spec["layers"]
        rng = np.random.default_rng(1289)
        coefficients = rng.uniform([-.58, -.58, -.2, .02, -.16, -.16],
                                   [.65, .65, .2, .32, .16, .16], (18, 6))
        nx, ny = spec["base_shape"]
        self.train = tuple(sample(nx+i%4, ny+(3*i)%5, 140+i, row)
                           for i, row in enumerate(coefficients))
        holdout = (sample(nx+6, ny+3, 281, (.3, .37, .07, .03, .09, -.11)),
                   sample(nx+5, ny+6, 286, (.6, -.24, -.08, .12, .04, .06)),
                   sample(nx+7, ny+4, 399, (-.23, .43, -.14, .11, -.13, .07)))
        self.batch = _pack_mesh_data(self.train, ("x", "y"), ("f", "k", "b"))
        self.holdout = _pack_mesh_data(holdout, ("x", "y"), ("f", "k", "b"))
        self.train_u = np.concatenate([mesh.observations["u"] for mesh in self.train])
        self.holdout_u = np.concatenate([mesh.observations["u"] for mesh in holdout])
        self.mass = normalized_weights(np.concatenate(self.batch.masses))
        self.exterior = normalized_weights(np.concatenate([_boundary_data(mesh, "boundary", False)[0]
                                                           for mesh in self.train]))
        # Independent validation integrates the exact analytic field with lumped triangle area.
        masses = []
        for data in holdout:
            mesh = data.mesh
            corners = mesh.vertices[mesh.cells]
            a, b = (corners[:, i]-corners[:, 0] for i in (1, 2))
            areas = abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) / 2
            mass = np.zeros(len(mesh.vertices))
            np.add.at(mass, mesh.cells, areas[:, None] / 3)
            masses.append(mass / mass.sum())
        self.holdout_mass = np.concatenate(masses) / len(masses)

    def validate(self, prediction):
        import numpy as np

        difference = np.asarray(prediction, dtype=np.float64).reshape(-1) - self.holdout_u
        mse = float(self.holdout_mass @ (difference*difference))
        scale = float(self.holdout_mass @ (self.holdout_u*self.holdout_u))
        return {"heldout_rms": mse**.5, "heldout_relative_l2": (mse/scale)**.5,
                "heldout_max_error": float(np.abs(difference).max())}


def graph_arrays(batch, backend):
    import numpy as np

    from nexde._meshgraph import _index

    coordinates = batch.points[:, :2]
    receiver, sender = batch.edges.T
    offsets = coordinates[sender] - coordinates[receiver]
    nodes = np.column_stack((batch.points, batch.boundary))
    edges = np.column_stack((offsets, np.linalg.norm(offsets, axis=1)))
    return (backend.array(nodes), backend.array(edges), _index(sender, backend),
            _index(receiver, backend), backend.array(1/batch.degree[:, None]))


def stencil_arrays(batch, backend):
    import numpy as np

    from nexde._meshgraph import _index, _neighborhood

    keys = ((0,), (1,), (0, 0), (1, 1))
    pieces = []
    cuts = np.r_[0, np.cumsum(batch.degree)]
    for entry, start, stop in zip(batch.data, batch.offsets, batch.offsets[1:]):
        edges = batch.edges[cuts[start]:cuts[stop]] - start
        center, neighbor, weight = _neighborhood(entry.mesh, edges, batch.degree[start:stop], keys, 2, 4)
        pieces.append((center + start, neighbor + start, weight))
    center, neighbor, weight = (np.concatenate(column) for column in zip(*pieces))
    return _index(center, backend), _index(neighbor, backend), backend.array(weight)


def reduce_rows(values, indices, size, backend):
    shape = (size, *values.shape[1:])
    if backend.kind == "torch":
        return values.new_zeros(shape).index_add(0, indices, values)
    return backend.xp.zeros(shape, dtype=values.dtype).at[indices].add(values)


def fixture_for_loss(case, backend):
    center, neighbor, stencil = stencil_arrays(case.batch, backend)
    forcing, diffusivity, trace = backend.array(case.batch.points[:, 2:]).T
    mass = backend.array(case.mass)
    exterior = backend.array(case.exterior)
    observations = backend.array(case.train_u)
    xp = backend.xp

    def derivative(value):
        contributions = stencil * (value[neighbor] - value[center])[:, None]
        return reduce_rows(contributions, center, len(case.batch), backend)

    kx, ky = derivative(diffusivity)[:, :2].T
    backend.evaluate(kx, ky)

    def objective(prediction):
        u = prediction[:, 0]
        ux, uy, uxx, uyy = derivative(u).T
        physics = u - .022*(diffusivity*(uxx + uyy) + kx*ux + ky*uy) - forcing
        boundary = u - trace
        observed = u - observations
        return xp.sum(mass*physics*physics) + xp.sum(exterior*boundary*boundary) + 5*xp.sum(mass*observed*observed)

    return objective


class Native:
    def __init__(self, case, route, dtype, seed, compile):
        from nexde import MeshOperator, Term, Trainer, field
        from nexde._fourier import grid_plan
        from nexde._meshgraph import MeshJets

        self.model = MeshOperator(("x", "y"), ("f", "k", "b"), width=case.width, layers=case.layers,
                                  dtype=dtype, device=route, seed=seed)
        self.backend = self.model.backend
        self.start = self.model._state()
        u, f, k, b = (field(i) for i in range(4))
        equation = u - .022*(k*(u.d(0, 0) + u.d(1, 1)) + k.d(0)*u.d(0) + k.d(1)*u.d(1)) - f
        self.trainer = Trainer(self.model, (Term(case.batch, equation, name="physics", sample_weights=case.mass),
                                           Term(case.batch, u-b, name="boundary", sample_weights=case.exterior),
                                           Term(case.batch, u-case.train_u, name="observations",
                                                weight=5., sample_weights=case.mass)),
                               optimizer="lbfgs", compile=compile)
        self.objective_calls = 0
        evaluate = self.trainer._lbfgs.evaluate

        def counted(state):
            self.objective_calls += 1
            return evaluate(state)

        self.trainer._lbfgs.evaluate = counted
        with self.backend.scope():
            self.holdout = MeshJets(self.model, case.holdout, self.backend.array(case.holdout.points),
                                    grid_plan((), 2), with_input_jets=False)
            self.predict = self.backend.compile(self.holdout.predict, compile)
        if self.trainer.compiled != compile:
            raise RuntimeError("requested native compilation route was not used")

    def reset(self):
        self.model._set_state(self.start)
        self.trainer._lbfgs.history.clear()
        self.trainer.iteration = 0

    def value_and_gradient(self):
        return self.trainer.loss_and_gradient()

    def run(self, count):
        self.trainer.fit(count, record_every=count)

    def prediction(self):
        with self.backend.scope():
            return self.backend.host(self.predict(self.model.parameters))[0]


class Control:
    def __init__(self, case, route, dtype, seed, compile, published):
        from nexde import MeshOperator
        from nexde._lbfgs import LBFGS
        from nexde.backend import Backend

        self.backend = backend = Backend(route, dtype)
        if published and route == "cpu":
            import torch

            # PyTorch CPU is a published control, while nexde CPU uses NumPy.
            backend.xp, backend.kind, backend.dtype = torch, "torch", getattr(torch, dtype)
        xp = backend.xp
        with backend.scope():
            train = graph_arrays(case.batch, backend)
            holdout = graph_arrays(case.holdout, backend)
            loss = fixture_for_loss(case, backend)
            if published:
                from torch.func import functional_call
                from torch_geometric.data import Data

                xp.set_num_threads(1)
                xp.manual_seed(seed)
                if published == "pina":
                    from pina.model import GraphNeuralOperator

                    lift = xp.nn.Linear(train[0].shape[1], case.width)
                    project = xp.nn.Linear(case.width, 1)
                    model = GraphNeuralOperator(lift, project, edge_features=train[1].shape[1],
                                                n_layers=case.layers, shared_weights=False)
                else:
                    from physicsnemo.models.meshgraphnet import MeshGraphNet

                    model = MeshGraphNet(train[0].shape[1], train[1].shape[1], 1, processor_size=case.layers,
                                         hidden_dim_processor=case.width, hidden_dim_node_encoder=case.width,
                                         hidden_dim_edge_encoder=case.width, hidden_dim_node_decoder=case.width,
                                         mlp_activation_fn="tanh", aggregation="mean")
                model.to(device=route, dtype=backend.dtype).eval()
                names, parameters = zip(*model.named_parameters())

                def graph_arguments(block):
                    nodes, edges, source, target, _ = block
                    pairs = xp.stack((source, target))
                    if published == "pina":
                        return (Data(x=nodes, edge_attr=edges, edge_index=pairs, num_nodes=len(nodes)),)
                    return nodes, edges, Data(edge_index=pairs, num_nodes=len(nodes))

                train_args, heldout_args = map(graph_arguments, (train, holdout))

                def train_model(state):
                    return functional_call(model, dict(zip(names, state)), train_args)

                def heldout_model(state):
                    return functional_call(model, dict(zip(names, state)), heldout_args)

                self.initial = tuple(p.detach() for p in parameters)
            else:
                model = MeshOperator(("x", "y"), ("f", "k", "b"), width=case.width,
                                     layers=case.layers, dtype=dtype, device=route, seed=seed)
                self.initial = model.parameters

                def predict(state, inputs):
                    node_input, edge_input, sender, receiver, scale = inputs
                    nodes = node_input @ state[0] + state[1]
                    edges = edge_input @ state[2] + state[3]
                    for i in range(4, 4 + 6*case.layers, 6):
                        link, edge, edge_bias, local, message, node_bias = state[i:i+6]
                        head, tail = xp.split(nodes @ link, 2, axis=1)
                        edges = edges + xp.tanh(edges @ edge + edge_bias + head[sender] + tail[receiver])
                        messages = reduce_rows(edges, receiver, len(nodes), backend) * scale
                        nodes = nodes + xp.tanh(nodes @ local + messages @ message + node_bias)
                    return nodes @ state[-2] + state[-1]

                def train_model(state):
                    return predict(state, train)

                def heldout_model(state):
                    return predict(state, holdout)

            def objective(state):
                return loss(train_model(state))

            if backend.kind == "torch":
                forward = backend.compile(objective, compile)

                def value_gradient(state):
                    active = tuple(p.detach().requires_grad_() for p in state)
                    value = forward(active)
                    gradients = xp.autograd.grad(value, active, allow_unused=published == "pina",
                                                 materialize_grads=published == "pina")
                    return value.detach(), gradients
            else:
                transform = backend.jax.value_and_grad if backend.kind == "jax" else xp.value_and_grad
                value_gradient = backend.compile(transform(objective), compile)
            self.evaluate = value_gradient
            self.predict = backend.compile(heldout_model, compile)
            self.objective_calls = 0

            def counted(state):
                self.objective_calls += 1
                return self.evaluate(state)

            self.optimizer = LBFGS(backend, counted, self.initial, 10)
            self.reset()

    def reset(self):
        self.state = self.initial
        self.optimizer.history.clear()

    def value_and_gradient(self):
        with self.backend.scope():
            value, gradient = self.evaluate(self.state)
            self.backend.evaluate(value, gradient)
            return float(self.backend.host(value)), tuple(self.backend.host(g) for g in gradient)

    def run(self, count):
        evaluation = None
        advance = getattr(self.optimizer, "advance", None)
        with self.backend.scope():
            for _ in range(count):
                if advance is None:
                    self.state, _ = self.optimizer.step(self.state, 1.)
                else:
                    self.state, _, evaluation = advance(self.state, 1., evaluation)
                self.backend.evaluate(self.state)
        self.backend.synchronize()

    def prediction(self):
        with self.backend.scope():
            return self.backend.host(self.predict(self.state))


def memory(backend):
    if backend.kind == "mlx":
        return int(backend.xp.get_peak_memory())
    if backend.kind == "jax":
        return (backend.jax_device.memory_stats() or {}).get("peak_bytes_in_use")
    if backend.kind == "torch":
        if backend.device.startswith("cuda"):
            return int(backend.xp.cuda.max_memory_allocated(backend.device))
    return None


def run(args, spec):
    import numpy as np

    route = spec["routes"][args.platform][args.method]
    dtype = spec["precision"][args.platform]
    compiled = route not in ("cpu", "mps") and "eager" not in args.method
    native = args.method.startswith("nexde")
    family = args.method.split("-")[0]
    published = family if family in PUBLISHED else None
    if native:
        version = verify_wheel(args.wheel)
    elif published:
        package, expected = PUBLISHED[published]
        version = metadata.version(package)
        if version != expected:
            raise RuntimeError(f"expected {package} {expected}, found {version}")
    else:
        version = metadata.version("jax" if route.endswith("xla") else "mlx")
    spec_case = spec["cases"][args.case]
    case = Case(spec_case)
    arm = (Native(case, route, dtype, args.seed, compiled) if native
           else Control(case, route, dtype, args.seed, compiled, published))
    backend = arm.backend
    if backend.device != route or backend.dtype_name != dtype:
        raise RuntimeError("the requested device and dtype are required")
    initial, gradient = arm.value_and_gradient()
    mark = perf_counter()
    warm_startup = mark - ENTRY
    gradient_signature = tuple(float(np.asarray(g, dtype=np.float64).ravel() @
                               np.sin(np.arange(g.size) + 1)) for g in gradient)
    start = ENTRY
    trials = []
    for repetition in range(2):
        validation_seconds, fit_seconds, history = 0., 0., []
        start_calls = arm.objective_calls
        if repetition:
            arm.reset()
            start = perf_counter()
        for cursor in range(0, spec_case["steps"], spec["validation_block"]):
            step = min(spec["validation_block"], spec_case["steps"] - cursor)
            before = perf_counter()
            arm.run(step)
            fit_seconds += perf_counter() - before
            before = perf_counter()
            accuracy = case.validate(arm.prediction())
            validation_seconds += perf_counter() - before
            history.append(dict(accuracy, steps=cursor+step, elapsed=perf_counter()-start))
        loss, _ = arm.value_and_gradient()
        elapsed = perf_counter() - start
        target = next((item for item in history if item["heldout_relative_l2"] <= spec_case["target"]), None)
        trials.append(dict(final_training_loss=loss, fit_seconds=fit_seconds, validation_seconds=validation_seconds,
                           total_seconds=elapsed, history=history, time_to_target=target,
                           objective_evaluations=arm.objective_calls-start_calls, **accuracy))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    emit(dict(status="ok", method=args.method, platform=args.platform, case=args.case, seed=args.seed,
              version=version, route=route, dtype=dtype, compiled=compiled, segments=len(case.train),
              training_nodes=len(case.batch), training_directed_edges=len(case.batch.edges),
              heldout_nodes=len(case.holdout), steps=spec_case["steps"], initial_loss=initial,
              initial_gradient_signature=gradient_signature, setup_seconds=warm_startup,
              warm=trials[1], fresh=trials[0], process_peak_bytes=rss*(1 if sys.platform == "darwin" else 1024),
              device_allocator_peak_bytes=memory(backend), host=platform.platform(),
              wheel_sha256=digest(args.wheel)))


def launch(args, spec):
    selected = args.methods.split(",") if args.methods else list(spec["routes"][args.platform])
    seeds = [args.seed] if args.seed is not None else spec["seeds"]
    cases = [args.case] if args.case else list(spec["cases"])
    environment = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0", "NVIDIA_TF32_OVERRIDE": "0",
                   "MLX_ENABLE_TF32": "0", "CUDA_CACHE_DISABLE": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                   "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1", "JAX_ENABLE_COMPILATION_CACHE": "0",
                   "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1"}
    environment.pop("PYTHONPATH", None)
    for case in cases:
        for seed in seeds:
            ordered = list(selected)
            random.Random(seed).shuffle(ordered)
            for method in ordered:
                python = args.published_python if method.split("-")[0] in PUBLISHED else sys.executable
                if python is None:
                    raise ValueError("Published runs require --published-python")
                command = [python, str(Path(__file__).resolve()), "worker", args.platform, str(args.wheel),
                           "--spec", str(args.spec), "--case", case, "--seed", str(seed), "--method", method]
                start = perf_counter()
                env = {**environment, "NEXDE_GRAPH_START": str(start)}
                with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      env=env, start_new_session=True) as process:
                    timed_out = False
                    try:
                        output, error = process.communicate(timeout=args.timeout)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            output, error = process.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            output, error = process.communicate()
                quantum = perf_counter()-start
                row = dict(status="error", case=case, platform=args.platform, seed=seed, method=method,
                           stderr=error, stdout=output, timed_out=timed_out)
                if not process.returncode and not timed_out:
                    row = json.loads(output.strip().splitlines()[-1])
                    if error:
                        row["stderr"] = error
                row["launch_wall_seconds"] = quantum
                emit(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("suite", "worker"))
    parser.add_argument("platform", choices=("cpu", "metal", "cuda"))
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--spec", type=Path, default=HERE / "suite.json")
    parser.add_argument("--case")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method")
    parser.add_argument("--methods")
    parser.add_argument("--published-python")
    parser.add_argument("--timeout", type=int, default=300)
    options = parser.parse_args()
    spec = json.loads(options.spec.read_text())
    (run if options.mode == "worker" else launch)(options, spec)


if __name__ == "__main__":
    main()
