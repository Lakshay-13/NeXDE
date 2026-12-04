"""Compare installed multiscale mesh training with the same graph under autodiff."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
sys.path[:0] = [str(BENCHMARKS), str(HERE.parent)]
from compare_graph import Case, fixture_for_loss, memory, reduce_rows
from compare_nexde import _pair, _versions, verify_wheel
from matched import emit
from matched_adapters import ArrayAD
from matched_targets import host_peak, within_target


def make_model(case, spec, route, dtype, seed):
    from nexde import MeshOperator

    return MeshOperator(("x", "y"), ("f", "k", "b"), width=case.width, layers=case.layers,
                        graph_levels=spec["graph_levels"], dtype=dtype, device=route, seed=seed)


class Native:
    def __init__(self, case, spec, route, dtype, seed):
        from nexde import Term, Trainer, field
        from nexde._fourier import grid_plan
        from nexde._meshgraph import MeshJets

        self.model = make_model(case, spec, route, dtype, seed)
        self.backend = self.model.backend
        u, f, k, trace = map(field, range(4))
        equation = u - .022*(k*(u.d(0, 0) + u.d(1, 1)) + k.d(0)*u.d(0) + k.d(1)*u.d(1)) - f
        terms = (Term(case.batch, equation, name="physics", sample_weights=case.mass),
                 Term(case.batch, u-trace, name="boundary", sample_weights=case.exterior),
                 Term(case.batch, u-case.train_u, name="observations", weight=5., sample_weights=case.mass))
        self.trainer = Trainer(self.model, terms, compile=route != "cpu")
        with self.backend.scope():
            query = MeshJets(self.model, case.holdout, self.backend.array(case.holdout.points), grid_plan((), 2),
                             with_input_jets=False)
            self.predict = self.backend.compile(query.predict, self.trainer.compiled)

    def initial(self):
        return self.trainer.loss_and_gradient()

    def fit(self, count, rate):
        self.trainer.lr = rate
        self.trainer.fit(count, record_every=count)

    @property
    def completed_updates(self):
        return self.trainer.iteration

    def prediction(self):
        with self.backend.scope():
            return self.backend.host(self.predict(self.model.parameters))[0]

    def synchronize(self):
        self.backend.synchronize()


def graph(batch, count, backend):
    import numpy as np
    from nexde._meshgraph import _hierarchical_graph, _index

    splits = np.r_[0, np.cumsum(batch.degree)]
    node, level, pairs, degree = _hierarchical_graph(batch, 0, len(batch.data), splits, {}, count)
    xp = backend.xp
    node, level = backend.array(node), backend.array(level)
    receiver, sender = (_index(indices, backend) for indices in pairs.T)
    offset = node[sender, :2] - node[receiver, :2]
    features = xp.concatenate((offset, xp.sqrt(xp.sum(offset*offset, axis=1))[:, None],
                               level[sender] - level[receiver]), axis=1)
    return xp.concatenate((node, level), axis=1), features, sender, receiver, backend.array(1 / degree[:, None])


class Control(ArrayAD):
    def __init__(self, case, spec, route, dtype, seed):
        model = make_model(case, spec, route, dtype, seed)
        self.backend = backend = model.backend
        self.xp = xp = backend.xp
        jax = backend.jax if backend.kind == "jax" else None
        self.iteration = 0
        with backend.scope():
            train = graph(case.batch, spec["graph_levels"], backend)
            held_out = graph(case.holdout, spec["graph_levels"], backend)
            loss = fixture_for_loss(case, backend)
            self.params = model.parameters
            self.m = tuple(xp.zeros_like(p) for p in self.params)
            self.v = tuple(xp.zeros_like(p) for p in self.params)

            def predict(state, data, count):
                inputs, geometry, sender, receiver, scale = data
                nodes = inputs @ state[0] + state[1]
                edges = geometry @ state[2] + state[3]
                for i in range(4, 4 + 6*case.layers, 6):
                    link, edge, bias, local, message, node_bias = state[i:i+6]
                    sent, received = xp.split(nodes @ link, 2, axis=1)
                    edges = edges + xp.tanh(edges @ edge + bias + sent[sender] + received[receiver])
                    messages = reduce_rows(edges, receiver, len(nodes), backend) * scale
                    nodes = nodes + xp.tanh(nodes @ local + messages @ message + node_bias)
                return nodes[:count] @ state[-2] + state[-1]

            self.predict = backend.compile(lambda state: predict(state, held_out, len(case.holdout)), True)
            vg = (jax if jax is not None else xp).value_and_grad(lambda state: loss(predict(state, train, len(case.batch))))
            self._vg = backend.compile(vg, True)

            def step(params, m, v, correction):
                _, gradient = vg(params)
                m = tuple(.9*a+(1-.9)*g for a, g in zip(m, gradient))
                v = tuple(.999*b+(1-.999)*(g*g) for b, g in zip(v, gradient))
                result = tuple(p-correction[0]*a/(xp.sqrt(b)/correction[1]+1e-8) for p, a, b in zip(params, m, v))
                return result, m, v

            self._repeat = None
            if jax is not None:
                def repeat(state, corrections):
                    def advance(carry, correction):
                        state, count = carry
                        return (step(*state, correction), count+1), None
                    return jax.lax.scan(advance, (state, 0), corrections)[0]

                self._repeat = backend.compile(repeat, True)
            else:
                self._step = backend.compile(step, True)
            backend.evaluate(self.params, train, held_out)

    def prediction(self):
        with self.backend.scope():
            return self.backend.host(self.predict(self.params))


def worker(args, plan):
    with redirect_stdout(sys.stderr):
        import numpy as np

        spec = plan["case"]
        route = plan["routes"][args.device][args.method]
        dtype = "float64" if args.device == "cpu" else "float32"
        case = Case(spec if not args.smoke else {**spec, "base_shape": [5, 6]})
        cls = Native if args.method.startswith("nexde") else Control
        arm = cls(case, spec, route, dtype, args.seed)
        assert (arm.backend.device, arm.backend.dtype_name) == (route, dtype)
        initial, gradients = arm.initial()
        arm.synchronize()
        direction = np.concatenate([np.asarray(g).ravel() for g in gradients]).astype(np.float64)
        if not np.isfinite(initial) or not np.isfinite(direction).all():
            raise FloatingPointError("nonfinite initial mesh loss or gradient")
        setup = perf_counter() - args.started
        steps = 4 if args.smoke else plan["steps"]
        times, validation, target = [], [], None
        rates = dict(plan["learning_rates"])
        for start in range(0, steps, plan["batch_updates"]):
            if start in rates:
                rate = rates[start]
            count = min(steps-start, plan["batch_updates"])
            begin = perf_counter()
            arm.fit(count, rate)
            arm.synchronize()
            times.append(perf_counter()-begin)
            done = start+count
            if done % plan["validation_every"] == 0 or done == steps:
                check = case.validate(arm.prediction())
                error = check["heldout_relative_l2"]
                row = {**check, "updates": done, "field_relative_l2": error,
                       "field_relative_by_component": [error], "coefficient_relative_error": {}}
                validation.append(row)
                if target is None and within_target(row, spec):
                    target = {**row, "elapsed_s": perf_counter()-args.started}
        final, _ = arm.initial()
        arm.synchronize()
        total = perf_counter()-args.started
        if arm.completed_updates != steps or not np.isfinite(final):
            raise RuntimeError("expected every requested update and a finite final loss")
        np.save(args.gradient, direction, allow_pickle=False)
    emit({"status":"ok", "route":route, "dtype":dtype, "steps":steps, "observed_updates":arm.completed_updates,
          "graph_levels":spec["graph_levels"], "training_nodes":len(case.batch), "held_out_nodes":len(case.holdout),
          "initial_loss":initial, "final_loss":final, "total_s":total, "warm_s":sum(times[1:]),
          "first_block_s":times[0], "setup_s":setup, "block_times_s":times, "validation":validation,
          "time_to_target":target, "device_peak_allocated_bytes":memory(arm.backend), "host_peak_rss_bytes":host_peak()})


def trial(args, seed, method, gradient):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    if args.device == "cuda":
        cache = gradient.parent/f"{seed}-{method}-ptx"
        cache.mkdir()
        env["MLX_PTX_CACHE_DIR"] = str(cache)
        env["CUDA_CACHE_DISABLE"] = "1"
    command = [sys.executable, __file__, "--worker", "--device", args.device, "--seed", str(seed),
               "--method", method, "--gradient", str(gradient)]
    started = perf_counter()
    try:
        result = subprocess.run([*command, "--started", repr(started), *(["--smoke"] if args.smoke else [])],
                                capture_output=True, text=True, env=env, timeout=args.timeout)
        if result.returncode:
            raise RuntimeError(result.stderr[-4000:])
        row = json.loads(result.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        row = {"status":"error", "reason":str(error)}
    return {"kind":"result", "device":args.device, "case":args.case, "method":method, "seed":seed,
            "process_wall_s":perf_counter()-started, **row}


def suite(args, plan):
    import numpy as np

    methods = list(plan["routes"][args.device])
    seeds = plan["seeds"][:1] if args.smoke else plan["seeds"]
    gpu = None
    if args.device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not visible or "," in visible:
            raise ValueError("select one CUDA device in CUDA_VISIBLE_DEVICES")
        gpu = subprocess.check_output(["nvidia-smi", "-i", visible,
                                       "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
    sources = [Path(__file__), HERE/"plan.json", HERE/"PLAN.md", *(HERE.parent/name for name in
               ("compare_graph.py","mesh_workload.py")), *(BENCHMARKS/name for name in
               ("compare_nexde.py","matched.py","matched_adapters.py","matched_targets.py","summarize_matched.py"))]
    emit({"kind":"metadata", "device":args.device, "system":platform.platform(), "gpu":gpu, "case":plan["case"],
          "seeds":seeds, "methods":methods, "frozen_run":not args.smoke,
          "versions":_versions(("nexde","numpy","jax","jaxlib","mlx","mlx-cuda")),
          "wheel":args.wheel.name, "wheel_sha256":verify_wheel(args.wheel),
          "inputs_sha256":{file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in sources}})
    errors = 0
    with TemporaryDirectory(prefix="nexde-multiscale-") as directory:
        for seed in seeds:
            order = list(methods)
            random.Random(seed).shuffle(order)
            results, directions = {}, {}
            for method in order:
                gradient = Path(directory)/f"{seed}-{method}.npy"
                row = results[method] = trial(args, seed, method, gradient)
                emit(row)
                if row["status"] == "ok":
                    directions[method] = np.load(gradient, allow_pickle=False)
                else:
                    errors += 1
            for a in methods:
                if a.startswith("nexde"):
                    for b in methods:
                        if not b.startswith("nexde"):
                            emit(_pair(results[a], results[b], directions, plan["case"], plan, require_observed=True))
    emit({"kind":"complete", "trials":len(methods)*len(seeds), "errors":errors})
    return int(bool(errors))


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1",
                      BLIS_NUM_THREADS="1", PYTORCH_ENABLE_MPS_FALLBACK="0", MLX_ENABLE_TF32="0",
                      NVIDIA_TF32_OVERRIDE="0", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      JAX_DEFAULT_MATMUL_PRECISION="highest", JAX_ENABLE_COMPILATION_CACHE="false")
    plan = json.loads((HERE/"plan.json").read_text())
    updates = plan["batch_updates"]
    if (plan["learning_rates"][0][0] != 0 or plan["validation_every"] % updates
            or any(step % updates for step, _ in plan["learning_rates"])):
        raise ValueError("validation and learning-rate changes must align with the measured update blocks")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", required=True, choices=plan["routes"])
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--timeout", type=float, default=300)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--method", help=argparse.SUPPRESS)
    cli.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = cli.parse_args()
    args.case = plan["case"]["name"]
    if args.worker:
        worker(args, plan)
        return 0
    if args.wheel is None:
        cli.error("supply the installed candidate wheel")
    return suite(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
