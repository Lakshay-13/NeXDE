"""Replay fixed-size CUDA Adam blocks on an installed NeXDE wheel."""

import argparse
from collections.abc import Sequence
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import compare_nexde as matched
from matched_adapters import PublicFit


CASES = ("poisson1d", "heat1d-4096", "inverse-diffusion", "index1-dae", "clamped-beam", "caputo")
NEURAL_ADAM = "torch-compiled-graph"
EAGER_ADAM = "torch-eager-graph"
TORCH_STOCK = "nexde-cuda-torch"
CANDIDATES = (NEURAL_ADAM, EAGER_ADAM)
CONTROLS = (TORCH_STOCK, "nexde", "mlx-ad", "mlx-jet-ad", "pinnx", "jax-jet-ad-cuda", "jax-jet-ad-cuda-capture")
METHODS = (*CANDIDATES, *CONTROLS)
DEVELOPMENT_SEED = 108379
DIAGNOSTIC_SEED = 80329


class CapturedFit(PublicFit):
    """Keep the Adam feedback state and schedule device-resident across launches."""

    def __init__(self, case, dtype, compiled):
        from nexde import MLP, Trainer

        self.model = MLP(case.widths, device="cuda", dtype=dtype, parameters=case.weights,
                         coefficients=case.coefficients, hard_constraints=case.hard_constraints)
        self.backend = self.model.backend
        self.trainer = Trainer(self.model, case.terms, compile=compiled)
        self.graph = None
        self.launches = 0

    def capture(self, values):
        torch, trainer = self.backend.xp, self.trainer
        cuda = torch.cuda
        begin = perf_counter()
        original = (self.model._state(), trainer.m, trainer.v)
        self.state = tuple(tuple(tensor.clone() for tensor in block) for block in original)
        self.corrections = self.backend.array(values)
        self.block_size = len(values)
        step = trainer._training_step
        params = trainer._weight_inputs
        current = cuda.current_stream(self.backend.device)
        warmup = cuda.Stream(device=self.backend.device)
        warmup.wait_stream(current)
        with cuda.stream(warmup):
            # Compile and initialize any libraries before stream capture.
            for _ in range(3):
                step(*self.state, self.corrections[0], *params)
        current.wait_stream(warmup)
        self.graph = cuda.CUDAGraph()
        with cuda.graph(self.graph, stream=warmup):
            state = self.state
            for i in range(self.block_size):
                parameters, first, second, loss = step(*state, self.corrections[i], *params)
                state = (parameters, first, second)
            for old, new in zip(self.state, state, strict=True):
                for dest, src in zip(old, new, strict=True):
                    dest.copy_(src)
        self.last_loss = loss
        self.capture_s = perf_counter() - begin

    def fit(self, steps, rate):
        torch, trainer = self.backend.xp, self.trainer
        trainer.lr = rate
        values = list(trainer._adam_corrections(steps))
        with torch.cuda.device(self.backend.device), torch.no_grad():
            if self.graph is None:
                self.capture(values)
            else:
                if self.block_size != steps:
                    raise ValueError("the fixed-block measurement needs the declared update size")
                self.corrections.copy_(self.backend.array(values))
            self.graph.replay()
            if not torch.isfinite(self.last_loss).item():
                raise FloatingPointError("nonfinite loss on a captured Adam block")
            # The graph owns its buffers. Give the ordinary trainer a snapshot.
            trainer._set_adam_state(tuple(tuple(t.clone() for t in leaf) for leaf in self.state))
            trainer.iteration += self.block_size
            self.launches += 1


def worker():
    slot = sys.argv.index("--method") + 1
    method = sys.argv[slot]
    if method.startswith("jax-"):
        import compact_probe

        return compact_probe.worker()
    if method in CANDIDATES:
        delegated, original_emit = matched._arm, matched.emit
        captured = None

        def build(which, case, device, dtype, controls, rates):
            nonlocal captured
            if which != method:
                return delegated(which, case, device, dtype, controls, rates)
            import torch

            torch.set_float32_matmul_precision("highest")
            torch.cuda.reset_peak_memory_stats()
            captured = CapturedFit(case, dtype, compiled=which == NEURAL_ADAM)
            if any(t.device.type != "cuda" or t.dtype != torch.float32 for t in captured.model._state()):
                raise RuntimeError("all measured model parameters must be CUDA float32 tensors")
            return captured, torch.cuda.max_memory_allocated

        def emit_trial(row):
            if captured is not None and row.get("status") == "ok":
                row.update(graph_capture_s=captured.capture_s, graph_replays=captured.launches,
                           graph_updates=captured.launches * captured.block_size)
                if row["graph_updates"] != row["observed_updates"]:
                    raise RuntimeError("recorded graph launches disagree with the optimizer count")
            original_emit(row)

        matched._arm, matched.emit = build, emit_trial
    return matched.main()


def plan(mode):
    if mode == "diagnostic":
        return (("inverse-diffusion", DIAGNOSTIC_SEED),)
    return tuple((name, DEVELOPMENT_SEED) for name in CASES)


def run(args):
    args.device, args.dev_steps = "cuda", None
    frozen = matched.FROZEN
    target = matched.HERE / "target_suite.json"
    cases = {row["name"]: row for row in json.loads(target.read_text())["cases"]}
    config = json.loads(frozen.read_text())
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True, timeout=10).strip()
    inputs = (Path(__file__), Path(matched.__file__), frozen, target, matched.HERE / "matched_adapters.py",
              matched.HERE / "pinnx_control.py")
    matched.emit({"kind": "metadata", "panel": args.panel, "plan": plan(args.panel), "methods": METHODS,
                  "steps": config["steps"], "block_updates": config["batch_updates"], "gpu": gpu,
                  "wheel": args.wheel.name, "wheel_sha256": matched.verify_wheel(args.wheel),
                  "versions": matched._versions(("nexde", "torch", "mlx", "jax", "jaxlib", "pinnx", "numpy")),
                  "inputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}})
    matched.__file__ = __file__
    errors = trials = 0
    with TemporaryDirectory(prefix="nexde-graph-fixed-") as scratch:
        for i, (case, seed) in enumerate(plan(args.panel)):
            order: Sequence[str] = METHODS[i % len(METHODS):] + METHODS[:i % len(METHODS)]
            if i % 2:
                order = order[::-1]
            rows, gradients = {}, {}
            for method in order:
                path = Path(scratch, f"{method}.npy")
                trial = matched._trial(args, method, case, seed, path)
                if trial["status"] == "ok":
                    if trial["observed_updates"] != config["steps"]:
                        raise RuntimeError("each measured arm must finish the declared work")
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
                rows[method] = trial
                matched.emit(trial)
                trials += 1
            for method in (*CANDIDATES, TORCH_STOCK, "nexde"):
                controls = (control for control in CONTROLS if control != method)
                for control in controls:
                    matched.emit(matched._pair(rows[method], rows[control], gradients, cases[case], config,
                                               require_observed=True))
    matched.emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(errors > 0)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        with TemporaryDirectory(prefix="nexde-graph-ptx-") as cache:
            os.environ["MLX_PTX_CACHE_DIR"] = cache
            raise SystemExit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--panel", choices=("diagnostic", "development"), required=True)
    parser.add_argument("--timeout", type=float, default=220.)
    args = parser.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu:
        parser.error("select one NVIDIA GPU by UUID")
    raise SystemExit(run(args))
