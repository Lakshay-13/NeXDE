"""Measure and qualify native CUDA execution on the matched PINN workloads."""

import argparse
from contextlib import redirect_stdout
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Set the arithmetic and thread policy before loading a numerical runtime.
os.environ["MLX_ENABLE_TF32"] = "0"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
from run import LEARNING_RATE_REDUCTIONS, STEPS, difference, emit, metadata

import numpy as np

from adapters import Pinnfit, build
from cases import ACCURACY, CASES, workload


CANDIDATE = "pinnfit-cuda-mlx"
COMPARATORS = ("pinnfit", "pinnfit-cuda-compiled", "deepxde", "neurodiffeq")
METHODS = (CANDIDATE, *COMPARATORS)
SEEDS = (45263, 45281, 45289)


def build_cuda(method, case):
    if method == CANDIDATE:
        return Pinnfit(case, "cuda-mlx", compile=True)
    return build(method, case, "cuda")


def measure(method, case, expected):
    start = perf_counter()
    arm = build_cuda(method, case)
    arm.synchronize()
    initial = difference(arm.initial(), expected)
    if not all(np.isfinite(initial)) or initial[0] > 1e-5 or initial[1] > 3e-5:
        raise RuntimeError(f"initial loss and parameter gradient errors {initial}")
    setup = perf_counter() - start
    for step in range(STEPS):
        if step in LEARNING_RATE_REDUCTIONS:
            arm.set_learning_rate(LEARNING_RATE_REDUCTIONS[step])
        arm.step()
    arm.synchronize()
    training = perf_counter() - start - setup
    prediction = arm.predict(case.validation).astype(np.float64)
    error = float(np.linalg.norm(prediction - case.expected) / np.linalg.norm(case.expected))
    if not np.isfinite(error):
        raise FloatingPointError("nonfinite field error")
    return {"kind": "result", "method": method, "case": case.name, "seed": case.seed,
            "initial_loss_error": initial[0], "initial_gradient_error": initial[1],
            "final_relative_l2": error, "setup_s": setup, "training_s": training,
            "total_s": perf_counter() - start}


def run():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the CUDA benchmark requires exactly one visible NVIDIA GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    gpu = torch.cuda.get_device_properties(0)
    emit({**metadata("cuda", METHODS), "steps": STEPS, "seeds": SEEDS, "cases": CASES,
          "gpu": {"name": gpu.name, "compute_capability": [gpu.major, gpu.minor],
                  "bytes": gpu.total_memory, "torch_cuda_version": torch.version.cuda},
          "MLX_ENABLE_TF32": os.environ["MLX_ENABLE_TF32"],
          "NVIDIA_TF32_OVERRIDE": os.environ["NVIDIA_TF32_OVERRIDE"]})
    tiny = workload("poisson1d", 1, device="cuda", size=8)
    for method in METHODS:
        start = perf_counter()
        with redirect_stdout(sys.stderr):
            build_cuda(method, tiny).synchronize()
        emit({"kind": "preload", "method": method, "seconds": perf_counter() - start})

    for seed in SEEDS:
        for number, name in enumerate(CASES):
            case = workload(name, seed, device="cuda")
            expected = Pinnfit(case, "cpu").initial()
            order = list(METHODS)
            np.random.default_rng(seed + number * 11711).shuffle(order)
            for method in order:
                with redirect_stdout(sys.stderr):
                    row = measure(method, case, expected)
                emit(row)
    emit({"kind": "complete", "rows": len(SEEDS) * len(CASES) * len(METHODS)})


def summarize(records):
    results = [row for row in records if row["kind"] == "result"]
    paired = {(r["seed"], r["case"], r["method"]): r for r in results}
    roster = set(product(SEEDS, CASES, METHODS))
    if (len(results) != len(roster) or paired.keys() != roster
            or sum(r["kind"] == "complete" and r.get("rows") == len(roster) for r in records) != 1):
        raise ValueError(f"expected {len(roster)} unique results from one completed CUDA run")
    for key, row in paired.items():
        losses = row["initial_loss_error"], row["initial_gradient_error"], row["final_relative_l2"]
        if not all(np.isfinite(losses)) or min(losses) < 0 or losses[0] > 1e-5 or losses[1] > 3e-5:
            raise ValueError(f"unqualified initial result {key}")
        if not np.isfinite(row["total_s"]) or row["total_s"] <= 0:
            raise ValueError(f"invalid elapsed time {key}")

    ratios, valid = [], []
    for seed, case in product(SEEDS, CASES):
        candidate = paired[seed, case, CANDIDATE]
        controls = [paired[seed, case, method] for method in COMPARATORS]
        ratios.append([candidate["total_s"] / control["total_s"] for control in controls])
        error = candidate["final_relative_l2"]
        valid.append([error <= ACCURACY[case] and control["final_relative_l2"] <= ACCURACY[case]
                      and error <= 1.10 * control["final_relative_l2"] + 1e-5 for control in controls])
    ratios = np.asarray(ratios)
    valid = np.asarray(valid)
    blocks = ratios.reshape(len(SEEDS), len(CASES), len(COMPARATORS))
    blocks = np.concatenate((blocks, blocks.max(axis=2, keepdims=True)), axis=2)
    draw = np.random.default_rng(45307).integers(len(SEEDS), size=(10000, len(SEEDS)))
    medians = np.median(blocks, axis=(0, 1))
    upper = np.quantile(np.median(blocks[draw], axis=(1, 2)), .95, axis=0)
    counts = [*valid.sum(axis=0), valid.all(axis=1).sum()]
    by_comparator = {
        method: {"median_ratio": float(m), "upper_ratio": float(u), "accuracy_pairs": int(n)}
        for method, m, u, n in zip((*COMPARATORS, "fastest"), medians, upper, counts)
    }
    pairs = len(SEEDS) * len(CASES)
    return {"pairs": pairs, "comparisons": by_comparator,
            "gate": bool((upper[-1] <= .85) and valid.all())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, help="analyze a complete CUDA JSONL run without a GPU")
    args = parser.parse_args()
    if args.summarize is None:
        run()
        return 0
    with args.summarize.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    report = summarize(records)
    emit(report)
    return int(not report["gate"])


if __name__ == "__main__":
    raise SystemExit(main())
