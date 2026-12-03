"""Print phase timestamps and annotate one fresh CUDA fit for Nsight Systems."""
import argparse
import ctypes
import json
import math
from pathlib import Path
from time import perf_counter


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--cases", type=Path, required=True)
    parse.add_argument("--case", required=True)
    parse.add_argument("--seed", type=int, required=True)
    parse.add_argument("--started", type=float, default=perf_counter())
    args = parse.parse_args()
    nvtx = ctypes.CDLL(str(Path(__file__).resolve().with_name("trace_nvtx.so")))
    nvtx.trace_push.argtypes = [ctypes.c_char_p]
    nvtx.trace_push.restype = nvtx.trace_pop.restype = None
    marks = {}

    def start(name):
        nvtx.trace_push(name.encode())
        marks[name] = [perf_counter() - args.started]

    def end(name):
        marks[name].append(perf_counter() - args.started)
        nvtx.trace_pop()

    start("imports")
    import numpy as np

    from matched_adapters import PublicFit
    from target_cases import target_case
    end("imports")
    start("build_problem")
    cases = json.loads(args.cases.read_text())["cases"]
    spec = next(item for item in cases if item["name"] == args.case)
    case = target_case(spec, args.seed, "cuda")
    end("build_problem")
    start("import_mlx")
    import mlx.core as mx
    end("import_mlx")
    if not mx.cuda.is_available() or mx.device_count(mx.gpu) != 1:
        raise RuntimeError("CUDA profiling needs exactly one visible NVIDIA GPU")
    start("bind_model")
    fit = PublicFit(case, "cuda", "pinnfit", "float32")
    fit.synchronize()
    end("bind_model")
    start("gradient_construct")
    backend = fit.backend
    with backend.scope():
        loss, gradients = fit.trainer._evaluate_loss_gradient(fit.model._state())
        end("gradient_construct")
        start("gradient_eval")
        backend.evaluate(loss, gradients)
        end("gradient_eval")
        start("gradient_host")
        loss = float(backend.host(loss))
        gradients = tuple(backend.host(g) for g in gradients)
    fit.synchronize()
    end("gradient_host")
    if not math.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients):
        raise FloatingPointError("nonfinite initialization")
    for phase in ("first_updates", "second_updates"):
        start(phase)
        fit.fit(50, .003)
        fit.synchronize()
        end(phase)
    start("validate")
    field, _ = fit.prediction(case.validation)
    fit.synchronize()
    error = float(np.linalg.norm(field.astype(np.float64) - case.reference) / np.linalg.norm(case.reference))
    end("validate")
    print(json.dumps({"seed": args.seed, "case": args.case, "phase_spans_s": marks,
                      "initial_loss": loss, "field_relative_l2": error}, allow_nan=False))


if __name__ == "__main__":
    main()
