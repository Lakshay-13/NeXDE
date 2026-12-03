"""Broker process for local repeat workers."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
import sys

from .repeats import _run_one


def _load_request(payload):
    paths, request = pickle.loads(payload)
    sys.path[:] = list(dict.fromkeys((*paths, *sys.path)))
    return pickle.loads(request)


def _bind_request(payload):
    global _REQUEST
    _REQUEST = _load_request(payload)


def _submit(index):
    problem, settings, jobs, _, _, solve_one = _REQUEST
    seed, resume = jobs[index]
    return _run_one(problem, settings, resume, seed, solve_one=solve_one)


def _ray_fit(payload, index, report_device=None):
    problem, settings, jobs, _, _, solve_one = _load_request(payload)
    if report_device is not None:
        settings["device"] = report_device.partition(":")[0]
    seed, resume = jobs[index]
    return _run_one(problem, settings, resume, seed, report_device=report_device, solve_one=solve_one)


def _restrict_cuda(device):
    if not device.startswith("cuda"):
        return None
    number = int(device.partition(":")[2] or "0")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        gpu = visible.split(",")[number] if visible is not None else str(number)
    except IndexError as error:
        raise ValueError(f"{device!r} is outside CUDA_VISIBLE_DEVICES") from error
    if not gpu or gpu == "-1":
        raise ValueError(f"no visible GPU for {device!r}")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    return device


def _ray_run(payload, settings, count, workers):
    try:
        import ray
    except ImportError as error:
        raise RuntimeError("Install nexde[ray] for the Ray repeat executor") from error
    cuda = _restrict_cuda(settings["device"])
    os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
    try:
        ray.init(address="local", num_cpus=workers, num_gpus=int(cuda is not None),
                 include_dashboard=False, log_to_driver=False)
        remote = ray.remote(num_cpus=1, num_gpus=(1/workers if cuda else 0))(_ray_fit)
        request = ray.put(payload)
        return tuple(ray.get([remote.remote(request, i, cuda) for i in range(count)]))
    finally:
        ray.shutdown()


def main():
    input_file, result_file = map(Path, sys.argv[1:])
    payload = input_file.read_bytes()
    _, settings, jobs, engine, workers, _ = _load_request(payload)
    if engine == "process":
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_bind_request, initargs=(payload,)) as pool:
            results = tuple(pool.map(_submit, range(len(jobs))))
    else:
        results = _ray_run(payload, settings, len(jobs), workers)
    result_file.write_bytes(pickle.dumps(results, protocol=pickle.HIGHEST_PROTOCOL))


if __name__ == "__main__":
    main()
