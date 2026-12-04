from importlib.util import find_spec
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from nexde import RepeatResult, Solution, device_info, example, field, operation, solve
from nexde import repeats as scheduling


def test_generated_seeds_are_distinct_and_repeatable():
    a = solve(example("inverse"), repeats=3, workers=1, seed=19, steps=4)
    b = solve(example("inverse"), repeats=3, workers=1, seed=19, steps=4)
    assert isinstance(a, RepeatResult)
    assert a.seeds == b.seeds and a.seeds[0] == 19 and len(set(a.seeds)) == 3
    assert a.report["validation"]["target_met"] is False
    np.testing.assert_array_equal(a([[.3], [.6]]), b([[.3], [.6]]))
    single = solve(example("inverse"), seeds=[19], steps=4)
    assert isinstance(single, Solution)
    np.testing.assert_array_equal(single([[.3]]), a[0]([[.3]]))
    assert solve(example("inverse"), seeds=np.array([19, 7]), executor="serial", steps=4).seeds == (19, 7)


def test_process_repeats_checkpoint_and_resume_without_a_main_guard(tmp_path):
    code = '''
import json
from pathlib import Path
import sys
import numpy as np
from nexde import example, solve

spec = example("inverse")
directory = Path(sys.argv[1]) / "repeats"
options = {"seeds": [11, 4, 7], "steps": 20, "workers": 2, "executor": "process"}
first = solve(spec, **options)
first.save(directory)
second = solve(spec, resume=directory, **options)
full = solve(spec, seeds=[11, 4, 7], steps=40, executor="serial")
np.testing.assert_array_equal(second([[.2], [.7]]), full([[.2], [.7]]))
print(json.dumps(first.report))
'''
    run = subprocess.run([sys.executable, "-c", code, str(tmp_path)], text=True,
                         capture_output=True, timeout=60, check=True)
    result = json.loads(run.stdout)
    assert result["executor"] == "process"
    assert result["workers"] == 2 and result["seeds"] == [11, 4, 7]
    assert sorted(p.name for p in (tmp_path / "repeats").glob("*.npz")) == [
        "seed-11.npz", "seed-4.npz", "seed-7.npz"]


def test_parallel_fit_serializes_local_custom_residuals():
    scale = 2.
    wrapped = operation("scale-two", lambda xp, x: scale*x, lambda xp, i, args, value: scale, field())
    problem = {"coordinates": {"x": [0, 1]}, "equations": (wrapped-field(),),
               "training": {"hidden": [], "interior": 12, "steps": 3}}
    spec = {"seeds": [7, 11], "workers": 2}
    serial = solve(problem, executor="serial", **spec)
    parallel = solve(problem, executor="process", **spec)
    np.testing.assert_array_equal(parallel([[.1], [.3]]), serial([[.1], [.3]]))


@pytest.mark.parametrize("executor", ("process", "ray"))
def test_repeats_import_a_callback_from_the_callers_python_path(tmp_path, executor):
    if executor == "ray" and find_spec("ray") is None:
        pytest.skip("Ray unavailable")
    modules = tmp_path / "callbacks;local"
    modules.mkdir()
    (modules / "matrix_objective.py").write_text('''
from nexde import tensor, tensor_operation

def value(xp, state):
    return state * 2

def reverse(xp, args, outcome, direction):
    return (direction * 2,)

def equations(symbols):
    x, y, coordinate = (symbols[k] for k in ("u", "v", "x"))
    matrix = tensor([[x-1-coordinate, y+coordinate]])
    return tensor_operation("worker-matrix", value, reverse, matrix, shape=(1, 2))
''')
    code = '''
import sys
import numpy as np
from nexde import solver_1d

sys.path.insert(0, sys.argv[1])
from matrix_objective import equations
solver = solver_1d((0, 1), equations, fields=("u", "v"), training={"hidden": [], "interior": 11})
options = {"seeds": [10, 8], "workers": 2}
executor = sys.argv[2]
parallel = solver.fit(5, executor=executor, **options)
serial = solver.fit(5, executor="serial", **options)
assert parallel.report["executor"] == executor
assert parallel.report["workers"] == 2
np.testing.assert_array_equal(parallel([[.14], [.71]]), serial([[.14], [.71]]))
'''
    run = subprocess.run([sys.executable, "-c", code, str(modules), executor], cwd=tmp_path,
                         capture_output=True, text=True, timeout=180 if executor == "ray" else 60)
    assert run.returncode == 0, run.stderr or run.stdout


@pytest.mark.parametrize("settings", [{"workers": 0}, {"repeats": 0},
                                        {"seeds": [2, 2]}, {"seeds": [1, 2], "repeats": 3}])
def test_repeat_settings_validation(settings):
    with pytest.raises(ValueError):
        solve(example("inverse"), **settings)


def test_gpu_defaults_to_one_worker_and_windows_can_select_ray(monkeypatch):
    assert scheduling._workers({"device": "metal", "workers": None, "executor": "auto"}, 5) == ("serial", 1)
    assert scheduling._workers({"device": "metal", "workers": 2, "executor": "auto"}, 5) == ("process", 2)
    monkeypatch.setattr(scheduling.sys, "platform", "win32")
    monkeypatch.setattr(scheduling, "find_spec", lambda _: object())
    assert scheduling._workers({"device": "cpu", "workers": 2, "executor": "auto"}, 5) == ("ray", 2)


@pytest.mark.parametrize(("device", "workers", "option", "value", "preallocate"), (
    ("cuda-xla:1", 2, None, None, "false"),
    ("cuda-xla", 1, None, None, None),
    ("cpu", 2, None, None, None),
    ("cuda-xla", 2, "XLA_PYTHON_CLIENT_PREALLOCATE", "true", "true"),
    ("cuda-xla", 2, "XLA_PYTHON_CLIENT_ALLOCATOR", "platform", None),
    ("cuda-xla", 2, "XLA_CLIENT_MEM_FRACTION", ".25", None),
    ("cuda-xla", 2, "XLA_PYTHON_CLIENT_MEM_FRACTION", ".25", None),
    ("cuda-xla", 2, "TF_GPU_ALLOCATOR", "cuda_malloc_async", None),
    ("cuda-xla", 2, "XLA_FLAGS", "--xla_gpu_memory_fraction_policy=0.25", None),
))
def test_parallel_repeat_worker_environment(monkeypatch, device, workers, option, value, preallocate):
    for name in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR", "XLA_CLIENT_MEM_FRACTION",
                 "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR", "XLA_FLAGS"):
        monkeypatch.delenv(name, raising=False)
    if option is not None:
        monkeypatch.setenv(option, value)
    parent = dict(os.environ)

    def worker(args, *, env, **_):
        assert env.get("XLA_PYTHON_CLIENT_PREALLOCATE") == preallocate
        if option is not None:
            assert env[option] == value
        Path(args[-1]).write_bytes(pickle.dumps(()))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(scheduling.subprocess, "run", worker)
    result = solve(example("inverse"), device=device, seeds=[7, 9], workers=workers, executor="process")
    assert result.executor == "process" and result.workers == workers
    assert dict(os.environ) == parent


@pytest.mark.parametrize(("device", "platform"), (("cpu-xla", "cpu"), ("cuda-xla", "cuda")))
@pytest.mark.parametrize(("policy", "expected"), ((None, "false"), ("true", "true")))
def test_cuda_client_gets_allocation_policy_before_jax_initialization(monkeypatch, device, platform, policy, expected):
    env = dict(os.environ)
    for name in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR", "XLA_CLIENT_MEM_FRACTION",
                 "XLA_PYTHON_CLIENT_MEM_FRACTION", "TF_GPU_ALLOCATOR", "XLA_FLAGS", "CUDA_VISIBLE_DEVICES"):
        env.pop(name, None)
    if policy is not None:
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = policy
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.setattr(sys, "platform", "linux")
    fake_jax = ModuleType("jax")
    fake_jax.numpy = np

    def devices(requested):
        assert requested == platform
        assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == expected
        return [SimpleNamespace(compute_capability="12.0")]

    fake_jax.devices = devices
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", np)
    assert device_info(device)["available"]


@pytest.mark.parametrize("mask", ["", "-1"])
def test_cuda_routes_report_an_empty_device_mask_before_importing_the_runtime(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    for name in ("jax", "mlx.core", "torch"):
        monkeypatch.setitem(sys.modules, name, None)
    for device in ("cuda", "cuda-mlx", "cuda-xla"):
        info = device_info(device)
        assert not info["available"]
        assert info["message"] == "CUDA_VISIBLE_DEVICES hides all NVIDIA devices"


def test_cli_repeats_and_per_seed_checkpoints(tmp_path):
    output = tmp_path / "checkpoints"
    command = [sys.executable, "-m", "nexde", "demo", "inverse", "--repeats", "2", "--workers", "2",
               "--seeds", "19", "27", "--checkpoint", str(output)]
    run = subprocess.run(command, text=True, capture_output=True, timeout=50)
    assert run.returncode == 0, run.stderr or run.stdout
    report = json.loads(run.stdout)
    assert report["seeds"] == [19, 27] and report["validation"]["target_met"]
    assert Path(report["checkpoint"]) == output
    assert (output / "seed-19.npz").is_file()
    assert (output / "repeat.json").is_file()
