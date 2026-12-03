"""Capture a warmed CUDA inverse fit with identical equations and optimizer settings."""
import ctypes
import json
from pathlib import Path
import sys
from time import perf_counter

driver, method = Path(sys.argv[1]).resolve(), sys.argv[2]
sys.path.insert(0, str(driver.parent))
from compare_nexde import FROZEN, _arm
from target_cases import target_case

config = json.loads(FROZEN.read_text())
suite = json.loads(driver.with_name("target_suite.json").read_text())
spec = next(row for row in suite["cases"] if row["name"] == "inverse-diffusion")
case = target_case(spec, 80311, "cuda")
arm, _ = _arm(method, case, "cuda", "float32", config["published_controls"], config["learning_rates"])
arm.initial()
arm.fit(50, 0.003)
arm.synchronize()
driver_api = ctypes.CDLL("libcuda.so.1")
if driver_api.cuProfilerStart() != 0:
    raise RuntimeError("could not start profiling")
started = perf_counter()
for _ in range(2):
    arm.fit(50, 0.003)
arm.synchronize()
elapsed = perf_counter() - started
if driver_api.cuProfilerStop() != 0:
    raise RuntimeError("could not stop profiling")
print(json.dumps({"method": method, "case": spec["name"], "seed": 80311, "warm_updates": 100,
                  "captured_s": elapsed, "loss": float(arm.initial()[0])}))
