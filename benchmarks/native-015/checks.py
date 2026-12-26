"""Validate the recorded source, environment and cross-version checkpoint identities."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIB = ROOT.parents[1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(file):
    for line in (ROOT / file).read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        if digest(LIB / name) != checksum:
            raise ValueError(f"checksum mismatch for {name}")


def verify_state(folder):
    found = set()
    for path in sorted(folder.glob("*-checkpoints.jsonl")):
        host = path.name.split("-")[0]
        for line in path.read_text().splitlines():
            row = json.loads(line)
            label = host, row["route"], row["optimizer"]
            if label in found or not (row["exact_at_load"] and row["exact_after_replay"]
                                    and row["final_iteration"] == 11 and row["state_arrays"] > 0):
                raise ValueError(f"missing or invalid resume state for {label}")
            limit = 3e-5 if row["dtype"] == "float32" else 1e-11
            if not 0 <= row["next_max_difference"] <= limit:
                raise ValueError(f"first update outside tolerance for {label}")
            found.add(label)
    expected = {(host, device, opt) for host, devices in
                [("apple", ("cpu", "metal", "mps", "cpu-xla")), ("linux", ("cpu", "cpu-xla", "cuda", "cuda-mlx", "cuda-xla"))]
                for device in devices for opt in ("adam", "lbfgs")}
    if expected != found:
        raise ValueError(f"unexpected checkpoint coverage {expected ^ found}")
    return len(found)


def verify_workflows(folder):
    routes = set()
    examples = None
    for host in ("apple", "linux"):
        for name in ("native", "workflows"):
            for line in (folder / f"{host}-{name}.jsonl").read_text().splitlines():
                row = json.loads(line)
                label = host, row["device"], row["dtype"], row["compiled"]
                routes.add(label)
                results = row["workflows"]
                if examples is None:
                    examples = set(results)
                if (not row["available"] or row["status"] != "passed" or set(results) != examples
                        or len(results) != 39 or any(r["status"] != "passed" for r in results.values())):
                    raise ValueError(f"incomplete workflow verification for {label}")
    if len(routes) != 18:
        raise ValueError("expected 18 distinct host, device, precision and compilation settings")
    repeats = [json.loads(line) for line in (folder / "repeats.jsonl").read_text().splitlines()]
    if (len(repeats) != 8 or any(r["workers"] != 2 or r["seeds"] != [19, 27, 41]
                                 or r["status"] != "passed" for r in repeats)):
        raise ValueError("incomplete two-worker experiments")
    return len(routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-only", action="store_true",
                        help="check archived results on newer revisions, without requiring the 0.15.1 source tree")
    if not parser.parse_args().records_only:
        verify("frozen.sha256")
        verify("sources.sha256")
        print("Verified frozen benchmark inputs and 0.15.1 sources")
    verify("evidence.sha256")
    folder = ROOT / "verification"
    print(f"Verified {verify_state(ROOT / 'patch')} additional 0.15.1 checkpoint continuations")
    print(f"Verified measurements, {verify_state(folder)} checkpoint continuations "
          f"and 39 workflows on {verify_workflows(folder)} configurations")
