"""Replay the representative Metal suite with the same projection policy."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import metal as driver


HERE = Path(__file__).resolve().parent


def main():
    if "--worker" in sys.argv:
        return driver.worker()
    runner = Path(driver.__file__)
    driver.__file__ = __file__
    cfg = json.loads(driver.matched.FROZEN.read_text())
    workload = json.loads((driver.matched.HERE / "target_suite.json").read_text())
    driver.PLAN = tuple((row["name"], seed) for row in workload["cases"] for seed in cfg["seeds"])
    emit = driver.matched.emit

    def record(row):
        if row["kind"] == "metadata":
            row.update(seeds=cfg["seeds"], frozen_run=True)
            row["inputs_sha256"].update({p.name: sha256(p.read_bytes()).hexdigest()
                                         for p in (runner, HERE / "METAL_CONFIRMATION.md")})
        emit(row)

    driver.matched.emit = record
    return driver.main()


if __name__ == "__main__":
    raise SystemExit(main())
