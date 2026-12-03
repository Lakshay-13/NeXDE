"""Replay the sparse grouped XLA wheel with the same comparison runner."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import compare_grouped_wheels as run


if __name__ == "__main__":
    measured_source = Path(run.__file__)
    emit = run.matched.emit
    run.__file__ = __file__
    if "--frozen-seeds" in sys.argv:
        sys.argv.remove("--frozen-seeds")
        run.SEEDS = tuple(json.loads(run.matched.FROZEN.read_text())["seeds"])
        scope = "previously frozen seeds and strict inverse case"
    else:
        scope = "installed sparse grouped XLA development replay"

    def record(row):
        if row.get("kind") == "metadata":
            row["scope"] = scope
            row["inputs_sha256"][measured_source.name] = sha256(measured_source.read_bytes()).hexdigest()
        emit(row)

    run.matched.emit = record
    raise SystemExit(run.main())
