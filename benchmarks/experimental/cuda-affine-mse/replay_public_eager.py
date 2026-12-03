"""Compare the installed public CUDA eager path with released and compiled controls."""

from hashlib import sha256
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import replay_wheels as replay


ORIGINAL_REPLAY = Path(replay.__file__)


def use_public_eager():
    import matched_adapters
    import nexde

    if nexde.__version__ != "0.9.4.dev22":
        raise RuntimeError("the public eager primary arm requires the dev22 wheel")
    trainer = matched_adapters.Trainer

    def fit_eager(*args, **options):
        options["compile"] = False
        return trainer(*args, **options)

    # The staged inverse runner imports Trainer again when it starts the readout.
    matched_adapters.Trainer = nexde.Trainer = fit_eager


def main():
    original_emit = replay.matched.emit

    def emit(row):
        if row.get("kind") == "metadata":
            row["source_sha256"][ORIGINAL_REPLAY.name] = sha256(ORIGINAL_REPLAY.read_bytes()).hexdigest()
            row["public_eager"] = {"method": "affine-eager", "adam_compile": False, "readout_compile": False}
        if "warm_adam_and_readout_s" in row:
            row.setdefault("warm_after_first_block_s", row["warm_s"])
            row["warm_s"] = row["warm_adam_and_readout_s"]
        original_emit(row)

    replay._enable_eager = use_public_eager
    replay.matched.emit = emit
    replay.__file__ = __file__
    return replay.main()


if __name__ == "__main__":
    raise SystemExit(main())
