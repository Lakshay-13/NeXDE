"""Recheck the index-three DAE with a compiled batched MLX coordinate JVP."""

from hashlib import sha256
from pathlib import Path

import compare


def main():
    original = Path(compare.__file__)
    compare.__file__ = __file__
    compare.CANDIDATES = {"metal": ("nexde",), "cuda": ("nexde",)}
    compare.CONTROLS = {device: ("mlx-jvp-1d", "mlx-jet-ad") for device in compare.CANDIDATES}
    emit = compare.matched.emit

    def record(row):
        if row.get("kind") == "metadata":
            sources = row["inputs_sha256"]
            sources["dae-index-reduction/mlx_recheck.py"] = sources.pop("dae-index-reduction/compare.py")
            sources["dae-index-reduction/compare.py"] = sha256(original.read_bytes()).hexdigest()
        emit(row)

    compare.matched.emit = record
    return compare.main()


if __name__ == "__main__":
    raise SystemExit(main())
