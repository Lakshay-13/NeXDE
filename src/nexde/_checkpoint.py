"""Pickle-free checkpoints with exclusive file creation."""

import errno
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def save_npz(path, spec, *weights, **arrays):
    metadata = json.dumps(spec, allow_nan=False)
    write_new(path, lambda file: np.savez(file, *weights, spec=metadata, **arrays))


def encode_npz(spec, *weights, **arrays):
    stream = BytesIO()
    np.savez(stream, *weights, spec=json.dumps(spec, allow_nan=False), **arrays)
    return stream.getvalue()


def write_new(path, write):
    """Flush a complete file before publishing it at a new destination."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
        try:
            write(file)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            _publish_new(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _publish_new(temporary, path):
    if os.name == "nt":
        # Windows rename fails if the destination already exists.
        os.rename(temporary, path)
        return
    try:
        os.link(temporary, path)
        return
    except OSError as error:
        if error.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
            raise

    # exFAT has no hard links. Reserve the name exclusively before replacing
    # our empty file, so competing writers cannot overwrite each other.
    with path.open("xb") as reservation:
        try:
            os.replace(temporary, path)
        except BaseException:
            try:
                if os.path.samestat(os.fstat(reservation.fileno()), path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass
            raise


def read_spec(file):
    try:
        value = json.loads(file["spec"].item())
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("checkpoint needs valid JSON metadata") from error
    if isinstance(value, dict) and value.get("format") in ("nexde-module-1", "nexde-torch-1"):
        return value
    if not isinstance(value, dict) or value.get("format", "pinnfit-1") not in (
            "pinnfit-1", "nexde-dense-1", "nexde-operator-1", "nexde-multifidelity-1", "nexde-dgm-1", "nexde-fourier-1",
            "nexde-fourier-2", "nexde-mesh-1", "nexde-mesh-2", "nexde-mesh-3", "nexde-mesh-4", "nexde-mesh-5"):
        raise ValueError("unrecognized model checkpoint format")
    return value


def checkpoint_info(path: str | Path) -> dict:
    """Read JSON checkpoint metadata without constructing a network or loading pickled objects."""
    with np.load(path, allow_pickle=False) as archive:
        spec = read_spec(archive)
        trainer = spec.get("trainer")
        if trainer is not None and not isinstance(trainer, dict):
            raise ValueError("invalid checkpoint trainer metadata")
        return {"resumable": trainer is not None, "model": {k: v for k, v in spec.items() if k != "trainer"},
                "trainer": trainer, "arrays": [name for name in archive.files if name != "spec"]}


def objective_signature(terms):
    from .expression import EquationGraph
    from .losses import Loss
    from .mesh import _MeshBatch

    digest = hashlib.sha256()

    def update(value):
        if isinstance(value, np.ndarray):
            digest.update(json.dumps([value.dtype.str, value.shape]).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, np.generic):
            update(value.item())
        else:
            digest.update(json.dumps(value, allow_nan=False).encode())
        digest.update(b"\x00")

    for term in terms:
        loss = ("custom", term.loss.name) if isinstance(term.loss, Loss) else ("builtin", term.loss)
        update((term.name, term.weight, term.paired, loss))
        if isinstance(term.points, _MeshBatch):
            update("mesh")
            for array in term.points.topology_arrays():
                update(array)
        else:
            update(np.asarray(term.points))
        update(np.asarray(term.normals) if term.normals is not None else None)
        if term.sample_weights is not None:
            update("sample_weights")
            update(np.asarray(term.sample_weights))
        expressions = term.residual if isinstance(term.residual, (list, tuple)) else (term.residual,)
        for expression in expressions:
            for node, positions in EquationGraph(expression).nodes:
                update((node.op, positions))
                if node.op == "tensor_call":
                    update((node.value.name, node.value.shape))
                else:
                    update(node.value.name if node.op == "custom" else node.value)
            digest.update(b"\x01")
        digest.update(b"\x02")
    return digest.hexdigest()
