"""The optional preparation step should never train or modify a user's model."""
import json
import os

import pytest

import nexde as nx
from nexde.cli import main


def test_private_cache_only(tmp_path):
    with pytest.raises(ValueError, match="cpu-xla"):
        nx.precompile(device="cpu")
    problem = nx.example("poisson")
    problem["training"]["repeats"] = 3
    with pytest.raises(ValueError, match="single"):
        nx.precompile(problem, cache_dir=tmp_path/"unused")
    assert not (tmp_path/"unused").exists()
    if os.name == "posix":
        shared = tmp_path/"shared"
        shared.mkdir()
        shared.chmod(0o755)
        with pytest.raises(ValueError, match="private"):
            nx.precompile(cache_dir=shared)
        link = tmp_path/"linked"
        link.symlink_to(shared)
        with pytest.raises(ValueError, match="symlink"):
            nx.precompile(cache_dir=link)


def test_disposable_fit_and_cli(tmp_path, capsys, monkeypatch):
    pytest.importorskip("jax")
    path = tmp_path/"cache"
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    problem = nx.example("poisson")
    original = json.dumps(problem)
    report = nx.precompile(problem, cache_dir=path, seed=7)
    assert report["cache_entries"] > 0 and report["cache_bytes"] > 0
    assert report["iterations"] == 1 and report["seed"] == 7
    assert "JAX_COMPILATION_CACHE_DIR" not in os.environ and original == json.dumps(problem)
    spec = tmp_path/"problem.json"
    spec.write_text(original)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(path))
    assert main(["precompile", "--problem", str(spec), "--seed", "7"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert cli["cache_dir"] == str(path.resolve()) and cli["device"] == "cpu-xla"
