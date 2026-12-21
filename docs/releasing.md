# Python package releases

Pushes and pull requests run the [installed-package checks](../.github/workflows/checks.yml). Start the [Python distributions workflow](../.github/workflows/release.yml) manually on the desired version tag. It checks the source distribution, builds native wheels for Linux, macOS, and Windows, and tests installed artifacts outside the source directory. Leave `publish` unchecked for a dry run. Selecting it on a version tag publishes the same tested files through the PyPI environment after every build succeeds. A tag push by itself does not start a second distribution build.

The first publication uploaded 30 native wheels and one source distribution for 0.9.3. Clean macOS and Linux environments installed the stable package from PyPI, verified the lowercase import and CLI, and exercised the packaged coupled heat example. [PyPI files](https://pypi.org/project/nexde/0.9.3/#files) · [Publishing run](https://github.com/Lakshay-13/NeXDE/actions/runs/47107291421)

NeXDE 0.9.4 published 30 wheels and one source distribution. Clean installs on Apple silicon and Linux verified the lowercase package and CLI, JSON Schema, the MCP server, and coupled PDE and Fourier examples. The published Linux wheel passed on an NVIDIA RTX PRO 5000 Blackwell, including CUDA XLA, PyTorch CUDA, and MLX with CUDA 12 and 13. Two-worker fits matched serial fits on Metal, Linux CPU-XLA, and CUDA XLA. The tagged Windows job tested automatic and explicit Ray execution. Older `pinnrun` weights and `pinnfit` optimizer checkpoints reproduced their predictions after migration. [PyPI files](https://pypi.org/project/nexde/0.9.4/#files) · [Published install evidence](../benchmarks/data/nexde-094-public-installed.json) · [Publishing run](https://github.com/Lakshay-13/NeXDE/actions/runs/47479343299)

NeXDE 0.9.5 published 30 wheels and one source distribution with strong-Wolfe L-BFGS and the matched CPU and CUDA results. [PyPI files](https://pypi.org/project/nexde/0.9.5/#files) · [Publishing run](https://github.com/Lakshay-13/NeXDE/actions/runs/49465326649)

The source and wheel jobs also exercise checkpoint recovery, concurrent saves, and overwrite protection. Check the model and optimizer state for exact equality immediately after reload. Compare independently trained float64 runs within numerical tolerance. When checking a release on a removable drive, use a new temporary directory on that volume and verify that a second save to the same path preserves the first file.

The project uses a Trusted Publisher with the following configuration. A new PyPI project can register the same fields through the pending-publisher form. [Trusted Publishing documentation](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

| PyPI field | Value |
|---|---|
| Project name | `nexde` |
| GitHub owner | `Lakshay-13` |
| GitHub repository | `NeXDE` |
| Workflow filename | `release.yml` |
| GitHub environment | `pypi` |

Once that publisher is active, dispatch the workflow on the verified stable version tag with publication enabled. Check the result in a new virtual environment using the default PyPI index.

```sh
python -m pip install nexde
python -c "import nexde; print(nexde.__version__)"
nexde example coupled-heat
```
