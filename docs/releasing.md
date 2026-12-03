# Python package releases

Tagged versions run the [Python distributions workflow](../.github/workflows/release.yml). It checks the source distribution, builds native wheels for Linux, macOS, and Windows, and tests installed artifacts outside the source directory. A tag-triggered run leaves its artifacts on GitHub. The `publish` job requires a manual run on a version tag with the publish input selected.

The first publication uploaded 30 native wheels and one source distribution for 0.9.3. Clean macOS and Linux environments installed the stable package from PyPI, verified the lowercase import and CLI, and exercised the packaged coupled heat example. [PyPI files](https://pypi.org/project/nexde/0.9.3/#files) · [Publishing run](https://github.com/Lakshay-13/NeXDE/actions/runs/47107291421)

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
