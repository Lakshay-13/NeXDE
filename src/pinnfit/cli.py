"""Compatibility entry point for python -m pinnfit.cli."""

from nexde.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
