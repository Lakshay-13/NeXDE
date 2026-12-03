"""Compatibility entry point for scripts that used the old module name."""

from nexde.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
