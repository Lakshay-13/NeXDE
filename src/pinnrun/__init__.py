"""Compatibility imports for earlier pinnrun installations."""

from typing import TYPE_CHECKING

import nexde as _nexde
from nexde import __all__, __version__
from nexde._compat import alias_modules

if TYPE_CHECKING:
    from nexde import *  # noqa: F403

alias_modules(__name__, globals())
del alias_modules


def __getattr__(name: str) -> object:
    if name in __all__:
        value = getattr(_nexde, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(globals().keys() | set(__all__))
