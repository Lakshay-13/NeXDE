"""Compatibility imports for earlier pinnfit installations."""

from nexde import *  # noqa: F403
from nexde import __all__, __version__
from nexde._compat import alias_modules

alias_modules(__name__, globals())
del alias_modules
