"""The compiled out-of-core classes and functions, from the rinnd extension module."""
from ..rinnd import _ooc

globals().update({name: getattr(_ooc, name) for name in dir(_ooc) if not name.startswith("__")})
