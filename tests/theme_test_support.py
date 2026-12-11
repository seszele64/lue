"""Test-local isolation for the theme suite.

This checkout is shadowed by an editable install whose finder maps
``lue.theme`` / ``lue.config_loader`` / ``lue.themes`` into a *different*
working tree. Left in place, tests would silently exercise that other tree
instead of the branch under test. This helper removes only that finder (and
its sys.path hook) from the importing process; it writes no product code and
creates no stubs. The same snippet is injected into subprocess snippets.
"""

from __future__ import annotations

from contextlib import contextmanager
import sys

import pytest

SCRUB_SNIPPET = (
    "import sys\n"
    "sys.meta_path[:] = [f for f in sys.meta_path if "
    "'lue_reader' not in str(getattr(f, '__module__', ''))]\n"
    "sys.path[:] = [p for p in sys.path if "
    "'__editable__.lue_reader' not in str(p)]\n"
)


def scrub_editable_lue_finders() -> None:
    """Drop the editable lue-reader finder; keep all other import machinery."""
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if "lue_reader" not in str(getattr(finder, "__module__", ""))
    ]
    sys.path[:] = [path for path in sys.path if "__editable__.lue_reader" not in str(path)]


@contextmanager
def raises_error_named(name: str):
    """Assert an error whose *class name* contains the contract's error name.

    The contract names ``ThemeError`` / ``ConfigError`` but not their import
    paths, so the tests do not invent an interface location.
    """
    with pytest.raises(Exception) as excinfo:
        yield
    assert name in type(excinfo.value).__name__, (name, repr(excinfo.value))
