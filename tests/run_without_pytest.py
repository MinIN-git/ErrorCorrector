"""Fallback runner when pytest is not installed: python -m tests.run_without_pytest"""
import contextlib
import inspect
import itertools
import sys
import tempfile
import traceback
import types
from pathlib import Path


def _install_minimal_pytest() -> None:
    """Just enough of pytest (parametrize, raises) to import the test modules."""
    try:
        import pytest  # noqa: F401
        return
    except ImportError:
        pass

    class Mark:
        def __init__(self, name, args):
            self.name, self.args = name, args

    def parametrize(*args):
        def decorate(func):
            func.pytestmark = [*getattr(func, "pytestmark", []), Mark("parametrize", args)]
            return func
        return decorate

    @contextlib.contextmanager
    def raises(exception):
        try:
            yield
        except exception:
            return
        raise AssertionError(f"{exception.__name__} not raised")

    module = types.ModuleType("pytest")
    module.mark = types.SimpleNamespace(parametrize=parametrize)
    module.raises = raises
    sys.modules["pytest"] = module


_install_minimal_pytest()

from tests import test_corrector, test_metrics, test_splits

failed = 0
for module in (test_splits, test_metrics, test_corrector):
    for name, func in inspect.getmembers(module, inspect.isfunction):
        if not name.startswith("test_"):
            continue
        marks = getattr(func, "pytestmark", [])
        grids = [list(zip(itertools.repeat(m.args[0]), m.args[1])) for m in marks if m.name == "parametrize"]
        for combo in itertools.product(*grids) if grids else [()]:
            kwargs = dict(combo)
            if "tmp_path" in inspect.signature(func).parameters:
                kwargs["tmp_path"] = Path(tempfile.mkdtemp())
            try:
                func(**kwargs)
                print(f"PASS {module.__name__}.{name} {kwargs if combo else ''}")
            except Exception:
                failed += 1
                print(f"FAIL {module.__name__}.{name} {kwargs}")
                traceback.print_exc()
print("failed:", failed)
raise SystemExit(1 if failed else 0)
