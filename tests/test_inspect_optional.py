import subprocess
import sys

import pytest


def test_core_does_not_import_inspect_and_adapter_has_install_hint():
    code = """
import sys
import importlib.abc

class NoInspect(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "inspect_ai":
            raise ModuleNotFoundError("Inspect deliberately unavailable", name=fullname)

sys.meta_path.insert(0, NoInspect())
from bounded_audit import Claim, AuditExample, SupportLabel, RandomPolicy, GroundTruthVerifier, audit
example = AuditExample("e", (Claim("c", "Supported"),), (), {"c": SupportLabel.SUPPORTED})
assert audit(example, RandomPolicy(42), 1, GroundTruthVerifier()).passed
assert not any(name.startswith("inspect_ai") for name in sys.modules)
try:
    import bounded_audit.inspect
except ImportError as error:
    assert "pip install 'bounded-audit[inspect]'" in str(error)
else:
    raise AssertionError("optional dependency error missing")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_transitive_import_failures_are_not_misreported():
    pytest.importorskip("inspect_ai")
    code = """
import sys
import importlib.abc
class BrokenInspect(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "inspect_ai":
            raise ModuleNotFoundError("broken transitive dependency", name="some_dependency")
sys.meta_path.insert(0, BrokenInspect())
try:
    import bounded_audit.inspect
except ModuleNotFoundError as error:
    assert error.name == "some_dependency"
else:
    raise AssertionError("transitive failure masked")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
