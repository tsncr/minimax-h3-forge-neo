"""The suite runs on Python 3.10 too (forge-release uses the system Python): unittest.TestCase.enterContext arrived in
3.11, so older Pythons get the same thing, the context entered and its exit added as a cleanup."""

import sys
import unittest
from pathlib import Path

if not hasattr(unittest.TestCase, "enterContext"):
    def enterContext(self, manager):
        result = type(manager).__enter__(manager)
        self.addCleanup(type(manager).__exit__, manager, None, None, None)
        return result

    unittest.TestCase.enterContext = enterContext


def _install_comfy_kitchen_shim() -> None:
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import forge_stubs

    forge_stubs.install_comfy_kitchen_shim()


_install_comfy_kitchen_shim()
