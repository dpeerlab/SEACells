"""``import SEACells`` works without IPython, which is not a dependency."""

import os
import subprocess
import sys

import SEACells


def test_import_without_ipython():
    root = os.path.dirname(os.path.dirname(os.path.abspath(SEACells.__file__)))
    code = (
        "import sys; sys.modules['IPython'] = None; "
        f"sys.path.insert(0, {root!r}); import SEACells"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
