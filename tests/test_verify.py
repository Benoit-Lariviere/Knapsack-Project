"""Runs verify.py (the independent checks) as part of pytest."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
ROOT = Path(__file__).resolve().parents[1]


def test_verify_script_passes():
    out = subprocess.run([sys.executable, "verify.py", "--quick"], cwd=ROOT,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "FAIL" not in out.stdout
