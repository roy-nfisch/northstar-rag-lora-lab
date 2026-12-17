"""Run the browser rendering regression with a small Node DOM harness."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")


@pytest.mark.unit
@pytest.mark.skipif(NODE is None, reason="Install Node to run the DOM harness")
def test_results_render_when_retrieval_metrics_are_unavailable():
    result = subprocess.run(
        [
            NODE,
            Path(__file__).with_name("web_render_check.js"),
            ROOT / "src/northstar/web/app.js",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
