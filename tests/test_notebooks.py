"""Execute every course notebook top to bottom (opt-in: `uv run pytest -m notebooks`)."""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import WEEKS_DIR

# Each week folder weeks/NNN_topic/ holds one notebook named NNN_topic.py.
NOTEBOOKS = sorted(WEEKS_DIR.glob("[0-9][0-9][0-9]_*/[0-9][0-9][0-9]_*.py"))


def test_notebooks_found() -> None:
    """Guard against the glob silently matching nothing after a rename."""
    assert NOTEBOOKS, f"no notebooks matched in {WEEKS_DIR}"


@pytest.mark.notebooks
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs(path: Path) -> None:
    """Running a marimo notebook as a script executes every cell; any exception fails it."""
    result = subprocess.run(  # noqa: S603 (fixed interpreter, repo-owned file)
        [sys.executable, str(path)], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "Traceback" not in result.stderr, result.stderr[-3000:]
