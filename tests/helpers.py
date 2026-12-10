"""Plain helpers shared by the tests (no pytest machinery; fixtures live in conftest.py)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import marimo as mo

WEEKS_DIR = Path(__file__).resolve().parent.parent / "weeks"


def load_notebook(notebook: str) -> ModuleType:
    """Import a course notebook as a module without running its cells.

    Args:
        notebook: File name of a notebook; it lives in ``weeks/<stem>/``.

    Returns:
        The module, whose ``app`` attribute is the marimo app.

    Raises:
        FileNotFoundError: If the notebook does not exist.
    """
    path = WEEKS_DIR / Path(notebook).stem / notebook
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def notebook_defs(notebook: str) -> dict[str, object]:
    """Run a notebook and return the names its cells define, such as reference solutions.

    Args:
        notebook: File name of a notebook; it lives in ``weeks/<stem>/``.

    Returns:
        Every global name the notebook defines, mapped to its value.
    """
    _, defs = load_notebook(notebook).app.run()
    return dict(defs)


def checkpoint_callout_kinds(notebook: str, stubs: dict[str, object]) -> list[str]:
    """Run a notebook with learner stubs replaced and record the kind of every callout it renders.

    Each checkpoint cell reports its verdict through ``mo.callout``: 'neutral' while the stub
    returns None, 'success' on a pass and 'danger' on a fail. Replacing a stub and counting the
    kinds shows which verdict the checkpoint gave for that implementation.

    Args:
        notebook: File name of a notebook; it lives in ``weeks/<stem>/``.
        stubs: Replacement for each learner function, keyed by the name the notebook defines.

    Returns:
        The ``kind`` of each ``mo.callout`` call, in execution order.

    Raises:
        FileNotFoundError: If the notebook does not exist.
    """
    module = load_notebook(notebook)
    kinds: list[str] = []
    original = mo.callout

    def recording_callout(value: object, kind: str = "neutral") -> mo.Html:
        """Record the kind, then render the callout as usual."""
        kinds.append(kind)
        return original(value, kind=kind)

    # Notebooks look up `mo.callout` at call time, so swapping the module attribute is enough.
    mo.callout = recording_callout
    try:
        module.app.run(defs=stubs)
    finally:
        mo.callout = original
    return kinds
