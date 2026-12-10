"""Checkpoint cells must not report a pass for a wrong learner implementation."""

from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from powersys import powerflow as pf
from tests.helpers import checkpoint_callout_kinds, notebook_defs

NOTEBOOK_070 = "070_ybus_and_dc_power_flow.py"


def nan_ptdf(n_bus: int, branches: pl.DataFrame, slack: int) -> np.ndarray:
    """A wrong PTDF of the right shape: every entry NaN."""
    return np.full((branches.height, n_bus), np.nan)


def test_ptdf_checkpoint_passes_reference_implementation() -> None:
    """Control: the reference PTDF earns one more 'success' callout than the untouched stub."""
    untouched = checkpoint_callout_kinds(NOTEBOOK_070, {})
    correct = checkpoint_callout_kinds(NOTEBOOK_070, {"my_ptdf": pf.ptdf_matrix})
    assert correct.count("success") == untouched.count("success") + 1


def test_ptdf_checkpoint_rejects_nan_matrix() -> None:
    """An all-NaN PTDF matrix must be reported as a fail, not a pass."""
    untouched = checkpoint_callout_kinds(NOTEBOOK_070, {})
    wrong = checkpoint_callout_kinds(NOTEBOOK_070, {"my_ptdf": nan_ptdf})
    assert wrong.count("success") == untouched.count("success")
    assert wrong.count("danger") == untouched.count("danger") + 1


def first_call_then_nan(correct: Callable[..., object], nan_value: object) -> Callable[..., object]:
    """A learner stub that answers the first test case correctly and returns NaN afterwards.

    Python's built-in ``max`` keeps its first element when a later one is NaN, so a checkpoint
    that reduces errors with it passes this stub. ``np.max`` propagates the NaN and fails it.
    """
    calls = []

    def stub(*args: object) -> object:
        calls.append(args)
        return correct(*args) if len(calls) == 1 else nan_value

    return stub


def branch_ybus(r: float, x: float, b: float, a: float, phi_deg: float) -> np.ndarray:
    """Two-port admittance matrix of one branch, from the reference Y-bus builder."""
    row = {
        "from_bus": [0],
        "to_bus": [1],
        "r": [r],
        "x": [x],
        "b": [b],
        "tap": [a],
        "shift_deg": [phi_deg],
    }
    return pf.build_ybus(2, pl.DataFrame(row))


NAN_2X2 = np.full((2, 2), np.nan, dtype=complex)


def partial_nan_stubs(notebook: str) -> dict[str, object]:
    """Stubs whose first output is right and whose later output is NaN, for each checkpoint."""
    if notebook.startswith("040"):
        ref = notebook_defs(notebook)["reference_three_zone"]
        return {"my_three_zone": lambda p: (ref(p)[0], np.nan)}
    elif notebook.startswith("050"):
        ref = notebook_defs(notebook)["reference_line_parameters"]
        return {"my_line_parameters": lambda geom: (ref(geom)[0], np.nan)}
    elif notebook.startswith("060"):
        ref = notebook_defs(notebook)["abcd_long"]
        return {"my_abcd_long_line": first_call_then_nan(ref, NAN_2X2)}
    else:
        return {"my_branch_ybus": first_call_then_nan(branch_ybus, NAN_2X2)}


@pytest.mark.parametrize(
    "notebook",
    [
        "040_per_unit_and_one_line_diagrams.py",
        "050_energy_sources_and_line_parameters.py",
        "060_line_models_pi_and_abcd.py",
        "090_transformer_models_and_taps.py",
    ],
)
def test_checkpoint_rejects_nan_after_a_correct_value(notebook: str) -> None:
    """A NaN that follows a correct value must be reported as a fail, not a pass."""
    untouched = checkpoint_callout_kinds(notebook, {})
    wrong = checkpoint_callout_kinds(notebook, partial_nan_stubs(notebook))
    assert wrong.count("success") == untouched.count("success")
    assert wrong.count("danger") == untouched.count("danger") + 1
