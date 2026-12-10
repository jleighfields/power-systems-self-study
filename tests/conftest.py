"""Shared fixtures: the course five-bus case and its Newton-Raphson solution."""

import pytest

from powersys import cases
from powersys import powerflow as pf


@pytest.fixture(scope="session")
def case() -> cases.Case:
    """The five-bus course case."""
    return cases.five_bus()


@pytest.fixture(scope="session")
def nr_result(case: cases.Case) -> pf.PowerFlowResult:
    """Newton-Raphson solution of the five-bus case from a flat start."""
    Y = pf.build_ybus(case.n_bus, cases.branches_pu(case))
    return pf.newton_raphson(
        Y, cases.injections_pu(case), cases.flat_start(case), case.buses["type"].to_list()
    )
