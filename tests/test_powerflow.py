"""Tests for powersys.powerflow on the five-bus case and small hand-built networks."""

import numpy as np
import polars as pl

from powersys import cases
from powersys import powerflow as pf


def test_ybus_rows_sum_to_shunts(case: cases.Case) -> None:
    br = cases.branches_pu(case)
    Y = pf.build_ybus(case.n_bus, br)
    assert np.allclose(Y, Y.T)
    # With no taps, each row sum equals the bus's total line-charging shunt.
    shunt = np.zeros(case.n_bus)
    for f, t, b in br.select("from_bus", "to_bus", "b").iter_rows():
        shunt[f] += b / 2
        shunt[t] += b / 2
    assert np.allclose(Y.sum(axis=1), 1j * shunt)


def test_off_nominal_tap_breaks_symmetry() -> None:
    br = pl.DataFrame(
        {"from_bus": [0], "to_bus": [1], "r": [0.0], "x": [0.1], "b": [0.0], "tap": [1.05]}
    )
    Y = pf.build_ybus(2, br)
    assert np.isclose(Y[0, 1], Y[1, 0])  # real tap keeps Y symmetric
    assert not np.isclose(Y[0, 0], Y[1, 1])
    br2 = br.with_columns(pl.lit(30.0).alias("shift_deg"))
    Y2 = pf.build_ybus(2, br2)
    assert not np.isclose(Y2[0, 1], Y2[1, 0])  # phase shifter does not


def test_newton_raphson_converges_quadratically(nr_result: pf.PowerFlowResult) -> None:
    h = nr_result.mismatch_history
    assert nr_result.converged
    assert nr_result.iterations <= 6
    assert h[-2] < h[-3] ** 1.5  # superlinear near the solution


def test_ptdf_reproduces_dc_flows(case: cases.Case) -> None:
    br = cases.branches_pu(case)
    P = cases.injections_pu(case).real.copy()
    P[0] = -P[1:].sum()
    _, flows = pf.dc_power_flow(case.n_bus, br, P)
    H = pf.ptdf_matrix(case.n_bus, br)
    assert np.allclose(H @ P, flows)


def test_lodf_matches_recomputed_outage(case: cases.Case) -> None:
    br = cases.branches_pu(case)
    P = cases.injections_pu(case).real.copy()
    P[0] = -P[1:].sum()
    _, f0 = pf.dc_power_flow(case.n_bus, br, P)
    L = pf.lodf_matrix(case.n_bus, br)
    k = 4  # take out L25
    _, f1 = pf.dc_power_flow(case.n_bus, br.filter(pl.int_range(pl.len()) != k), P)
    predicted = np.delete(f0 + L[:, k] * f0[k], k)
    assert np.allclose(predicted, f1)


def test_ptdf_depends_on_slack_only_through_reference(case: cases.Case) -> None:
    br = cases.branches_pu(case)
    H0 = pf.ptdf_matrix(case.n_bus, br, slack=0)
    H2 = pf.ptdf_matrix(case.n_bus, br, slack=2)
    # A bus-to-bus transfer (inject at 3, withdraw at 1) is reference independent.
    assert np.allclose(H0[:, 3] - H0[:, 1], H2[:, 3] - H2[:, 1])

