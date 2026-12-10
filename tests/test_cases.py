"""Tests for powersys.cases: pandapower and PyPSA versions reproduce the reference solution."""

import numpy as np
import pandapower as pp

from powersys import cases
from powersys import powerflow as pf


def test_matches_pandapower(case: cases.Case, nr_result: pf.PowerFlowResult) -> None:
    net = cases.to_pandapower(case)
    pp.runpp(net, algorithm="nr", tolerance_mva=1e-9, init="flat", numba=False)
    assert np.allclose(net.res_bus.vm_pu.values, nr_result.vm, atol=1e-8)
    assert np.allclose(net.res_bus.va_degree.values, nr_result.va_deg, atol=1e-6)


def test_matches_pypsa(case: cases.Case, nr_result: pf.PowerFlowResult) -> None:
    n = cases.to_pypsa(case)
    n.pf()
    assert np.allclose(n.buses_t.v_mag_pu.iloc[0].values, nr_result.vm, atol=1e-6)
    assert np.allclose(np.degrees(n.buses_t.v_ang.iloc[0].values), nr_result.va_deg, atol=1e-4)
