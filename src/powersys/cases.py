"""Test networks used across the course.

``five_bus()`` is a small meshed 230 kV system in physical units. Weeks 4 and 7 to 10
reuse it so the same network is seen in per unit, DC power flow, AC power flow,
and fault analysis. Converters build equivalent pandapower and PyPSA models
for verification.
"""


from dataclasses import dataclass

import numpy as np
import pandapower as pp
import polars as pl
import pypsa

F_HZ = 60.0


@dataclass(frozen=True)
class Case:
    """A network in physical units.

    Attributes:
        name: Case name.
        base_mva: System power base for per-unit conversion.
        buses: Columns bus (1-based label), name, type ('slack', 'pv' or 'pq'),
            vn_kv, pd_mw, qd_mvar, pg_mw, v_set_pu, and x, y drawing coordinates.
        lines: Columns line, from_bus, to_bus (1-based labels), length_km,
            r_ohm_per_km, x_ohm_per_km, c_nf_per_km, max_i_ka.
    """

    name: str
    base_mva: float
    buses: pl.DataFrame
    lines: pl.DataFrame

    @property
    def n_bus(self) -> int:
        """Number of buses."""
        return self.buses.height


def five_bus() -> Case:
    """Five-bus, seven-line 230 kV test system used in weeks 4 and 7 to 10.

    Returns:
        The case in physical units.
    """
    buses = pl.DataFrame(
        {
            "bus": [1, 2, 3, 4, 5],
            "name": ["North Hydro", "Metro", "Valley Gas", "Industrial", "Suburb"],
            "type": ["slack", "pq", "pv", "pq", "pq"],
            "vn_kv": [230.0] * 5,
            "pd_mw": [0.0, 250.0, 0.0, 150.0, 120.0],
            "qd_mvar": [0.0, 100.0, 0.0, 60.0, 40.0],
            "pg_mw": [0.0, 0.0, 200.0, 0.0, 0.0],
            "v_set_pu": [1.02, 1.0, 1.01, 1.0, 1.0],
            # Drawing coordinates for one-line diagrams (arbitrary units).
            "x": [0.0, 2.0, 4.0, 3.0, 1.0],
            "y": [2.0, 2.0, 1.6, 0.0, 0.0],
        }
    )
    lines = pl.DataFrame(
        {
            "line": ["L12", "L15", "L23", "L24", "L25", "L34", "L45"],
            "from_bus": [1, 1, 2, 2, 2, 3, 4],
            "to_bus": [2, 5, 3, 4, 5, 4, 5],
            "length_km": [120.0, 90.0, 80.0, 100.0, 70.0, 60.0, 110.0],
            "r_ohm_per_km": [0.05] * 7,
            "x_ohm_per_km": [0.49] * 7,
            "c_nf_per_km": [9.0] * 7,
            "max_i_ka": [1.2] * 7,
        }
    )
    return Case("course five-bus", 100.0, buses, lines)


def branches_pu(case: Case) -> pl.DataFrame:
    """Convert the line table to per-unit branch parameters.

    Z_base = V_base^2 / S_base. Series r and x divide by Z_base; the total shunt
    susceptance b = 2 pi f C l multiplies by Z_base.

    Args:
        case: Network in physical units.

    Returns:
        Branch table with 0-based from_bus and to_bus, and r, x, b in per unit.
    """
    vn = dict(zip(case.buses["bus"], case.buses["vn_kv"], strict=True))
    z_base = np.array([vn[f] ** 2 / case.base_mva for f in case.lines["from_bus"]])
    L = case.lines
    r_ohm = (L["r_ohm_per_km"] * L["length_km"]).to_numpy()
    x_ohm = (L["x_ohm_per_km"] * L["length_km"]).to_numpy()
    b_s = (2 * np.pi * F_HZ * L["c_nf_per_km"] * 1e-9 * L["length_km"]).to_numpy()
    return pl.DataFrame(
        {
            "line": L["line"],
            "from_bus": L["from_bus"] - 1,
            "to_bus": L["to_bus"] - 1,
            "r": r_ohm / z_base,
            "x": x_ohm / z_base,
            "b": b_s * z_base,
        }
    )


def injections_pu(case: Case) -> np.ndarray:
    """Specified complex injections S = (Pg - Pd) - jQd.

    Args:
        case: Network in physical units.

    Returns:
        Per-unit injections, one per bus.
    """
    B = case.buses
    p = (B["pg_mw"] - B["pd_mw"]).to_numpy() / case.base_mva
    q = -B["qd_mvar"].to_numpy() / case.base_mva
    return p + 1j * q


def flat_start(case: Case) -> np.ndarray:
    """Flat-start voltages: set-point magnitudes at slack and PV buses, 1.0 elsewhere.

    Args:
        case: Network in physical units.

    Returns:
        Complex starting voltages with zero angles.
    """
    vm = np.where(
        case.buses["type"].is_in(["slack", "pv"]).to_numpy(),
        case.buses["v_set_pu"].to_numpy(),
        1.0,
    )
    return vm.astype(complex)


def to_pandapower(case: Case) -> pp.pandapowerNet:
    """Build an equivalent pandapower network.

    Args:
        case: Network in physical units.

    Returns:
        A pandapower network with the same buses, lines, loads and generators.
    """
    net = pp.create_empty_network(name=case.name, f_hz=F_HZ, sn_mva=case.base_mva)
    idx = {}
    for row in case.buses.iter_rows(named=True):
        idx[row["bus"]] = pp.create_bus(net, vn_kv=row["vn_kv"], name=row["name"])
        if row["type"] == "slack":
            pp.create_ext_grid(net, idx[row["bus"]], vm_pu=row["v_set_pu"], va_degree=0.0)
        elif row["type"] == "pv":
            pp.create_gen(net, idx[row["bus"]], p_mw=row["pg_mw"], vm_pu=row["v_set_pu"])
        if row["pd_mw"] or row["qd_mvar"]:
            pp.create_load(net, idx[row["bus"]], p_mw=row["pd_mw"], q_mvar=row["qd_mvar"])
    for row in case.lines.iter_rows(named=True):
        pp.create_line_from_parameters(
            net,
            from_bus=idx[row["from_bus"]],
            to_bus=idx[row["to_bus"]],
            length_km=row["length_km"],
            r_ohm_per_km=row["r_ohm_per_km"],
            x_ohm_per_km=row["x_ohm_per_km"],
            c_nf_per_km=row["c_nf_per_km"],
            max_i_ka=row["max_i_ka"],
            name=row["line"],
        )
    return net


def to_pypsa(case: Case) -> pypsa.Network:
    """Build an equivalent PyPSA network (line r and x in ohms, b in siemens).

    The PV generator carries ``p_set`` for power flow (``n.pf()``). In PyPSA 1.x a
    generator's ``p_set`` also fixes its dispatch in ``n.optimize()``, so drop it
    before running an OPF on this network.

    Args:
        case: Network in physical units.

    Returns:
        A PyPSA network with the same buses, lines, loads and generators.
    """
    n = pypsa.Network()
    n.name = case.name
    vn = dict(zip(case.buses["bus"], case.buses["vn_kv"], strict=True))
    for row in case.buses.iter_rows(named=True):
        bus = str(row["bus"])
        n.add("Bus", bus, v_nom=row["vn_kv"], v_mag_pu_set=row["v_set_pu"])
        if row["type"] == "slack":
            n.add("Generator", f"G{bus}", bus=bus, control="Slack")
        elif row["type"] == "pv":
            n.add("Generator", f"G{bus}", bus=bus, control="PV", p_set=row["pg_mw"])
        if row["pd_mw"] or row["qd_mvar"]:
            n.add("Load", f"D{bus}", bus=bus, p_set=row["pd_mw"], q_set=row["qd_mvar"])
    for row in case.lines.iter_rows(named=True):
        n.add(
            "Line",
            row["line"],
            bus0=str(row["from_bus"]),
            bus1=str(row["to_bus"]),
            r=row["r_ohm_per_km"] * row["length_km"],
            x=row["x_ohm_per_km"] * row["length_km"],
            b=2 * np.pi * F_HZ * row["c_nf_per_km"] * 1e-9 * row["length_km"],
            s_nom=np.sqrt(3) * vn[row["from_bus"]] * row["max_i_ka"],
        )
    return n
