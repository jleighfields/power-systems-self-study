"""Reference power-flow routines.

The notebooks derive each of these from scratch first. Later notebooks import
the versions here so they can focus on the new idea (taps, faults, dynamics)
rather than re-deriving the Y-bus every week.

Conventions
-----------
* Buses are indexed 0..n-1 in code. Case tables carry 1-based labels for display.
* Branch tables are polars DataFrames with columns
  ``from_bus, to_bus, r, x, b`` (per unit, b is total line charging) and
  optionally ``tap`` (off-nominal ratio, from side) and ``shift_deg``.
  This matches the MATPOWER branch model.
* Complex power injections are generation minus load, in per unit.
"""


from dataclasses import dataclass, field

import numpy as np
import polars as pl


def column_or_default(df: pl.DataFrame, name: str, default: float) -> np.ndarray:
    """Return a column as a float array, or a constant array when the column is absent.

    Args:
        df: Branch table.
        name: Column name.
        default: Value used for every row when ``name`` is not a column.

    Returns:
        Float array with one entry per row.
    """
    if name in df.columns:
        return df[name].to_numpy().astype(float)
    return np.full(df.height, default, dtype=float)


def branch_admittances(
    branches: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the 2x2 two-port admittance entries of every branch.

    The branch is a series impedance r + jx with total charging b split half at
    each end, and an ideal transformer of complex ratio t = tap * exp(j * shift)
    on the from side.

    Args:
        branches: Branch table (see module docstring).

    Returns:
        Arrays (Yff, Yft, Ytf, Ytt), one entry per branch.
    """
    r = column_or_default(branches, "r", 0.0)
    x = column_or_default(branches, "x", 0.0)
    b = column_or_default(branches, "b", 0.0)
    tap = column_or_default(branches, "tap", 1.0)
    tap = np.where(tap == 0, 1.0, tap)  # MATPOWER uses 0 to mean "no transformer"
    shift = np.deg2rad(column_or_default(branches, "shift_deg", 0.0))
    t = tap * np.exp(1j * shift)
    ys = 1.0 / (r + 1j * x)
    ytt = ys + 0.5j * b
    yff = ytt / (t * np.conj(t))
    yft = -ys / np.conj(t)
    ytf = -ys / t
    return yff, yft, ytf, ytt


def build_ybus(
    n_bus: int, branches: pl.DataFrame, shunt_y: np.ndarray | None = None
) -> np.ndarray:
    """Assemble the dense bus admittance matrix.

    Args:
        n_bus: Number of buses.
        branches: Branch table (see module docstring).
        shunt_y: Bus shunt admittances G + jB in per unit, for example capacitor banks.

    Returns:
        Complex n_bus x n_bus Y-bus.
    """
    f = branches["from_bus"].to_numpy()
    t = branches["to_bus"].to_numpy()
    yff, yft, ytf, ytt = branch_admittances(branches)
    Y = np.zeros((n_bus, n_bus), dtype=complex)
    np.add.at(Y, (f, f), yff)
    np.add.at(Y, (f, t), yft)
    np.add.at(Y, (t, f), ytf)
    np.add.at(Y, (t, t), ytt)
    if shunt_y is not None:
        Y[np.diag_indices(n_bus)] += np.asarray(shunt_y, dtype=complex)
    return Y


def dsbus_dv(Y: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Partial derivatives of bus injections S = V conj(Y V) w.r.t. angle and magnitude.

    Args:
        Y: Bus admittance matrix.
        V: Complex bus voltages.

    Returns:
        (dS_dVa, dS_dVm), each an n x n complex matrix. Real parts give the P rows
        of the Jacobian and imaginary parts give the Q rows.
    """
    dV = np.diag(V)
    dI = np.diag(Y @ V)
    dVn = np.diag(V / np.abs(V))
    dS_dVm = dV @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
    dS_dVa = 1j * dV @ np.conj(dI - Y @ dV)
    return dS_dVa, dS_dVm


@dataclass
class PowerFlowResult:
    """Outcome of a Newton-Raphson solve.

    Attributes:
        V: Complex bus voltages in per unit.
        converged: Whether the mismatch fell below the tolerance.
        iterations: Newton steps taken.
        mismatch_history: Largest absolute P or Q mismatch before each step.
    """

    V: np.ndarray
    converged: bool
    iterations: int
    mismatch_history: list[float] = field(default_factory=list)

    @property
    def vm(self) -> np.ndarray:
        """Voltage magnitudes in per unit."""
        return np.abs(self.V)

    @property
    def va_deg(self) -> np.ndarray:
        """Voltage angles in degrees."""
        return np.rad2deg(np.angle(self.V))


def newton_raphson(
    Y: np.ndarray,
    S_spec: np.ndarray,
    V0: np.ndarray,
    bus_type: list[str],
    tol: float = 1e-10,
    max_iter: int = 20,
) -> PowerFlowResult:
    """Polar-form Newton-Raphson AC power flow.

    Args:
        Y: Bus admittance matrix.
        S_spec: Specified net injections (generation minus load) in per unit.
            Entries for the slack bus, and Q for PV buses, are ignored.
        V0: Initial voltages. Magnitudes at slack and PV buses are held fixed,
            as is the slack angle.
        bus_type: 'slack', 'pv' or 'pq' for each bus.
        tol: Convergence tolerance on the largest mismatch, per unit.
        max_iter: Maximum Newton steps.

    Returns:
        The solved voltages and convergence record.
    """
    bus_type = np.asarray([s.lower() for s in bus_type])
    pv = np.flatnonzero(bus_type == "pv")
    pq = np.flatnonzero(bus_type == "pq")
    pvpq = np.concatenate([pv, pq])
    n_a, n_m = len(pvpq), len(pq)

    V = np.asarray(V0, dtype=complex).copy()
    Va, Vm = np.angle(V), np.abs(V)
    history: list[float] = []
    for it in range(max_iter + 1):
        mis = V * np.conj(Y @ V) - S_spec
        F = np.concatenate([mis[pvpq].real, mis[pq].imag])
        norm = float(np.max(np.abs(F))) if F.size else 0.0
        history.append(norm)
        if norm < tol:
            return PowerFlowResult(V, True, it, history)
        if it == max_iter:
            break
        dS_dVa, dS_dVm = dsbus_dv(Y, V)
        J = np.block(
            [
                [dS_dVa[np.ix_(pvpq, pvpq)].real, dS_dVm[np.ix_(pvpq, pq)].real],
                [dS_dVa[np.ix_(pq, pvpq)].imag, dS_dVm[np.ix_(pq, pq)].imag],
            ]
        )
        dx = np.linalg.solve(J, -F)
        Va[pvpq] += dx[:n_a]
        Vm[pq] += dx[n_a : n_a + n_m]
        V = Vm * np.exp(1j * Va)
    return PowerFlowResult(V, False, max_iter, history)


def branch_flows(branches: pl.DataFrame, V: np.ndarray, base_mva: float = 1.0) -> pl.DataFrame:
    """Complex power at each end of every branch, and the branch loss.

    Args:
        branches: Branch table (see module docstring).
        V: Complex bus voltages in per unit.
        base_mva: Multiplier for the output; 1.0 returns per unit, the system base returns MW.

    Returns:
        One row per branch with P and Q at each end and the real-power loss.
    """
    f = branches["from_bus"].to_numpy()
    t = branches["to_bus"].to_numpy()
    yff, yft, ytf, ytt = branch_admittances(branches)
    i_f = yff * V[f] + yft * V[t]
    i_t = ytf * V[f] + ytt * V[t]
    s_f = V[f] * np.conj(i_f) * base_mva
    s_t = V[t] * np.conj(i_t) * base_mva
    return pl.DataFrame(
        {
            "from_bus": f,
            "to_bus": t,
            "p_from": s_f.real,
            "q_from": s_f.imag,
            "p_to": s_t.real,
            "q_to": s_t.imag,
            "p_loss": (s_f + s_t).real,
        }
    )


# ---------------------------------------------------------------------------
# DC power flow and sensitivity factors
# ---------------------------------------------------------------------------


def incidence_matrix(n_bus: int, branches: pl.DataFrame) -> np.ndarray:
    """Branch-bus incidence matrix.

    Args:
        n_bus: Number of buses.
        branches: Branch table (see module docstring).

    Returns:
        C with shape (n_branch, n_bus): +1 at the from bus, -1 at the to bus.
    """
    m = branches.height
    C = np.zeros((m, n_bus))
    C[np.arange(m), branches["from_bus"].to_numpy()] = 1.0
    C[np.arange(m), branches["to_bus"].to_numpy()] = -1.0
    return C


def dc_matrices(n_bus: int, branches: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Susceptance matrices for the DC approximation, using b_ij = 1 / (x_ij * tap).

    The ``shift_deg`` column is not read: a phase shifter is treated as a plain
    reactance, so ``dc_power_flow`` and ``ptdf_matrix`` return the flows for zero
    phase shift. ``build_ybus`` does apply the shift.

    Args:
        n_bus: Number of buses.
        branches: Branch table (see module docstring).

    Returns:
        (Bbus, Bf): Bbus maps bus angles to injections (P = Bbus theta) and Bf maps
        bus angles to branch flows (P_f = Bf theta).
    """
    x = column_or_default(branches, "x", 0.0)
    tap = column_or_default(branches, "tap", 1.0)
    tap = np.where(tap == 0, 1.0, tap)
    bser = 1.0 / (x * tap)
    C = incidence_matrix(n_bus, branches)
    Bf = bser[:, None] * C
    Bbus = C.T @ Bf
    return Bbus, Bf


def dc_power_flow(
    n_bus: int, branches: pl.DataFrame, P: np.ndarray, slack: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the DC power flow.

    Args:
        n_bus: Number of buses.
        branches: Branch table (see module docstring).
        P: Net real-power injections in per unit. The slack entry is ignored.
        slack: Index of the reference bus, whose angle is fixed at zero.

    Returns:
        (theta in radians, branch flows in per unit).
    """
    Bbus, Bf = dc_matrices(n_bus, branches)
    keep = np.setdiff1d(np.arange(n_bus), [slack])
    theta = np.zeros(n_bus)
    theta[keep] = np.linalg.solve(Bbus[np.ix_(keep, keep)], np.asarray(P, float)[keep])
    return theta, Bf @ theta


def ptdf_matrix(n_bus: int, branches: pl.DataFrame, slack: int = 0) -> np.ndarray:
    """Power transfer distribution factors for a given slack.

    Args:
        n_bus: Number of buses.
        branches: Branch table (see module docstring).
        slack: Index of the bus that absorbs every injection.

    Returns:
        Matrix of shape (n_branch, n_bus). Column k is the change in branch flows
        when one per unit is injected at bus k and withdrawn at the slack, so
        the slack column is zero.
    """
    Bbus, Bf = dc_matrices(n_bus, branches)
    keep = np.setdiff1d(np.arange(n_bus), [slack])
    X = np.zeros((n_bus, n_bus))
    X[np.ix_(keep, keep)] = np.linalg.inv(Bbus[np.ix_(keep, keep)])
    return Bf @ X


def lodf_matrix(n_bus: int, branches: pl.DataFrame, slack: int = 0) -> np.ndarray:
    """Line outage distribution factors.

    Args:
        n_bus: Number of buses.
        branches: Branch table (see module docstring).
        slack: Reference bus for the underlying PTDFs; LODFs do not depend on it.

    Returns:
        Matrix of shape (n_branch, n_branch). Entry (l, k) is the fraction of the
        pre-outage flow on branch k that shifts onto branch l when k is removed.
        The diagonal is -1. Columns for branches whose outage islands the
        network are NaN.
    """
    H = ptdf_matrix(n_bus, branches, slack)
    C = incidence_matrix(n_bus, branches)
    Hk = H @ C.T  # flow on l from a 1 pu transfer between the ends of k
    denom = 1.0 - np.diag(Hk)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = Hk / denom[None, :]
    L[:, np.isclose(denom, 0.0)] = np.nan
    np.fill_diagonal(L, -1.0)
    return L
