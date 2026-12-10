import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 7: Y-bus, power flow equations, DC power flow")

with app.setup:
    import logging

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots
    from scipy.optimize import linprog

    from powersys import cases
    from powersys.phasor import fmt_rect
    from powersys.plotting import PALETTE, network_diagram
    from powersys.powerflow import (
        branch_flows,
        build_ybus,
        dc_matrices,
        dc_power_flow,
        incidence_matrix,
        lodf_matrix,
        newton_raphson,
        ptdf_matrix,
    )
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms

    logging.getLogger("pypsa").setLevel(logging.WARNING)
    logging.getLogger("linopy").setLevel(logging.WARNING)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 7: Y-bus, power flow equations and DC power flow

    **Phase 2, Power systems.** Time budget: 5 to 6 hours.

    Weeks 1 to 6 gave you phasors, complex power, per unit and line models. This week assembles them into
    the network equations every power flow and market model rests on, then simplifies those equations to
    the linear model you already use in DC OPF. By the end you should be able to derive every matrix in a
    shift-factor-based market clearing engine from the line table.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises at the end.

    | Section | Idea | Market connection |
    |:---|:---|:---|
    | A | Y-bus by stamping, with line charging; sparsity | Network model in every EMS and market engine |
    | B | AC power flow equations from $S = V\,(YV)^*$; bus types; why a slack bus | Losses, the slack reference |
    | C | DC power flow, derived step by step; $\mathbf{P} = \mathbf{B}\boldsymbol\theta$ | The DC OPF network model |
    | D | DC vs. AC on the five-bus case | What the DC model leaves out |
    | E | PTDFs, reference bus, LODFs, reactance changes | Shift factors, contingency screening |
    | F | Linear OPF formulations: angle, PTDF, cycle-based (PyPSA) | What `n.optimize()` builds |
    | G | DC OPF, LMPs and their decomposition | Energy, congestion and loss components |

    All examples use the course's 230 kV five-bus case (`powersys.cases.five_bus()`), the same network as
    week 4, on a 100 MVA base.
    """)
    return


@app.cell
def _():
    case = cases.five_bus()
    branches = cases.branches_pu(case)
    n_bus, n_line = case.n_bus, branches.height
    base_mva = case.base_mva
    S_spec = cases.injections_pu(case)
    bus_type = case.buses["type"].to_list()
    line_names = branches["line"].to_list()
    bus_labels = [f"bus {b}" for b in case.buses["bus"]]
    _vn = dict(zip(case.buses["bus"], case.buses["vn_kv"], strict=True))
    # Thermal rating in MVA: sqrt(3) * V_line-to-line (kV) * I_max (kA).
    ratings_mw = np.array(
        [np.sqrt(3) * _vn[f] * i for f, i in zip(case.lines["from_bus"], case.lines["max_i_ka"], strict=True)]
    )
    mo.vstack(
        [
            mo.md("**Buses** (loads and generation in MW and Mvar)"),
            case.buses.drop("x", "y"),
            mo.md("**Lines in per unit** (from `cases.branches_pu`, 0-based bus indices)"),
            branches.with_columns(pl.col("r", "x", "b").round(5)),
        ]
    )
    return (
        S_spec,
        base_mva,
        branches,
        bus_labels,
        bus_type,
        case,
        line_names,
        n_bus,
        n_line,
        ratings_mw,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. The bus admittance matrix by stamping

    Week 1 built a nodal matrix by stamping one element at a time. The Y-bus uses the same rule with the
    week 6 pi model of each line: series admittance $y_\ell = 1/(r_\ell + jx_\ell)$ between its two buses
    and half the total charging susceptance, $jb_\ell/2$, from each end to ground. For a line from $k$ to $m$:

    $$Y_{kk} \mathrel{+}= y_\ell + j\tfrac{b_\ell}{2}, \qquad Y_{mm} \mathrel{+}= y_\ell + j\tfrac{b_\ell}{2},
    \qquad Y_{km} \mathrel{-}= y_\ell, \qquad Y_{mk} \mathrel{-}= y_\ell .$$

    KCL at every bus then reads $\mathbf{I} = \mathbf{Y}\mathbf{V}$, where $I_k$ is the current injected
    into the network at bus $k$ by generators minus loads. Below is the stamping loop, checked against the
    course reference `build_ybus`.
    """)
    return


@app.cell
def _():
    def stamp_ybus(n_bus: int, branches: pl.DataFrame, include_charging: bool = True) -> np.ndarray:
        """Assemble the Y-bus by stamping each line's pi model.

        Args:
            n_bus: Number of buses.
            branches: Line table with 0-based from_bus, to_bus and per-unit r, x, b (total charging).
            include_charging: Add b/2 to ground at each end when True.

        Returns:
            Complex n_bus x n_bus admittance matrix in per unit.
        """
        Y = np.zeros((n_bus, n_bus), dtype=complex)
        for br in branches.iter_rows(named=True):
            k, m = br["from_bus"], br["to_bus"]
            y = 1 / (br["r"] + 1j * br["x"])
            Y[k, k] += y
            Y[m, m] += y
            Y[k, m] -= y
            Y[m, k] -= y
            if include_charging:
                Y[k, k] += 0.5j * br["b"]
                Y[m, m] += 0.5j * br["b"]
        return Y

    return (stamp_ybus,)


@app.cell
def _(branches, bus_labels, n_bus, stamp_ybus):
    ybus = stamp_ybus(n_bus, branches)
    ybus_err = float(np.max(np.abs(ybus - build_ybus(n_bus, branches))))
    mo.vstack(
        [
            pl.DataFrame({"": bus_labels} | {bus_labels[c]: [fmt_rect(ybus[r, c], 2) for r in range(n_bus)] for c in range(n_bus)}),
            mo.callout(
                mo.md(f"Stamped Y-bus vs. `build_ybus`: max abs difference {ybus_err:.1e} pu."),
                kind="success" if ybus_err < 1e-12 else "danger",
            ),
        ]
    )
    return (ybus,)


@app.cell(hide_code=True)
def _(ybus):
    _off = ybus[~np.eye(ybus.shape[0], dtype=bool) & (np.abs(ybus) > 0)]
    mo.md(rf"""
    **Reading the matrix.** Off-diagonals are $-y_\ell$: their real parts are negative (from
    {_off.real.min():.2f} to {_off.real.max():.2f}) and their imaginary parts positive (from {_off.imag.min():.2f} to
    {_off.imag.max():.2f}), because a series inductive branch has negative susceptance and the stamp flips the sign. Diagonals carry the sum of the connected series admittances
    plus the charging. A missing line is an exact zero, which is what makes the Y-bus **sparse**.

    Use the view below to look at one part of the matrix at a time, switch the charging off, or take a
    line out of service.
    """)
    return


@app.cell
def _(line_names):
    ybus_part = mo.ui.dropdown(["|Y|", "G = Re Y", "B = Im Y"], value="B = Im Y", label="Show")
    ybus_charging = mo.ui.switch(label="Include line charging b/2", value=True)
    ybus_outage = mo.ui.dropdown(["none"] + line_names, value="none", label="Line out of service")
    return ybus_charging, ybus_outage, ybus_part


@app.cell(hide_code=True)
def _(branches, bus_labels, n_bus, stamp_ybus, ybus_charging, ybus_outage, ybus_part):
    def ybus_view(part: str, charging: bool, outage: str) -> mo.Html:
        """Heatmap of one part of the Y-bus with the selected charging and outage settings.

        Args:
            part: Which part to show: "|Y|", "G = Re Y" or "B = Im Y".
            charging: Include line charging when True.
            outage: Line name to remove, or "none".

        Returns:
            The view with controls, chart, tiles and narrative.
        """
        in_service = branches.filter(pl.col("line") != outage)
        Y = stamp_ybus(n_bus, in_service, include_charging=charging)
        Y_all = stamp_ybus(n_bus, branches, include_charging=charging)
        values = {"|Y|": np.abs(Y), "G = Re Y": Y.real, "B = Im Y": Y.imag}[part]
        nonzero = np.abs(Y) > 1e-12
        z = np.where(nonzero, values, np.nan)
        changed = ~np.isclose(Y, Y_all)
        text = [
            [("" if not nonzero[r, c] else f"{values[r, c]:.2f}") + (" *" if changed[r, c] else "") for c in range(n_bus)]
            for r in range(n_bus)
        ]
        heat = go.Figure(
            go.Heatmap(
                z=z, x=bus_labels, y=bus_labels, text=text, texttemplate="%{text}",
                colorscale="RdBu", zmid=0, colorbar=dict(title="pu"),
                hovertemplate="Y[%{y}, %{x}]: %{text}<extra></extra>",
            )
        )
        heat.update_yaxes(autorange="reversed")
        heat.update_layout(title=f"{part} (blank = structural zero, * = changed by outage)", margin=dict(t=50))

        row_sums = Y.sum(axis=1)
        bars = go.Figure(
            go.Bar(x=bus_labels, y=row_sums.imag, marker_color=PALETTE[2],
                   text=[f"{v:.3f}" for v in row_sums.imag], textposition="outside")
        )
        bars.update_yaxes(title="Im(row sum) (pu)")
        bars.update_layout(title="Row sums = shunt admittance at each bus", margin=dict(t=50))

        nnz = int(nonzero.sum())
        rank = int(np.linalg.matrix_rank(Y))
        if charging:
            story = (
                f"With charging, row $k$ sums to $j\\sum b_\\ell/2$ over the lines at bus $k$: the row sums "
                f"are the total shunt susceptance, from {row_sums.imag.min():.3f} to {row_sums.imag.max():.3f} pu. "
                f"The matrix has rank {rank} of {n_bus}, so it is invertible, but its condition number is "
                f"{np.linalg.cond(Y):.0f} because the charging is small compared with the series terms."
            )
        else:
            story = (
                "Without charging, every row sums to zero (current injected at one bus with all voltages equal "
                f"produces no flow), so the matrix has rank {rank} of {n_bus}. One bus must serve as the "
                "reference, the same reason the DC $\\mathbf{B}$ matrix needs its slack row removed in section C."
            )
        if outage != "none":
            story += (
                f" Removing {outage} changed {int(changed.sum())} entries (marked *): the two diagonals and the "
                "two off-diagonals that line stamped. This is the low-rank update behind LODFs in section E."
            )
        return mo.vstack(
            [
                mo.hstack([ybus_part, ybus_charging, ybus_outage], justify="start", gap=2),
                mo.hstack([show_chart(heat, 400), show_chart(bars, 400)], widths=[0.58, 0.42]),
                stat_row(
                    [
                        (f"{nnz} of {n_bus**2}", "nonzero entries"),
                        (f"{100 * nnz / n_bus**2:.0f}%", "density"),
                        (f"{rank}", "rank"),
                        (f"{in_service.height}", "lines in service"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**stamp**: one branch's contribution to $\mathbf{Y}$ &ensp;|&ensp; **G, B**: conductance and "
                    r"susceptance parts &ensp;|&ensp; **structural zero**: no line between two buses &ensp;|&ensp; "
                    r"**density**: share of nonzero entries"
                ),
            ]
        )

    ybus_view(ybus_part.value, ybus_charging.value, ybus_outage.value)
    return


@app.cell(hide_code=True)
def _(n_bus, n_line):
    mo.md(rf"""
    **Sparsity at scale.** The Y-bus has $n + 2L$ nonzeros: one diagonal per bus and two off-diagonals per
    line. Here that is ${n_bus} + 2 \cdot {n_line} = {n_bus + 2 * n_line}$ of ${n_bus**2}$. Transmission buses
    connect to a handful of neighbors whatever the system size, so $L$ grows roughly in proportion to $n$
    and the density falls like $1/n$. For example, a 10,000-bus network with 1.3 lines per bus would have
    density $(1 + 2 \cdot 1.3)/10{{,}}000 = {100 * (1 + 2.6) / 10_000:.3f}\%$. Power flow codes store $\mathbf{{Y}}$ in sparse
    format and factor it with sparse LU, which is what makes 10,000-bus cases tractable. Inverses such as
    $\mathbf{{B}}^{{-1}}$ are dense, which is why PTDF matrices are expensive to store for large systems.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. The AC power flow equations

    Loads and generators are specified in MW and Mvar, not in amperes, so the linear system
    $\mathbf{I} = \mathbf{Y}\mathbf{V}$ is not yet usable. The complex power injected at bus $i$ is
    $S_i = V_i I_i^*$ (week 2). Substituting $I_i = \sum_k Y_{ik} V_k$:

    $$S_i = P_i + jQ_i = V_i \Big(\sum_{k} Y_{ik} V_k\Big)^{*}, \qquad\text{or in vector form}\qquad
    \mathbf{S} = \mathbf{V} \odot (\mathbf{Y}\mathbf{V})^{*}.$$

    Now write each voltage in polar form, $V_i = |V_i| e^{j\theta_i}$, and each admittance in rectangular
    form, $Y_{ik} = G_{ik} + jB_{ik}$. With $\theta_{ik} = \theta_i - \theta_k$:

    $$S_i = \sum_k |V_i||V_k| e^{j\theta_{ik}} (G_{ik} - jB_{ik})
         = \sum_k |V_i||V_k| (\cos\theta_{ik} + j\sin\theta_{ik})(G_{ik} - jB_{ik}).$$

    Multiply out and collect the real and imaginary parts:

    $$\boxed{P_i = \sum_{k=1}^{n} |V_i||V_k|\left(G_{ik}\cos\theta_{ik} + B_{ik}\sin\theta_{ik}\right)}
    \qquad
    \boxed{Q_i = \sum_{k=1}^{n} |V_i||V_k|\left(G_{ik}\sin\theta_{ik} - B_{ik}\cos\theta_{ik}\right)}$$

    These $2n$ real equations are **nonlinear** in the unknowns: products of magnitudes and sines and
    cosines of angle differences. Only angle **differences** appear, so adding a constant to every angle
    changes nothing; one angle must be fixed by convention. Week 8 solves them with Newton-Raphson. Here,
    the course reference solver supplies the operating point and the loops below evaluate the boxed
    formulas term by term to confirm they reproduce $\mathbf{V} \odot (\mathbf{Y}\mathbf{V})^*$.
    """)
    return


@app.cell
def _():
    def power_injections_trig(Y: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the polar power flow equations with explicit loops.

        Args:
            Y: Bus admittance matrix.
            V: Complex bus voltages in per unit.

        Returns:
            (P, Q): real and reactive power injected at each bus, per unit.
        """
        n = len(V)
        vm, va = np.abs(V), np.angle(V)
        G, B = Y.real, Y.imag
        P, Q = np.zeros(n), np.zeros(n)
        for i in range(n):
            for k in range(n):
                th = va[i] - va[k]
                P[i] += vm[i] * vm[k] * (G[i, k] * np.cos(th) + B[i, k] * np.sin(th))
                Q[i] += vm[i] * vm[k] * (G[i, k] * np.sin(th) - B[i, k] * np.cos(th))
        return P, Q

    return (power_injections_trig,)


@app.cell
def _(S_spec, base_mva, bus_type, case, power_injections_trig, ybus):
    ac_base = newton_raphson(ybus, S_spec, cases.flat_start(case), bus_type)
    _P, _Q = power_injections_trig(ybus, ac_base.V)
    _S_vec = ac_base.V * np.conj(ybus @ ac_base.V)
    _err = max(np.max(np.abs(_P - _S_vec.real)), np.max(np.abs(_Q - _S_vec.imag)))
    ac_losses_mw = float(_P.sum() * base_mva)
    mo.vstack(
        [
            pl.DataFrame(
                {
                    "bus": case.buses["bus"],
                    "type": bus_type,
                    "|V| (pu)": ac_base.vm.round(4),
                    "angle (deg)": ac_base.va_deg.round(3),
                    "P (MW)": (_P * base_mva).round(2),
                    "Q (Mvar)": (_Q * base_mva).round(2),
                    "P specified (MW)": (S_spec.real * base_mva).round(2),
                    "Q specified (Mvar)": (S_spec.imag * base_mva).round(2),
                }
            ),
            mo.callout(
                mo.md(
                    f"Trig loops vs. $\\mathbf{{V}} \\odot (\\mathbf{{Y}}\\mathbf{{V}})^*$: max difference {_err:.1e} pu. "
                    f"The solver converged in {ac_base.iterations} iterations. The specified columns match at the PQ "
                    "buses (P and Q) and the PV bus (P only); the other entries were unknowns the solver found."
                ),
                kind="success" if _err < 1e-10 else "danger",
            ),
        ]
    )
    return ac_base, ac_losses_mw


@app.cell(hide_code=True)
def _(ac_base, ac_losses_mw, base_mva, bus_type, case, ybus):
    _n_pv = bus_type.count("pv")
    _n_pq = bus_type.count("pq")
    _p_slack = (ac_base.V * np.conj(ybus @ ac_base.V))[0].real
    _load = float(case.buses["pd_mw"].sum())
    _gen3 = float(case.buses["pg_mw"].sum())
    mo.md(rf"""
    ### Bus types: what is known and what is solved for

    Each bus has four quantities, $P$, $Q$, $|V|$ and $\theta$, and two equations. Two of the four are
    specified and two are solved for:

    | Type | Typical equipment | Specified | Unknown | In this case |
    |:---|:---|:---|:---|:---|
    | Slack (reference) | Large generator or interconnection | $\lvert V\rvert$, $\theta = 0$ | $P$, $Q$ | bus 1 |
    | PV | Generator with voltage regulator | $P$, $\lvert V\rvert$ | $Q$, $\theta$ | {_n_pv} bus (bus 3) |
    | PQ | Load, or generator at fixed output | $P$, $Q$ | $\lvert V\rvert$, $\theta$ | {_n_pq} buses |

    The unknowns that need an iterative solve are the angles at all non-slack buses and the magnitudes at
    PQ buses: $(n-1) + n_{{PQ}} = {len(bus_type) - 1} + {_n_pq} = {len(bus_type) - 1 + _n_pq}$ for this case, matched by
    the same number of equations ($P$ at every non-slack bus, $Q$ at every PQ bus). Once those are known,
    the slack $P, Q$ and the PV-bus $Q$ follow by evaluating the formulas.

    **Why a slack bus is needed.** Two separate reasons:

    1. **Losses are not known in advance.** Total generation must equal total load plus $I^2R$ losses, and
       the losses depend on the flows, which depend on the solution. Here the loads total
       {_load:.0f} MW, bus 3 produces {_gen3:.0f} MW, and the slack supplies
       {_p_slack * base_mva:.2f} MW; the extra {ac_losses_mw:.2f} MW is the line losses, found only after solving.
       Someone has to be free to pick them up, and that is the slack.
    2. **Angle reference.** Only angle differences appear in the equations, so one angle is fixed at 0 to
       make the solution unique. This is the same reason the Y-bus without shunts (section A) is singular.

    The two roles can be separated: market models often use a distributed slack (losses shared by many
    units) while still fixing one bus angle. Section G shows how the reference choice moves the energy
    component of the LMP without moving any LMP.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. DC power flow, derived step by step

    Start from the flow on a single line from bus $i$ to bus $j$ with series admittance
    $y = g + jb_s = 1/(r + jx)$ and no shunt charging. The current is $y(V_i - V_j)$, so
    $S_{ij} = V_i\,[y(V_i - V_j)]^*$, whose real part is

    $$P_{ij} = g|V_i|^2 - |V_i||V_j|\left(g\cos\theta_{ij} + b_s\sin\theta_{ij}\right).$$

    Now apply three approximations, each justified for high-voltage transmission:

    1. **$R \ll X$.** Lines have $X/R$ between about 5 and 15 (here $0.49/0.05 \approx 9.8$). Setting $r = 0$
       gives $g = 0$ and $b_s = -1/x$ (week 1, section D). Then $P_{ij} = |V_i||V_j|\sin\theta_{ij}/x$.
       This also sets losses to zero.
    2. **$|V| \approx 1$ pu everywhere.** Voltages are held within a few percent of nominal, so
       $P_{ij} \approx \sin\theta_{ij}/x$. Reactive power and voltage magnitudes drop out of the model.
    3. **Small angle differences.** Across a line, $|\theta_{ij}|$ is usually below 10 to 15 degrees, so
       $\sin\theta_{ij} \approx \theta_{ij}$ in radians (the error at 10° is 0.5%).

    The result is linear:

    $$\boxed{P_{ij} = \frac{\theta_i - \theta_j}{x_{ij}}}$$

    Summing the flows leaving each bus gives the nodal balance, $P_i = \sum_j (\theta_i - \theta_j)/x_{ij}$, which
    stamps exactly like a conductance matrix with $1/x$ in place of $1/R$:

    $$\mathbf{P} = \mathbf{B}'\boldsymbol\theta, \qquad
    B'_{ii} = \sum_{j} \frac{1}{x_{ij}}, \qquad B'_{ij} = -\frac{1}{x_{ij}}.$$

    In matrix form with the branch-bus incidence matrix $\mathbf{K}$ ($+1$ at the from bus, $-1$ at the to
    bus) and $\mathbf{D} = \operatorname{diag}(1/x_\ell)$: line flows are $\mathbf{f} = \mathbf{D}\mathbf{K}\boldsymbol\theta$
    and $\mathbf{B}' = \mathbf{K}^\top\mathbf{D}\mathbf{K}$.

    $\mathbf{B}'$ has zero row sums, so it is singular (rank $n-1$). Fix the slack angle at 0, delete its row
    and column, and solve the reduced $(n-1)\times(n-1)$ system for the other angles. The slack row is the
    one equation you drop: its injection is whatever balances the rest, and with zero losses that is minus
    the sum of the others.

    Sign note: $\mathbf{B}'$ is approximately $-\operatorname{Im}\mathbf{Y}$ without charging. MATPOWER and
    `powersys.dc_matrices` use $\mathbf{B}'$ with positive diagonals, which is the convention below.
    """)
    return


@app.cell
def _():
    def stamp_bprime(n_bus: int, branches: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Build the DC power flow matrices by stamping 1/x.

        Args:
            n_bus: Number of buses.
            branches: Line table with 0-based from_bus, to_bus and per-unit x.

        Returns:
            (Bprime, Bf): Bprime maps bus angles to injections, Bf maps bus angles to line flows.
        """
        Bp = np.zeros((n_bus, n_bus))
        Bf = np.zeros((branches.height, n_bus))
        for row, br in enumerate(branches.iter_rows(named=True)):
            k, m, b = br["from_bus"], br["to_bus"], 1.0 / br["x"]
            Bp[k, k] += b
            Bp[m, m] += b
            Bp[k, m] -= b
            Bp[m, k] -= b
            Bf[row, k], Bf[row, m] = b, -b
        return Bp, Bf

    return (stamp_bprime,)


@app.cell
def _(S_spec, ac_base, base_mva, branches, bus_labels, n_bus, stamp_bprime, ybus):
    Bprime, Bf_line = stamp_bprime(n_bus, branches)
    _keep = np.arange(1, n_bus)  # slack is bus 1 (index 0)
    theta_dc = np.zeros(n_bus)
    theta_dc[_keep] = np.linalg.solve(Bprime[np.ix_(_keep, _keep)], S_spec.real[_keep])
    flow_dc_mw = Bf_line @ theta_dc * base_mva
    _theta_ref, _f_ref = dc_power_flow(n_bus, branches, S_spec.real, slack=0)
    _err = max(np.max(np.abs(theta_dc - _theta_ref)), np.max(np.abs(flow_dc_mw / base_mva - _f_ref)))
    _ref_B, _ = dc_matrices(n_bus, branches)
    _ybus_series = build_ybus(n_bus, branches.with_columns(pl.lit(0.0).alias("b")))
    _gap = float(np.max(np.abs(Bprime + _ybus_series.imag)))
    mo.vstack(
        [
            mo.md("**Reduced $\\mathbf{B}'$ (slack row and column removed), per unit**"),
            pl.DataFrame({"": bus_labels[1:]} | {bus_labels[c]: Bprime[1:, c].round(3) for c in range(1, n_bus)}),
            pl.DataFrame(
                {
                    "bus": bus_labels,
                    "DC angle (deg)": np.rad2deg(theta_dc).round(3),
                    "AC angle (deg)": ac_base.va_deg.round(3),
                }
            ),
            mo.callout(
                mo.md(
                    f"Hand-stamped DC solution vs. `dc_power_flow`: max difference {_err:.1e}; "
                    f"`dc_matrices` agrees to {np.max(np.abs(_ref_B - Bprime)):.1e}. "
                    f"$\\mathbf{{B}}'$ differs from $-\\operatorname{{Im}}\\mathbf{{Y}}$ (series part) by up to {_gap:.3f} pu "
                    "because the Y-bus uses $x/(r^2 + x^2)$ where DC uses $1/x$. DC angles are within "
                    f"{np.max(np.abs(np.rad2deg(theta_dc) - ac_base.va_deg)):.2f} degrees of the AC solution."
                ),
                kind="success" if _err < 1e-12 else "danger",
            ),
        ]
    )
    return Bf_line, Bprime, flow_dc_mw, theta_dc


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. DC vs. AC on the five-bus case

    The DC model keeps real power and angles and drops resistance, voltage magnitude and reactive power.
    The view below runs both models at once. Scale the loads to stress the network and scale the line
    resistance to break the $R \ll X$ assumption, then watch where the two disagree.
    """)
    return


@app.cell
def _():
    dcac_load = mo.ui.slider(0.4, 1.8, step=0.05, value=1.0, label="Load scale (P and Q)", show_value=True)
    dcac_rmult = mo.ui.slider(0.0, 5.0, step=0.25, value=1.0, label="Resistance multiplier", show_value=True)
    return dcac_load, dcac_rmult


@app.cell(hide_code=True)
def _(base_mva, branches, bus_type, case, dcac_load, dcac_rmult, line_names, n_bus):
    def dc_ac_view(load_scale: float, r_mult: float) -> mo.Html:
        """Compare AC and DC line flows with scaled loads and scaled resistance.

        Args:
            load_scale: Multiplier on every load's P and Q (bus 3 generation stays at 200 MW).
            r_mult: Multiplier on every line resistance.

        Returns:
            The view with controls, charts, tiles and narrative.
        """
        B = case.buses
        pd_mw = B["pd_mw"].to_numpy() * load_scale
        qd = B["qd_mvar"].to_numpy() * load_scale
        S = (B["pg_mw"].to_numpy() - pd_mw - 1j * qd) / base_mva
        brs = branches.with_columns(pl.col("r") * r_mult)
        Y = build_ybus(n_bus, brs)
        ac = newton_raphson(Y, S, cases.flat_start(case), bus_type)
        theta, f_dc = dc_power_flow(n_bus, brs, S.real)
        f_dc = f_dc * base_mva
        if not ac.converged:
            return mo.vstack(
                [
                    mo.hstack([dcac_load, dcac_rmult], justify="start", gap=2),
                    mo.callout(
                        mo.md(
                            f"The AC power flow did not converge at load scale {load_scale:.2f}: the network cannot "
                            "deliver this much power at acceptable voltages (week 8 covers this voltage-collapse limit). "
                            "The DC model still returns an answer, because it has no voltage magnitudes to collapse."
                        ),
                        kind="warn",
                    ),
                ]
            )
        fl = branch_flows(brs, ac.V, base_mva)
        p_ac = fl["p_from"].to_numpy()
        err = f_dc - p_ac
        losses = float(fl["p_loss"].sum())
        q_series = float(np.sum(np.abs(ac.V[fl["from_bus"].to_numpy()] - ac.V[fl["to_bus"].to_numpy()]) ** 2
                                * brs["x"].to_numpy() / (brs["r"].to_numpy() ** 2 + brs["x"].to_numpy() ** 2))) * base_mva
        q_charging = float(np.sum(brs["b"].to_numpy() / 2 * (np.abs(ac.V[fl["from_bus"].to_numpy()]) ** 2
                                                              + np.abs(ac.V[fl["to_bus"].to_numpy()]) ** 2))) * base_mva
        slack_ac = float((ac.V * np.conj(Y @ ac.V))[0].real * base_mva)
        slack_dc = float(pd_mw.sum() - B["pg_mw"].sum())

        fig = make_subplots(1, 2, column_widths=[0.62, 0.38],
                            subplot_titles=("Real power at the from end (MW)", "DC minus AC (MW)"))
        fig.add_bar(x=line_names, y=p_ac, name="AC", marker_color=PALETTE[0], row=1, col=1)
        fig.add_bar(x=line_names, y=f_dc, name="DC", marker_color=PALETTE[4], row=1, col=1)
        fig.add_bar(x=line_names, y=err, name="error", marker_color=PALETTE[1], showlegend=False, row=1, col=2)
        fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))

        table = pl.DataFrame(
            {
                "line": line_names,
                "AC P from (MW)": p_ac.round(2),
                "AC P to (MW)": fl["p_to"].to_numpy().round(2),
                "DC flow (MW)": f_dc.round(2),
                "DC - AC (MW)": err.round(2),
                "AC loss (MW)": fl["p_loss"].to_numpy().round(3),
                "AC Q from (Mvar)": fl["q_from"].to_numpy().round(2),
            }
        )
        worst = int(np.argmax(np.abs(err)))
        story = (
            f"The AC slack supplies {slack_ac:.1f} MW and the DC slack {slack_dc:.1f} MW. The {slack_ac - slack_dc:.2f} MW "
            f"difference is the AC losses ({losses:.2f} MW): the DC model has no resistance, so the extra generation "
            "needed to cover $I^2R$ never appears and every MW injected arrives. Losses also make each line's AC flow "
            "differ between its two ends (compare the P from and P to columns). "
            f"The largest flow error is on {line_names[worst]}: {err[worst]:+.1f} MW. "
            f"Reactive power is absent from DC altogether: in the AC solution the line series reactances absorb "
            f"{q_series:.1f} Mvar ($I^2X$) while the line charging supplies {q_charging:.1f} Mvar ($bV^2/2$ at each end), "
            "and the voltage magnitudes that result range from "
            f"{ac.vm.min():.3f} to {ac.vm.max():.3f} pu rather than the assumed 1.0."
        )
        if r_mult >= 3:
            story += (
                f" With resistance at {r_mult:.2f} times nominal, X/R is about "
                f"{float(np.mean(brs['x'] / brs['r'])):.1f}, and the losses the "
                "DC model ignores grow accordingly."
            )
        return mo.vstack(
            [
                mo.hstack([dcac_load, dcac_rmult], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{losses:.2f} MW", "AC losses"),
                        (f"{np.max(np.abs(err)):.2f} MW", "max |DC - AC|"),
                        (f"{100 * np.max(np.abs(err)) / np.max(np.abs(p_ac)):.1f}%", "of largest AC flow"),
                        (f"{np.max(np.abs(np.rad2deg(theta) - ac.va_deg)):.2f}°", "max angle error"),
                        (f"{ac.iterations}", "NR iterations"),
                    ]
                ),
                mo.md(story),
                table,
                terms(
                    r"**from end / to end**: the two terminals of a line; AC flows differ by the loss &ensp;|&ensp; "
                    r"**line charging**: reactive power produced by the shunt capacitance &ensp;|&ensp; "
                    r"**$I^2X$**: reactive power absorbed by the series reactance"
                ),
            ]
        )

    dc_ac_view(dcac_load.value, dcac_rmult.value)
    return


@app.cell(hide_code=True)
def _(ac_base, base_mva, branches, flow_dc_mw):
    _p_ac = branch_flows(branches, ac_base.V, base_mva)["p_from"].to_numpy()
    mo.md(rf"""
    **What to take away.** At nominal load the DC flows are within {np.max(np.abs(flow_dc_mw - _p_ac)):.1f} MW of
    the AC from-end flows on this network. That is {100 * np.max(np.abs(flow_dc_mw - _p_ac)) / np.max(np.abs(_p_ac)):.1f}% of the largest flow, the kind of
    error market engines accept in exchange for a linear model. The errors are systematic: DC has no losses, so it understates the slack's output, and it is blind to voltage problems. Market engines add back a loss approximation through loss sensitivity factors
    (the loss component of the LMP) and check voltages with separate AC studies.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Power transfer distribution factors (shift factors)

    Because DC power flow is linear, the flow on every line is a fixed linear combination of the bus
    injections. With reference bus $r$, define the reduced inverse

    $$\mathbf{X}_r = \begin{bmatrix} (\mathbf{B}'_{\text{red}})^{-1} & \\ & 0 \end{bmatrix}
    \quad(\text{zero row and column at } r), \qquad
    \boxed{\mathbf{H}_r = \mathbf{B}_f\,\mathbf{X}_r = \mathbf{D}\mathbf{K}\,\mathbf{X}_r}.$$

    Entry $H_{\ell k}$ is the MW change on line $\ell$ when 1 MW is injected at bus $k$ and withdrawn at
    the reference. Line flows are then $\mathbf{f} = \mathbf{H}_r\,\mathbf{P}$ for any balanced injection
    vector $\mathbf{P}$. This is the shift factor matrix you see in market software.

    Three facts to confirm below:

    - **Constant for a fixed topology.** $\mathbf{H}$ depends only on the reactances and the connectivity,
      not on the operating point, so it is computed once per topology.
    - **The reference matters for columns, not for flows.** Changing the reference from bus $r$ to bus $s$
      subtracts column $s$ from every column: $\mathbf{H}_s = \mathbf{H}_r - \mathbf{H}_r\mathbf{e}_s\mathbf{1}^\top$.
      A **transfer** PTDF from bus $a$ to bus $b$, $H_{\ell a} - H_{\ell b}$, is the same for every reference,
      and so is every flow computed from a balanced injection vector.
    - **They change when the network changes:** an outage (LODFs) or a reactance change (series
      compensation, a reconductored line) gives a new $\mathbf{H}$.
    """)
    return


@app.cell
def _(S_spec, base_mva, branches, flow_dc_mw, line_names, n_bus):
    ptdf_bus1 = ptdf_matrix(n_bus, branches, slack=0)
    _f_ptdf = ptdf_bus1 @ S_spec.real * base_mva
    mo.vstack(
        [
            mo.md("**PTDF matrix, reference bus 1** (rows: lines; columns: injection bus)"),
            pl.DataFrame({"line": line_names} | {f"bus {k + 1}": ptdf_bus1[:, k].round(4) for k in range(n_bus)}),
            mo.callout(
                mo.md(
                    f"$\\mathbf{{H}}\\mathbf{{P}}$ vs. the DC power flow of section C: max difference "
                    f"{np.max(np.abs(_f_ptdf - flow_dc_mw)):.1e} MW. Column 1 is zero because an injection at the "
                    "reference is withdrawn at the same bus."
                ),
                kind="success" if np.allclose(_f_ptdf, flow_dc_mw) else "danger",
            ),
        ]
    )
    return (ptdf_bus1,)


@app.cell
def _(bus_labels):
    ptdf_ref = mo.ui.dropdown({b: i for i, b in enumerate(bus_labels)}, value="bus 1", label="Reference bus")
    ptdf_g3 = mo.ui.slider(0, 400, step=10, value=200, label="Generation at bus 3 (MW)", show_value=True)
    ptdf_d2 = mo.ui.slider(0, 400, step=10, value=250, label="Load at bus 2 (MW)", show_value=True)
    ptdf_d4 = mo.ui.slider(0, 300, step=10, value=150, label="Load at bus 4 (MW)", show_value=True)
    ptdf_d5 = mo.ui.slider(0, 300, step=10, value=120, label="Load at bus 5 (MW)", show_value=True)
    return ptdf_d2, ptdf_d4, ptdf_d5, ptdf_g3, ptdf_ref


@app.cell(hide_code=True)
def _(
    branches,
    bus_labels,
    case,
    line_names,
    n_bus,
    ptdf_bus1,
    ptdf_d2,
    ptdf_d4,
    ptdf_d5,
    ptdf_g3,
    ptdf_ref,
    ratings_mw,
):
    def ptdf_view(ref: int, g3: float, d2: float, d4: float, d5: float) -> mo.Html:
        """Show the PTDF matrix for a reference bus and the flows it gives for the chosen injections.

        Args:
            ref: 0-based index of the reference bus.
            g3: Generation at bus 3 in MW.
            d2: Load at bus 2 in MW.
            d4: Load at bus 4 in MW.
            d5: Load at bus 5 in MW.

        Returns:
            The view with controls, charts, tiles and narrative.
        """
        H = ptdf_matrix(n_bus, branches, slack=ref)
        g1 = d2 + d4 + d5 - g3  # bus 1 generation balances the system (lossless)
        P = np.array([g1, -d2, g3, -d4, -d5])
        flows = H @ P
        flows_bus1 = ptdf_bus1 @ P
        heat = go.Figure(
            go.Heatmap(
                z=H, x=bus_labels, y=line_names, text=np.round(H, 3), texttemplate="%{text}",
                colorscale="RdBu", zmid=0, zmin=-1, zmax=1, colorbar=dict(title="MW/MW"),
                hovertemplate="line %{y}, inject at %{x}: %{z:.4f}<extra></extra>",
            )
        )
        heat.update_yaxes(autorange="reversed")
        heat.update_layout(title=f"PTDF matrix, reference {bus_labels[ref]}", margin=dict(t=50))
        diagram = network_diagram(
            case.buses, case.lines, flows_mw=flows, ratings_mw=ratings_mw,
            bus_values=P, bus_value_label="P = ", title="DC flows f = H P (MW)", height=420,
        )
        i34 = line_names.index("L34")
        transfer = H[i34, 2] - H[i34, 3]
        transfer_bus1 = ptdf_bus1[i34, 2] - ptdf_bus1[i34, 3]
        story = (
            f"Bus 1 generation balances the system at {g1:.0f} MW"
            + (" (negative: bus 1 is absorbing power)" if g1 < 0 else "")
            + f". With {bus_labels[ref]} as reference its column is all zeros"
            + (
                ". Pick another reference bus to see every column shift."
                if ref == 0
                else f", and every other column equals the bus 1 reference column minus the bus 1 reference column for "
                f"{bus_labels[ref]}. Despite the different matrix, the flows are identical: max difference from the bus 1 "
                f"reference is {np.max(np.abs(flows - flows_bus1)):.1e} MW, because $\\mathbf{{P}}$ sums to zero."
            )
            + f" The transfer PTDF on L34 for 1 MW from bus 3 to bus 4 is {transfer:.4f} here and "
            f"{transfer_bus1:.4f} with the bus 1 reference. "
            f"L34 carries {flows[i34]:.0f} MW, {100 * abs(flows[i34]) / ratings_mw[i34]:.0f}% of its {ratings_mw[i34]:.0f} MVA rating."
        )
        return mo.vstack(
            [
                mo.hstack([ptdf_ref, ptdf_g3], justify="start", gap=2),
                mo.hstack([ptdf_d2, ptdf_d4, ptdf_d5], justify="start", wrap=True),
                mo.hstack([show_chart(heat, 420), show_chart(diagram, 420)], widths=[0.45, 0.55]),
                stat_row(
                    [
                        (f"{g1:.0f} MW", "bus 1 generation"),
                        (f"{transfer:.4f}", "L34 PTDF, bus 3 to bus 4"),
                        (f"{np.max(np.abs(flows) / ratings_mw) * 100:.0f}%", "highest line loading"),
                        (f"{np.max(np.abs(flows - flows_bus1)):.1e}", "flow change vs. bus 1 ref (MW)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**PTDF / shift factor** $H_{\ell k}$: MW on line $\ell$ per MW injected at $k$ and withdrawn at the "
                    r"reference &ensp;|&ensp; **transfer PTDF**: $H_{\ell a} - H_{\ell b}$, independent of the reference "
                    r"&ensp;|&ensp; line color: gray below 70% loading, orange 70 to 100%, vermillion above"
                ),
            ]
        )

    ptdf_view(ptdf_ref.value, ptdf_g3.value, ptdf_d2.value, ptdf_d4.value, ptdf_d5.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Line outage distribution factors

    When line $k$ trips, its pre-outage flow $f_k$ has to go somewhere. In the DC model the redistribution is
    linear and can be computed from the PTDFs without re-solving. Let $\phi_{\ell k} = H_{\ell a} - H_{\ell b}$ be
    the transfer PTDF on line $\ell$ for a transfer between the two ends $a$, $b$ of line $k$. Then

    $$\text{LODF}_{\ell k} = \frac{\phi_{\ell k}}{1 - \phi_{kk}}, \qquad
    f_\ell^{\text{post}} = f_\ell + \text{LODF}_{\ell k}\, f_k .$$

    The idea: model the outage as an injection at $a$ and withdrawal at $b$ just large enough to cancel the flow on
    line $k$; the denominator accounts for the share of that injection that would itself flow on $k$. If
    $\phi_{kk} = 1$ the line is the only path between its ends and its outage islands the network. Contingency
    analysis in market software (SCED with $N-1$ constraints) uses exactly these factors.
    """)
    return


@app.cell
def _(branches, line_names, n_bus):
    lodf = lodf_matrix(n_bus, branches)
    mo.vstack(
        [
            mo.md("**LODF matrix** (row: monitored line; column: outaged line; diagonal is -1 by convention)"),
            pl.DataFrame({"monitored": line_names} | {f"out {k}": lodf[:, i].round(4) for i, k in enumerate(line_names)}),
        ]
    )
    return (lodf,)


@app.cell
def _(line_names):
    lodf_out = mo.ui.dropdown(line_names, value="L25", label="Line outage")
    return (lodf_out,)


@app.cell(hide_code=True)
def _(S_spec, base_mva, branches, case, flow_dc_mw, line_names, lodf, lodf_out, n_bus, ratings_mw):
    def lodf_view(outage: str) -> mo.Html:
        """Compare LODF-predicted post-outage flows with a re-solved DC power flow.

        Args:
            outage: Name of the line taken out of service.

        Returns:
            The view with controls, charts, tiles and narrative.
        """
        k = line_names.index(outage)
        predicted = flow_dc_mw + lodf[:, k] * flow_dc_mw[k]
        keep = [i for i in range(len(line_names)) if i != k]
        _, f_post = dc_power_flow(n_bus, branches.filter(pl.col("line") != outage), S_spec.real)
        recomputed = np.full(len(line_names), 0.0)
        recomputed[keep] = f_post * base_mva
        gap = float(np.max(np.abs(predicted[keep] - recomputed[keep])))
        others = np.array(keep)
        top = others[np.argmax(np.abs(lodf[others, k]))]

        bars = go.Figure()
        bars.add_bar(x=line_names, y=flow_dc_mw, name="pre-outage", marker_color="lightgray")
        bars.add_bar(x=line_names, y=predicted, name="LODF prediction", marker_color=PALETTE[0])
        bars.add_scatter(x=line_names, y=recomputed, mode="markers", name="re-solved DC",
                         marker=dict(color=PALETTE[1], size=12, symbol="diamond"))
        bars.update_yaxes(title="Flow at from end (MW)")
        bars.update_layout(barmode="group", title=f"Flows with {outage} out of service", margin=dict(t=50),
                           legend=dict(orientation="h", y=1.12, x=0))
        diagram = network_diagram(
            case.buses, case.lines.filter(pl.col("line") != outage),
            flows_mw=recomputed[keep], ratings_mw=ratings_mw[keep],
            title=f"Post-outage DC flows ({outage} removed)", height=400,
        )
        story = (
            f"Before the outage {outage} carried {flow_dc_mw[k]:.1f} MW. After it trips, the largest change is on "
            f"{line_names[top]}, whose LODF is {lodf[top, k]:+.3f}: it changes by {lodf[top, k] * flow_dc_mw[k]:+.1f} MW. "
            f"The LODF prediction matches the re-solved DC power flow to {gap:.1e} MW, so in DC the prediction is exact, "
            "not an approximation. Only the reactance-weighted topology enters, so the same LODF column applies to any "
            "dispatch."
        )
        return mo.vstack(
            [
                lodf_out,
                mo.hstack([show_chart(bars, 400), show_chart(diagram, 400)], widths="equal"),
                stat_row(
                    [
                        (f"{flow_dc_mw[k]:.1f} MW", f"pre-outage flow on {outage}"),
                        (f"{line_names[top]}: {lodf[top, k]:+.3f}", "largest LODF"),
                        (f"{gap:.1e} MW", "prediction error"),
                        (f"{100 * np.max(np.abs(recomputed[keep]) / ratings_mw[keep]):.0f}%", "highest post-outage loading"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**LODF** $\text{LODF}_{\ell k}$: share of line $k$'s pre-outage flow that moves onto line $\ell$ "
                    r"&ensp;|&ensp; **N-1**: the system must stay within limits after any single outage &ensp;|&ensp; "
                    r"**islanding**: an outage that splits the network"
                ),
            ]
        )

    lodf_view(lodf_out.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Reactance changes

    PTDFs depend on every reactance. Series capacitors (which cancel part of a line's inductive reactance),
    reconductoring, and phase-shifting transformers (week 9) all change $\mathbf{H}$. Lower reactance on a
    line attracts flow to it, at the expense of the parallel paths. Pick a line and scale its reactance;
    a multiplier of 0.6 corresponds to 40% series compensation.
    """)
    return


@app.cell
def _(line_names):
    react_line = mo.ui.dropdown(line_names, value="L15", label="Line")
    react_mult = mo.ui.slider(0.3, 2.0, step=0.05, value=0.6, label="Reactance multiplier", show_value=True)
    return react_line, react_mult


@app.cell(hide_code=True)
def _(
    S_spec,
    base_mva,
    branches,
    bus_labels,
    flow_dc_mw,
    line_names,
    n_bus,
    ptdf_bus1,
    react_line,
    react_mult,
):
    def reactance_view(line: str, mult: float) -> mo.Html:
        """Show how scaling one line's reactance changes the PTDFs and the DC flows.

        Args:
            line: Name of the line whose reactance is scaled.
            mult: Reactance multiplier.

        Returns:
            The view with controls, charts, tiles and narrative.
        """
        k = line_names.index(line)
        brs = branches.with_columns(
            pl.when(pl.col("line") == line).then(pl.col("x") * mult).otherwise(pl.col("x")).alias("x")
        )
        H_new = ptdf_matrix(n_bus, brs, slack=0)
        dH = H_new - ptdf_bus1
        f_new = H_new @ S_spec.real * base_mva
        fig = make_subplots(1, 2, column_widths=[0.45, 0.55],
                            subplot_titles=("Change in PTDF (reference bus 1)", "DC flows (MW)"))
        fig.add_heatmap(z=dH, x=bus_labels, y=line_names, text=np.round(dH, 3), texttemplate="%{text}",
                        colorscale="RdBu", zmid=0, showscale=False, row=1, col=1)
        fig.update_yaxes(autorange="reversed", row=1, col=1)
        fig.add_bar(x=line_names, y=flow_dc_mw, name="original x", marker_color="lightgray", row=1, col=2)
        fig.add_bar(x=line_names, y=f_new, name=f"x scaled by {mult:.2f} on {line}", marker_color=PALETTE[0], row=1, col=2)
        fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.15, x=0.45))
        story = (
            f"Scaling the reactance of {line} by {mult:.2f} moves its flow from {flow_dc_mw[k]:.1f} MW to {f_new[k]:.1f} MW. "
            f"The largest PTDF change is {np.max(np.abs(dH)):.3f} MW/MW. "
            + (
                "A lower reactance makes the line a lower-impedance path, so it attracts a larger share of every transfer, "
                "and parallel lines are relieved. This is how series compensation is used to manage congestion."
                if mult < 1
                else "A higher reactance pushes flow onto the parallel paths."
                if mult > 1
                else "At 1.00 nothing changes."
            )
            + " In market terms: a shift factor table is valid only for the topology and impedances it was computed with."
        )
        return mo.vstack(
            [
                mo.hstack([react_line, react_mult], justify="start", gap=2),
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{flow_dc_mw[k]:.1f} MW", f"{line} flow before"),
                        (f"{f_new[k]:.1f} MW", f"{line} flow after"),
                        (f"{np.max(np.abs(dH)):.3f}", "max |change in PTDF|"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**series compensation**: a capacitor in series with a line, cancelling part of its reactance "
                    r"&ensp;|&ensp; **percent compensation**: $100\,(1 - x_\text{new}/x)$"
                ),
            ]
        )

    reactance_view(react_line.value, react_mult.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Linear OPF formulations and the cycle basis

    A DC OPF minimizes generation cost $\mathbf{c}^\top\mathbf{g}$ subject to generator limits, line limits
    $|\mathbf{f}| \le \bar{\mathbf{f}}$, and the DC network equations. The network equations can be written
    three equivalent ways. Let $\mathbf{A}$ map generators to buses, $\mathbf{d}$ be loads and $\mathbf{K}$
    the branch-bus incidence matrix (so $\mathbf{K}^\top\mathbf{f}$ is the net flow out of each bus).

    | Formulation | Variables | Network constraints |
    |:---|:---|:---|
    | **Angle-based** | $\mathbf{g}$, $\boldsymbol\theta$ | $\mathbf{A}\mathbf{g} - \mathbf{d} = \mathbf{B}'\boldsymbol\theta$, $\ \mathbf{f} = \mathbf{B}_f\boldsymbol\theta$, $\ \theta_r = 0$ |
    | **PTDF-based** | $\mathbf{g}$ | $\mathbf{1}^\top(\mathbf{A}\mathbf{g} - \mathbf{d}) = 0$, $\ \mathbf{f} = \mathbf{H}(\mathbf{A}\mathbf{g} - \mathbf{d})$ |
    | **Cycle-based** | $\mathbf{g}$, $\mathbf{f}$ | KCL: $\mathbf{A}\mathbf{g} - \mathbf{d} = \mathbf{K}^\top\mathbf{f}$; KVL: $\mathbf{C}^\top \operatorname{diag}(\mathbf{x})\,\mathbf{f} = \mathbf{0}$ |

    The **cycle-based** form drops angles. KCL says flows balance at each bus. KVL says that around any closed
    loop of lines the angle differences sum to zero: since $f_\ell x_\ell = \theta_a - \theta_b$ for each line,
    $\sum_{\ell \in \text{cycle}} \pm x_\ell f_\ell = 0$. A connected network with $L$ lines and $N$ buses has
    $L - N + 1$ independent cycles. The columns of $\mathbf{C}$ ($L \times (L - N + 1)$, entries $\pm 1$ for
    the direction a cycle traverses each line) form a cycle basis.

    Hörsch, Ronellenfitsch, Witthaut and Brown (2018, *Linear optimal power flow using cycle flows*, Electric
    Power Systems Research) compared the formulations and report that the cycle-based one solved fastest on
    their test networks, because its constraint matrix stays sparse while the PTDF matrix is dense. It is the
    formulation PyPSA builds in `n.optimize()` (Brown, Hörsch and Schlachtberger, 2018, *PyPSA: Python for
    Power System Analysis*, Journal of Open Research Software, describes it as the default). Older,
    Pyomo-based PyPSA versions exposed all of them through `lopf(formulation=...)`, with the options
    `"angles"`, `"cycles"`, `"kirchhoff"` and `"ptdf"`; the default `"kirchhoff"` is the cycle-based form in
    the table, with line flows as variables.

    The cycle basis below comes from a spanning tree: each line not in the tree closes exactly one cycle
    with the tree path between its ends.
    """)
    return


@app.cell
def _():
    def fundamental_cycles(n_bus: int, branches: pl.DataFrame) -> np.ndarray:
        """Cycle basis from a breadth-first spanning tree rooted at bus 0.

        Each line outside the tree, traversed from its from bus to its to bus, closes one cycle through
        the tree path back to its from bus.

        Args:
            n_bus: Number of buses (the network must be connected).
            branches: Line table with 0-based from_bus and to_bus.

        Returns:
            Matrix of shape (n_line, n_line - n_bus + 1) with entries +1 or -1 where the cycle traverses
            a line along or against its from-to direction, and 0 elsewhere.
        """
        fb, tb = branches["from_bus"].to_list(), branches["to_bus"].to_list()
        adjacent = {b: [] for b in range(n_bus)}
        for ln, (a, b) in enumerate(zip(fb, tb, strict=True)):
            adjacent[a].append((b, ln))
            adjacent[b].append((a, ln))
        parent = {0: (None, None)}  # bus -> (parent bus, line to parent)
        order = [0]
        for u in order:
            for v, ln in adjacent[u]:
                if v not in parent:
                    parent[v] = (u, ln)
                    order.append(v)
        tree_lines = {ln for _, ln in parent.values() if ln is not None}

        def walk_to_root(bus: int, sign: float, col: np.ndarray) -> None:
            """Add the tree path from ``bus`` to the root into ``col``, with ``sign`` +1 for travel toward the root.

            Args:
                bus: Starting bus.
                sign: +1 to traverse toward the root, -1 to traverse away from it.
                col: Cycle vector updated in place.
            """
            while parent[bus][0] is not None:
                up, ln = parent[bus]
                along = fb[ln] == bus  # moving bus -> up follows the line's from-to direction
                col[ln] += sign * (1.0 if along else -1.0)
                bus = up

        columns = []
        for ln in range(len(fb)):
            if ln not in tree_lines:
                col = np.zeros(len(fb))
                col[ln] = 1.0  # from bus to to bus along the closing line
                walk_to_root(tb[ln], +1.0, col)  # to bus up to the root
                walk_to_root(fb[ln], -1.0, col)  # root back down to the from bus
                columns.append(col)
        return np.array(columns).T

    return (fundamental_cycles,)


@app.cell
def _(ac_base, base_mva, branches, case, flow_dc_mw, fundamental_cycles, line_names, n_bus, n_line):
    cycle_basis = fundamental_cycles(n_bus, branches)
    incidence = incidence_matrix(n_bus, branches)
    _x = branches["x"].to_numpy()
    _kvl_dc = cycle_basis.T @ (_x * flow_dc_mw / base_mva)
    _p_ac = branch_flows(branches, ac_base.V)["p_from"].to_numpy()
    _kvl_ac = cycle_basis.T @ (_x * _p_ac)
    _net = cases.to_pypsa(case)
    _net.determine_network_topology()
    _cm = _net.cycle_matrix()
    _cm.index = _cm.index.get_level_values("name")
    _C_pypsa = _cm.reindex(line_names).to_numpy()
    _rank_joint = int(np.linalg.matrix_rank(np.hstack([cycle_basis, _C_pypsa])))
    mo.vstack(
        [
            pl.DataFrame({"line": line_names} | {f"cycle {j + 1}": cycle_basis[:, j].astype(int) for j in range(cycle_basis.shape[1])}),
            mo.callout(
                mo.md(
                    f"$L - N + 1 = {n_line} - {n_bus} + 1 = {n_line - n_bus + 1}$ cycles found. "
                    f"Each is a closed loop: $\\max|\\mathbf{{K}}^\\top\\mathbf{{C}}| = {np.max(np.abs(incidence.T @ cycle_basis)):.0f}$. "
                    f"KVL on the DC flows: $\\mathbf{{C}}^\\top\\operatorname{{diag}}(\\mathbf{{x}})\\mathbf{{f}}$ = "
                    f"{', '.join(f'{v:.1e}' for v in _kvl_dc)} (zero to rounding). "
                    f"PyPSA's `cycle_matrix()` gives a different basis of the same cycle space: stacking both gives rank "
                    f"{_rank_joint}, not {2 * cycle_basis.shape[1]}. "
                    f"On the AC flows the same sums are {', '.join(f'{v:.4f}' for v in _kvl_ac)} pu: small but nonzero, "
                    "because AC flows are not exactly $(\\theta_a - \\theta_b)/x$."
                ),
                kind="success" if np.max(np.abs(_kvl_dc)) < 1e-10 and _rank_joint == cycle_basis.shape[1] else "danger",
            ),
        ]
    )
    return cycle_basis, incidence


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. DC OPF, LMPs and their decomposition

    To price the network, give the five-bus case three generators with assumed offers. The costs and
    capacities below are illustrative, chosen so that congestion appears at moderate line limits; they are
    not part of the course case file. Every line gets the same limit, set by the slider.
    """)
    return


@app.cell
def _(case):
    opf_gens = pl.DataFrame(
        {
            "generator": ["G1 hydro", "G3 combined cycle", "G5 peaker"],
            "bus": [1, 3, 5],
            "cost_per_mwh": [15.0, 35.0, 60.0],
            "pmax_mw": [600.0, 300.0, 150.0],
        }
    )
    opf_load_mw = case.buses["pd_mw"].to_numpy()
    gen_to_bus = np.zeros((case.n_bus, opf_gens.height))
    gen_to_bus[opf_gens["bus"].to_numpy() - 1, np.arange(opf_gens.height)] = 1.0
    opf_gens
    return gen_to_bus, opf_gens, opf_load_mw


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **LMPs as duals.** In the PTDF formulation, write the energy balance with multiplier $\lambda$ and each
    line limit with multiplier $\mu_\ell^+ \ge 0$ (flow at $+\bar f_\ell$) or $\mu_\ell^- \ge 0$ (flow at
    $-\bar f_\ell$). The LMP at bus $k$ is the change in optimal cost when 1 MW more load is served at $k$:

    $$\text{LMP}_k = \underbrace{\lambda}_{\text{energy}}
    \;\underbrace{-\;\sum_\ell H_{\ell k}\,(\mu_\ell^+ - \mu_\ell^-)}_{\text{congestion}}
    \;+\;\underbrace{0}_{\text{loss (DC)}} .$$

    Load at $k$ is served from the reference, so it adds $-H_{\ell k}$ MW to line $\ell$ for each MW; each
    binding line charges its shadow price for that. The **energy** component is the price at the reference
    bus, where every PTDF is zero. A lossless DC model has no **loss** component; ISO models add one from
    loss sensitivity factors, and it also depends on the reference.

    **Reference dependence.** Change the reference and $\mathbf{H}$ shifts by a column, so $\lambda$ and the
    congestion components move by equal and opposite amounts while every LMP stays the same. With a
    distributed reference weighted by load share $w$ (used by several ISOs), $\mathbf{H}_w = \mathbf{H}_1 -
    \mathbf{H}_1 \mathbf{w}\mathbf{1}^\top$ and the energy component becomes the load-weighted average LMP
    $\mathbf{w}^\top\text{LMP}$. The code below solves the PTDF form with `scipy.optimize.linprog` (HiGHS)
    and reads $\lambda$ and $\mu$ from the duals.
    """)
    return


@app.cell
def _(
    Bf_line,
    Bprime,
    base_mva,
    branches,
    cycle_basis,
    gen_to_bus,
    incidence,
    n_bus,
    n_line,
    opf_gens,
    opf_load_mw,
):
    def reference_ptdf(ref: str) -> np.ndarray:
        """PTDF matrix for a single reference bus or the load-weighted distributed reference.

        Args:
            ref: "1" to "5" for a bus reference, or "dist" for the load-weighted distributed reference.

        Returns:
            PTDF matrix of shape (n_line, n_bus).
        """
        H1 = ptdf_matrix(n_bus, branches, slack=0)
        if ref == "dist":
            w = opf_load_mw / opf_load_mw.sum()
            return H1 - np.outer(H1 @ w, np.ones(n_bus))
        return ptdf_matrix(n_bus, branches, slack=int(ref) - 1)

    def opf_ptdf(limit_mw: float, H: np.ndarray) -> dict | None:
        """Solve the PTDF-based DC OPF and decompose the LMPs.

        Args:
            limit_mw: Limit applied to every line, in MW.
            H: PTDF matrix defining the reference.

        Returns:
            Dispatch, flows, cost, energy and congestion components and LMPs, or None when infeasible.
        """
        cost = opf_gens["cost_per_mwh"].to_numpy()
        HA = H @ gen_to_bus
        res = linprog(
            cost,
            A_ub=np.vstack([HA, -HA]),
            b_ub=np.concatenate([limit_mw + H @ opf_load_mw, limit_mw - H @ opf_load_mw]),
            A_eq=np.ones((1, len(cost))),
            b_eq=[opf_load_mw.sum()],
            bounds=[(0.0, p) for p in opf_gens["pmax_mw"]],
            method="highs",
        )
        if res.status != 0:
            return None
        # HiGHS marginals are d(cost)/d(rhs); for <= rows they are <= 0, so mu = -marginal.
        mu_up, mu_dn = -res.ineqlin.marginals[:n_line], -res.ineqlin.marginals[n_line:]
        energy = float(res.eqlin.marginals[0])
        congestion = -H.T @ (mu_up - mu_dn)
        return {
            "g": res.x,
            "flows": H @ (gen_to_bus @ res.x - opf_load_mw),
            "cost": float(res.fun),
            "energy": energy,
            "congestion": congestion,
            "lmp": energy + congestion,
            "mu": mu_up - mu_dn,
        }

    def opf_angle(limit_mw: float) -> dict | None:
        """Solve the angle-based DC OPF; LMPs are the duals of the nodal balances.

        Args:
            limit_mw: Limit applied to every line, in MW.

        Returns:
            Dispatch, cost and LMPs, or None when infeasible.
        """
        n_g = opf_gens.height
        A_eq = np.vstack(
            [
                np.hstack([gen_to_bus, -base_mva * Bprime]),  # A g - d = B' theta (MW)
                np.concatenate([np.zeros(n_g), np.eye(n_bus)[0]])[None, :],  # theta_1 = 0
            ]
        )
        A_flow = np.hstack([np.zeros((n_line, n_g)), base_mva * Bf_line])
        res = linprog(
            np.concatenate([opf_gens["cost_per_mwh"].to_numpy(), np.zeros(n_bus)]),
            A_ub=np.vstack([A_flow, -A_flow]),
            b_ub=np.full(2 * n_line, limit_mw),
            A_eq=A_eq,
            b_eq=np.concatenate([opf_load_mw, [0.0]]),
            bounds=[(0.0, p) for p in opf_gens["pmax_mw"]] + [(None, None)] * n_bus,
            method="highs",
        )
        if res.status != 0:
            return None
        return {"g": res.x[:n_g], "cost": float(res.fun), "lmp": res.eqlin.marginals[:n_bus],
                "nnz": int(np.count_nonzero(A_eq)) + 2 * int(np.count_nonzero(A_flow))}

    def opf_cycle(limit_mw: float) -> dict | None:
        """Solve the cycle-based DC OPF (KCL plus KVL around a cycle basis); LMPs are the KCL duals.

        Args:
            limit_mw: Limit applied to every line, in MW.

        Returns:
            Dispatch, cost and LMPs, or None when infeasible.
        """
        n_g, n_c = opf_gens.height, cycle_basis.shape[1]
        x = branches["x"].to_numpy()
        A_eq = np.vstack(
            [
                np.hstack([gen_to_bus, -incidence.T]),  # KCL: A g - d = K^T f
                np.hstack([np.zeros((n_c, n_g)), cycle_basis.T * x]),  # KVL: C^T diag(x) f = 0
            ]
        )
        res = linprog(
            np.concatenate([opf_gens["cost_per_mwh"].to_numpy(), np.zeros(n_line)]),
            A_eq=A_eq,
            b_eq=np.concatenate([opf_load_mw, np.zeros(n_c)]),
            bounds=[(0.0, p) for p in opf_gens["pmax_mw"]] + [(-limit_mw, limit_mw)] * n_line,
            method="highs",
        )
        if res.status != 0:
            return None
        return {"g": res.x[:n_g], "cost": float(res.fun), "lmp": res.eqlin.marginals[:n_bus],
                "nnz": int(np.count_nonzero(A_eq))}

    return opf_angle, opf_cycle, opf_ptdf, reference_ptdf


@app.cell
def _():
    opf_limit = mo.ui.slider(100, 500, step=5, value=150, label="Limit on every line (MW)", show_value=True)
    opf_ref = mo.ui.dropdown(
        {"bus 1": "1", "bus 2": "2", "bus 3": "3", "bus 4": "4", "bus 5": "5", "load-weighted (distributed)": "dist"},
        value="bus 1",
        label="Reference for the LMP decomposition",
    )
    return opf_limit, opf_ref


@app.cell(hide_code=True)
def _(bus_labels, case, gen_to_bus, line_names, opf_gens, opf_limit, opf_load_mw, opf_ptdf, opf_ref, reference_ptdf):
    def opf_view(limit_mw: float, ref: str) -> mo.Html:
        """Solve the DC OPF for a line limit and show dispatch, LMPs and their decomposition.

        Args:
            limit_mw: Limit applied to every line, in MW.
            ref: Reference choice passed to reference_ptdf.

        Returns:
            The view with controls, charts, tiles and narrative.
        """
        out = opf_ptdf(limit_mw, reference_ptdf(ref))
        controls = mo.hstack([opf_limit, opf_ref], justify="start", gap=2)
        if out is None:
            return mo.vstack(
                [
                    controls,
                    mo.callout(
                        mo.md(
                            f"No feasible dispatch with every line limited to {limit_mw} MW: the loads cannot be served "
                            "without overloading some line. Raise the limit."
                        ),
                        kind="danger",
                    ),
                ]
            )
        lmp, energy, cong = out["lmp"], out["energy"], out["congestion"]
        binding = [line_names[i] for i in np.flatnonzero(np.abs(out["mu"]) > 1e-6)]
        gen_inj = gen_to_bus @ out["g"]
        rent = float(lmp @ opf_load_mw - lmp @ gen_inj)
        rent_mu = float(np.abs(out["mu"]) @ np.full(len(line_names), limit_mw))
        diagram = network_diagram(
            case.buses, case.lines, flows_mw=out["flows"], ratings_mw=np.full(len(line_names), float(limit_mw)),
            bus_values=lmp, bus_value_label="LMP $", title="DC OPF flows and LMPs ($/MWh)", height=420,
        )
        bars = go.Figure()
        bars.add_bar(x=bus_labels, y=np.full(len(bus_labels), energy), name="energy", marker_color=PALETTE[0])
        bars.add_bar(x=bus_labels, y=cong, name="congestion", marker_color=PALETTE[4])
        bars.add_bar(x=bus_labels, y=np.zeros(len(bus_labels)), name="loss (0 in DC)", marker_color=PALETTE[2])
        bars.add_scatter(x=bus_labels, y=lmp, mode="markers+text", name="LMP", text=[f"{v:.2f}" for v in lmp],
                         textposition="top center", marker=dict(color="black", size=10, symbol="diamond"))
        bars.update_layout(barmode="relative", title="LMP = energy + congestion + loss", margin=dict(t=50),
                           legend=dict(orientation="h", y=1.12, x=0))
        bars.update_yaxes(title="$/MWh")
        dispatch = ", ".join(f"{n} {g:.1f} MW" for n, g in zip(opf_gens["generator"], out["g"], strict=True))
        if binding:
            story = (
                f"Dispatch: {dispatch}. Binding: {', '.join(binding)}. Cheap hydro at bus 1 cannot reach all the load, "
                f"so more expensive units run and LMPs separate, from {lmp.min():.2f} to {lmp.max():.2f} $/MWh. "
                f"With the {opf_ref.selected_key} reference the energy component is {energy:.2f} $/MWh and the congestion "
                f"components make up the rest; switch the reference and watch the bars move while the diamonds stay put. "
                f"Congestion rent, the payments by loads minus payments to generators, is {rent:,.0f} $/h; it equals the "
                f"sum of shadow price times limit over binding lines ({rent_mu:,.0f} $/h)."
            )
        else:
            story = (
                f"Dispatch: {dispatch}. No line binds, so every bus pays the marginal unit's offer, {energy:.2f} $/MWh, "
                "for any reference, and congestion components are zero. Lower the limit until a line binds."
            )
        return mo.vstack(
            [
                controls,
                mo.hstack([show_chart(diagram, 420), show_chart(bars, 420)], widths="equal"),
                stat_row(
                    [
                        (f"{out['cost']:,.0f} $/h", "total cost"),
                        (f"{energy:.2f}", "energy component ($/MWh)"),
                        (f"{lmp.max() - lmp.min():.2f}", "LMP spread ($/MWh)"),
                        (f"{rent:,.0f} $/h", "congestion rent"),
                        (", ".join(binding) or "none", "binding lines"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**LMP**: marginal cost of serving 1 MW more load at a bus &ensp;|&ensp; **shadow price** $\mu$: "
                    r"cost reduction per MW of extra line capacity &ensp;|&ensp; **congestion rent**: "
                    r"$\sum_k \text{LMP}_k(d_k - g_k)$, collected by the market operator"
                ),
            ]
        )

    opf_view(opf_limit.value, opf_ref.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The three formulations give the same answer

    The table re-solves the OPF at the current slider limit with all three formulations. Dispatch, cost and
    LMPs agree; only the size and density of the constraint matrix differ. For the angle and cycle forms the
    LMPs are read directly from the duals of the nodal balance (KCL) rows.
    """)
    return


@app.cell(hide_code=True)
def _(branches, cycle_basis, gen_to_bus, n_bus, n_line, opf_angle, opf_cycle, opf_gens, opf_limit, opf_ptdf):
    def formulation_table(limit_mw: float) -> mo.Html:
        """Solve the DC OPF with the angle, PTDF and cycle formulations and tabulate the results.

        Args:
            limit_mw: Limit applied to every line, in MW.

        Returns:
            A table and a callout on agreement.
        """
        H = ptdf_matrix(n_bus, branches, slack=0)
        sols = {"angle": opf_angle(limit_mw), "PTDF": opf_ptdf(limit_mw, H), "cycle": opf_cycle(limit_mw)}
        if any(s is None for s in sols.values()):
            return mo.callout(mo.md("Infeasible at this limit."), kind="danger")
        n_g = opf_gens.height
        sizes = {
            "angle": (n_g + n_bus, n_bus + 1, 2 * n_line, sols["angle"]["nnz"]),
            # One balance row of ones plus the dense PTDF rows for both flow directions.
            "PTDF": (n_g, 1, 2 * n_line, n_g + 2 * int(np.count_nonzero(np.abs(H @ gen_to_bus) > 1e-12))),
            "cycle": (n_g + n_line, n_bus + cycle_basis.shape[1], 0, sols["cycle"]["nnz"]),
        }
        rows = []
        for name, s in sols.items():
            v, e, i, nnz = sizes[name]
            rows.append(
                {"formulation": name, "variables": v, "equalities": e, "inequalities": i, "matrix nonzeros": nnz,
                 "cost ($/h)": round(s["cost"], 2)}
                | {f"{g} (MW)": round(float(x), 2) for g, x in zip(opf_gens["generator"], s["g"], strict=True)}
                | {f"LMP {k + 1}": round(float(p), 3) for k, p in enumerate(s["lmp"])}
            )
        gap = max(np.max(np.abs(sols[a]["lmp"] - sols["PTDF"]["lmp"])) for a in ("angle", "cycle"))
        return mo.vstack(
            [
                pl.DataFrame(rows),
                mo.callout(
                    mo.md(
                        f"Max LMP difference between formulations: {gap:.1e} $/MWh. The cycle form keeps line flows as "
                        "variables with simple bounds, so its line limits are bounds rather than constraint rows."
                    ),
                    kind="success" if gap < 1e-6 else "danger",
                ),
            ]
        )

    formulation_table(opf_limit.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Cross-checks with PyPSA

    PyPSA's linear power flow `n.lpf()` solves the same DC equations from the physical line table (`x` in
    ohms, converted by PyPSA to per unit on its own base). Its line flows should match section C exactly.
    The button below also solves the current OPF with `n.optimize()` (cycle-based, HiGHS) so you can compare
    its LMPs (`n.buses_t.marginal_price`) with the linprog result.
    """)
    return


@app.cell
def _(case, flow_dc_mw, line_names):
    _net = cases.to_pypsa(case)
    _net.lpf()
    _p0 = _net.lines_t.p0.iloc[0].reindex(line_names).to_numpy()
    mo.vstack(
        [
            pl.DataFrame({"line": line_names, "hand DC (MW)": flow_dc_mw.round(4), "PyPSA lpf (MW)": _p0.round(4)}),
            mo.callout(
                mo.md(f"PyPSA `lpf` vs. the hand-built DC power flow: max difference {np.max(np.abs(_p0 - flow_dc_mw)):.1e} MW."),
                kind="success" if np.allclose(_p0, flow_dc_mw, atol=1e-6) else "danger",
            ),
        ]
    )
    return


@app.cell
def _():
    pypsa_opf_button = mo.ui.run_button(label="Solve the current OPF in PyPSA")
    pypsa_opf_button
    return (pypsa_opf_button,)


@app.cell(hide_code=True)
def _(bus_labels, case, line_names, opf_gens, opf_limit, opf_ptdf, pypsa_opf_button, reference_ptdf):
    mo.stop(not pypsa_opf_button.value, mo.md("Press the button to run PyPSA's `n.optimize()` at the current line limit."))
    _net = cases.to_pypsa(case)
    _net.remove("Generator", _net.generators.index)
    for _row in opf_gens.iter_rows(named=True):
        _net.add("Generator", _row["generator"], bus=str(_row["bus"]), p_nom=_row["pmax_mw"],
                 marginal_cost=_row["cost_per_mwh"])
    _net.lines["s_nom"] = float(opf_limit.value)
    _status = _net.optimize(solver_name="highs", solver_options={"output_flag": False})
    _mine = opf_ptdf(opf_limit.value, reference_ptdf("1"))
    if _status[0] != "ok" or _mine is None:
        _out = mo.callout(mo.md(f"PyPSA status {_status}; linprog feasible: {_mine is not None}."), kind="warn")
    else:
        _lmp_pypsa = _net.buses_t.marginal_price.iloc[0].to_numpy()
        _gap = float(np.max(np.abs(_lmp_pypsa - _mine["lmp"])))
        _out = mo.vstack(
            [
                pl.DataFrame({"bus": bus_labels, "linprog LMP": _mine["lmp"].round(3), "PyPSA LMP": _lmp_pypsa.round(3)}),
                mo.callout(
                    mo.md(
                        f"Limit {opf_limit.value} MW: PyPSA objective {_net.objective:,.2f} $/h vs. linprog {_mine['cost']:,.2f} $/h; "
                        f"max LMP difference {_gap:.1e} $/MWh."
                    ),
                    kind="success" if _gap < 1e-4 else "danger",
                ),
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** How many unknowns does the Newton-Raphson power flow solve for in the five-bus case
    (one slack, one PV, three PQ buses)?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("Number of unknowns")
    return (ex1,)


@app.cell(hide_code=True)
def _(bus_type, ex1):
    _npq, _n = bus_type.count("pq"), len(bus_type)
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, (_n - 1) + _npq, hint="Angles at non-slack buses plus magnitudes at PQ buses."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Angles at the {_n - 1} non-slack buses plus magnitudes at the {_npq} PQ buses: ${_n - 1} + {_npq} = {_n - 1 + _npq}$.
    The matching equations are $P$ at the {_n - 1} non-slack buses and $Q$ at the {_npq} PQ buses. The PV bus
    $Q$ and the slack $P$ and $Q$ are computed afterward.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Exercise 2.** A line with $x = 0.08$ pu (100 MVA base) has $\theta_i - \theta_j = 6°$. What flow, in MW,
    does DC power flow predict? How far off is it from the lossless AC value $\sin(\theta_{ij})/x$ with
    $|V| = 1$?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("DC flow (MW)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _dc = np.deg2rad(6) / 0.08 * 100
    _ac = np.sin(np.deg2rad(6)) / 0.08 * 100
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _dc, unit="MW", hint="Convert degrees to radians before dividing by x."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $6° = {np.deg2rad(6):.5f}$ rad, so $P_{{ij}} = {np.deg2rad(6):.5f}/0.08 = {np.deg2rad(6) / 0.08:.4f}$ pu
    $= {_dc:.2f}$ MW. The lossless AC value is $\sin(6°)/0.08 = {_ac:.2f}$ MW, so the small-angle step
    overstates the flow by {_dc - _ac:.2f} MW ({100 * (_dc - _ac) / _ac:.2f}%). A common slip is to divide
    6 by 0.08 directly, which gives a flow in "degree per unit" that is off by a factor of $180/\pi$.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Exercise 3.** A trader schedules a 100 MW transfer from bus 3 to bus 2. By how many MW does the flow on
    L34 change (positive means more flow from bus 3 to bus 4)? Use the PTDF table in section E with any
    reference bus.
    """)
    return


@app.cell
def _():
    ex3 = answer_box("Change on L34 (MW)")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3, line_names, ptdf_bus1):
    _i = line_names.index("L34")
    _h3, _h2 = ptdf_bus1[_i, 2], ptdf_bus1[_i, 1]
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, 100 * (_h3 - _h2), unit="MW", hint="Transfer PTDF = H[L34, bus 3] - H[L34, bus 2]."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    With bus 1 as reference, $H_{{L34,3}} = {_h3:.4f}$ and $H_{{L34,2}} = {_h2:.4f}$. The transfer injects at
    bus 3 and withdraws at bus 2, so the change is $100\,({_h3:.4f} - ({_h2:.4f})) = {100 * (_h3 - _h2):.2f}$ MW.
    Any other reference subtracts the same number from both entries and gives the same answer.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Exercise 4.** In the base case (section C flows), line L34 trips. What is the DC flow on L23 afterward,
    in MW (from bus 2 toward bus 3 is positive)? Use the LODF table, then check with the outage view.
    """)
    return


@app.cell
def _():
    ex4 = answer_box("Post-outage flow on L23 (MW)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4, flow_dc_mw, line_names, lodf):
    _k, _l = line_names.index("L34"), line_names.index("L23")
    _post = flow_dc_mw[_l] + lodf[_l, _k] * flow_dc_mw[_k]
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _post, unit="MW", hint="f_post = f_L23 + LODF[L23, L34] * f_L34."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Pre-outage, $f_{{L23}} = {flow_dc_mw[_l]:.2f}$ MW and $f_{{L34}} = {flow_dc_mw[_k]:.2f}$ MW, and
    $\text{{LODF}}_{{L23,L34}} = {lodf[_l, _k]:.4f}$. So
    $f_{{L23}}^\text{{post}} = {flow_dc_mw[_l]:.2f} + ({lodf[_l, _k]:.4f})({flow_dc_mw[_k]:.2f}) = {_post:.2f}$ MW.
    Bus 3 has only two lines. With L34 gone, everything bus 3 injects must leave on L23, toward bus 2, which
    is why the post-outage flow is minus the bus 3 injection.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(line_names, opf_ptdf, reference_ptdf):
    ex5_case = opf_ptdf(150.0, reference_ptdf("1"))
    _b = int(np.argmax(np.abs(ex5_case["mu"])))
    mo.md(rf"""
    **Exercise 5.** In the section G OPF with every line limited to 150 MW and bus 1 as reference, the only
    binding line is {line_names[_b]}, at its limit in the from-to direction, with shadow price
    $\mu = {abs(ex5_case["mu"][_b]):.4f}$ \$/MWh per MW. The energy component is
    $\lambda = {ex5_case["energy"]:.2f}$ \$/MWh. Using the PTDF table in section E (reference bus 1), what is
    the LMP at bus 5?
    """)
    return (ex5_case,)


@app.cell
def _():
    ex5 = answer_box("LMP at bus 5 ($/MWh)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5, ex5_case, line_names, ptdf_bus1):
    _b = int(np.argmax(np.abs(ex5_case["mu"])))
    _mu = ex5_case["mu"][_b]
    _h = ptdf_bus1[_b, 4]
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, ex5_case["lmp"][4], unit="$/MWh", hint="LMP_k = lambda - H[l, k] * mu."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\text{{LMP}}_5 = \lambda - H_{{{line_names[_b]},5}}\,\mu = {ex5_case["energy"]:.2f} - ({_h:.4f})({_mu:.4f})
    = {ex5_case["lmp"][4]:.2f}$ \$/MWh. Serving 1 MW more at bus 5 from bus 1 would push $-H = {-_h:.4f}$ MW more
    onto {line_names[_b]}, which is already full, so the extra MW must instead come from a redispatch that costs
    $\mu$ per MW of relief. The same formula gives every other LMP, for example bus 3 at
    {ex5_case["lmp"][2]:.2f} \$/MWh, which equals G3's offer because G3 is the marginal unit there.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Exercise 6 (concept).** An analyst compares two ISOs' published LMP components and finds that one
    reports a larger energy component and smaller congestion components at every node than the other, for
    the same hour and network. Can both be right? Which quantities can be compared across the two
    publications, and which cannot?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    Yes, if they use different references. Changing the reference shifts the energy component by a constant
    and every congestion component by the opposite constant, leaving each LMP unchanged (section G). LMPs,
    LMP **differences** between nodes, and transfer PTDFs are reference-independent and can be compared.
    The energy and congestion components individually, and single-bus PTDFs, are defined relative to the
    reference and cannot be compared without converting to a common reference. The same holds for the loss
    component in an AC-based or loss-adjusted model: it is measured relative to losses at the reference.
    FTR and CRR settlement uses congestion component **differences** between source and sink, which is
    why the reference choice does not change their value.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: write your own PTDF function

    Complete `my_ptdf` below. It receives the number of buses, a branch table with columns `from_bus`,
    `to_bus` (0-based) and `x` (pu), and the index of the reference bus. Return the PTDF matrix of shape
    `(n_line, n_bus)` whose column `slack` is zero. You may use `dc_matrices(n_bus, branches)` to get
    $\mathbf{B}'$ and $\mathbf{B}_f$, or build them yourself.

    The check compares your function with `powersys.powerflow.ptdf_matrix` for every reference bus of the
    five-bus case, and for the case with L25 out of service.
    """)
    return


@app.cell
def _():
    def my_ptdf(n_bus: int, branches: pl.DataFrame, slack: int) -> np.ndarray | None:
        """Learner implementation of the PTDF matrix.

        Args:
            n_bus: Number of buses.
            branches: Branch table with 0-based from_bus, to_bus and per-unit x.
            slack: Index of the reference bus.

        Returns:
            PTDF matrix of shape (n_line, n_bus), or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: Bbus, Bf = dc_matrices(n_bus, branches); invert Bbus with the slack row and column removed,
        # place the inverse in an n_bus x n_bus zero matrix, and multiply by Bf.
        return None

    return (my_ptdf,)


@app.cell(hide_code=True)
def _(branches, my_ptdf, n_bus):
    def checkpoint_ptdf_result() -> mo.Html:
        """Compare my_ptdf with the reference on every slack choice and one outage case.

        Returns:
            A neutral, success or danger callout.
        """
        tests = [(branches, s, f"slack bus {s + 1}") for s in range(n_bus)]
        tests.append((branches.filter(pl.col("line") != "L25"), 0, "L25 out, slack bus 1"))
        worst, label = 0.0, ""
        for brs, s, name in tests:
            mine = my_ptdf(n_bus, brs, s)
            if mine is None:
                return mo.callout(mo.md("Not attempted yet. Fill in `my_ptdf` above."), kind="neutral")
            mine = np.asarray(mine, dtype=float)
            ref = ptdf_matrix(n_bus, brs, slack=s)
            err = float(np.max(np.abs(mine - ref))) if mine.shape == ref.shape else np.inf
            # A NaN error compares False with everything, so test for it explicitly.
            if np.isnan(err) or err >= worst:
                worst, label = err, name
        if worst < 1e-9:
            return mo.callout(
                mo.md(f"**Pass.** Your PTDFs match the reference in all {len(tests)} tests (max abs difference {worst:.1e})."),
                kind="success",
            )
        return mo.callout(
            mo.md(
                f"**Not yet.** Largest difference {worst:.3e} in the test '{label}'. Check the shape (lines by buses), "
                "that the slack column is zero, and the sign convention ($+1/x$ at the from bus in $\\mathbf{B}_f$)."
            ),
            kind="danger",
        )

    checkpoint_ptdf_result()
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_ptdf(n_bus, branches, slack):
        Bbus, Bf = dc_matrices(n_bus, branches)
        keep = [k for k in range(n_bus) if k != slack]
        X = np.zeros((n_bus, n_bus))
        X[np.ix_(keep, keep)] = np.linalg.inv(Bbus[np.ix_(keep, keep)])
        return Bf @ X
    ```
    Self-checks: column `slack` is zero; `H @ P` reproduces `dc_power_flow` for any balanced `P`; and for
    two references $r$, $s$, `H_s == H_r - H_r[:, [s]]`. For large systems, solve
    $\mathbf{B}'_\text{red}\mathbf{Z} = \mathbf{B}_f^\top$ with a sparse factorization instead of forming the inverse.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Schaum's and textbook references

    | Source | Chapter topic |
    |:---|:---|
    | Schaum's Electric Power Systems (Nasar) | Power flow studies: bus admittance matrix, power flow equations, bus classification (solved problems) |
    | Mohan, *Electric Power Systems: A First Course* | Power flow in power system networks: Y-bus, power flow equations, DC power flow approximation |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Power flows: direct solutions to linear equations, the power flow problem, DC power flow; PowerWorld examples on the bus admittance matrix |
    | Schaum's Electric Circuits (Nahvi & Edminister) | Analysis methods: node-voltage method in matrix form (refresher for stamping) |
    | Hörsch, Ronellenfitsch, Witthaut & Brown (2018), *Linear optimal power flow using cycle flows* | Cycle-based KVL formulation and the comparison with angle and PTDF formulations |
    | Brown, Hörsch & Schlachtberger (2018), *PyPSA: Python for Power System Analysis* | Linear power flow and linear OPF in PyPSA |

    **Next week:** Newton-Raphson for the AC power flow equations of section B: the Jacobian, quadratic
    convergence, and verification against pandapower to four decimal places.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'nasar',
                7,
                'Sections 7.2 and 7.3 (bus admittance matrix, elements of Ybus): 4 solved problems; check each Y-bus with powersys.powerflow.build_ybus',
                'Y-bus construction',
            ),
            (
                'nasar',
                8,
                'Sections 8.1 (power flow in a short line) and 8.3 (power-flow equations): 3 solved problems',
                'AC power flow equations, DC derivation',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
