import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 8: Newton-Raphson power flow")

with app.setup:
    import logging

    import marimo as mo
    import numpy as np
    import pandapower as pp
    import plotly.graph_objects as go
    import polars as pl
    import scipy.linalg as sla
    from plotly.subplots import make_subplots

    from powersys import cases
    from powersys.plotting import PALETTE, network_diagram
    from powersys.powerflow import branch_flows, build_ybus, dsbus_dv, newton_raphson
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms

    logging.getLogger("pypsa").setLevel(logging.WARNING)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 8: Newton-Raphson power flow

    **Phase 2, Power systems.** Time budget: 5 to 6 hours.

    Week 7 built the Y-bus, wrote the AC power flow equations

    $$P_i = \sum_k |V_i||V_k|\left(G_{ik}\cos\theta_{ik} + B_{ik}\sin\theta_{ik}\right), \qquad
    Q_i = \sum_k |V_i||V_k|\left(G_{ik}\sin\theta_{ik} - B_{ik}\cos\theta_{ik}\right),$$

    sorted buses into slack, PV and PQ, and then linearized everything into DC power flow. This week solves
    the nonlinear equations exactly. Newton-Raphson (NR) is the standard AC power flow method, offered by
    PowerWorld and PSS/E and used by pandapower (`algorithm="nr"`) and PyPSA's `n.pf()`. You will write it from
    scratch, check every derivative, and then see where it stops working: near the nose of the PV curve, where
    the network cannot deliver more power.

    **How to use this notebook.** Read a section, move the controls, then do the exercises. The checkpoint
    asks for your own NR solver, compared bus by bus with pandapower to four decimal places.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Newton's method in one dimension and in $n$ dimensions | Every nonlinear solve in the course |
    | B | Mismatch equations, unknowns and the polar Jacobian | AC OPF, state estimation, loss factors |
    | C | The NR solver, quadratic convergence, iteration by iteration | Checkpoint |
    | D | Starting point, multiple solutions | Why flat start is the default |
    | E | Load growth, the PV curve and voltage collapse | Voltage-stability transfer limits |
    | F | Generator reactive limits: PV-to-PQ switching | Reactive capability in market models |
    | G | Gauss-Seidel and fast decoupled power flow | Contingency screening speed |
    | H | Verification against pandapower and PyPSA | Trusting library results |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. Newton's method

    ### One dimension

    To solve $f(x) = 0$, replace $f$ near the current guess $x_k$ by its tangent line,
    $f(x) \approx f(x_k) + f'(x_k)(x - x_k)$, and jump to where the tangent crosses zero:

    $$x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}.$$

    Near a root where $f' \neq 0$ the error roughly squares at every step,
    $|e_{k+1}| \approx C\,|e_k|^2$, so the number of correct digits doubles per iteration
    (**quadratic convergence**). Far from a root, or where $f'$ is close to zero, the tangent can send the
    next guess anywhere.

    ### A power-flow example with one unknown

    A generator at $E = 1\angle\delta$ feeds an infinite bus $V = 1\angle 0$ through a lossless line of
    reactance $X$. The real power transferred is

    $$P(\delta) = \frac{E V}{X}\sin\delta = P_\text{max}\sin\delta .$$

    Given a scheduled $P_\text{spec}$, Newton solves $f(\delta) = P_\text{max}\sin\delta - P_\text{spec} = 0$
    with $f'(\delta) = P_\text{max}\cos\delta$. With $X = 0.5$ pu, $P_\text{max} = 2$ pu. Move the controls:
    raise $P_\text{spec}$ toward $P_\text{max}$, start beyond $90°$, or ask for more than $P_\text{max}$.
    """)
    return


@app.cell
def _():
    nd_p_spec = mo.ui.slider(0.2, 2.4, step=0.05, value=1.0, label="P_spec (pu)", show_value=True)
    nd_delta0 = mo.ui.slider(-30, 170, step=5, value=0, label="Starting angle δ0 (deg)", show_value=True)
    nd_steps = mo.ui.slider(1, 8, step=1, value=3, label="Newton steps", show_value=True)
    return nd_delta0, nd_p_spec, nd_steps


@app.cell(hide_code=True)
def _(nd_delta0, nd_p_spec, nd_steps):
    def newton_1d_view(p_spec: float, delta0_deg: float, n_steps: int) -> mo.Html:
        """Newton iterates for P_max sin(delta) = P_spec, drawn as tangent steps.

        Args:
            p_spec: Scheduled transfer in per unit.
            delta0_deg: Starting angle in degrees.
            n_steps: Number of Newton steps to take.

        Returns:
            The rendered view.
        """
        p_max = 2.0
        deltas = [np.deg2rad(delta0_deg)]
        for _k in range(n_steps):
            d = deltas[-1]
            slope = p_max * np.cos(d)
            if abs(slope) < 1e-9:
                break
            deltas.append(d - (p_max * np.sin(d) - p_spec) / slope)
        deltas = np.array(deltas)
        resid = p_max * np.sin(deltas) - p_spec

        grid = np.linspace(-60, 200, 521)
        fig = go.Figure()
        fig.add_scatter(x=grid, y=p_max * np.sin(np.deg2rad(grid)), mode="lines",
                        line=dict(color=PALETTE[0], width=2.5), name="P(δ) = Pmax sin δ")
        fig.add_hline(y=p_spec, line=dict(color=PALETTE[1], dash="dash"),
                      annotation_text="P_spec", annotation_position="top left")
        for k in range(len(deltas) - 1):
            d0, d1 = np.rad2deg(deltas[k]), np.rad2deg(deltas[k + 1])
            fig.add_scatter(x=[d0, d1], y=[p_max * np.sin(deltas[k]), p_spec], mode="lines",
                            line=dict(color=PALETTE[4], width=1.5), showlegend=k == 0, name="tangent step")
            fig.add_scatter(x=[d1, d1], y=[p_spec, p_max * np.sin(deltas[k + 1])], mode="lines",
                            line=dict(color="gray", width=1, dash="dot"), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=np.rad2deg(deltas), y=p_max * np.sin(deltas), mode="markers+text",
                        text=[f"δ{k}" for k in range(len(deltas))], textposition="top center",
                        marker=dict(color="black", size=9), name="iterates")
        fig.update_xaxes(title="δ (degrees)", range=[-60, 200])
        fig.update_yaxes(title="P (pu)", range=[-2.3, 2.6])
        fig.update_layout(title="Newton on the two-bus power-angle curve", margin=dict(t=50))

        tbl = pl.DataFrame(
            {
                "k": list(range(len(deltas))),
                "δ_k (deg)": np.round(np.rad2deg(deltas), 4),
                "f(δ_k) (pu)": [f"{x:.2e}" for x in resid],
            }
        )
        final_deg = float(np.rad2deg(deltas[-1]))
        wrapped = (final_deg + 180) % 360 - 180
        if p_spec > p_max:
            story = (
                f"P_spec = {p_spec:.2f} pu exceeds P_max = {p_max:.1f} pu, so the horizontal line never meets the "
                "curve and **no solution exists**. Newton keeps jumping; each tangent near the peak is nearly flat "
                "and throws the next guess far away. This is the one-dimensional picture of voltage collapse in "
                "section E."
            )
        elif abs(resid[-1]) < 1e-6:
            d_low = np.rad2deg(np.arcsin(p_spec / p_max))
            which = "the normal solution" if abs(wrapped - d_low) < 1e-3 else "the high-angle solution"
            story = (
                f"After {len(deltas) - 1} steps, δ = {final_deg:.4f}° with |f| = {abs(resid[-1]):.1e} pu, which is "
                f"{which}. The two solutions are {d_low:.2f}° and {180 - d_low:.2f}°. The high-angle one is "
                "mathematically valid but operationally unstable; the starting point decides which one Newton finds."
            )
        else:
            story = (
                f"After {len(deltas) - 1} steps the residual is still {abs(resid[-1]):.2e} pu. Add steps, or watch how "
                "slowly the iterates move when P_spec is close to P_max, where the slope cos δ at the root is small."
            )
        return mo.vstack(
            [
                mo.hstack([nd_p_spec, nd_delta0, nd_steps], justify="start", wrap=True),
                mo.hstack([show_chart(fig, 380), tbl], widths=[0.65, 0.35]),
                stat_row(
                    [
                        (f"{final_deg:.3f}°", "δ after last step"),
                        (f"{abs(resid[-1]):.1e}", "|f(δ)| (pu)"),
                        (f"{p_max * np.cos(deltas[-1]):.3f}", "slope f′(δ) (pu/rad)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**iterate** $\delta_k$: the guess after $k$ steps &ensp;|&ensp; **residual** $f(\delta_k)$: how far "
                    r"the equation is from balanced &ensp;|&ensp; **$P_\text{max} = EV/X$**: the most the line can carry"
                ),
            ]
        )

    newton_1d_view(nd_p_spec.value, nd_delta0.value, nd_steps.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### $n$ dimensions

    For a system $\mathbf{F}(\mathbf{x}) = \mathbf{0}$ with $n$ equations and $n$ unknowns, the tangent line
    becomes the tangent plane, and the derivative becomes the **Jacobian** matrix
    $J_{ij} = \partial F_i / \partial x_j$:

    $$\mathbf{F}(\mathbf{x}_k + \Delta\mathbf{x}) \approx \mathbf{F}(\mathbf{x}_k) + \mathbf{J}(\mathbf{x}_k)\,\Delta\mathbf{x} = \mathbf{0}
    \quad\Longrightarrow\quad
    \mathbf{J}(\mathbf{x}_k)\,\Delta\mathbf{x} = -\mathbf{F}(\mathbf{x}_k), \qquad \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\mathbf{x}.$$

    Each iteration is one sparse linear solve. You never invert $\mathbf{J}$; you factor it (LU) and
    back-substitute. If $\mathbf{J}$ is singular at the root, the linear solve breaks down and quadratic
    convergence is lost. In power flow that happens at the nose of the PV curve.

    If you know Newton from optimization: it is the same method applied to the gradient,
    $\nabla L(\mathbf{x}) = \mathbf{0}$, with the Hessian as the Jacobian. Interior-point solvers for AC OPF
    do exactly that on the KKT conditions, and the power-flow Jacobian below is a block of that KKT matrix.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Mismatch equations and the polar Jacobian

    ### Knowns and unknowns

    | Bus type | Specified | Unknown | Equations used |
    |:---|:---|:---|:---|
    | Slack | $|V|$, $\theta = 0$ | $P$, $Q$ | none (computed afterward) |
    | PV (generator) | $P$, $|V|$ | $\theta$, $Q$ | $P$ |
    | PQ (load) | $P$, $Q$ | $\theta$, $|V|$ | $P$ and $Q$ |

    The state vector stacks the unknown angles and then the unknown magnitudes:
    $\mathbf{x} = [\boldsymbol\theta_\text{PV,PQ};\ |\mathbf{V}|_\text{PQ}]$. The **mismatch** is specified minus
    computed injection,

    $$\Delta P_i = P_i^\text{spec} - P_i(\mathbf{x}) \quad (i \in \text{PV} \cup \text{PQ}), \qquad
    \Delta Q_i = Q_i^\text{spec} - Q_i(\mathbf{x}) \quad (i \in \text{PQ}),$$

    so there are $N_\text{PV} + 2N_\text{PQ}$ equations and the same number of unknowns. The slack bus has no
    equation because its $P$ and $Q$ absorb whatever is left, including losses that are not known until the
    voltages are known. $Q$ at PV buses is likewise an output.

    With $F = -\Delta$, the Newton step reads $\mathbf{J}\,\Delta\mathbf{x} = [\Delta\mathbf{P};\ \Delta\mathbf{Q}]$.
    """)
    return


@app.cell
def _():
    case = cases.five_bus()
    branches = cases.branches_pu(case)
    Ybus = build_ybus(case.n_bus, branches)
    S_spec = cases.injections_pu(case)
    bus_type = case.buses["type"].to_list()
    V_flat = cases.flat_start(case)
    # Thermal rating of each line, sqrt(3) * V_LL * I_max, used to color the one-line diagram.
    ratings_mw = (np.sqrt(3) * 230.0 * case.lines["max_i_ka"]).to_numpy()
    case.buses.select("bus", "name", "type", "pd_mw", "qd_mvar", "pg_mw", "v_set_pu")
    return S_spec, V_flat, Ybus, branches, bus_type, case, ratings_mw


@app.cell(hide_code=True)
def _(bus_type, case):
    _n_pv = bus_type.count("pv")
    _n_pq = bus_type.count("pq")
    mo.md(
        f"""
    The course five-bus case (table above) has one slack bus, {_n_pv} PV bus and {_n_pq} PQ buses, so NR solves
    {_n_pv + _n_pq} angle equations and {_n_pq} magnitude equations: a {_n_pv + 2 * _n_pq} × {_n_pv + 2 * _n_pq}
    Jacobian. Its power base is {case.base_mva:.0f} MVA.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Deriving the Jacobian element by element

    Write $\theta_{ik} = \theta_i - \theta_k$. Differentiate $P_i$ and $Q_i$ above term by term. Only the
    $k$-th term of the sum depends on $\theta_k$ or $|V_k|$ when $k \ne i$, which gives the
    **off-diagonal** entries ($k \neq i$):

    $$\frac{\partial P_i}{\partial \theta_k} = |V_i||V_k|\left(G_{ik}\sin\theta_{ik} - B_{ik}\cos\theta_{ik}\right), \qquad
    \frac{\partial P_i}{\partial |V_k|} = |V_i|\left(G_{ik}\cos\theta_{ik} + B_{ik}\sin\theta_{ik}\right),$$

    $$\frac{\partial Q_i}{\partial \theta_k} = -|V_i||V_k|\left(G_{ik}\cos\theta_{ik} + B_{ik}\sin\theta_{ik}\right), \qquad
    \frac{\partial Q_i}{\partial |V_k|} = |V_i|\left(G_{ik}\sin\theta_{ik} - B_{ik}\cos\theta_{ik}\right).$$

    On the **diagonal**, $\theta_i$ appears in every term of the sum (through $\theta_{ik}$), and $|V_i|$
    appears in every term plus twice in the $k = i$ term. Summing the derivatives and recognizing $P_i$ and
    $Q_i$ in the result:

    $$\frac{\partial P_i}{\partial \theta_i} = -Q_i - B_{ii}|V_i|^2, \qquad
    \frac{\partial P_i}{\partial |V_i|} = \frac{P_i}{|V_i|} + G_{ii}|V_i|,$$

    $$\frac{\partial Q_i}{\partial \theta_i} = P_i - G_{ii}|V_i|^2, \qquad
    \frac{\partial Q_i}{\partial |V_i|} = \frac{Q_i}{|V_i|} - B_{ii}|V_i|.$$

    The four blocks are often called $\mathbf{H} = \partial\mathbf{P}/\partial\boldsymbol\theta$,
    $\mathbf{N} = \partial\mathbf{P}/\partial|\mathbf{V}|$, $\mathbf{M} = \partial\mathbf{Q}/\partial\boldsymbol\theta$ and
    $\mathbf{L} = \partial\mathbf{Q}/\partial|\mathbf{V}|$:

    $$\mathbf{J} = \begin{bmatrix} \mathbf{H} & \mathbf{N} \\ \mathbf{M} & \mathbf{L}\end{bmatrix}.$$

    **Link to DC power flow.** At a flat start ($|V| = 1$, all $\theta = 0$) with $G \approx 0$,
    $\partial P_i/\partial\theta_k = -B_{ik}$ and $\mathbf{N}, \mathbf{M} \approx \mathbf{0}$. So $\mathbf{H}$ is the
    DC power flow matrix from week 7, and one Newton step from flat start restricted to the angles is
    exactly a DC power flow. The small size of $\mathbf{N}$ and $\mathbf{M}$ on high-voltage networks is
    also what fast decoupled power flow (section G) exploits.

    The cell below codes these formulas with explicit loops, so each line matches one equation above.
    """)
    return


@app.cell
def _():
    def index_sets(types: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split buses by type in the order used for the state vector.

        Args:
            types: 'slack', 'pv' or 'pq' for each bus.

        Returns:
            (pv, pq, pvpq): bus indices of PV buses, PQ buses, and PV followed by PQ.
        """
        t = np.asarray(types)
        pv = np.flatnonzero(t == "pv")
        pq = np.flatnonzero(t == "pq")
        return pv, pq, np.concatenate([pv, pq])

    def power_injections(Y: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computed real and reactive injections from the polar power flow equations.

        Args:
            Y: Bus admittance matrix.
            V: Complex bus voltages.

        Returns:
            (P, Q) in per unit, one entry per bus.
        """
        G, B = Y.real, Y.imag
        vm, va = np.abs(V), np.angle(V)
        n = len(V)
        P, Q = np.zeros(n), np.zeros(n)
        for i in range(n):
            for k in range(n):
                t = va[i] - va[k]
                P[i] += vm[i] * vm[k] * (G[i, k] * np.cos(t) + B[i, k] * np.sin(t))
                Q[i] += vm[i] * vm[k] * (G[i, k] * np.sin(t) - B[i, k] * np.cos(t))
        return P, Q

    def polar_jacobian(Y: np.ndarray, V: np.ndarray, pvpq: np.ndarray, pq: np.ndarray) -> np.ndarray:
        """Power flow Jacobian [[dP/dθ, dP/d|V|], [dQ/dθ, dQ/d|V|]] from the element formulas.

        Args:
            Y: Bus admittance matrix.
            V: Complex bus voltages.
            pvpq: Buses whose angle is unknown (rows of P and columns of θ), PV then PQ.
            pq: Buses whose magnitude is unknown (rows of Q and columns of |V|).

        Returns:
            The square Jacobian of size len(pvpq) + len(pq).
        """
        G, B = Y.real, Y.imag
        vm, va = np.abs(V), np.angle(V)
        P, Q = power_injections(Y, V)
        na = len(pvpq)
        J = np.zeros((na + len(pq), na + len(pq)))
        # Each row is one equation (P at pvpq, then Q at pq); each column one unknown (θ, then |V|).
        rows = [("P", i) for i in pvpq] + [("Q", i) for i in pq]
        cols = [("th", k) for k in pvpq] + [("vm", k) for k in pq]
        for r, (eq, i) in enumerate(rows):
            for c, (var, k) in enumerate(cols):
                t = va[i] - va[k]
                gc_bs = G[i, k] * np.cos(t) + B[i, k] * np.sin(t)
                gs_bc = G[i, k] * np.sin(t) - B[i, k] * np.cos(t)
                if eq == "P" and var == "th":
                    J[r, c] = -Q[i] - B[i, i] * vm[i] ** 2 if i == k else vm[i] * vm[k] * gs_bc
                elif eq == "P" and var == "vm":
                    J[r, c] = P[i] / vm[i] + G[i, i] * vm[i] if i == k else vm[i] * gc_bs
                elif eq == "Q" and var == "th":
                    J[r, c] = P[i] - G[i, i] * vm[i] ** 2 if i == k else -vm[i] * vm[k] * gc_bs
                else:
                    J[r, c] = Q[i] / vm[i] - B[i, i] * vm[i] if i == k else vm[i] * gs_bc
        return J

    return index_sets, polar_jacobian, power_injections


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Checking the derivatives two ways

    Hand-derived Jacobians are where power-flow code usually goes wrong, so check them before trusting
    them. The view below evaluates the loop-based Jacobian at a non-flat operating point and compares it with:

    1. a **finite-difference** Jacobian, perturbing one unknown at a time by $h$:
       $J_{:,j} \approx [\mathbf{F}(\mathbf{x} + h\mathbf{e}_j) - \mathbf{F}(\mathbf{x})]/h$, and
    2. the course reference `powersys.powerflow.dsbus_dv`, which computes the same derivatives in complex
       matrix form, $\partial \mathbf{S}/\partial\boldsymbol\theta = j\,\mathrm{diag}(\mathbf{V})\,\overline{\mathrm{diag}(\mathbf{I}) - \mathbf{Y}\mathrm{diag}(\mathbf{V})}$
       (the MATPOWER formulation).

    Move the step size. The finite-difference error is large for big $h$ (truncation, the tangent is not
    the secant) and large again for tiny $h$ (floating-point cancellation in $F(x+h) - F(x)$).
    """)
    return


@app.cell
def _():
    fd_exp = mo.ui.slider(-13, -1, step=1, value=-7, label="log10 of finite-difference step h", show_value=True)
    return (fd_exp,)


@app.cell(hide_code=True)
def _(Ybus, bus_type, fd_exp, index_sets, polar_jacobian, power_injections):
    def fd_jacobian(Y: np.ndarray, V: np.ndarray, pvpq: np.ndarray, pq: np.ndarray, h: float) -> np.ndarray:
        """Forward-difference Jacobian of the computed injections with respect to (θ, |V|).

        Args:
            Y: Bus admittance matrix.
            V: Complex bus voltages at the expansion point.
            pvpq: Buses with unknown angle.
            pq: Buses with unknown magnitude.
            h: Perturbation size in radians or per unit.

        Returns:
            The finite-difference Jacobian, same layout as polar_jacobian.
        """
        vm0, va0 = np.abs(V), np.angle(V)

        def stacked(vm: np.ndarray, va: np.ndarray) -> np.ndarray:
            """Stack P at pvpq and Q at pq for the given polar voltages."""
            P, Q = power_injections(Y, vm * np.exp(1j * va))
            return np.concatenate([P[pvpq], Q[pq]])

        f0 = stacked(vm0, va0)
        cols = []
        for k in pvpq:
            va = va0.copy()
            va[k] += h
            cols.append((stacked(vm0, va) - f0) / h)
        for k in pq:
            vm = vm0.copy()
            vm[k] += h
            cols.append((stacked(vm, va0) - f0) / h)
        return np.column_stack(cols)

    def jacobian_check_view(log_h: int) -> mo.Html:
        """Compare the loop Jacobian with finite differences and with dsbus_dv.

        Args:
            log_h: Base-10 exponent of the finite-difference step.

        Returns:
            The rendered view.
        """
        pv, pq, pvpq = index_sets(bus_type)
        # A non-flat test point so that no derivative term vanishes by symmetry.
        V = np.array([1.02, 0.97, 1.01, 0.98, 0.96]) * np.exp(1j * np.deg2rad([0, -8, -5, -9, -7]))
        J = polar_jacobian(Ybus, V, pvpq, pq)
        dVa, dVm = dsbus_dv(Ybus, V)
        J_ref = np.block(
            [
                [dVa[np.ix_(pvpq, pvpq)].real, dVm[np.ix_(pvpq, pq)].real],
                [dVa[np.ix_(pq, pvpq)].imag, dVm[np.ix_(pq, pq)].imag],
            ]
        )
        err_ref = float(np.max(np.abs(J - J_ref)))
        hs = 10.0 ** np.arange(-13, 0)
        errs = [float(np.max(np.abs(J - fd_jacobian(Ybus, V, pvpq, pq, h)))) for h in hs]
        err_now = errs[list(np.arange(-13, 0)).index(log_h)]

        labels = [f"θ{k + 1}" for k in pvpq] + [f"|V{k + 1}|" for k in pq]
        rlabels = [f"P{k + 1}" for k in pvpq] + [f"Q{k + 1}" for k in pq]
        fig = make_subplots(1, 2, column_widths=[0.5, 0.5],
                            subplot_titles=("Jacobian at the test point (pu)", "Max |J − J_fd| vs. step h"))
        fig.add_trace(
            go.Heatmap(z=J, x=labels, y=rlabels, text=np.round(J, 2), texttemplate="%{text}",
                       colorscale="RdBu", zmid=0, showscale=False,
                       hovertemplate="∂%{y}/∂%{x} = %{z:.4f}<extra></extra>"),
            row=1, col=1,
        )
        fig.update_yaxes(autorange="reversed", row=1, col=1)
        fig.add_scatter(x=hs, y=errs, mode="lines+markers", line=dict(color=PALETTE[0]), showlegend=False,
                        row=1, col=2)
        fig.add_scatter(x=[10.0**log_h], y=[err_now], mode="markers", marker=dict(size=14, color=PALETTE[1]),
                        showlegend=False, row=1, col=2)
        fig.update_xaxes(type="log", title="h", row=1, col=2)
        fig.update_yaxes(type="log", title="max abs error", row=1, col=2)
        best = hs[int(np.argmin(errs))]
        return mo.vstack(
            [
                fd_exp,
                show_chart(fig, 420),
                stat_row(
                    [
                        (f"{err_ref:.1e}", "max |J_loops − J_dsbus_dv|"),
                        (f"{err_now:.1e}", f"max |J_loops − J_fd| at h = 1e{log_h}"),
                        (f"1e{int(np.log10(best))}", "step with the smallest FD error"),
                    ]
                ),
                mo.md(
                    f"The loop Jacobian and `dsbus_dv` agree to {err_ref:.1e}, which is rounding error: the two are "
                    f"the same derivatives written differently. Finite differences agree to {err_now:.1e} at "
                    f"h = 1e{log_h}. The error is smallest near h = 1e{int(np.log10(best))}, roughly the square root "
                    "of machine precision, as expected for a forward difference. The block structure is visible: "
                    "the large entries sit in the dP/dθ and dQ/d|V| blocks, the off-diagonal blocks are small."
                ),
                terms(
                    r"**finite difference**: slope of a secant over a small step &ensp;|&ensp; **truncation error**: "
                    r"from the curvature ignored by the secant, $O(h)$ &ensp;|&ensp; **rounding error**: from "
                    r"subtracting nearly equal numbers, $O(\epsilon/h)$"
                ),
            ]
        )

    jacobian_check_view(fd_exp.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. The Newton-Raphson solver

    The algorithm, polar form:

    1. Start from $\mathbf{x}_0$: slack and PV magnitudes at their set points, PQ magnitudes at 1.0,
       all angles 0 (**flat start**).
    2. Compute $P_i(\mathbf{x})$, $Q_i(\mathbf{x})$ and the mismatch $[\Delta\mathbf{P};\ \Delta\mathbf{Q}]$.
    3. Stop if $\max|\text{mismatch}| <$ tolerance (here $10^{-10}$ pu).
    4. Build $\mathbf{J}$, solve $\mathbf{J}\,\Delta\mathbf{x} = [\Delta\mathbf{P};\ \Delta\mathbf{Q}]$, update
       $\boldsymbol\theta \mathrel{+}= \Delta\boldsymbol\theta$ and $|\mathbf{V}| \mathrel{+}= \Delta|\mathbf{V}|$, go to 2.
    5. After convergence, compute slack $P$, $Q$ and PV-bus $Q$ from the power flow equations.
    """)
    return


@app.cell
def _(index_sets, polar_jacobian, power_injections):
    def nr_solve(
        Y: np.ndarray,
        S: np.ndarray,
        V0: np.ndarray,
        types: list[str],
        tol: float = 1e-10,
        max_iter: int = 20,
    ) -> dict:
        """Polar Newton-Raphson power flow built from the loop Jacobian.

        Args:
            Y: Bus admittance matrix.
            S: Specified net injections (generation minus load), per unit.
            V0: Starting voltages; slack and PV magnitudes and the slack angle stay fixed.
            types: 'slack', 'pv' or 'pq' for each bus.
            tol: Convergence tolerance on the largest mismatch, per unit.
            max_iter: Maximum Newton steps.

        Returns:
            Dictionary with V (final voltages), history (voltages before each step and at the end),
            mismatch (largest mismatch at each entry of history), converged and iterations.
        """
        pv, pq, pvpq = index_sets(types)
        na = len(pvpq)
        V = np.asarray(V0, dtype=complex).copy()
        history, mismatch = [V.copy()], []
        converged = False
        with np.errstate(all="ignore"):
            for _it in range(max_iter + 1):
                P, Q = power_injections(Y, V)
                dPQ = np.concatenate([S.real[pvpq] - P[pvpq], S.imag[pq] - Q[pq]])
                norm = float(np.max(np.abs(dPQ)))
                mismatch.append(norm)
                if not np.isfinite(norm):
                    break
                if norm < tol:
                    converged = True
                    break
                if _it == max_iter:
                    break
                try:
                    dx = np.linalg.solve(polar_jacobian(Y, V, pvpq, pq), dPQ)
                except np.linalg.LinAlgError:
                    break
                va, vm = np.angle(V), np.abs(V)
                va[pvpq] += dx[:na]
                vm[pq] += dx[na:]
                V = vm * np.exp(1j * va)
                history.append(V.copy())
        return {
            "V": V,
            "history": history,
            "mismatch": mismatch,
            "converged": converged,
            "iterations": len(history) - 1,
        }

    return (nr_solve,)


@app.cell
def _(S_spec, V_flat, Ybus, bus_type, nr_solve):
    nr_base = nr_solve(Ybus, S_spec, V_flat, bus_type)
    _e = np.array(nr_base["mismatch"])
    _ratio = [None] + [float(_e[k + 1] / _e[k] ** 2) for k in range(len(_e) - 1)]
    convergence_table = pl.DataFrame(
        {
            "iteration": list(range(len(_e))),
            "max mismatch (pu)": [f"{x:.3e}" for x in _e],
            "max mismatch (MW or Mvar)": [f"{100 * x:.3e}" for x in _e],
            "e_k / e_(k-1)^2": [None if r is None else f"{r:.3f}" for r in _ratio],
        }
    )
    convergence_table
    return convergence_table, nr_base


@app.cell(hide_code=True)
def _(convergence_table, nr_base):
    _e = nr_base["mismatch"]
    _r = np.array([float(x) for x in convergence_table["e_k / e_(k-1)^2"].drop_nulls()])
    _fig = go.Figure()
    _fig.add_scatter(x=list(range(len(_e))), y=_e, mode="lines+markers", line=dict(color=PALETTE[0], width=2.5),
                     marker=dict(size=10), name="NR from flat start")
    _fig.add_hline(y=1e-10, line=dict(color="gray", dash="dash"), annotation_text="tolerance 1e-10 pu")
    _fig.update_yaxes(type="log", title="largest |ΔP| or |ΔQ| (pu)", exponentformat="power")
    _fig.update_xaxes(title="iteration", dtick=1)
    _fig.update_layout(title="Quadratic convergence on a log scale", margin=dict(t=50))
    mo.vstack(
        [
            show_chart(_fig, 360),
            mo.md(
                f"NR converged in **{nr_base['iterations']} iterations** from flat start. On a log axis the curve "
                f"bends downward: the exponent roughly doubles each step ({_e[1]:.1e}, {_e[2]:.1e}, {_e[3]:.1e}, ...). "
                f"A linearly convergent method would draw a straight line. The last column of the table stays "
                f"bounded, between {_r.min():.3f} and {_r.max():.3f}, while the mismatch itself falls by "
                f"{np.log10(_e[0] / _e[-1]):.0f} orders of magnitude. That is the signature of quadratic convergence, "
                "$e_{k} \\approx C e_{k-1}^2$; for a linearly convergent method this ratio would grow without bound."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Watching the iterations

    Slide through the iterates. Iteration 0 is flat start. Bars show the current magnitudes and angles; the
    markers show the converged solution. The one-line diagram shows the line flows that the current
    voltages imply, measured at the sending end.
    """)
    return


@app.cell
def _(nr_base):
    nr_iter = mo.ui.slider(0, nr_base["iterations"], step=1, value=0, label="NR iteration", show_value=True)
    return (nr_iter,)


@app.cell(hide_code=True)
def _(branches, case, nr_base, nr_iter, ratings_mw):
    def nr_stepper_view(k: int) -> mo.Html:
        """Show the k-th Newton iterate against the converged solution.

        Args:
            k: Iteration index, 0 for the starting point.

        Returns:
            The rendered view.
        """
        V = nr_base["history"][k]
        V_end = nr_base["V"]
        names = [f"{b} {n}" for b, n in zip(case.buses["bus"], case.buses["name"], strict=True)]
        fig = make_subplots(1, 2, subplot_titles=("|V| (pu)", "angle (degrees)"))
        fig.add_bar(x=names, y=np.abs(V), marker_color=PALETTE[0], name=f"iteration {k}", row=1, col=1)
        fig.add_scatter(x=names, y=np.abs(V_end), mode="markers", marker=dict(color="black", size=11, symbol="x"),
                        name="converged", row=1, col=1)
        fig.add_bar(x=names, y=np.angle(V, deg=True), marker_color=PALETTE[2], showlegend=False, row=1, col=2)
        fig.add_scatter(x=names, y=np.angle(V_end, deg=True), mode="markers", showlegend=False,
                        marker=dict(color="black", size=11, symbol="x"), row=1, col=2)
        fig.update_yaxes(range=[0.94, 1.04], row=1, col=1)
        fig.update_yaxes(range=[-12, 1], row=1, col=2)

        flows = branch_flows(branches, V, case.base_mva)["p_from"].to_numpy()
        diag = network_diagram(case.buses, case.lines, flows_mw=flows, ratings_mw=ratings_mw,
                               bus_values=np.abs(V), bus_value_label="|V| = ", height=420)
        dv = float(np.max(np.abs(np.abs(V) - np.abs(V_end))))
        da = float(np.max(np.abs(np.angle(V, deg=True) - np.angle(V_end, deg=True))))
        mis = nr_base["mismatch"][k]
        if k == 0:
            story = (
                f"Flat start: every angle is zero, so the only real-power flows come from the small magnitude "
                f"differences at the slack and PV set points (largest {np.abs(flows).max():.1f} MW), and the largest "
                f"mismatch is {100 * mis:.1f} MW or Mvar. The voltages are already within {dv:.3f} pu of the answer, "
                "which is why flat start works on normally loaded networks."
            )
        elif k == 1:
            story = (
                f"After one step the angles are within {da:.3f}° of the answer. This first step is close to a DC power "
                f"flow (section B), which is why DC flows are a good guess. The mismatch fell to {100 * mis:.3f} MW or Mvar."
            )
        else:
            story = (
                f"Iteration {k}: largest error {dv:.1e} pu in magnitude and {da:.1e}° in angle; mismatch "
                f"{100 * mis:.1e} MW or Mvar. The bars no longer move visibly, but the digits keep doubling."
            )
        return mo.vstack(
            [
                nr_iter,
                mo.hstack([show_chart(fig, 380), show_chart(diag, 420)], widths="equal"),
                stat_row(
                    [
                        (f"{100 * mis:.2e}", "max mismatch (MW or Mvar)"),
                        (f"{dv:.1e}", "max ||V| error| (pu)"),
                        (f"{da:.1e}", "max angle error (deg)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**iterate**: the voltages after $k$ Newton steps &ensp;|&ensp; **mismatch**: specified minus "
                    r"computed injection &ensp;|&ensp; **flat start**: $|V| = 1$ (or set point), $\theta = 0$"
                ),
            ]
        )

    nr_stepper_view(nr_iter.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Sensitivity to the starting point

    The power flow equations are quadratic in the rectangular voltage components, so they can have several
    solutions. For a normally loaded network one solution sits near 1 pu (the **high-voltage** or operable
    solution) and others sit at very low voltage and large angles. Newton converges to whichever root's basin
    contains the starting point, or diverges.

    Change the starting magnitude at the PQ buses and the starting angle at every non-slack bus. Flat start
    is magnitude 1.0, angle 0.
    """)
    return


@app.cell
def _():
    start_vm = mo.ui.slider(0.1, 2.0, step=0.05, value=1.0, label="Start |V| at PQ buses (pu)", show_value=True)
    start_ang = mo.ui.slider(-120, 30, step=5, value=0, label="Start angle at non-slack buses (deg)", show_value=True)
    return start_ang, start_vm


@app.cell(hide_code=True)
def _(S_spec, V_flat, Ybus, bus_type, case, nr_base, nr_solve, start_ang, start_vm):
    def start_point_view(vm0: float, ang0: float) -> mo.Html:
        """Run NR from a user-chosen start and classify the outcome.

        Args:
            vm0: Starting magnitude at PQ buses in per unit.
            ang0: Starting angle at PV and PQ buses in degrees.

        Returns:
            The rendered view.
        """
        is_pq = np.array(bus_type) == "pq"
        vm = np.where(is_pq, vm0, np.abs(V_flat))
        va = np.where(np.array(bus_type) == "slack", 0.0, np.deg2rad(ang0))
        res = nr_solve(Ybus, S_spec, vm * np.exp(1j * va), bus_type, max_iter=30)
        V = res["V"]
        same = res["converged"] and np.allclose(V, nr_base["V"], atol=1e-6)
        if same:
            outcome = "high-voltage solution"
            story = (
                f"Converged in {res['iterations']} iterations to the same operating point as flat start "
                f"(flat start took {nr_base['iterations']}). Starts farther away cost a few extra iterations "
                "before the quadratic phase begins."
            )
        elif res["converged"]:
            outcome = "low-voltage solution"
            story = (
                f"Converged in {res['iterations']} iterations, but to a **different solution**: the lowest PQ voltage is "
                f"{np.abs(V)[is_pq].min():.3f} pu. It satisfies every power flow equation to the tolerance, yet no "
                "operator would run there: currents are several times larger and the point is on the lower half of "
                "the PV curve (section E). A solver that only checks the mismatch cannot tell the two apart, so "
                "check that voltages are plausible."
            )
        else:
            outcome = "did not converge"
            story = (
                f"No convergence in {res['iterations']} iterations; the final mismatch is "
                f"{res['mismatch'][-1]:.2e} pu. The start lies outside every root's basin of attraction, or the "
                "Jacobian became singular along the way. Commercial tools fall back to a DC power flow start or "
                "step-size control in this situation."
            )
        e = np.array(res["mismatch"], dtype=float)
        e = np.where(np.isfinite(e), e, np.nan)
        fig = make_subplots(1, 2, subplot_titles=("Mismatch history", "Solution |V| vs. flat-start solution"))
        fig.add_scatter(x=list(range(len(e))), y=e, mode="lines+markers", line=dict(color=PALETTE[1]),
                        name="this start", row=1, col=1)
        fig.add_scatter(x=list(range(len(nr_base["mismatch"]))), y=nr_base["mismatch"], mode="lines+markers",
                        line=dict(color=PALETTE[0], dash="dot"), name="flat start", row=1, col=1)
        fig.update_yaxes(type="log", exponentformat="power", title="max mismatch (pu)", row=1, col=1)
        fig.update_xaxes(title="iteration", row=1, col=1)
        labels = [str(b) for b in case.buses["bus"]]
        fig.add_bar(x=labels, y=np.abs(nr_base["V"]), marker_color="lightgray", name="flat-start solution",
                    row=1, col=2)
        if res["converged"]:
            fig.add_bar(x=labels, y=np.abs(V), marker_color=PALETTE[1], name="this start", row=1, col=2)
        fig.update_xaxes(title="bus", row=1, col=2)
        fig.update_layout(barmode="group")
        return mo.vstack(
            [
                mo.hstack([start_vm, start_ang], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (outcome, "outcome"),
                        (str(res["iterations"]), "iterations"),
                        (f"{np.abs(V).min():.3f}" if res["converged"] else "n/a", "lowest |V| (pu)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**basin of attraction**: the starting points from which Newton reaches a given root &ensp;|&ensp; "
                    r"**low-voltage solution**: a valid but inoperable root of the power flow equations"
                ),
            ]
        )

    start_point_view(start_vm.value, start_ang.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Try a start magnitude of 0.5 pu with angle $-90°$ to land on the low-voltage solution, and 0.3 pu with
    angle 0 to see divergence. The practical lessons: start from flat or from a previous solution (a
    **warm start**, which is what real-time and market tools do interval to interval), and always sanity-check
    the voltages of a converged case.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Load growth, the PV curve and voltage collapse

    Scale every load ($P$ and $Q$ together, constant power factor) and the bus 3 generator's dispatch by
    a factor $\lambda$; the slack bus supplies the rest plus losses. As $\lambda$ grows, PQ-bus voltages
    fall, Newton needs more iterations, and beyond a critical $\lambda$ no solution exists at all.

    The reason is the same as the one-dimensional example in section A: power delivered over a reactance
    cannot exceed a maximum. At that maximum the Jacobian is singular, the PV curve $|V|(\lambda)$ has a
    vertical tangent (the **nose**), and the two solutions, high-voltage and low-voltage, merge. The smallest
    singular value of $\mathbf{J}$ is a direct measure of how close the case is to the nose.
    """)
    return


@app.cell
def _(case):
    def scaled_injection(lam: float) -> np.ndarray:
        """Net injections with loads and the PV generator dispatch scaled by lam.

        Args:
            lam: Load scaling factor; 1.0 is the base case.

        Returns:
            Complex per-unit injections, generation minus load.
        """
        B = case.buses
        load = (B["pd_mw"].to_numpy() + 1j * B["qd_mvar"].to_numpy()) / case.base_mva
        gen = B["pg_mw"].to_numpy() / case.base_mva
        return lam * (gen - load)

    load_scale = mo.ui.slider(1.0, 3.0, step=0.05, value=1.0, label="Load scaling λ", show_value=True)
    return load_scale, scaled_injection


@app.cell(hide_code=True)
def _(
    V_flat,
    Ybus,
    bus_type,
    case,
    index_sets,
    load_scale,
    nr_solve,
    polar_jacobian,
    scaled_injection,
):
    def load_scaling_view(lam: float) -> mo.Html:
        """NR from flat start at load scaling lam, with iteration count and Jacobian conditioning.

        Args:
            lam: Load scaling factor.

        Returns:
            The rendered view.
        """
        res = nr_solve(Ybus, scaled_injection(lam), V_flat, bus_type, max_iter=30)
        _pv, pq, pvpq = index_sets(bus_type)
        V = res["V"]
        smin = (
            float(np.linalg.svd(polar_jacobian(Ybus, V, pvpq, pq), compute_uv=False).min())
            if res["converged"]
            else float("nan")
        )
        e = np.array(res["mismatch"], dtype=float)
        e = np.where(np.isfinite(e), e, np.nan)
        fig = make_subplots(1, 2, subplot_titles=("Mismatch history", "Bus voltage magnitudes"))
        fig.add_scatter(x=list(range(len(e))), y=e, mode="lines+markers", line=dict(color=PALETTE[0]),
                        showlegend=False, row=1, col=1)
        fig.update_yaxes(type="log", exponentformat="power", title="max mismatch (pu)", row=1, col=1)
        fig.update_xaxes(title="iteration", row=1, col=1)
        labels = [f"{b} {n}" for b, n in zip(case.buses["bus"], case.buses["name"], strict=True)]
        fig.add_bar(x=labels, y=np.abs(V) if res["converged"] else [0] * case.n_bus,
                    marker_color=PALETTE[2], showlegend=False, row=1, col=2)
        fig.add_hline(y=0.95, line=dict(color="gray", dash="dash"), row=1, col=2)
        fig.update_yaxes(range=[0.6, 1.05], title="|V| (pu)", row=1, col=2)
        total_load = lam * case.buses["pd_mw"].sum()
        if res["converged"]:
            story = (
                f"At λ = {lam:.2f} (total load {total_load:.0f} MW), NR converged in {res['iterations']} iterations "
                f"from flat start. The lowest voltage is {np.abs(V).min():.3f} pu and the smallest singular value of "
                f"the Jacobian is {smin:.3f}. As λ approaches the nose this number heads to zero, each Newton step "
                "solves a nearly singular system, and the iteration count rises."
            )
        else:
            story = (
                f"At λ = {lam:.2f} (total load {total_load:.0f} MW), NR **did not converge** in {res['iterations']} "
                "iterations from flat start. Either the case is past the nose, where no solution exists, or flat start "
                "is too far from a solution that does exist. The gated sweep below separates the two by warm-starting "
                "each λ from the previous solution."
            )
        return mo.vstack(
            [
                load_scale,
                show_chart(fig, 360),
                stat_row(
                    [
                        ("yes" if res["converged"] else "no", "converged"),
                        (str(res["iterations"]), "iterations"),
                        (f"{np.abs(V).min():.3f}" if res["converged"] else "n/a", "lowest |V| (pu)"),
                        (f"{smin:.3f}" if res["converged"] else "n/a", "smallest singular value of J"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**λ**: load scaling factor &ensp;|&ensp; **singular value**: $\sigma_\text{min}(\mathbf{J}) = 0$ "
                    r"means $\mathbf{J}$ is singular &ensp;|&ensp; **nose**: the maximum loadability point of the PV curve"
                ),
            ]
        )

    load_scaling_view(load_scale.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Tracing the PV curve (gated)

    The button runs a sweep: starting at $\lambda = 1$, it increases $\lambda$, solves NR warm-started from
    the previous solution, and halves the step whenever NR fails, until the step is below $10^{-4}$. The last
    converged point approximates the nose. This is a simple version of **continuation power flow**, which
    PowerWorld's PV tool and PSS/E's PV analysis implement with a predictor-corrector that can also round the
    nose and trace the lower half of the curve.
    """)
    return


@app.cell
def _():
    pv_run = mo.ui.run_button(label="Trace the PV curve")
    pv_run
    return (pv_run,)


@app.cell
def _(V_flat, Ybus, bus_type, index_sets, nr_solve, polar_jacobian, pv_run, scaled_injection):
    mo.stop(not pv_run.value, mo.md("Press **Trace the PV curve** to run the sweep."))
    _pv, _pq, _pvpq = index_sets(bus_type)
    _lam, _step, _V = 1.0, 0.1, V_flat.copy()
    _rows = []
    while _step > 1e-4:
        _res = nr_solve(Ybus, scaled_injection(_lam), _V, bus_type, max_iter=15)
        # A converged point far below 0.5 pu is the low-voltage root, not the next point on the upper curve.
        if _res["converged"] and np.abs(_res["V"]).min() > 0.5:
            _V = _res["V"]
            _sv = np.linalg.svd(polar_jacobian(Ybus, _V, _pvpq, _pq), compute_uv=False).min()
            _rows.append([_lam, _res["iterations"], float(_sv), *np.abs(_V)])
            _lam += _step
        else:
            _lam -= _step
            _step /= 2
            _lam += _step
    pv_curve = pl.DataFrame(
        _rows, schema=["lam", "iterations", "sigma_min", "v1", "v2", "v3", "v4", "v5"], orient="row"
    )
    return (pv_curve,)


@app.cell(hide_code=True)
def _(case, load_scale, pv_curve):
    def pv_curve_view(lam_marker: float) -> mo.Html:
        """Draw the traced PV curves and the Jacobian's smallest singular value.

        Args:
            lam_marker: Current value of the load scaling slider, marked on the curves.

        Returns:
            The rendered view.
        """
        lam_nose = float(pv_curve["lam"].max())
        fig = make_subplots(1, 2, subplot_titles=("PV curves (upper branch)", "σ_min(J) along the curve"))
        for i, b in enumerate([2, 4, 5]):
            fig.add_scatter(x=pv_curve["lam"], y=pv_curve[f"v{b}"], mode="lines",
                            line=dict(color=PALETTE[i], width=2.5), name=f"bus {b}", row=1, col=1)
        fig.add_scatter(x=pv_curve["lam"], y=pv_curve["sigma_min"], mode="lines",
                        line=dict(color=PALETTE[3], width=2.5), name="σ_min(J)", row=1, col=2)
        for col in (1, 2):
            fig.add_vline(x=lam_marker, line=dict(color="gray", dash="dot"), row=1, col=col)
            fig.add_vline(x=lam_nose, line=dict(color=PALETTE[1], dash="dash"), row=1, col=col)
        fig.update_xaxes(title="λ", row=1, col=1)
        fig.update_xaxes(title="λ", row=1, col=2)
        fig.update_yaxes(title="|V| (pu)", row=1, col=1)
        fig.update_yaxes(title="smallest singular value", rangemode="tozero", row=1, col=2)
        nose_row = pv_curve.filter(pl.col("lam") == lam_nose)
        base_mw = case.buses["pd_mw"].sum()
        # Sweep point closest to halfway between the base case and the nose.
        mid = pv_curve.with_columns(gap=(pl.col("lam") - (1 + lam_nose) / 2).abs()).sort("gap").row(0, named=True)
        first = pv_curve.row(0, named=True)
        return mo.vstack(
            [
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{lam_nose:.4f}", "λ at the nose"),
                        (f"{lam_nose * base_mw:.0f} MW", "total load at the nose"),
                        (f"{nose_row['v5'][0]:.3f} pu", "bus 5 |V| at the nose"),
                        (f"{pv_curve.height}", "converged sweep points"),
                    ]
                ),
                mo.md(
                    f"The network can serve at most about λ = {lam_nose:.3f} times the base load "
                    f"({lam_nose * base_mw:.0f} MW against {base_mw:.0f} MW). At the nose bus 5 is at "
                    f"{nose_row['v5'][0]:.3f} pu. Halfway there, at λ = {mid['lam']:.2f}, it is at {mid['v5']:.3f} pu: "
                    f"the first half of the load growth lowers bus 5 by {first['v5'] - mid['v5']:.3f} pu and the second "
                    f"half by {mid['v5'] - nose_row['v5'][0]:.3f} pu, so the voltage falls steeply only near the end. "
                    f"σ_min(J) goes from {first['sigma_min']:.3f} at the base case to {mid['sigma_min']:.3f} halfway "
                    f"and {nose_row['sigma_min'][0]:.4f} at the last converged point. It reaches zero exactly at the "
                    "nose, which is why proximity-to-collapse indices are built from the Jacobian rather than from a "
                    f"voltage threshold. The dotted line is the slider value λ = {lam_marker:.2f} from the view above."
                ),
                mo.md(
                    "**Market connection.** Many WECC and other interface limits are not thermal but voltage-stability "
                    "limits: planners trace PV curves for increasing transfers and set the operating limit a margin "
                    "below the nose. Those limits enter market models as fixed or nomogram-based interface "
                    "constraints, which a DC OPF cannot derive on its own because it has no voltage magnitudes."
                ),
                terms(
                    r"**PV curve**: voltage vs. load or transfer level &ensp;|&ensp; **voltage collapse**: loss of a "
                    r"solution as load passes the nose &ensp;|&ensp; **continuation power flow**: predictor-corrector "
                    r"tracing of the PV curve through the nose"
                ),
            ]
        )

    pv_curve_view(load_scale.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Generator reactive limits: PV-to-PQ switching

    A PV bus holds $|V|$ at its set point by producing whatever $Q$ is needed. A real generator has a
    reactive capability $Q_\text{min} \le Q_g \le Q_\text{max}$ (the capability curve). The standard
    outer loop:

    1. Solve NR with all generators as PV.
    2. For each PV bus compute $Q_g = Q_i(\mathbf{x}) + Q_d$. If $Q_g > Q_\text{max}$, convert the bus to PQ with
       $Q_g$ fixed at $Q_\text{max}$ (likewise for $Q_\text{min}$). Its voltage is now free to drop.
    3. Re-solve, warm-started, and repeat until no bus changes type.

    Production tools also allow a PQ bus to switch back to PV if its voltage recovers past the set point.
    The view below implements steps 1 to 3 for the generator at bus 3.
    """)
    return


@app.cell
def _(case, nr_solve, power_injections):
    def nr_with_q_limits(
        Y: np.ndarray,
        S: np.ndarray,
        V0: np.ndarray,
        types: list[str],
        q_load: np.ndarray,
        q_min: np.ndarray,
        q_max: np.ndarray,
    ) -> tuple[dict, list[str], np.ndarray]:
        """Newton-Raphson with PV-to-PQ switching at generator reactive limits.

        Args:
            Y: Bus admittance matrix.
            S: Specified injections, per unit.
            V0: Starting voltages.
            types: Initial bus types.
            q_load: Reactive load at each bus, per unit.
            q_min: Lower reactive limit of the generator at each bus, per unit (-inf if none).
            q_max: Upper reactive limit of the generator at each bus, per unit (inf if none).

        Returns:
            (NR result, final bus types, generator reactive output per bus in per unit).
        """
        types = list(types)
        S = np.asarray(S, dtype=complex).copy()
        V = np.asarray(V0, dtype=complex)
        for _round in range(len(types) + 1):
            res = nr_solve(Y, S, V, types)
            V = res["V"]
            q_gen = power_injections(Y, V)[1] + q_load
            changed = False
            for i, t in enumerate(types):
                if t == "pv" and (q_gen[i] > q_max[i] or q_gen[i] < q_min[i]):
                    q_lim = q_max[i] if q_gen[i] > q_max[i] else q_min[i]
                    types[i] = "pq"
                    S[i] = S[i].real + 1j * (q_lim - q_load[i])
                    changed = True
            if not changed:
                break
        return res, types, power_injections(Y, V)[1] + q_load

    q_load_pu = case.buses["qd_mvar"].to_numpy() / case.base_mva
    return nr_with_q_limits, q_load_pu


@app.cell
def _():
    q_max_mvar = mo.ui.slider(20, 150, step=5, value=60, label="Bus 3 generator Q_max (Mvar)", show_value=True)
    q_enforce = mo.ui.switch(label="Enforce reactive limits", value=True)
    return q_enforce, q_max_mvar


@app.cell(hide_code=True)
def _(
    S_spec,
    V_flat,
    Ybus,
    bus_type,
    case,
    nr_base,
    nr_with_q_limits,
    q_enforce,
    q_load_pu,
    q_max_mvar,
):
    def q_limit_view(qmax: float, enforce: bool) -> mo.Html:
        """Solve with and without the bus 3 reactive limit and compare voltages.

        Args:
            qmax: Upper reactive limit of the bus 3 generator in Mvar.
            enforce: Whether to apply PV-to-PQ switching.

        Returns:
            The rendered view.
        """
        n = case.n_bus
        q_hi = np.full(n, np.inf)
        q_lo = np.full(n, -np.inf)
        if enforce:
            q_hi[2], q_lo[2] = qmax / case.base_mva, -qmax / case.base_mva
        res, types, q_gen = nr_with_q_limits(Ybus, S_spec, V_flat, bus_type, q_load_pu, q_lo, q_hi)
        q_unlim = (nr_base["V"] * np.conj(Ybus @ nr_base["V"])).imag[2] * case.base_mva
        labels = [f"{b} {nm}" for b, nm in zip(case.buses["bus"], case.buses["name"], strict=True)]
        fig = go.Figure()
        fig.add_bar(x=labels, y=np.abs(nr_base["V"]), marker_color="lightgray", name="no reactive limit")
        fig.add_bar(x=labels, y=np.abs(res["V"]), marker_color=PALETTE[0], name="current setting",
                    text=[f"{x:.4f}" for x in np.abs(res["V"])], textposition="outside")
        fig.update_yaxes(title="|V| (pu)", range=[min(0.9, float(np.abs(res["V"]).min()) - 0.02), 1.05])
        fig.update_layout(barmode="group", title="Voltage profile with and without the limit", margin=dict(t=50))
        switched = types[2] == "pq"
        if switched:
            story = (
                f"Without a limit, bus 3 needs {q_unlim:.1f} Mvar to hold {abs(V_flat[2]):.2f} pu. With "
                f"Q_max = {qmax} Mvar the generator hits its limit, bus 3 switches to **PQ** with Q fixed at "
                f"{q_gen[2] * case.base_mva:.1f} Mvar, and its voltage drops to {abs(res['V'][2]):.4f} pu. "
                f"The load buses fall with it; bus 2 goes from {abs(nr_base['V'][1]):.4f} to {abs(res['V'][1]):.4f} pu."
            )
        else:
            story = (
                f"Bus 3 stays **PV**: it produces {q_gen[2] * case.base_mva:.1f} Mvar, "
                + (f"inside its {qmax} Mvar limit." if enforce else "with no limit applied.")
                + f" Its voltage holds at {abs(res['V'][2]):.4f} pu."
            )
        return mo.vstack(
            [
                mo.hstack([q_max_mvar, q_enforce], justify="start", gap=2),
                show_chart(fig, 360),
                stat_row(
                    [
                        (types[2].upper(), "bus 3 type after solve"),
                        (f"{q_gen[2] * case.base_mva:.1f} Mvar", "bus 3 generator Q"),
                        (f"{abs(res['V'][2]):.4f} pu", "bus 3 |V|"),
                        (f"{np.abs(res['V']).min():.4f} pu", "lowest |V|"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**capability curve**: a generator's allowed $(P, Q)$ region &ensp;|&ensp; **PV-to-PQ switching**: "
                    r"replacing the voltage set point with a fixed $Q$ at the limit"
                ),
            ]
        )

    q_limit_view(q_max_mvar.value, q_enforce.value)
    return


@app.cell
def _(S_spec, V_flat, Ybus, bus_type, case, nr_with_q_limits, q_load_pu):
    # pandapower check at a fixed 60 Mvar limit; computed once, independent of the sliders.
    _qlim = 60.0
    _net = cases.to_pandapower(case)
    _net.gen["max_q_mvar"] = _qlim
    _net.gen["min_q_mvar"] = -_qlim
    pp.runpp(_net, enforce_q_lims=True, init="flat", tolerance_mva=1e-9, numba=False)
    _hi = np.full(case.n_bus, np.inf)
    _lo = np.full(case.n_bus, -np.inf)
    _hi[2], _lo[2] = _qlim / case.base_mva, -_qlim / case.base_mva
    _res, _types, _q = nr_with_q_limits(Ybus, S_spec, V_flat, bus_type, q_load_pu, _lo, _hi)
    _pp_vm = _net.res_bus["vm_pu"].to_numpy()
    _diff = float(np.max(np.abs(np.abs(_res["V"]) - _pp_vm)))
    mo.vstack(
        [
            pl.DataFrame(
                {
                    "bus": case.buses["bus"],
                    "|V| this notebook": np.round(np.abs(_res["V"]), 6),
                    "|V| pandapower (enforce_q_lims)": np.round(_pp_vm, 6),
                }
            ),
            mo.md(
                f"With a {_qlim:.0f} Mvar limit, pandapower's `enforce_q_lims=True` and the outer loop above agree to "
                f"{_diff:.1e} pu in |V|. pandapower reports the generator at {_net.res_gen['q_mvar'].iloc[0]:.1f} Mvar."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Market connection.** Reactive limits are why a unit's MW and Mvar cannot be dispatched independently,
    and why reliability-must-run and voltage-support contracts exist for units in load pockets. A DC market
    model ignores all of this; the AC feasibility check that follows a market run (or the AC OPF in some
    ISOs) is where these limits bind.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. Other solution methods: Gauss-Seidel and fast decoupled

    **Gauss-Seidel (GS)** rearranges each bus's equation $S_i^* = V_i^* \sum_k Y_{ik}V_k$ into a fixed-point
    update,

    $$V_i \leftarrow \frac{1}{Y_{ii}}\left(\frac{S_i^*}{V_i^*} - \sum_{k\ne i} Y_{ik} V_k\right),$$

    sweeping through the buses and using new values as soon as they are available. PV buses first compute
    $Q_i$ from the current voltages, then rescale $|V_i|$ to the set point. Each sweep is cheap, but
    convergence is linear and slows as the network grows. An acceleration factor $\alpha$ (over-relaxation,
    $V_i \leftarrow V_i + \alpha(V_i^\text{new} - V_i)$) helps. GS appears in older textbooks and hand
    calculations; production tools use Newton variants.

    **Fast decoupled load flow (FDLF)** uses the observations from section B: on high-voltage networks
    $\mathbf{N}$ and $\mathbf{M}$ are small, and near flat start $\mathbf{H} \approx \mathbf{B}'$ and
    $\mathbf{L} \approx \mathbf{B}''$ are constant. The iteration alternates

    $$\mathbf{B}'\,\Delta\boldsymbol\theta = \Delta\mathbf{P}/|\mathbf{V}|, \qquad \mathbf{B}''\,\Delta|\mathbf{V}| = \Delta\mathbf{Q}/|\mathbf{V}|,$$

    with $\mathbf{B}'$ built from $1/x$ only (no $r$, no shunts; the "XB" variant) and $\mathbf{B}'' = -\operatorname{Im}\mathbf{Y}$
    on the PQ buses. Both matrices are factored **once**. Convergence is linear but each iteration is
    a pair of back-substitutions, so FDLF is used where many similar solves are needed, such as contingency
    screening. Note that $\mathbf{B}'$ is the DC power flow matrix.
    """)
    return


@app.cell
def _(index_sets, power_injections):
    def gauss_seidel(
        Y: np.ndarray, S: np.ndarray, V0: np.ndarray, types: list[str], alpha: float = 1.0,
        tol: float = 1e-8, max_iter: int = 500,
    ) -> tuple[np.ndarray, list[float]]:
        """Gauss-Seidel power flow with acceleration.

        Args:
            Y: Bus admittance matrix.
            S: Specified injections, per unit.
            V0: Starting voltages; PV magnitudes are held at their starting values.
            types: 'slack', 'pv' or 'pq' for each bus.
            alpha: Acceleration (over-relaxation) factor.
            tol: Tolerance on the largest P or Q mismatch, per unit.
            max_iter: Maximum sweeps.

        Returns:
            (voltages, largest mismatch before each sweep).
        """
        _pv, pq, pvpq = index_sets(types)
        V = np.asarray(V0, dtype=complex).copy()
        vset = np.abs(V)
        history = []
        for _it in range(max_iter):
            P, Q = power_injections(Y, V)
            history.append(float(max(np.abs(S.real[pvpq] - P[pvpq]).max(), np.abs(S.imag[pq] - Q[pq]).max())))
            if history[-1] < tol:
                break
            for i in pvpq:
                Si = S[i]
                if types[i] == "pv":
                    Si = S[i].real + 1j * float(np.imag(V[i] * np.conj(Y[i] @ V)))
                v_new = (np.conj(Si) / np.conj(V[i]) - (Y[i] @ V - Y[i, i] * V[i])) / Y[i, i]
                V[i] = V[i] + alpha * (v_new - V[i])
                if types[i] == "pv":
                    V[i] = vset[i] * V[i] / abs(V[i])
        return V, history

    def fast_decoupled(
        Y: np.ndarray, branches_xb: pl.DataFrame, S: np.ndarray, V0: np.ndarray, types: list[str],
        tol: float = 1e-8, max_iter: int = 100,
    ) -> tuple[np.ndarray, list[float]]:
        """Fast decoupled (XB) power flow with constant, pre-factored B' and B''.

        Args:
            Y: Bus admittance matrix.
            branches_xb: Branch table used to build B' from reactances only.
            S: Specified injections, per unit.
            V0: Starting voltages.
            types: 'slack', 'pv' or 'pq' for each bus.
            tol: Tolerance on the largest P or Q mismatch, per unit.
            max_iter: Maximum iterations (each is one P half-step and one Q half-step).

        Returns:
            (voltages, largest mismatch before each iteration).
        """
        _pv, pq, pvpq = index_sets(types)
        n = len(V0)
        xb = branches_xb.with_columns(r=0.0, b=0.0)
        B_p = -build_ybus(n, xb).imag[np.ix_(pvpq, pvpq)]
        B_pp = -Y.imag[np.ix_(pq, pq)]
        lu_p, lu_pp = sla.lu_factor(B_p), sla.lu_factor(B_pp)
        V = np.asarray(V0, dtype=complex).copy()
        history = []
        for _it in range(max_iter):
            P, Q = power_injections(Y, V)
            dP, dQ = S.real - P, S.imag - Q
            history.append(float(max(np.abs(dP[pvpq]).max(), np.abs(dQ[pq]).max())))
            if history[-1] < tol:
                break
            vm, va = np.abs(V), np.angle(V)
            va[pvpq] += sla.lu_solve(lu_p, dP[pvpq] / vm[pvpq])
            V = vm * np.exp(1j * va)
            Q = power_injections(Y, V)[1]
            vm[pq] += sla.lu_solve(lu_pp, (S.imag - Q)[pq] / vm[pq])
            V = vm * np.exp(1j * va)
        return V, history

    return fast_decoupled, gauss_seidel


@app.cell
def _():
    gs_alpha = mo.ui.slider(1.0, 1.9, step=0.05, value=1.0, label="Gauss-Seidel acceleration α", show_value=True)
    return (gs_alpha,)


@app.cell(hide_code=True)
def _(S_spec, V_flat, Ybus, branches, bus_type, fast_decoupled, gauss_seidel, gs_alpha, nr_base):
    def methods_view(alpha: float) -> mo.Html:
        """Compare mismatch histories of NR, fast decoupled and Gauss-Seidel.

        Args:
            alpha: Gauss-Seidel acceleration factor.

        Returns:
            The rendered view.
        """
        V_gs, h_gs = gauss_seidel(Ybus, S_spec, V_flat, bus_type, alpha=alpha)
        V_fd, h_fd = fast_decoupled(Ybus, branches, S_spec, V_flat, bus_type)
        V_nr = nr_base["V"]
        fig = go.Figure()
        for name, h, color in [("Newton-Raphson", nr_base["mismatch"], PALETTE[0]),
                               ("Fast decoupled (XB)", h_fd, PALETTE[2]),
                               (f"Gauss-Seidel, α = {alpha:.2f}", h_gs, PALETTE[1])]:
            fig.add_scatter(x=list(range(len(h))), y=h, mode="lines+markers", name=name,
                            line=dict(color=color, width=2.5), marker=dict(size=5))
        fig.add_hline(y=1e-8, line=dict(color="gray", dash="dash"), annotation_text="1e-8 pu")
        fig.update_yaxes(type="log", exponentformat="power", title="largest mismatch (pu)")
        fig.update_xaxes(title="iteration")
        fig.update_layout(title="Convergence of three power flow methods", margin=dict(t=50))
        gs_ok = h_gs[-1] < 1e-8
        tbl = pl.DataFrame(
            {
                "method": ["Newton-Raphson", "Fast decoupled (XB)", f"Gauss-Seidel (α = {alpha:.2f})"],
                "iterations": [nr_base["iterations"], len(h_fd) - 1, len(h_gs) - 1],
                "converged": [True, h_fd[-1] < 1e-8, gs_ok],
                "max |V − V_NR| (pu)": [0.0, float(np.max(np.abs(V_fd - V_nr))), float(np.max(np.abs(V_gs - V_nr)))],
            }
        )
        return mo.vstack(
            [
                gs_alpha,
                mo.hstack([show_chart(fig, 380), tbl], widths=[0.6, 0.4]),
                mo.md(
                    f"All three reach the same voltages. NR needs {nr_base['iterations']} iterations, FDLF "
                    f"{len(h_fd) - 1} and Gauss-Seidel {len(h_gs) - 1} at α = {alpha:.2f}"
                    + ("" if gs_ok else " (stopped at the iteration cap without converging)")
                    + ". FDLF and GS plot as straight lines on the log axis (linear convergence); NR curves downward. "
                    "Iteration counts are not the whole cost: an NR iteration rebuilds and factors the Jacobian, an "
                    "FDLF iteration reuses two factorizations, and a GS sweep touches each bus once."
                ),
                terms(
                    r"**linear convergence**: error shrinks by a roughly constant factor per iteration &ensp;|&ensp; "
                    r"**over-relaxation**: stepping past the plain fixed-point update by $\alpha > 1$ &ensp;|&ensp; "
                    r"**$\mathbf{B}', \mathbf{B}''$**: constant FDLF matrices for the P-θ and Q-V half steps"
                ),
            ]
        )

    methods_view(gs_alpha.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## H. Verification against pandapower and PyPSA

    The from-scratch solver is now compared with two libraries built independently from the same case data
    (`cases.to_pandapower` and `cases.to_pypsa`). pandapower uses NR with its own Y-bus built from
    line parameters in ohms per km and nF per km; PyPSA's `n.pf()` uses NR on a Y-bus built from line $r$,
    $x$ in ohms and $b$ in siemens. Agreement to many decimal places means the per-unit conversion, the line
    charging split and the solver all match.
    """)
    return


@app.cell
def _(case, nr_base):
    pp_net = cases.to_pandapower(case)
    pp.runpp(pp_net, algorithm="nr", init="flat", tolerance_mva=1e-9, numba=False)
    pp_bus = pl.from_pandas(pp_net.res_bus[["vm_pu", "va_degree"]])

    _n = cases.to_pypsa(case)
    _n.pf()
    _pypsa_vm = _n.buses_t.v_mag_pu.iloc[0].to_numpy()
    _pypsa_va = np.degrees(_n.buses_t.v_ang.iloc[0].to_numpy())

    library_compare = pl.DataFrame(
        {
            "bus": case.buses["bus"],
            "|V| scratch": np.abs(nr_base["V"]),
            "|V| pandapower": pp_bus["vm_pu"],
            "|V| PyPSA": _pypsa_vm,
            "angle scratch (deg)": np.angle(nr_base["V"], deg=True),
            "angle pandapower (deg)": pp_bus["va_degree"],
            "angle PyPSA (deg)": _pypsa_va,
        }
    )
    library_compare
    return library_compare, pp_bus


@app.cell(hide_code=True)
def _(library_compare, pp_net):
    _d = library_compare
    _vm_pp = float((_d["|V| scratch"] - _d["|V| pandapower"]).abs().max())
    _va_pp = float((_d["angle scratch (deg)"] - _d["angle pandapower (deg)"]).abs().max())
    _vm_py = float((_d["|V| scratch"] - _d["|V| PyPSA"]).abs().max())
    _va_py = float((_d["angle scratch (deg)"] - _d["angle PyPSA (deg)"]).abs().max())
    _slack_mw = float(pp_net.res_ext_grid["p_mw"].iloc[0])
    _loss_mw = float(pp_net.res_line["pl_mw"].sum())
    mo.vstack(
        [
            stat_row(
                [
                    (f"{_vm_pp:.1e}", "max ||V| diff| vs. pandapower (pu)"),
                    (f"{_va_pp:.1e}", "max angle diff vs. pandapower (deg)"),
                    (f"{_vm_py:.1e}", "max ||V| diff| vs. PyPSA (pu)"),
                    (f"{_va_py:.1e}", "max angle diff vs. PyPSA (deg)"),
                ]
            ),
            mo.md(
                f"Differences are at the level of the solver tolerances, far below the four decimal places the "
                f"checkpoint asks for. pandapower reports the slack (external grid) supplying {_slack_mw:.2f} MW "
                f"and line losses summing to {_loss_mw:.2f} MW (exercise 5 asks you to get the losses from the "
                "bus injections instead)."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Hands-on with PowerWorld.** Glover, Overbye, Sarma and Birchfield ship PowerWorld Simulator cases with
    the power flow chapter. The worked examples on the five-bus and 37-bus systems are a good next step: solve
    the case, open the Jacobian and mismatch displays (Case Information), lower a generator's Mvar limit and
    watch the bus switch from PV to PQ, and use the PV tool to trace a curve like the one in section E.
    Reproduce one of their small cases in this notebook's `nr_solve` and compare the bus voltages.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** For $f(\delta) = 2\sin\delta - 1$ (the section A example with $P_\text{spec} = 1$ pu),
    start Newton at $\delta_0 = 0$ and take two steps. What is $\delta_2$ in degrees?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("δ2 (degrees)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _d1 = 0.0 - (2 * np.sin(0.0) - 1) / (2 * np.cos(0.0))
    _d2 = _d1 - (2 * np.sin(_d1) - 1) / (2 * np.cos(_d1))
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, np.rad2deg(_d2), unit="°", hint="Work in radians; convert only at the end."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $f'(\delta) = 2\cos\delta$. Step 1: $\delta_1 = 0 - (0 - 1)/2 = {_d1:.4f}$ rad.
    Step 2: $\delta_2 = \delta_1 - (2\sin\delta_1 - 1)/(2\cos\delta_1) = {_d2:.6f}$ rad $= {np.rad2deg(_d2):.4f}°$.
    The exact root is $\arcsin(0.5) = 30°$, so after two steps the error is
    ${abs(np.rad2deg(_d2) - 30):.2e}°$.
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
    **Exercise 2.** The generator at bus 3 hits its reactive limit and bus 3 becomes a PQ bus. How many
    equations does the five-bus Newton-Raphson now solve (the size of the Jacobian)?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("Number of equations")
    return (ex2,)


@app.cell(hide_code=True)
def _(bus_type, ex2):
    _types = ["pq" if t == "pv" else t for t in bus_type]
    _n = _types.count("pv") + 2 * _types.count("pq")
    _n0 = bus_type.count("pv") + 2 * bus_type.count("pq")
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _n, hint="Count one equation per PV bus and two per PQ bus."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        f"""
    Before switching: {bus_type.count("pv")} PV and {bus_type.count("pq")} PQ buses give {_n0} equations.
    After bus 3 becomes PQ there are {_types.count("pq")} PQ buses and no PV buses, so the count is
    2 × {_types.count("pq")} = {_n}. The new unknown is |V3|; the new equation is the Q balance at bus 3 with
    Q fixed at the limit.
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
    **Exercise 3.** At the flat start of the five-bus case, what is the Jacobian entry
    $\partial P_2/\partial\theta_2$ (bus 2, Metro), in per unit? Use the diagonal formula from section B.
    Compare it with $-B_{22}$.
    """)
    return


@app.cell
def _():
    ex3 = answer_box("∂P2/∂θ2 (pu)")
    return (ex3,)


@app.cell(hide_code=True)
def _(V_flat, Ybus, branches, ex3, power_injections):
    _P, _Q = power_injections(Ybus, V_flat)
    _B22 = Ybus.imag[1, 1]
    _h = -_Q[1] - _B22 * abs(V_flat[1]) ** 2
    _at2 = branches.filter((pl.col("from_bus") == 1) | (pl.col("to_bus") == 1))
    _charging = float((_at2["b"] / 2).sum())
    _series = float((_at2["x"] / (_at2["r"] ** 2 + _at2["x"] ** 2)).sum())
    _dc = float((1 / _at2["x"]).sum())
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _h, hint="H_ii = −Q_i − B_ii |V_i|², with Q_i computed at flat start."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    At flat start $|V_2| = 1$ and all angles are zero. The power flow equations give
    $Q_2 = {_Q[1]:.4f}$ pu and the Y-bus gives $B_{{22}} = {_B22:.4f}$ pu, so
    $\partial P_2/\partial\theta_2 = -Q_2 - B_{{22}} = {_h:.4f}$ pu, against $-B_{{22}} = {-_B22:.4f}$ pu.

    Where the difference comes from: $-B_{{22}}$ is the sum of the series susceptances
    $\sum x/(r^2+x^2) = {_series:.4f}$ minus the line charging $\sum b/2 = {_charging:.4f}$ at bus 2.
    The $-Q_2$ term adds the charging back and a further {_h - _series:.4f} pu because buses 1 and 3 sit at
    their set points above 1 pu. What remains is close to the DC power flow diagonal of week 7,
    $\sum 1/x = {_dc:.4f}$ pu (which also drops $r$). This is the sense in which one flat-start Newton step on
    the angles is a DC power flow.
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
    **Exercise 4.** In the solved base case (no reactive limits), how much reactive power does the generator
    at bus 3 produce, in Mvar?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("Q_g at bus 3 (Mvar)")
    return (ex4,)


@app.cell(hide_code=True)
def _(Ybus, case, ex4, nr_base, power_injections):
    _P, _Q = power_injections(Ybus, nr_base["V"])
    _qd = case.buses["qd_mvar"][2]
    _qg = _Q[2] * case.base_mva + _qd
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _qg, unit="Mvar", hint="Q_g = Q_i(solution) + Q_d at bus 3."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Evaluate $Q_3 = \sum_k |V_3||V_k|(G_{{3k}}\sin\theta_{{3k}} - B_{{3k}}\cos\theta_{{3k}})$ at the converged voltages:
    $Q_3 = {_Q[2]:.4f}$ pu $= {_Q[2] * case.base_mva:.2f}$ Mvar. Bus 3 has {_qd:.0f} Mvar of load, so the generator
    produces {_qg:.2f} Mvar. This is the number section F compares with the reactive limit.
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
    **Exercise 5.** What are the total real-power losses of the base case, in MW? (Hint: the losses are the
    sum of all bus injections.)
    """)
    return


@app.cell
def _():
    ex5 = answer_box("Losses (MW)")
    return (ex5,)


@app.cell(hide_code=True)
def _(Ybus, case, ex5, nr_base, power_injections):
    _P, _Q = power_injections(Ybus, nr_base["V"])
    _loss = _P.sum() * case.base_mva
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _loss, unit="MW", hint="Slack P plus the other net injections."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    The slack supplies $P_1 = {_P[0] * case.base_mva:.2f}$ MW. Bus 3 injects {case.buses["pg_mw"].sum():.0f} MW and the
    loads take {case.buses["pd_mw"].sum():.0f} MW, so losses are
    ${_P[0] * case.base_mva:.2f} + {case.buses["pg_mw"].sum():.0f} - {case.buses["pd_mw"].sum():.0f} = {_loss:.2f}$ MW,
    or {100 * _loss / case.buses["pd_mw"].sum():.2f}% of load. DC power flow (week 7) reports zero losses, and the
    slack's AC output is exactly that much larger than its DC output. In a market, this is what the loss
    component of the LMP prices.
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
    **Exercise 6 (concept).** Newton-Raphson fails to converge on a heavily loaded case. List two different
    causes, and for each say how you would tell which one you face.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    1. **No solution exists** (the case is past the nose of the PV curve). Check by reducing the load
       stepwise from a solvable case with warm starts, as in section E: if the smallest singular value of the
       Jacobian heads to zero as you approach the target, the loading is infeasible. The fix is physical
       (reactive support, less transfer, load shedding), not numerical.
    2. **A solution exists but the start is outside its basin** (section D). Check by starting from a DC
       power flow solution or a nearby solved case, or by using step-size control (damped Newton). If any of
       these converges, the problem was numerical.

    A third practical cause is bad data, for example a sign error in a load or a line with a reactance
    entered in ohms instead of per unit; the mismatch usually blows up at a single bus, which points to it.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: your own Newton-Raphson matches pandapower to four decimals

    Complete `my_newton_raphson` below. Inputs:

    - `Y`: complex $n \times n$ Y-bus,
    - `S_spec`: complex net injections (generation minus load) in per unit; ignore the slack entry and the
      imaginary part at PV buses,
    - `V0`: complex starting voltages (flat start); hold slack and PV magnitudes and the slack angle fixed,
    - `bus_type`: a list of `'slack'`, `'pv'` or `'pq'`.

    Return the complex bus voltages. The check runs it on the five-bus case and compares $|V|$ (pu) and
    angle (degrees) at every bus with pandapower. Pass means every difference is below $5\times10^{-5}$,
    i.e. agreement to four decimal places. Write the Jacobian yourself (from the section B formulas or the
    complex-matrix form); do not call `newton_raphson` or `nr_solve`.
    """)
    return


@app.cell
def _():
    def my_newton_raphson(
        Y: np.ndarray, S_spec: np.ndarray, V0: np.ndarray, bus_type: list[str]
    ) -> np.ndarray | None:
        """Solve the AC power flow by Newton-Raphson in polar form.

        Args:
            Y: Bus admittance matrix (pu).
            S_spec: Specified complex injections, generation minus load (pu).
            V0: Starting complex bus voltages (pu).
            bus_type: 'slack', 'pv' or 'pq' for each bus.

        Returns:
            The converged complex bus voltages, or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: pv = buses typed 'pv', pq = buses typed 'pq', pvpq = pv followed by pq.
        # Loop: mismatch = S_spec - V * conj(Y @ V); stack real parts at pvpq and imaginary parts at pq;
        # build the Jacobian, solve J dx = mismatch, update angles at pvpq and magnitudes at pq.
        return None

    return (my_newton_raphson,)


@app.cell(hide_code=True)
def _(S_spec, V_flat, Ybus, bus_type, case, my_newton_raphson, pp_bus):
    _yours = my_newton_raphson(Ybus, S_spec, V_flat.copy(), list(bus_type))
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_newton_raphson` above."), kind="neutral")
    else:
        _V = np.asarray(_yours, dtype=complex)
        _tbl = pl.DataFrame(
            {
                "bus": case.buses["bus"],
                "|V| yours": np.round(np.abs(_V), 6),
                "|V| pandapower": np.round(pp_bus["vm_pu"].to_numpy(), 6),
                "angle yours (deg)": np.round(np.angle(_V, deg=True), 6),
                "angle pandapower (deg)": np.round(pp_bus["va_degree"].to_numpy(), 6),
            }
        ).with_columns(
            (pl.col("|V| yours") - pl.col("|V| pandapower")).abs().alias("||V| diff|"),
            (pl.col("angle yours (deg)") - pl.col("angle pandapower (deg)")).abs().alias("|angle diff|"),
        )
        _dv = float(np.max(np.abs(np.abs(_V) - pp_bus["vm_pu"].to_numpy())))
        _da = float(np.max(np.abs(np.angle(_V, deg=True) - pp_bus["va_degree"].to_numpy())))
        _ok = _dv < 5e-5 and _da < 5e-5
        _out = mo.callout(
            mo.vstack(
                [
                    mo.md(
                        f"**Pass.** Your solver matches pandapower to four decimals (max |V| difference {_dv:.1e} pu, "
                        f"max angle difference {_da:.1e}°)."
                        if _ok
                        else f"**Not yet.** Max |V| difference {_dv:.2e} pu and max angle difference {_da:.2e}°. "
                        "Check the Jacobian signs against the finite-difference check, and that slack and PV "
                        "magnitudes stay fixed."
                    ),
                    _tbl,
                ]
            ),
            kind="success" if _ok else "danger",
        )
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_newton_raphson(Y, S_spec, V0, bus_type):
        t = np.asarray(bus_type)
        pv, pq = np.flatnonzero(t == "pv"), np.flatnonzero(t == "pq")
        pvpq = np.concatenate([pv, pq])
        na = len(pvpq)
        V = np.asarray(V0, dtype=complex).copy()
        for _ in range(20):
            mis = S_spec - V * np.conj(Y @ V)
            F = np.concatenate([mis.real[pvpq], mis.imag[pq]])
            if np.max(np.abs(F)) < 1e-10:
                break
            # Complex-matrix Jacobian: dS/dθ and dS/d|V| (same entries as the section B formulas).
            I = Y @ V
            dS_dth = 1j * np.diag(V) @ np.conj(np.diag(I) - Y @ np.diag(V))
            dS_dvm = np.diag(V) @ np.conj(Y @ np.diag(V / abs(V))) + np.diag(np.conj(I) * V / abs(V))
            J = np.block([
                [dS_dth[np.ix_(pvpq, pvpq)].real, dS_dvm[np.ix_(pvpq, pq)].real],
                [dS_dth[np.ix_(pq, pvpq)].imag, dS_dvm[np.ix_(pq, pq)].imag],
            ])
            dx = np.linalg.solve(J, F)
            va, vm = np.angle(V), np.abs(V)
            va[pvpq] += dx[:na]
            vm[pq] += dx[na:]
            V = vm * np.exp(1j * va)
        return V
    ```
    The sign convention: with mismatch = specified minus computed, $\mathbf{J}\Delta\mathbf{x} = $ mismatch,
    and the update is added. Using computed minus specified instead flips the sign of the step.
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
    | Schaum's Electric Power Systems (Nasar) | Load flow (power flow) studies: Gauss-Seidel and Newton-Raphson solved problems, bus classification |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Power flows: direct and iterative solutions, Newton-Raphson, Jacobian, fast decoupled and DC power flow, generator reactive limits, PowerWorld power flow examples; voltage stability and PV curves (power system controls and stability material) |
    | Mohan, *Electric Power Systems: A First Course* | Power flow in power system networks: Newton-Raphson, Jacobian, PV and PQ buses |
    | Schaum's Differential Equations (Bronson & Costa) | Not needed this week; Newton's method appears in numerical-methods material if you want a refresher |

    **Next week:** transformer models and off-nominal taps: the equivalent circuit, the tap-changing
    pi-equivalent in the Y-bus, and phase-shifting transformers that steer real power.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'nasar',
                8,
                'Section 8.4 (Gauss and Gauss-Seidel): 2 solved problems; do one sweep by hand',
                'Method comparison view',
            ),
            (
                'nasar',
                8,
                'Section 8.5 (Newton-Raphson): 3 solved problems, one full iteration by hand including the Jacobian',
                'Jacobian derivation and checkpoint',
            ),
            (
                'nasar',
                8,
                'Section 8.6 (bus voltage specification and regulation): 2 solved problems',
                'Q-limit view',
            ),
            (
                'calculus',
                48,
                '3 solved problems on partial derivatives of functions with sines and cosines',
                'Jacobian derivation',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
