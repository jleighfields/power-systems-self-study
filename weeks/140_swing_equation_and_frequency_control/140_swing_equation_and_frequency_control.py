import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 14: Swing equation, equal-area criterion, frequency control")

with app.setup:
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots
    from scipy import linalg, signal
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    from powersys.plotting import PALETTE
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 14: Swing equation, equal-area criterion, governor response and AGC

    **Phase 3, ODEs and dynamics.** Time budget: 5 to 6 hours.

    This week puts weeks 11 to 13 to work on the two dynamic questions a grid operator asks after a disturbance:

    1. **Do the generators stay in synchronism?** (transient stability, seconds). A fault weakens the network,
       generators accelerate, and the question is whether they can be pulled back once the fault is cleared.
       The swing equation and the equal-area criterion answer it, and the answer is a **critical clearing time**
       that protection systems must beat.
    2. **Where does frequency go, and how is it restored?** (frequency control, seconds to minutes). After a
       generator trips, inertia sets the initial rate of fall, governors arrest the fall at a nadir and hold
       frequency at a new offset, and automatic generation control (AGC) returns frequency and tie-line flows
       to schedule. You already price the last two layers as primary frequency response and regulation reserves.

    **How to use this notebook.** Read a section, move the controls until the figure matches your intuition,
    then do the exercises at the end.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Swing equation and per-unit inertia $H$ | All rotor-angle and frequency dynamics |
    | B | SMIB model before, during and after a fault | Transient stability studies |
    | C | Equal-area criterion, interactive clearing time | Stability margins without simulation |
    | D | Critical clearing angle and time; simulation check | Protection requirements |
    | E | System frequency response: inertia, droop, nadir, ROCOF | Low-inertia grids, fast frequency response |
    | F | Two-area AGC, ACE and integral control | Regulation markets; ECE480A9 RL for grid control |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. The swing equation

    Newton's second law for a rotating shaft: $J\,\frac{d\omega_m}{dt} = T_m - T_e$, where $J$ is the moment of
    inertia (kg m²), $\omega_m$ the mechanical speed, $T_m$ the turbine torque and $T_e$ the electromagnetic torque.
    Multiplying by $\omega_m$ turns torques into powers, $J\omega_m\dot\omega_m = P_m - P_e$. Two normalizations
    make this usable across machines of any size:

    - **Inertia constant** $H = \dfrac{\tfrac12 J\omega_{sm}^2}{S_\text{rated}}$, in seconds: the stored kinetic
      energy at synchronous speed divided by the machine rating. It is the time the machine could supply rated
      power from its stored energy alone. Synchronous machines have $H$ of a few seconds, roughly 2 to 10 s on
      their own rating. Wind and solar plants connected through inverters contribute none unless their controls
      emulate it.
    - **Rotor angle** $\delta$ (electrical radians) measured against a reference rotating at synchronous speed
      $\omega_s = 2\pi f_0$, so that $\dot\delta = \omega - \omega_s$.

    Dividing by $S_\text{rated}$ and keeping $\omega \approx \omega_s$ in the coefficient gives the **swing equation**
    in per unit:

    $$\frac{2H}{\omega_s}\,\frac{d^2\delta}{dt^2} = P_m - P_e - D\,\Delta\omega
    \quad\Longleftrightarrow\quad
    \dot\delta = \omega_s\,\Delta\omega, \qquad 2H\,\dot{\Delta\omega} = P_m - P_e - D\,\Delta\omega ,$$

    where $\Delta\omega$ is the speed deviation in per unit and $D$ (pu power per pu speed) lumps damper windings and
    load sensitivity. The second form is the state-space model from week 13. To move $H$ to a common system base,
    scale by the rating: $H_\text{sys} = H_\text{mach}\,S_\text{mach}/S_\text{sys}$. Machines that swing together
    add their inertias on the common base.

    For a generator with internal voltage $E$ behind a transfer reactance $X$ to an infinite bus of voltage $V$:

    $$P_e = \frac{EV}{X}\sin\delta = P_{\max}\sin\delta .$$

    A fault or a line outage changes $X$ and therefore the whole power-angle curve. That is the mechanism behind
    transient instability.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. The test system: a three-phase fault on one of two parallel lines

    A generator (internal EMF $E'$ behind transient reactance $X'_d$, inertia $H$) feeds an infinite bus $V$
    through a transformer $X_T$ and two parallel lines of reactance $X_L$ each. The data are printed under the
    next code cell.

    - **Pre-fault:** both lines in service, $X_\text{pre} = X'_d + X_T + X_L/2$.
    - **During the fault:** a solid three-phase fault on line 2, at a fraction $\alpha$ of its length from the
      generator end. The transfer reactance comes from a Kron reduction of the three-node network (internal EMF,
      generator-side bus, infinite bus) with the faulted point grounded. A fault at the generator-side bus
      ($\alpha = 0$) short-circuits the path entirely, so $P_e = 0$ while it lasts.
    - **Post-fault:** the breakers at both ends of line 2 open, $X_\text{post} = X'_d + X_T + X_L$.

    The cell below computes the three power-angle amplitudes. The during-fault curve is a scaled sine, so all
    three phases share the form $P_{\max}\sin\delta$.
    """)
    return


@app.cell
def _():
    F0_HZ = 60.0
    W_S = 2 * np.pi * F0_HZ  # synchronous speed, electrical rad/s
    GEN_H = 5.0
    GEN_E, BUS_V = 1.2, 1.0
    X_GEN, X_TR, X_LINE = 0.2, 0.1, 0.4

    def fault_transfer_reactance(alpha: float) -> float:
        """Transfer reactance from the internal EMF to the infinite bus during a fault on line 2.

        Kron-reduces the generator-side bus out of the network. The branches are the generator plus transformer
        (EMF to bus 1), line 1 (bus 1 to the infinite bus) and the faulted part of line 2 (bus 1 to ground through
        alpha times the line reactance). The remainder of line 2 connects the fault to the infinite bus and does not
        affect the transfer reactance, because the infinite bus voltage is fixed.

        Args:
            alpha: Fault location as a fraction of line 2 measured from the generator end, 0 <= alpha < 1.

        Returns:
            The transfer reactance in pu; infinite for a fault at the generator-side bus.
        """
        if alpha <= 0:
            return float("inf")
        x_a, x_b = X_GEN + X_TR, X_LINE
        y_bus1 = 1 / x_a + 1 / x_b + 1 / (alpha * X_LINE)  # self-susceptance magnitude of bus 1
        return x_a * x_b * y_bus1

    PMAX_PRE = GEN_E * BUS_V / (X_GEN + X_TR + X_LINE / 2)
    PMAX_POST = GEN_E * BUS_V / (X_GEN + X_TR + X_LINE)
    pmax_table = pl.DataFrame(
        {
            "condition": ["pre-fault", "fault at alpha = 0.5", "fault at alpha = 0 (generator-side bus)", "post-fault"],
            "transfer reactance (pu)": [
                X_GEN + X_TR + X_LINE / 2, fault_transfer_reactance(0.5), float("inf"), X_GEN + X_TR + X_LINE,
            ],
            "Pmax = EV/X (pu)": [
                PMAX_PRE, GEN_E * BUS_V / fault_transfer_reactance(0.5), 0.0, PMAX_POST,
            ],
        }
    )
    mo.vstack(
        [
            mo.md(
                f"Test system data: $E'$ = {GEN_E} pu, $X'_d$ = {X_GEN} pu, $X_T$ = {X_TR} pu, $X_L$ = {X_LINE} pu per "
                f"line, $V$ = {BUS_V} pu, $H$ = {GEN_H} s, $f_0$ = {F0_HZ:.0f} Hz."
            ),
            pmax_table,
        ]
    )
    return (
        BUS_V,
        F0_HZ,
        GEN_E,
        GEN_H,
        PMAX_POST,
        PMAX_PRE,
        W_S,
        fault_transfer_reactance,
    )


@app.cell
def _(W_S):
    def swing_rhs(t: float, x: np.ndarray, H: float, Pm: float, Pmax: float, D: float) -> list[float]:
        """Classical swing equation with P_e = Pmax sin(delta).

        Args:
            t: Time (s), unused because each fault stage is time invariant.
            x: State [delta (rad), speed deviation (pu)].
            H: Inertia constant (s).
            Pm: Mechanical power (pu).
            Pmax: Amplitude of the power-angle curve for the current network (pu).
            D: Damping (pu).

        Returns:
            Time derivative of the state.
        """
        return [W_S * x[1], (Pm - Pmax * np.sin(x[0]) - D * x[1]) / (2 * H)]

    def simulate_fault(
        tc: float,
        H: float,
        Pm: float,
        pmax_pre: float,
        pmax_fault: float,
        pmax_post: float,
        horizon: float = 5.0,
        D: float = 0.0,
        n_points: int = 1500,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Simulate a fault applied at t = 0 and cleared at tc, starting from the pre-fault equilibrium.

        Stability is judged on the first swing: the machine loses synchronism if the rotor angle passes
        180 degrees, beyond the post-fault unstable equilibrium. The run stops at 360 degrees.

        Args:
            tc: Clearing time (s).
            H: Inertia constant (s).
            Pm: Mechanical power (pu).
            pmax_pre: Pre-fault power-angle amplitude (pu).
            pmax_fault: During-fault amplitude (pu).
            pmax_post: Post-fault amplitude (pu).
            horizon: Simulated time after clearing (s).
            D: Damping (pu).
            n_points: Number of output samples over the whole run.

        Returns:
            Time (s), rotor angle (rad), speed deviation (pu), and whether the machine stayed in synchronism.
        """
        d0 = np.arcsin(Pm / pmax_pre)
        t_all = np.linspace(0, tc + horizon, n_points)
        t1 = np.r_[t_all[t_all < tc], tc]
        s1 = solve_ivp(swing_rhs, (0, tc), [d0, 0.0], t_eval=t1, args=(H, Pm, pmax_fault, D), rtol=1e-10, atol=1e-12)

        def slipped(t: float, x: np.ndarray, *args: float) -> float:
            """Zero when the rotor angle reaches 360 degrees."""
            return x[0] - 2 * np.pi

        slipped.terminal = True
        slipped.direction = 1
        t2 = t_all[t_all > tc]
        s2 = solve_ivp(
            swing_rhs, (tc, tc + horizon), s1.y[:, -1], t_eval=t2, args=(H, Pm, pmax_post, D),
            rtol=1e-10, atol=1e-12, events=slipped,
        )
        t = np.r_[s1.t, s2.t]
        y = np.hstack([s1.y, s2.y])
        stable = bool(np.max(y[0]) < np.pi and s2.t_events[0].size == 0)
        return t, y[0], y[1], stable

    return simulate_fault, swing_rhs


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. The equal-area criterion

    Take the swing equation without damping, $\frac{2H}{\omega_s}\ddot\delta = P_m - P_e(\delta)$, multiply both
    sides by $\dot\delta$ and integrate from the starting angle $\delta_0$ (where $\dot\delta = 0$):

    $$\frac{H}{\omega_s}\,\dot\delta^2 = \int_{\delta_0}^{\delta}\big(P_m - P_e(\theta)\big)\,d\theta .$$

    The left side is kinetic energy relative to synchronous speed. The rotor stops accelerating away and turns
    back at the angle $\delta_\text{peak}$ where $\dot\delta = 0$ again, which requires the integral to return to
    zero. Split it at the clearing angle $\delta_c$:

    $$\underbrace{\int_{\delta_0}^{\delta_c}\big(P_m - P_{e,\text{fault}}\big)\,d\delta}_{A_1\ \text{accelerating area}}
    = \underbrace{\int_{\delta_c}^{\delta_\text{peak}}\big(P_{e,\text{post}} - P_m\big)\,d\delta}_{A_2\ \text{decelerating area}} .$$

    The decelerating area cannot extend past $\delta_\text{max} = \pi - \arcsin(P_m/P_{\max,\text{post}})$: beyond it
    $P_{e,\text{post}} < P_m$ again and the rotor accelerates away for good. So the machine stays in synchronism if
    and only if the **available** decelerating area, from $\delta_c$ to $\delta_\text{max}$, is at least $A_1$. With
    $P_e = P_{\max}\sin\delta$ in each stage both areas have closed forms:

    $$A_1 = P_m(\delta_c - \delta_0) + P_{\max,f}(\cos\delta_c - \cos\delta_0), \qquad
    A_2^\text{avail} = P_{\max,\text{post}}(\cos\delta_c - \cos\delta_\text{max}) - P_m(\delta_\text{max} - \delta_c).$$

    Move the clearing time. The left panels are `solve_ivp` simulations of the nonlinear swing equation; the right
    panel shades the two areas for the same event. They should agree on stability every time.
    """)
    return


@app.cell
def _():
    eac_tc = mo.ui.slider(0.02, 0.60, step=0.01, value=0.15, label="Clearing time t_c (s)", show_value=True)
    eac_alpha = mo.ui.slider(0, 90, step=10, value=0, label="Fault location on line 2 (% from generator)", show_value=True)
    eac_pm = mo.ui.slider(0.5, 1.4, step=0.05, value=0.9, label="Mechanical power P_m (pu)", show_value=True)
    return eac_alpha, eac_pm, eac_tc


@app.cell
def _(swing_rhs):
    def equal_area_quantities(Pm: float, pmax_pre: float, pmax_fault: float, pmax_post: float) -> dict[str, float | None]:
        """Initial angle, maximum post-fault angle and critical clearing angle from the equal-area criterion.

        Args:
            Pm: Mechanical power (pu).
            pmax_pre: Pre-fault power-angle amplitude (pu).
            pmax_fault: During-fault amplitude (pu).
            pmax_post: Post-fault amplitude (pu); must exceed Pm.

        Returns:
            Dict with delta0, delta_max, delta_cr_closed (closed form) and delta_cr_brentq (root of A1 - A2),
            all in radians. The critical angles are None when every clearing angle up to delta_max is stable.
        """
        d0 = np.arcsin(Pm / pmax_pre)
        dmax = np.pi - np.arcsin(Pm / pmax_post)

        def area_gap(dc: float) -> float:
            """A1 minus the available A2 for clearing angle dc."""
            a1 = Pm * (dc - d0) + pmax_fault * (np.cos(dc) - np.cos(d0))
            a2 = pmax_post * (np.cos(dc) - np.cos(dmax)) - Pm * (dmax - dc)
            return a1 - a2

        c = (Pm * (dmax - d0) + pmax_post * np.cos(dmax) - pmax_fault * np.cos(d0)) / (pmax_post - pmax_fault)
        if area_gap(dmax) > 0:
            closed, root = float(np.arccos(c)), float(brentq(area_gap, d0, dmax, xtol=1e-14))
        else:
            closed = root = None
        return dict(delta0=float(d0), delta_max=float(dmax), delta_cr_closed=closed, delta_cr_brentq=root)

    def time_to_angle(target: float, H: float, Pm: float, pmax_pre: float, pmax_fault: float, t_max: float = 10.0) -> float:
        """Time for the fault-on trajectory to reach a rotor angle, or infinity if it never does.

        Without damping the fault-on trajectory does not depend on when the fault will be cleared, so the critical
        clearing time is the moment this trajectory reaches the critical clearing angle.

        Args:
            target: Rotor angle to reach (rad).
            H: Inertia constant (s).
            Pm: Mechanical power (pu).
            pmax_pre: Pre-fault amplitude, which sets the starting angle (pu).
            pmax_fault: During-fault amplitude (pu).
            t_max: Longest time to integrate (s).

        Returns:
            The time in seconds.
        """

        def reached(t: float, x: np.ndarray, *args: float) -> float:
            """Zero when delta equals the target angle."""
            return x[0] - target

        reached.terminal = True
        reached.direction = 1
        sol = solve_ivp(
            swing_rhs, (0, t_max), [np.arcsin(Pm / pmax_pre), 0.0], args=(H, Pm, pmax_fault, 0.0),
            events=reached, rtol=1e-11, atol=1e-13,
        )
        return float(sol.t_events[0][0]) if sol.t_events[0].size else float("inf")

    return equal_area_quantities, time_to_angle


@app.cell(hide_code=True)
def _(
    BUS_V,
    F0_HZ,
    GEN_E,
    GEN_H,
    PMAX_POST,
    PMAX_PRE,
    eac_alpha,
    eac_pm,
    eac_tc,
    equal_area_quantities,
    fault_transfer_reactance,
    simulate_fault,
    time_to_angle,
):
    def equal_area_view(tc: float, alpha_pct: float, Pm: float) -> mo.Html:
        """Simulated swing curves next to the equal-area construction for one fault and clearing time.

        Args:
            tc: Clearing time (s).
            alpha_pct: Fault location on line 2, percent of length from the generator end.
            Pm: Mechanical power (pu).

        Returns:
            The view.
        """
        pmax_f = GEN_E * BUS_V / fault_transfer_reactance(alpha_pct / 100)
        q = equal_area_quantities(Pm, PMAX_PRE, pmax_f, PMAX_POST)
        d0, dmax = q["delta0"], q["delta_max"]
        t, delta, dw, stable_sim = simulate_fault(tc, GEN_H, Pm, PMAX_PRE, pmax_f, PMAX_POST)
        dc = float(np.interp(tc, t, delta))
        a1 = Pm * (dc - d0) + pmax_f * (np.cos(dc) - np.cos(d0))
        a2 = max(PMAX_POST * (np.cos(dc) - np.cos(dmax)) - Pm * (dmax - dc), 0.0) if dc < dmax else 0.0
        stable_eac = a2 >= a1
        dcr = q["delta_cr_closed"]
        t_cr = time_to_angle(dcr, GEN_H, Pm, PMAX_PRE, pmax_f) if dcr is not None else float("inf")

        fig = make_subplots(
            2, 2, column_widths=[0.48, 0.52], specs=[[{}, {"rowspan": 2}], [{}, None]], shared_xaxes="columns",
            subplot_titles=("Rotor angle δ(t)", "Power-angle curves and areas", "Speed deviation"),
            vertical_spacing=0.12,
        )
        show = t <= 3.0
        fig.add_scatter(x=t[show], y=np.degrees(delta[show]), name="δ(t)", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_vline(x=tc, line=dict(color="gray", dash="dash"), row=1, col=1)
        fig.add_vline(x=tc, line=dict(color="gray", dash="dash"), row=2, col=1)
        fig.add_scatter(x=t[show], y=dw[show] * F0_HZ, name="Δf (Hz)", line=dict(color=PALETTE[3], width=2.5), row=2, col=1)
        fig.update_yaxes(title="δ (degrees)", row=1, col=1)
        fig.update_yaxes(title="Hz", row=2, col=1)
        fig.update_xaxes(title="t (s)", row=2, col=1)

        dd = np.linspace(0, np.pi, 300)
        fig.add_scatter(x=np.degrees(dd), y=PMAX_PRE * np.sin(dd), name="pre-fault", line=dict(color="gray", dash="dot"), row=1, col=2)
        fig.add_scatter(x=np.degrees(dd), y=pmax_f * np.sin(dd), name="during fault", line=dict(color=PALETTE[1], width=2), row=1, col=2)
        fig.add_scatter(x=np.degrees(dd), y=PMAX_POST * np.sin(dd), name="post-fault", line=dict(color=PALETTE[2], width=2.5), row=1, col=2)
        fig.add_hline(y=Pm, line=dict(color="black", width=1.5), row=1, col=2)
        # A1: between P_m and the during-fault curve from delta0 to delta_c.
        g1 = np.linspace(d0, min(dc, np.pi), 100)
        fig.add_scatter(
            x=np.degrees(np.r_[g1, g1[::-1]]), y=np.r_[np.full_like(g1, Pm), pmax_f * np.sin(g1[::-1])],
            fill="toself", fillcolor="rgba(213,94,0,0.30)", line=dict(width=0), name=f"A1 = {a1:.3f}", row=1, col=2,
        )
        if dc < dmax:
            g2 = np.linspace(dc, dmax, 100)
            fig.add_scatter(
                x=np.degrees(np.r_[g2, g2[::-1]]), y=np.r_[PMAX_POST * np.sin(g2), np.full_like(g2, Pm)],
                fill="toself", fillcolor="rgba(0,158,115,0.30)", line=dict(width=0),
                name=f"A2 available = {a2:.3f}", row=1, col=2,
            )
        if dcr is not None:
            fig.add_vline(x=np.degrees(dcr), line=dict(color=PALETTE[3], dash="dash"), row=1, col=2)
            fig.add_annotation(x=np.degrees(dcr), y=1.05 * PMAX_PRE, text="δ_cr", showarrow=False, row=1, col=2)
        fig.add_vline(x=np.degrees(dc), line=dict(color="black", dash="dot"), row=1, col=2)
        fig.add_annotation(x=np.degrees(dc), y=-0.12, text="δ_c", showarrow=False, row=1, col=2)
        fig.update_xaxes(title="δ (degrees)", range=[0, 180], row=1, col=2)
        fig.update_yaxes(title="P (pu)", range=[-0.2, 1.15 * PMAX_PRE], row=1, col=2)

        fault_txt = (
            "a fault at the generator-side bus, so $P_e = 0$ during the fault"
            if alpha_pct == 0
            else f"a fault {alpha_pct}% along line 2, where the generator can still deliver up to {pmax_f:.3f} pu"
        )
        if stable_eac:
            dpk = brentq(
                lambda d: PMAX_POST * (np.cos(dc) - np.cos(d)) - Pm * (d - dc) - a1, dc, dmax
            ) if a1 > 0 else dc
            verdict = (
                f"The available decelerating area {a2:.3f} exceeds $A_1$ = {a1:.3f}, so the machine **stays in "
                f"synchronism**. Equal areas predict a first-swing peak of {np.degrees(dpk):.1f}°; the simulation "
                f"peaks at {np.degrees(delta.max()):.1f}°. "
            )
        else:
            verdict = (
                f"$A_1$ = {a1:.3f} exceeds the available decelerating area {a2:.3f}, so the rotor passes "
                f"$\\delta_\\text{{max}}$ = {np.degrees(dmax):.1f}° with speed to spare and **loses synchronism** "
                "(the simulation shows the angle running away: pole slipping). "
            )
        if np.isfinite(t_cr):
            margin = (
                f"The critical clearing angle is {np.degrees(dcr):.1f}°, reached at $t_{{cr}}$ = {t_cr:.4f} s, so this "
                f"clearing time leaves a margin of {t_cr - tc:+.3f} s."
            )
        else:
            margin = "For this fault the fault-on trajectory never reaches a critical angle: any clearing time is stable."
        agree = "agree" if stable_eac == stable_sim else "disagree (check the tolerance near the boundary)"
        return mo.vstack(
            [
                mo.hstack([eac_tc, eac_alpha, eac_pm], justify="start", wrap=True),
                show_chart(fig, 480),
                stat_row(
                    [
                        (f"{np.degrees(d0):.1f}°", "Initial angle δ0"),
                        (f"{np.degrees(dc):.1f}°", "Clearing angle δc"),
                        (f"{t_cr:.4f} s" if np.isfinite(t_cr) else "none", "Critical clearing time"),
                        ("stable" if stable_sim else "unstable", "Simulation verdict"),
                    ]
                ),
                mo.md(
                    f"For {fault_txt}, cleared at {tc:.2f} s, the rotor has advanced from {np.degrees(d0):.1f}° to "
                    f"{np.degrees(dc):.1f}°. {verdict}{margin} The simulation and the equal-area test {agree}."
                ),
                terms(
                    r"**$A_1$**: kinetic energy gained during the fault &ensp;|&ensp; **$A_2$**: energy the post-fault network "
                    r"can absorb before $\delta_\text{max}$ &ensp;|&ensp; **critical clearing angle** $\delta_{cr}$: clearing "
                    r"angle with $A_1 = A_2^\text{avail}$ &ensp;|&ensp; **pole slipping**: loss of synchronism"
                ),
            ]
        )

    equal_area_view(eac_tc.value, eac_alpha.value, eac_pm.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Things to try: at $\alpha = 0$, raise $t_c$ until the verdict flips and note that it flips exactly when the
    dotted $\delta_c$ line crosses the $\delta_{cr}$ line. Move the fault away from the generator: the during-fault
    curve rises, $A_1$ shrinks, and the critical clearing time grows. Raise $P_m$: the starting angle rises and the
    space between $P_m$ and the post-fault curve shrinks, so a heavily loaded unit has less time to clear.

    ## D. Critical clearing angle and critical clearing time

    Setting $A_1 = A_2^\text{avail}$ at $\delta_c = \delta_{cr}$ and solving gives the **critical clearing angle**:

    $$\cos\delta_{cr} = \frac{P_m(\delta_\text{max} - \delta_0) + P_{\max,\text{post}}\cos\delta_\text{max} -
    P_{\max,f}\cos\delta_0}{P_{\max,\text{post}} - P_{\max,f}} .$$

    The same angle can be found numerically as the root of $A_1(\delta_c) - A_2^\text{avail}(\delta_c)$ with
    `scipy.optimize.brentq`. That route works for any during- and post-fault curves, including ones with
    resistance or several machines, where no closed form exists.

    Turning the angle into a **time** needs the fault-on trajectory. When $P_e = 0$ during the fault, the swing
    equation is $\frac{2H}{\omega_s}\ddot\delta = P_m$, a constant acceleration, so
    $\delta(t) = \delta_0 + \frac{\omega_s P_m}{4H}t^2$ and

    $$t_{cr} = \sqrt{\frac{4H\,(\delta_{cr} - \delta_0)}{\omega_s P_m}} .$$

    For any other fault, $\delta(t)$ during the fault has no elementary closed form, so $t_{cr}$ comes from
    simulation. Two simulation routes are compared below: (1) integrate the fault-on trajectory until it reaches
    $\delta_{cr}$ (valid because, without damping, the fault-on path does not depend on the clearing time), and
    (2) treat the equal-area result as unknown and **bisect on the clearing time** using full fault-and-clear
    simulations, the method that also works for detailed multi-machine models. Bisection runs a few dozen
    simulations per case (one per halving of the bracket), so it waits for the button.
    """)
    return


@app.cell
def _():
    cct_run = mo.ui.run_button(label="Run bisection on simulations")
    cct_run
    return (cct_run,)


@app.cell
def _(simulate_fault):
    def cct_by_bisection(
        H: float, Pm: float, pmax_pre: float, pmax_fault: float, pmax_post: float, tol: float = 1e-5
    ) -> float:
        """Critical clearing time by bisection on full fault-and-clear simulations.

        Args:
            H: Inertia constant (s).
            Pm: Mechanical power (pu).
            pmax_pre: Pre-fault power-angle amplitude (pu).
            pmax_fault: During-fault amplitude (pu).
            pmax_post: Post-fault amplitude (pu).
            tol: Width of the final bracket (s).

        Returns:
            The midpoint of the final bracket, or infinity if clearing after 10 s is still stable.
        """
        lo, hi = 0.0, 0.5
        while simulate_fault(hi, H, Pm, pmax_pre, pmax_fault, pmax_post, n_points=200)[3]:
            lo, hi = hi, 2 * hi
            if hi > 10:
                return float("inf")
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if simulate_fault(mid, H, Pm, pmax_pre, pmax_fault, pmax_post, n_points=200)[3]:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return (cct_by_bisection,)


@app.cell(hide_code=True)
def _(
    BUS_V,
    GEN_E,
    GEN_H,
    PMAX_POST,
    PMAX_PRE,
    W_S,
    cct_by_bisection,
    cct_run,
    equal_area_quantities,
    fault_transfer_reactance,
    time_to_angle,
):
    mo.stop(not cct_run.value, mo.md("Press **Run bisection on simulations** to fill in the comparison table."))
    _Pm = 0.9
    _rows = []
    for _label, _alpha in [("generator-side bus (P_e = 0)", 0.0), ("midpoint of line 2", 0.5)]:
        _pf = GEN_E * BUS_V / fault_transfer_reactance(_alpha)
        _q = equal_area_quantities(_Pm, PMAX_PRE, _pf, PMAX_POST)
        _t_event = time_to_angle(_q["delta_cr_closed"], GEN_H, _Pm, PMAX_PRE, _pf)
        _t_closed = (
            float(np.sqrt(4 * GEN_H * (_q["delta_cr_closed"] - _q["delta0"]) / (W_S * _Pm))) if _alpha == 0 else None
        )
        _t_bis = cct_by_bisection(GEN_H, _Pm, PMAX_PRE, _pf, PMAX_POST)
        _rows.append(
            {
                "fault location": _label,
                "delta_cr closed form (deg)": np.degrees(_q["delta_cr_closed"]),
                "delta_cr brentq (deg)": np.degrees(_q["delta_cr_brentq"]),
                "t_cr closed form (s)": _t_closed,
                "t_cr fault-on trajectory (s)": _t_event,
                "t_cr bisection (s)": _t_bis,
            }
        )
    cct_table = pl.DataFrame(_rows)
    _r0 = _rows[0]
    mo.vstack(
        [
            cct_table,
            mo.md(
                f"For the $P_e = 0$ fault the closed form gives $t_{{cr}}$ = {_r0['t_cr closed form (s)']:.5f} s and "
                f"bisection on simulations gives {_r0['t_cr bisection (s)']:.5f} s, a relative difference of "
                f"{abs(_r0['t_cr bisection (s)'] / _r0['t_cr closed form (s)'] - 1):.1e}. The midpoint fault leaves the "
                f"generator able to export power during the fault, so it tolerates "
                f"{_rows[1]['t_cr bisection (s)'] / _r0['t_cr bisection (s)']:.2f} times as long a clearing time. "
                "Protection on transmission systems typically clears faults in a few cycles (tens of milliseconds), "
                "well inside these limits for this system."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What this simple model leaves out.** Real studies add damping and governor action (both help), the
    excitation system and the decay of $E'$ (which can help or hurt), multiple machines swinging against each other,
    and second-swing instability. Those models are integrated numerically; there is no equal-area shortcut, but the
    idea of comparing energy gained during the fault with energy the network can absorb afterward carries over as
    transient energy functions. The ECE480A9 pairing of **CNNs with contingency and security assessment** trains
    networks to predict exactly this kind of stable or unstable verdict, using simulations like these as labels.

    ## E. System frequency response: inertia, droop, nadir and ROCOF

    For frequency control the individual rotor angles matter less than the common frequency. Adding the swing
    equations of all machines that swing together, on a common base, gives one aggregate equation with the system
    inertia $H$ and frequency deviation $\Delta f$ (pu). After a sudden loss of generation $\Delta P$ (pu):

    $$2H\,\frac{d\Delta f}{dt} = \Delta P_m - \Delta P - D\,\Delta f .$$

    **Rate of change of frequency (ROCOF).** At $t = 0^+$ nothing else has moved yet, so
    $\left.\frac{d\Delta f}{dt}\right|_{0^+} = -\frac{\Delta P}{2H}$ pu/s, or $-\frac{\Delta P}{2H}f_0$ Hz/s.
    Inertia is the only thing that limits the initial slope.

    **Primary control (governor droop).** Each governor raises output in proportion to the frequency drop, through a
    lag that lumps valve and turbine dynamics: $T_g\,\dot{\Delta P}_m = -\Delta f/R - \Delta P_m$. This is the
    proportional controller of week 12, so frequency settles at an offset (final value theorem):

    $$\Delta f_{ss} = \frac{-\Delta P}{D + 1/R} .$$

    **Nadir.** Between the two, governors are still ramping while inertia runs out. The lowest frequency, the nadir,
    depends on $H$, $R$ and $T_g$ together; it is what under-frequency load-shedding relays react to. A single lag
    of a few seconds approximates a reheat steam unit; a gas turbine or a battery responds faster.
    """)
    return


@app.cell
def _():
    sfr_h = mo.ui.slider(1, 10, step=0.5, value=5.0, label="System inertia H (s)", show_value=True)
    sfr_r = mo.ui.slider(steps=[0.03, 0.04, 0.05, 0.06, 0.08, 0.1], value=0.05, label="Droop R (pu)", show_value=True)
    sfr_tg = mo.ui.slider(0.5, 10, step=0.5, value=4.0, label="Governor-turbine lag T_g (s)", show_value=True)
    sfr_dp = mo.ui.slider(0.01, 0.2, step=0.01, value=0.05, label="Generation lost ΔP (pu)", show_value=True)
    return sfr_dp, sfr_h, sfr_r, sfr_tg


@app.cell
def _():
    SFR_D = 1.0  # load damping (pu/pu): load falls about 1% per 1% frequency drop, a common textbook value
    SFR_H_REF = 6.0  # reference inertia (s) for the comparison curve
    UFLS_HZ = 59.5  # illustrative first under-frequency load-shedding threshold for the chart, not a specific standard

    def sfr_response(H: float, R: float, Tg: float, dP: float, t: np.ndarray, D: float) -> np.ndarray:
        """Frequency deviation (pu) after a step loss of generation, from the aggregate system frequency model.

        The model is 2H dDf/dt = DPm - dP - D Df with Tg dDPm/dt = -Df/R - DPm, so
        Df(s)/dP(s) = -(1 + s Tg) / [(2Hs + D)(1 + s Tg) + 1/R].

        Args:
            H: System inertia constant (s).
            R: Droop (pu).
            Tg: Governor-turbine time constant (s).
            dP: Generation lost (pu).
            t: Time grid (s), starting at 0.
            D: Load damping (pu).

        Returns:
            Frequency deviation on the grid, in per unit.
        """
        num = [-dP * Tg, -dP]
        den = np.polyadd(np.polymul([2 * H, D], [Tg, 1.0]), [1.0 / R])
        _, y = signal.step((num, den), T=t)
        return y

    return SFR_D, SFR_H_REF, UFLS_HZ, sfr_response


@app.cell(hide_code=True)
def _(F0_HZ, SFR_D, SFR_H_REF, UFLS_HZ, sfr_dp, sfr_h, sfr_r, sfr_response, sfr_tg):
    def frequency_response_view(H: float, R: float, Tg: float, dP: float) -> mo.Html:
        """Frequency after a generation loss, and how the nadir and ROCOF depend on inertia.

        Args:
            H: System inertia (s).
            R: Droop (pu).
            Tg: Governor-turbine lag (s).
            dP: Generation lost (pu).

        Returns:
            The view.
        """
        t = np.linspace(0, 30, 3001)
        f = F0_HZ * (1 + sfr_response(H, R, Tg, dP, t, SFR_D))
        f_ref = F0_HZ * (1 + sfr_response(SFR_H_REF, R, Tg, dP, t, SFR_D))
        i_nadir = int(np.argmin(f))
        rocof = dP / (2 * H) * F0_HZ
        f_ss = F0_HZ * (1 - dP / (SFR_D + 1 / R))
        rocof_sim = (f[1] - f[0]) / (t[1] - t[0])

        h_grid = np.arange(1.0, 10.01, 0.5)
        nadirs = np.array([F0_HZ * (1 + sfr_response(h, R, Tg, dP, t, SFR_D).min()) for h in h_grid])

        fig = make_subplots(
            1, 2, column_widths=[0.6, 0.4], specs=[[{}, {"secondary_y": True}]],
            subplot_titles=("Frequency after the loss", "Nadir and initial ROCOF vs. inertia"),
        )
        fig.add_scatter(x=t, y=f_ref, name=f"reference H = {SFR_H_REF:.0f} s", line=dict(color="gray", dash="dot"), row=1, col=1)
        fig.add_scatter(x=t, y=f, name=f"H = {H} s", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=[0, 1.0], y=[F0_HZ, F0_HZ - rocof], mode="lines", line=dict(color=PALETTE[1], dash="dash"), name="initial slope −ΔP f0/(2H)", row=1, col=1)
        fig.add_hline(y=f_ss, line=dict(color=PALETTE[2], dash="dash"), annotation_text="settling value", row=1, col=1)
        fig.add_hline(y=UFLS_HZ, line=dict(color=PALETTE[1], width=1), annotation_text="illustrative UFLS threshold", annotation_position="bottom right", row=1, col=1)
        fig.add_scatter(x=[t[i_nadir]], y=[f[i_nadir]], mode="markers", marker=dict(size=11, color="black"), name="nadir", row=1, col=1)
        fig.update_xaxes(title="t (s)", row=1, col=1)
        fig.update_yaxes(title="Frequency (Hz)", range=[min(f.min(), f_ref.min(), UFLS_HZ) - 0.1, F0_HZ + 0.05], row=1, col=1)
        fig.add_scatter(x=h_grid, y=nadirs, name="nadir (Hz)", line=dict(color=PALETTE[0], width=2.5), row=1, col=2)
        fig.add_scatter(
            x=h_grid, y=dP / (2 * h_grid) * F0_HZ, name="ROCOF (Hz/s, right axis)",
            line=dict(color=PALETTE[1], width=2.5), row=1, col=2, secondary_y=True,
        )
        fig.add_scatter(x=[H], y=[f[i_nadir]], mode="markers", marker=dict(size=11, color="black"), showlegend=False, row=1, col=2)
        fig.update_xaxes(title="H (s)", row=1, col=2)
        fig.update_yaxes(title="nadir (Hz)", row=1, col=2, secondary_y=False)
        fig.update_yaxes(title="ROCOF (Hz/s)", row=1, col=2, secondary_y=True)

        crosses = f[i_nadir] < UFLS_HZ
        return mo.vstack(
            [
                mo.hstack([sfr_h, sfr_r], justify="start", gap=2),
                mo.hstack([sfr_tg, sfr_dp], justify="start", gap=2),
                show_chart(fig, 420),
                stat_row(
                    [
                        (f"{rocof:.3f} Hz/s", "Initial ROCOF ΔP f0/(2H)"),
                        (f"{f[i_nadir]:.3f} Hz", f"Nadir at {t[i_nadir]:.1f} s"),
                        (f"{f_ss:.3f} Hz", "Settling frequency"),
                        (f"{f_ss - f[i_nadir]:.3f} Hz", "Nadir below settling value"),
                    ]
                ),
                mo.md(
                    f"Losing {dP:.2f} pu of generation with H = {H} s starts frequency falling at {rocof:.3f} Hz/s "
                    f"(the simulation's first step gives {-rocof_sim:.3f} Hz/s). Governors arrest the fall at "
                    f"{f[i_nadir]:.3f} Hz after {t[i_nadir]:.1f} s and frequency settles at {f_ss:.3f} Hz, the droop "
                    f"offset $-\\Delta P/(D+1/R)$. With the reference inertia of {SFR_H_REF:.0f} s the nadir would be "
                    f"{f_ref.min():.3f} Hz. Inertia changes ROCOF and nadir but not the settling value. "
                    + (
                        f"This nadir is below the illustrative {UFLS_HZ} Hz load-shedding line."
                        if crosses
                        else f"This nadir stays above the illustrative {UFLS_HZ} Hz load-shedding line."
                    )
                    + " Replacing synchronous machines with inverter-based resources lowers $H$, which is why "
                    "several system operators now procure fast frequency response from batteries and inverters: "
                    "a faster responder (smaller $T_g$) recovers the nadir that lost inertia gives away."
                ),
                terms(
                    r"**ROCOF**: rate of change of frequency &ensp;|&ensp; **nadir**: minimum frequency &ensp;|&ensp; "
                    r"**droop** $R$: pu frequency change for a 1 pu output change &ensp;|&ensp; **UFLS**: under-frequency "
                    r"load shedding &ensp;|&ensp; **primary frequency response**: the governor action shown here"
                ),
            ]
        )

    frequency_response_view(sfr_h.value, sfr_r.value, sfr_tg.value, sfr_dp.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Secondary control: two areas, ACE and AGC

    Droop leaves two errors in an interconnection: frequency stays low, and the tie lines carry unscheduled power
    because every area's governors helped cover one area's loss. **Automatic generation control** removes both
    with integral action on a single signal per area, the **area control error**:

    $$\text{ACE}_i = \Delta P_{\text{tie},i} + B_i\,\Delta f_i, \qquad \dot{\Delta P}_{c,i} = -K_i\,\text{ACE}_i ,$$

    where $\Delta P_{\text{tie},i}$ is the deviation of net exports from schedule and $B_i$ the **frequency bias**.
    Setting $B_i$ equal to the area's natural response $\beta_i = D_i + 1/R_i$ makes ACE measure the area's own
    imbalance once governors have settled: after a load step in area 1, the tie-line and frequency terms of
    $\text{ACE}_2$ cancel, so area 2's AGC does little. During the first seconds they are not yet in that
    proportion, so area 2 still moves slightly. (NERC writes the
    bias term as $-10B\,\Delta f$ with $B$ negative and in MW per 0.1 Hz, which gives ACE the same value and sign
    as here.)

    **Two-area model.** Each area is the section E model with its own $H$, $D$, $R$ and a governor lag; the tie-line
    flow from area 1 to area 2 obeys $\dot{\Delta P}_\text{tie} = T_{12}(\Delta f_1 - \Delta f_2)$, with $T_{12}$ =
    $\omega_s P_s$ and $P_s$ the tie's synchronizing coefficient (week 13). The supplementary command $\Delta P_{c,i}$
    adds to the governor setpoint. With no AGC ($K = 0$) the final value theorem gives

    $$\Delta f_{ss} = \frac{-\Delta P_{L1}}{\beta_1 + \beta_2}, \qquad \Delta P_{\text{tie},ss} = \frac{-\beta_2\,\Delta P_{L1}}{\beta_1 + \beta_2} .$$

    Both areas are identical; their data are printed under the next code cell. Apply a load step in area 1 and
    raise the integral gain.
    """)
    return


@app.cell
def _(W_S):
    AGC_H, AGC_D, AGC_R, AGC_TG, AGC_PS = 5.0, 1.0, 0.05, 0.5, 0.2
    AGC_BETA = AGC_D + 1 / AGC_R

    def two_area_matrices(Ki: float, bias: float) -> tuple[np.ndarray, np.ndarray]:
        """State matrix and load-input vector of the two-area AGC model.

        States are [df1, df2, dPm1, dPm2, dPtie12, dPc1, dPc2] in per unit; the input is the load step in area 1.

        Args:
            Ki: Integral gain of both AGC controllers (1/s).
            bias: Frequency bias B used in both ACE signals (pu power per pu frequency).

        Returns:
            The 7 × 7 matrix A and the input vector b for x' = A x + b dPL1.
        """
        H, D, R, Tg = AGC_H, AGC_D, AGC_R, AGC_TG
        T12 = W_S * AGC_PS
        A = np.zeros((7, 7))
        A[0, [0, 2, 4]] = [-D / (2 * H), 1 / (2 * H), -1 / (2 * H)]
        A[1, [1, 3, 4]] = [-D / (2 * H), 1 / (2 * H), 1 / (2 * H)]
        A[2, [0, 2, 5]] = [-1 / (R * Tg), -1 / Tg, 1 / Tg]
        A[3, [1, 3, 6]] = [-1 / (R * Tg), -1 / Tg, 1 / Tg]
        A[4, [0, 1]] = [T12, -T12]
        A[5, [0, 4]] = [-Ki * bias, -Ki]  # ACE1 = dPtie12 + B df1
        A[6, [1, 4]] = [-Ki * bias, Ki]  # ACE2 = -dPtie12 + B df2
        b = np.zeros(7)
        b[0] = -1 / (2 * H)
        return A, b

    def simulate_linear_step(A: np.ndarray, b: np.ndarray, u: float, t_end: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact zero-order-hold simulation of x' = A x + b u from rest, with u constant.

        Uses one matrix exponential of the augmented matrix [[A, b u], [0, 0]], then repeated multiplication.

        Args:
            A: State matrix.
            b: Input vector.
            u: Constant input value.
            t_end: Final time (s).
            dt: Output step (s).

        Returns:
            Time grid and states (one row per time).
        """
        n = len(b)
        M = np.zeros((n + 1, n + 1))
        M[:n, :n] = A
        M[:n, n] = b * u
        Phi = linalg.expm(M * dt)
        steps = int(round(t_end / dt))
        z = np.zeros(n + 1)
        z[n] = 1.0
        out = np.zeros((steps + 1, n))
        for k in range(steps):
            z = Phi @ z
            out[k + 1] = z[:n]
        return np.linspace(0, steps * dt, steps + 1), out

    mo.md(
        f"Two-area data (each area): $H$ = {AGC_H} s, $D$ = {AGC_D} pu, $R$ = {AGC_R} pu, $T_g$ = {AGC_TG} s, so "
        f"$\\beta$ = {AGC_BETA:.0f} pu/pu; tie synchronizing coefficient $P_s$ = {AGC_PS} pu/rad, "
        f"$T_{{12}} = \\omega_s P_s$ = {W_S * AGC_PS:.1f} pu/s."
    )
    return AGC_BETA, simulate_linear_step, two_area_matrices


@app.cell
def _():
    agc_ki = mo.ui.slider(
        steps=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0], value=0.05, label="AGC integral gain K (1/s)", show_value=True
    )
    agc_dpl = mo.ui.slider(0.01, 0.2, step=0.01, value=0.05, label="Load step in area 1 (pu)", show_value=True)
    agc_bias = mo.ui.dropdown(["B = β", "B = 0.5 β", "B = 2 β"], value="B = β", label="Frequency bias")
    return agc_bias, agc_dpl, agc_ki


@app.cell(hide_code=True)
def _(AGC_BETA, F0_HZ, agc_bias, agc_dpl, agc_ki, simulate_linear_step, two_area_matrices):
    def agc_view(Ki: float, dPL1: float, bias_label: str) -> mo.Html:
        """Two-area response to a load step in area 1 with integral AGC on ACE.

        Args:
            Ki: AGC integral gain (1/s).
            dPL1: Load step in area 1 (pu).
            bias_label: Dropdown label choosing B as a multiple of beta.

        Returns:
            The view.
        """
        bias = AGC_BETA * {"B = β": 1.0, "B = 0.5 β": 0.5, "B = 2 β": 2.0}[bias_label]
        A, b = two_area_matrices(Ki, bias)
        t, x = simulate_linear_step(A, b, dPL1, 180.0, 0.05)
        lam = np.linalg.eigvals(A)
        df1, df2, pm1, pm2, ptie, pc1, pc2 = x.T
        ace1 = ptie + bias * df1
        mileage1 = float(np.sum(np.abs(np.diff(pc1))))
        mileage2 = float(np.sum(np.abs(np.diff(pc2))))
        df_noagc = -dPL1 / (2 * AGC_BETA)
        ptie_noagc = -AGC_BETA * dPL1 / (2 * AGC_BETA)

        fig = make_subplots(2, 1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("Frequency", "Power (pu)"))
        fig.add_scatter(x=t, y=F0_HZ + F0_HZ * df1, name="f1", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=t, y=F0_HZ + F0_HZ * df2, name="f2", line=dict(color=PALETTE[5], width=2, dash="dash"), row=1, col=1)
        fig.add_hline(y=F0_HZ + F0_HZ * df_noagc, line=dict(color="gray", dash="dot"), annotation_text="droop only", row=1, col=1)
        fig.add_scatter(x=t, y=ptie, name="ΔP_tie 1→2", line=dict(color=PALETTE[1], width=2.5), row=2, col=1)
        fig.add_scatter(x=t, y=pm1, name="ΔP_m1", line=dict(color=PALETTE[2], width=2), row=2, col=1)
        fig.add_scatter(x=t, y=pm2, name="ΔP_m2", line=dict(color=PALETTE[3], width=2), row=2, col=1)
        fig.add_scatter(x=t, y=ace1, name="ACE1", line=dict(color="black", width=1.5, dash="dot"), row=2, col=1)
        fig.update_yaxes(title="Hz", row=1, col=1)
        fig.update_xaxes(title="t (s)", row=2, col=1)

        if Ki == 0:
            story = (
                f"Without AGC, droop alone leaves frequency at {F0_HZ * df1[-1]:+.4f} Hz (theory "
                f"{F0_HZ * df_noagc:+.4f} Hz) and area 2 exporting {-ptie[-1]:.4f} pu into area 1 (theory "
                f"{-ptie_noagc:.4f} pu): area 2's governors cover half of a load step that is not theirs."
            )
        elif lam.real.max() >= 0:
            story = (
                f"With K = {Ki} the loop is unstable (largest eigenvalue real part {lam.real.max():+.4f}): "
                "integral action this aggressive fights the governors and the tie-line oscillation."
            )
        else:
            story = (
                f"With K = {Ki}, AGC integrates ACE1 toward zero. After 180 s, frequency is {F0_HZ * df1[-1]:+.5f} Hz off "
                f"nominal, tie-line deviation is {ptie[-1]:+.5f} pu, and area 1's generation is up {pm1[-1]:.4f} pu "
                f"for a {dPL1:.2f} pu load step, while area 2 has returned to {pm2[-1]:+.4f} pu. "
                f"Area 1's AGC setpoint traveled {mileage1:.4f} pu (its regulation mileage) and area 2's "
                f"{mileage2:.4f} pu."
            )
            if mileage1 > 1.5 * dPL1:
                story += (
                    f" The setpoint travels {mileage1 / dPL1:.1f} times the size of the load step: the high gain "
                    "overshoots and oscillates, which accumulates mileage without doing more useful work."
                )
            if bias_label != "B = β":
                _, x_ref = simulate_linear_step(*two_area_matrices(Ki, AGC_BETA), dPL1, 180.0, 0.05)
                mileage2_ref = float(np.sum(np.abs(np.diff(x_ref[:, 6]))))
                story += (
                    f" Because $B \\neq \\beta$, the tie-line and frequency terms of area 2's ACE no longer cancel "
                    f"after the governors settle, so area 2's AGC moves {mileage2:.4f} pu, against {mileage2_ref:.4f} pu "
                    "with $B = \\beta$, for a disturbance that is not in area 2."
                )
            if lam.real.max() > -0.02:
                story += f" The slowest mode decays with time constant {-1 / lam.real.max():.0f} s, so recovery is slow."
        return mo.vstack(
            [
                mo.hstack([agc_ki, agc_dpl, agc_bias], justify="start", wrap=True),
                show_chart(fig, 480),
                stat_row(
                    [
                        (f"{F0_HZ * df1.min():+.4f} Hz", "Area 1 nadir deviation"),
                        (f"{F0_HZ * df1[-1]:+.5f} Hz", "Δf1 at 180 s"),
                        (f"{ptie[-1]:+.5f} pu", "ΔP_tie at 180 s"),
                        (f"{mileage1:.4f} pu", "Area 1 AGC mileage"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**ACE**: area control error &ensp;|&ensp; **frequency bias** $B$ &ensp;|&ensp; $\beta = D + 1/R$: "
                    r"natural frequency response &ensp;|&ensp; **regulation mileage**: total movement of the regulation "
                    r"setpoint, $\sum|\Delta P_c(t_{k+1}) - \Delta P_c(t_k)|$"
                ),
            ]
        )

    agc_view(agc_ki.value, agc_dpl.value, agc_bias.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Market and course connections

    **Regulation markets.** The AGC setpoint $\Delta P_c$ is what a regulation resource follows. ISOs procure
    regulation up and down capacity ahead of time, then send AGC signals every few seconds. FERC Order 755 (2011)
    requires organized markets to pay regulation resources for performance as well as capacity, and CAISO and PJM,
    for example, include a **mileage** component that pays for the total movement requested, the quantity in the
    stat tile above. A higher AGC gain restores frequency faster but generates more mileage; a fast, accurate
    resource such as a battery earns more per MW of capacity under mileage payments. Primary frequency response
    (section E) is a separate obligation; in North America NERC sets frequency response obligations per
    balancing authority, measured in MW per 0.1 Hz.

    **ECE480A9: reinforcement learning for frequency response and grid control.** The two-area model is a standard
    RL environment: the state is $(\Delta f_1, \Delta f_2, \Delta P_\text{tie}, \text{ACE}_1, \dots)$, the action is the
    setpoint change $\Delta P_{c,i}$, and the reward penalizes $\text{ACE}^2$ and control effort (mileage). The integral
    controller here is the baseline a learned policy has to beat, and the eigenvalue check (instability at high gain)
    is the kind of safety property such a policy must respect. With one agent per area, it becomes the multi-agent
    RL problem paired with DER coordination.

    **ECE480A9: neural ODEs for power system dynamics.** The swing equation is $\dot x = f(x)$ with a known
    $f$. A neural ODE learns $f$ from measured trajectories (for example PMU recordings after real events); the
    natural physics-informed variant keeps the swing-equation structure and learns only the unknown parts, such as
    an aggregate $H$, damping or governor response. Every simulation in this notebook can generate training data.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** A small system on a 1000 MVA base has a 500 MVA unit with $H$ = 6 s, a 300 MVA unit with
    $H$ = 3 s and 200 MW of inverter-based solar with no inertia emulation. What is the system inertia constant on
    the 1000 MVA base?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("H_sys (s)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _h = (500 * 6 + 300 * 3 + 200 * 0) / 1000
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _h, unit="s", hint="Convert each H to the system base: H S_mach / S_sys, then add."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Stored energies add: $6 \cdot 500 + 3 \cdot 300 + 0 = {500 * 6 + 300 * 3}$ MW s. Dividing by 1000 MVA gives
    $H_\text{{sys}} = {_h}$ s. The solar plant adds MW but no stored energy. Had the same 200 MW come from a
    synchronous unit, its $H$ would have added to the numerator and $H_\text{{sys}}$ would be higher.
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
    **Exercise 2.** The 300 MVA unit in exercise 1 trips while producing 100 MW. Using the system inertia that
    remains after the trip (on the 1000 MVA base), what is the initial ROCOF in Hz/s at 60 Hz?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("ROCOF (Hz/s)")
    return (ex2,)


@app.cell(hide_code=True)
def _(F0_HZ, ex2):
    _h_after = 500 * 6 / 1000
    _rocof = 0.1 / (2 * _h_after) * F0_HZ
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _rocof, unit="Hz/s", hint="ROCOF = ΔP f0 / (2H), with ΔP in pu of the 1000 MVA base."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    The tripped unit takes its inertia with it, leaving $H = 6 \cdot 500/1000 = {_h_after}$ s. With
    $\Delta P = 100/1000 = 0.1$ pu, ROCOF $= 0.1 \cdot 60 / (2 \cdot {_h_after}) = {_rocof:.4f}$ Hz/s (reported as a
    magnitude; frequency is falling).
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
    **Exercise 3.** A generator with $P_m$ = 1.0 pu operates on a network with $P_{\max}$ = 2.0 pu both before and
    after a fault, and the fault reduces $P_e$ to zero. Find the critical clearing angle in degrees.
    """)
    return


@app.cell
def _():
    ex3 = answer_box("δ_cr (degrees)")
    return (ex3,)


@app.cell(hide_code=True)
def _(equal_area_quantities, ex3):
    _q = equal_area_quantities(1.0, 2.0, 0.0, 2.0)
    _dcr = np.degrees(_q["delta_cr_closed"])
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _dcr, unit="°", hint="δ0 = 30°, δmax = 150°; use the closed form with P_max,f = 0."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\delta_0 = \arcsin(1/2) = 30°$ and $\delta_\text{{max}} = 180° - 30° = 150°$. With $P_{{\max,f}} = 0$ and
    $P_{{\max,\text{{post}}}} = 2$:
    $\cos\delta_{{cr}} = \frac{{1\cdot(5\pi/6 - \pi/6) + 2\cos 150°}}{{2}} = \frac{{\pi}}{{3}} - \frac{{\sqrt3}}{{2}}
    = {np.cos(_q["delta_cr_closed"]):.4f}$, so $\delta_{{cr}} = {_dcr:.2f}°$. The brentq root gives
    {np.degrees(_q["delta_cr_brentq"]):.2f}°.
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
    **Exercise 4.** For the generator in exercise 3 with $H$ = 5 s at 60 Hz, what is the critical clearing time?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("t_cr (s)")
    return (ex4,)


@app.cell(hide_code=True)
def _(W_S, equal_area_quantities, ex4):
    _q = equal_area_quantities(1.0, 2.0, 0.0, 2.0)
    _tcr = np.sqrt(4 * 5.0 * (_q["delta_cr_closed"] - _q["delta0"]) / (W_S * 1.0))
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _tcr, unit="s", hint="t_cr = sqrt(4H(δcr − δ0)/(ωs Pm)), angles in radians."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\delta_{{cr}} - \delta_0 = {_q["delta_cr_closed"] - _q["delta0"]:.4f}$ rad. Then
    $t_{{cr}} = \sqrt{{4 \cdot 5 \cdot {_q["delta_cr_closed"] - _q["delta0"]:.4f} / ({W_S:.2f} \cdot 1.0)}} = {_tcr:.4f}$ s,
    about {_tcr * 60:.0f} cycles at 60 Hz. The angles must be in radians: with degrees the result is too large by a factor of $\sqrt{{180/\pi}} \approx 7.6$.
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
    **Exercise 5.** Two identical areas each have $D$ = 1 pu and $R$ = 0.05 pu on a common base. Area 1's load rises
    by 0.1 pu and there is no AGC. What is the steady-state deviation of the tie-line flow from area 1 to area 2,
    in pu? (Sign matters: positive means more export from area 1.)
    """)
    return


@app.cell
def _():
    ex5 = answer_box("ΔP_tie 1→2 (pu)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5):
    _beta = 1.0 + 1 / 0.05
    _ptie = -_beta * 0.1 / (2 * _beta)
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _ptie, unit="pu", hint="ΔP_tie = −β2 ΔP_L1/(β1 + β2)."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\beta_1 = \beta_2 = {_beta}$ pu/pu. $\Delta f_{{ss}} = -0.1/{2 * _beta} = {-0.1 / (2 * _beta):.5f}$ pu, and
    $\Delta P_{{\text{{tie}}}} = -\beta_2\cdot 0.1/(\beta_1+\beta_2) = {_ptie:.3f}$ pu: area 1 imports 0.05 pu, half its
    load step, from area 2's governors and load damping. AGC with $B = \beta$ returns this flow to schedule.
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
    **Exercise 6 (concept).** Some balancing areas once ran **flat tie-line control**, with $\text{ACE} = \Delta P_\text{tie}$
    (that is, $B = 0$). What goes wrong after a generator trips in a neighboring area? What goes wrong with
    **flat frequency control**, $\text{ACE} = B\,\Delta f$ only?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    With flat tie-line control, the healthy area's governors correctly push extra power toward the area with the
    trip, but that extra export is a tie-line deviation, so its AGC immediately pulls its own generation back down.
    It undoes its own primary response and frequency stays low longer, leaving the whole correction to the area
    that tripped. With flat frequency control, every area responds to any frequency deviation as if it were its own,
    so all areas keep moving generation until frequency is restored, and the tie flows end wherever that leaves them,
    off schedule. Tie-line bias control with $B$ close to $\beta$ makes each area's ACE measure its own imbalance,
    so in steady state only the area with the problem corrects it. Try $B = 0.5\beta$ and $B = 2\beta$ in the section F view.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: critical clearing time by simulation

    This is the checkpoint from the course plan. Complete `my_critical_clearing_time` so that it **finds the critical
    clearing time by simulating** the swing equation with `solve_ivp`, for a fault that makes $P_e = 0$ until it is
    cleared. Arguments: inertia `H` (s), mechanical power `Pm` (pu), pre-fault and post-fault amplitudes
    `pmax_pre`, `pmax_post` (pu) and nominal frequency `f0` (Hz). Start from the pre-fault equilibrium with no
    damping.

    Do not use the equal-area formulas inside the function; write the simulation and a search over clearing times
    (bisection is enough). The check compares your answer with the equal-area closed form
    $t_{cr} = \sqrt{4H(\delta_{cr}-\delta_0)/(\omega_s P_m)}$ for $H$ = 4 s, $P_m$ = 0.8 pu, $P_{\max,\text{pre}}$ =
    2.0 pu, $P_{\max,\text{post}}$ = 1.5 pu, 60 Hz, and passes within 1%.
    """)
    return


@app.cell
def _():
    def my_critical_clearing_time(H: float, Pm: float, pmax_pre: float, pmax_post: float, f0: float) -> float | None:
        """Critical clearing time (s) for a fault with P_e = 0, found by simulation.

        Args:
            H: Inertia constant (s).
            Pm: Mechanical power (pu).
            pmax_pre: Pre-fault power-angle amplitude (pu).
            pmax_post: Post-fault power-angle amplitude (pu).
            f0: Nominal frequency (Hz).

        Returns:
            The critical clearing time in seconds, or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: write is_stable(tc): integrate with Pmax = 0 from 0 to tc, then with pmax_post for a few seconds,
        # and report whether delta stays below pi. Then bisect on tc between a stable and an unstable value.
        return None

    return (my_critical_clearing_time,)


@app.cell(hide_code=True)
def _(equal_area_quantities, my_critical_clearing_time):
    cp_H, cp_Pm, cp_pre, cp_post, cp_f0 = 4.0, 0.8, 2.0, 1.5, 60.0
    _q = equal_area_quantities(cp_Pm, cp_pre, 0.0, cp_post)
    cp_ref = float(np.sqrt(4 * cp_H * (_q["delta_cr_closed"] - _q["delta0"]) / (2 * np.pi * cp_f0 * cp_Pm)))
    _yours = my_critical_clearing_time(cp_H, cp_Pm, cp_pre, cp_post, cp_f0)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_critical_clearing_time` above."), kind="neutral")
    else:
        _rel = abs(float(_yours) / cp_ref - 1)
        _ok = _rel < 0.01
        _out = mo.callout(
            mo.md(
                f"**Pass.** Your simulated critical clearing time {float(_yours):.5f} s is within {100 * _rel:.3f}% of the "
                f"equal-area result {cp_ref:.5f} s."
                if _ok
                else f"**Not yet.** Your value {float(_yours):.5f} s differs from the equal-area result by {100 * _rel:.2f}%. "
                "Check that delta starts at arcsin(Pm/pmax_pre), that speed is in per unit with the factor 2 pi f0 in "
                "the angle equation, and that the post-fault run is long enough to see the first swing."
            ),
            kind="success" if _ok else "danger",
        )
    mo.vstack(
        [
            _out,
            stat_row(
                [
                    (f"{np.degrees(_q['delta0']):.2f}°", "δ0"),
                    (f"{np.degrees(_q['delta_cr_closed']):.2f}°", "δ_cr (equal area)"),
                    (f"{cp_ref:.5f} s", "t_cr (equal area)"),
                ]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_critical_clearing_time(H, Pm, pmax_pre, pmax_post, f0):
        ws = 2 * np.pi * f0

        def rhs(t, x, pmax):
            return [ws * x[1], (Pm - pmax * np.sin(x[0])) / (2 * H)]

        def passes_pi(t, x, pmax):
            return x[0] - np.pi

        passes_pi.terminal = True
        passes_pi.direction = 1

        def is_stable(tc):
            d0 = np.arcsin(Pm / pmax_pre)
            fault = solve_ivp(rhs, (0, tc), [d0, 0.0], args=(0.0,), rtol=1e-10, atol=1e-12)
            if fault.y[0, -1] >= np.pi:
                return False
            post = solve_ivp(rhs, (tc, tc + 5), fault.y[:, -1], args=(pmax_post,),
                             events=passes_pi, rtol=1e-10, atol=1e-12)
            return post.t_events[0].size == 0

        lo, hi = 0.0, 1.0  # 1 s of a zero-power fault is unstable for any realistic data
        while hi - lo > 1e-6:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if is_stable(mid) else (lo, mid)
        return 0.5 * (lo + hi)
    ```
    The post-fault run must last long enough for a near-critical swing, which lingers close to the unstable
    equilibrium before deciding; 5 s is ample here.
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
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Transient stability: the swing equation, simplified synchronous machine model, equal-area criterion, numerical integration of the swing equation, multimachine stability; power system controls: turbine-governor control, load-frequency control, economic dispatch interaction |
    | Schaum's Electric Power Systems (Nasar) | Power system stability: swing equation, equal-area criterion, critical clearing angle (solved problems) |
    | Mohan, *Electric Power Systems: A First Course* | Transient stability and the equal-area criterion; control of real power and frequency; interconnected operation and AGC |
    | Schaum's Differential Equations (Bronson & Costa) | Nonlinear second-order equations, numerical methods for initial-value problems |
    | Optional: Schaum's Feedback and Control Systems | Integral control and steady-state error, applied to the AGC loop |

    ## Where this leads

    This notebook closes the course plan. Weeks 11 to 14 built the dynamic toolkit ECE480A9 assumes: ODEs in state
    form, linearization and eigenvalues for small-signal behavior, the nonlinear swing equation for transient
    stability, and the frequency-control hierarchy from inertia through governors to AGC. In ECE480A9, the same
    models become **environments and data generators**: transient stability simulations label contingency datasets
    for CNN-based security assessment, the AGC loop is the environment for reinforcement learning in frequency
    control, and the swing equation is the physics a neural ODE should rediscover from measurements. A useful habit
    to keep: for every learned model, check it against the physics-based answer from these notebooks (the final
    value theorem, an eigenvalue, the equal-area margin) before trusting it.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'nasar',
                10,
                'Sections 10.1 and 10.2 (inertia constant and swing equation, H on a common MVA base): 3 solved problems',
                'Swing equation',
            ),
            (
                'nasar',
                10,
                'Sections 10.3 and 10.4 (equal-area criterion, critical clearing angle): 4 solved problems',
                'Equal-area view and the checkpoint',
            ),
            (
                'nasar',
                10,
                'Sections 10.5 and 10.6 (two-machine system, step-by-step solution): 2 solved problems',
                'Simulation with solve_ivp',
            ),
            (
                'nasar',
                9,
                'Section 9.4 (power system control): 2 solved problems; section 9.1 (economic distribution of load) is optional background for markets',
                'Governor droop and AGC views',
            ),
            (
                'odes',
                20,
                '2 solved problems with the Runge-Kutta method',
                'Simulation with solve_ivp',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
