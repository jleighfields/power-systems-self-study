import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 2: Complex power, power factor and correction")

with app.setup:
    import logging

    import marimo as mo
    import numpy as np
    import pandapower as pp
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots

    from powersys.phasor import fmt, fmt_rect, polar
    from powersys.plotting import PALETTE, phasor_diagram
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms

    logging.getLogger("pandapower").setLevel(logging.WARNING)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 2: Complex power, power factor and correction

    **Phase 1, Circuits.** Time budget: 5 to 6 hours.

    Week 1 solved for voltages and currents. This week turns them into **power**, the quantity markets
    trade and operators balance. In AC circuits power has two parts: **real power** $P$, which does work
    and is what an LMP prices, and **reactive power** $Q$, which sloshes back and forth between sources and
    the magnetic and electric fields of the network every cycle. $Q$ does no net work, but it loads wires
    and transformers with current and it controls voltage.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises at the end. Each exercise has an answer box that checks your number
    and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Instantaneous power $p(t) = v(t)\,i(t)$ | Why average power is $P = |V||I|\cos\theta$ |
    | B | Complex power $S = \tilde V\tilde I^* = P + jQ$, power triangle | Bus injections in power flow (weeks 7 and 8) |
    | C | Leading, lagging and the sign of $Q$ | Generator capability curves, voltage control |
    | D | Conservation of complex power | Power balance at every bus |
    | E | Power factor correction | Checkpoint; line loading and losses |
    | F | Capacitor output $Q = BV^2$, verified in pandapower | Voltage support, shunt modeling in PyPSA and pandapower |
    | G | Market and operations connection | Why reactive power matters even though LMPs ignore it |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. Instantaneous power

    Take a load with RMS voltage $|V|$ and RMS current $|I|$, with the current lagging the voltage by the
    **power factor angle** $\theta$:

    $$v(t) = \sqrt2|V|\cos\omega t, \qquad i(t) = \sqrt2|I|\cos(\omega t - \theta).$$

    The product-to-sum identity $2\cos a\cos b = \cos(a-b) + \cos(a+b)$ splits the instantaneous power into
    two parts that oscillate at **twice** the line frequency:

    $$p(t) = v(t)\,i(t) = \underbrace{|V||I|\cos\theta\,\bigl(1 + \cos 2\omega t\bigr)}_{\text{never negative, average } P}
    \; + \; \underbrace{|V||I|\sin\theta\,\sin 2\omega t}_{\text{average zero, amplitude } Q}.$$

    - $P = |V||I|\cos\theta$ is the **average** of $p(t)$, in watts. It is the energy delivered per second.
    - $Q = |V||I|\sin\theta$ is the **amplitude** of the part that flows into the load for a quarter cycle and
      back out the next. Its unit is the volt-ampere reactive (var).
    - $\cos\theta$ is the **power factor**: the fraction of $|V||I|$ that does work.

    The view uses 120 V RMS and 10 A RMS. Set $\theta = 0$ (a resistor) and $\theta = 90°$ (a pure
    inductor) and compare.
    """)
    return


@app.cell
def _():
    pf_angle = mo.ui.slider(-90, 90, step=5, value=37, label="Power factor angle θ (deg, + = current lags)", show_value=True)
    return (pf_angle,)


@app.cell(hide_code=True)
def _(pf_angle):
    def inst_power_view(theta_deg: float) -> mo.Html:
        """Plot v(t), i(t) and p(t) with the two components of instantaneous power.

        Args:
            theta_deg: Power factor angle in degrees, positive when current lags voltage.

        Returns:
            The rendered view.
        """
        V, I = 120.0, 10.0
        th = np.deg2rad(theta_deg)
        wt = np.linspace(0, 4 * np.pi, 721)
        v = np.sqrt(2) * V * np.cos(wt)
        i = np.sqrt(2) * I * np.cos(wt - th)
        p = v * i
        P, Q = V * I * np.cos(th), V * I * np.sin(th)
        p_real = P * (1 + np.cos(2 * wt))
        p_reac = Q * np.sin(2 * wt)
        decomposition_err = float(np.max(np.abs(p - (p_real + p_reac))))
        frac_negative = float(np.mean(p[:-1] < -1e-9))

        deg = np.degrees(wt)
        fig = make_subplots(
            2, 1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.4, 0.6],
            subplot_titles=("Voltage and current (scaled to the same peak)", "Instantaneous power"),
        )
        fig.add_scatter(x=deg, y=v / v.max(), name="v(t)", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=deg, y=i / i.max(), name="i(t)", line=dict(color=PALETTE[1], width=2.5), row=1, col=1)
        fig.add_scatter(x=deg, y=p, name="p(t) = v i", line=dict(color="black", width=3), row=2, col=1)
        fig.add_scatter(
            x=deg, y=p_real, name="P(1 + cos 2ωt)", line=dict(color=PALETTE[2], width=2, dash="dash"), row=2, col=1,
        )
        fig.add_scatter(
            x=deg, y=p_reac, name="Q sin 2ωt", line=dict(color=PALETTE[3], width=2, dash="dash"), row=2, col=1,
        )
        fig.add_hline(y=P, line=dict(color=PALETTE[2], width=1.5), row=2, col=1,
                      annotation_text=f"average P = {P:.0f} W", annotation_position="top right")
        fig.add_hrect(y0=-2 * V * I, y1=0, fillcolor=PALETTE[1], opacity=0.06, line_width=0, row=2, col=1)
        fig.update_xaxes(title="ωt (degrees)", dtick=90, range=[0, 720], row=2, col=1)
        fig.update_yaxes(range=[-1.15, 1.15], row=1, col=1)
        fig.update_yaxes(title="W", range=[-1.25 * V * I, 2.2 * V * I], row=2, col=1)

        if abs(theta_deg) < 1e-9:
            kind = "a resistor: p(t) never goes negative and all of |V||I| is real power"
        elif abs(theta_deg) == 90:
            kind = (
                "a pure " + ("inductor" if theta_deg > 0 else "capacitor")
                + ": p(t) is positive and negative for equal times, so the average is zero"
            )
        elif theta_deg > 0:
            kind = "an inductive load: current lags voltage"
        else:
            kind = "a capacitive load: current leads voltage"
        note = (
            f"θ = {theta_deg}° is {kind}. p(t) swings between {p.min():.0f} W and {p.max():.0f} W around its "
            f"average of {P:.0f} W, and is negative for {100 * frac_negative:.0f}% of each cycle (shaded): during "
            f"those intervals the load returns stored energy to the source. The reactive component has amplitude "
            f"|Q| = {abs(Q):.0f} var and averages to zero. The two dashed curves add up to p(t) exactly "
            f"(largest difference {decomposition_err:.1e} W)."
        )
        return mo.vstack(
            [
                pf_angle,
                show_chart(fig, 480),
                stat_row(
                    [
                        (f"{P:.0f} W", "P, average power"),
                        (f"{Q:+.0f} var", "Q, reactive power"),
                        (f"{V * I:.0f} VA", "|S| = |V||I|"),
                        (f"{np.cos(th):.3f}", "power factor cos θ"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**RMS**: root mean square, peak/$\sqrt2$ for a sinusoid &ensp;|&ensp; "
                    r"**power factor angle** $\theta = \phi_v - \phi_i$ &ensp;|&ensp; "
                    r"**var**: volt-ampere reactive, the unit of $Q$"
                ),
            ]
        )

    inst_power_view(pf_angle.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Complex power $S = \tilde V\tilde I^*$ and the power triangle

    $P$ and $Q$ are the real and imaginary parts of one complex number, the **complex power**

    $$S = \tilde V\,\tilde I^* = |V||I|\angle(\phi_v - \phi_i) = |V||I|\cos\theta + j\,|V||I|\sin\theta = P + jQ .$$

    **Why the conjugate.** $\tilde V\tilde I$ would have angle $\phi_v + \phi_i$, which changes if you move the
    system's zero-degree reference. Conjugating the current subtracts its angle instead, so $S$ depends only on
    the angle **between** voltage and current, $\theta = \phi_v - \phi_i$, which is physical. (Week 0, section D,
    shows this numerically.)

    | Quantity | Symbol | Unit | Formula |
    |:---|:---|:---|:---|
    | Complex power | $S$ | VA | $\tilde V\tilde I^*$ |
    | Apparent power | $|S|$ | VA | $|V||I| = \sqrt{P^2+Q^2}$ |
    | Real power | $P$ | W | $|S|\cos\theta$ |
    | Reactive power | $Q$ | var | $|S|\sin\theta$ |
    | Power factor | pf | none | $\cos\theta = P/|S|$ |

    Drawn in the complex plane, $P$, $jQ$ and $S$ form the **power triangle**. Equipment ratings are in VA
    because current heats conductors whether it carries $P$ or $Q$.

    For a load with impedance $Z$: $S = |I|^2 Z = |V|^2 / Z^*$, so the angle of $S$ equals the angle of $Z$.

    The view fixes $|V| = 240$ V. The reference angle slider rotates both phasors together; watch $S$ stay
    put while $\tilde V\tilde I$ (no conjugate) moves.
    """)
    return


@app.cell
def _():
    def add_power_triangle(
        fig: go.Figure,
        S: complex,
        color: str,
        label: str,
        row: int | None = None,
        col: int | None = None,
        dash: str = "solid",
    ) -> None:
        """Draw P along the real axis, Q vertically from its tip, and S as the hypotenuse.

        Args:
            fig: Figure to draw into (modified in place).
            S: Complex power, in whatever unit the axes use.
            color: Line color for the hypotenuse.
            label: Legend label for the triangle.
            row: Subplot row, when fig has subplots.
            col: Subplot column, when fig has subplots.
            dash: Line dash style.
        """
        P, Q = S.real, S.imag
        cell = dict(row=row, col=col) if row is not None else {}
        fig.add_scatter(
            x=[0, P], y=[0, 0], mode="lines", line=dict(color=PALETTE[0], width=4, dash=dash),
            name=f"P ({label})", legendgroup=label, **cell,
        )
        fig.add_scatter(
            x=[P, P], y=[0, Q], mode="lines", line=dict(color=PALETTE[1], width=4, dash=dash),
            name=f"Q ({label})", legendgroup=label, **cell,
        )
        fig.add_scatter(
            x=[0, P], y=[0, Q], mode="lines+markers", line=dict(color=color, width=3, dash=dash),
            marker=dict(size=[0, 9], color=color), name=f"S ({label})", legendgroup=label,
            hovertemplate=f"{label}<br>P = {P:.3g}<br>Q = {Q:+.3g}<br>|S| = {abs(S):.3g}<extra></extra>", **cell,
        )

    def pf_label(S: complex) -> str:
        """Describe the power factor of a load-convention complex power.

        Args:
            S: Complex power absorbed by the load.

        Returns:
            Text such as '0.800 lagging'.
        """
        pf = abs(S.real) / abs(S) if abs(S) > 0 else 1.0
        if abs(S.imag) < 1e-9 * max(abs(S), 1.0):
            return f"{pf:.3f} (unity)"
        return f"{pf:.3f} {'lagging' if S.imag > 0 else 'leading'}"

    return add_power_triangle, pf_label


@app.cell
def _():
    tri_ref = mo.ui.slider(-90, 90, step=5, value=0, label="Reference angle φv (deg)", show_value=True)
    tri_theta = mo.ui.slider(-90, 90, step=5, value=30, label="PF angle θ = φv − φi (deg)", show_value=True)
    tri_i = mo.ui.slider(1, 20, step=1, value=12, label="|I| (A RMS)", show_value=True)
    return tri_i, tri_ref, tri_theta


@app.cell(hide_code=True)
def _(add_power_triangle, pf_label, tri_i, tri_ref, tri_theta):
    def triangle_view(phi_v: float, theta_deg: float, i_mag: float) -> mo.Html:
        """Show V and I phasors next to the power triangle of S = V I*.

        Args:
            phi_v: Voltage phase angle in degrees (the arbitrary reference).
            theta_deg: Power factor angle in degrees, positive when current lags.
            i_mag: RMS current magnitude in amperes.

        Returns:
            The rendered view.
        """
        V = polar(240.0, phi_v)
        I = polar(i_mag, phi_v - theta_deg)
        S = V * np.conj(I)
        no_conj = V * I
        pd_fig = phasor_diagram(
            {f"V = {fmt(V, 0, 'V')} (÷240)": V / 240, f"I = {fmt(I, 1, 'A')} (÷20)": I / 20},
            title="Phasors (each scaled to fit)", limit=1.15, size=360,
        )
        tri = go.Figure()
        add_power_triangle(tri, S / 1e3, PALETTE[2], "load")
        lim = 240 * 20 / 1e3 * 1.08
        tri.update_xaxes(range=[-0.1 * lim, lim], title="P (kW)", zeroline=True, zerolinecolor="gray")
        tri.update_yaxes(range=[-lim, lim], title="Q (kvar)", zeroline=True, zerolinecolor="gray",
                         scaleanchor="x", scaleratio=1)
        tri.update_layout(title="Power triangle", margin=dict(t=50), showlegend=False)

        if abs(theta_deg) < 1e-9:
            story = "Current is in phase with voltage, Q = 0 and the triangle collapses to a line: a resistive load."
        elif theta_deg > 0:
            story = (
                f"Current **lags** voltage by {theta_deg}°, so θ > 0 and Q = {S.imag:+.0f} var. The load **absorbs** "
                "reactive power, as an inductive load does (ELI: voltage before current in an inductor)."
            )
        else:
            story = (
                f"Current **leads** voltage by {-theta_deg}°, so θ < 0 and Q = {S.imag:+.0f} var. The load "
                "absorbs negative reactive power, which means it **supplies** it, as a capacitor does "
                "(ICE: current before voltage in a capacitor)."
            )
        story += (
            f" The reference slider rotates V and I together and S stays at {fmt_rect(S, 0)} VA, while the "
            f"meaningless product V·I (no conjugate) sits at angle {np.angle(no_conj, deg=True):.0f}°, "
            f"which is φv + φi."
        )
        return mo.vstack(
            [
                mo.hstack([tri_ref, tri_theta, tri_i], justify="start", wrap=True),
                mo.hstack([show_chart(pd_fig), show_chart(tri, 360)], widths=[0.45, 0.55]),
                stat_row(
                    [
                        (f"{S.real:.0f} W", "P"),
                        (f"{S.imag:+.0f} var", "Q"),
                        (f"{abs(S):.0f} VA", "|S|"),
                        (pf_label(S), "power factor"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**complex power** $S = \tilde V\tilde I^* = P + jQ$ (VA) &ensp;|&ensp; "
                    r"**apparent power** $|S|$ &ensp;|&ensp; **load convention**: current measured into the "
                    r"element, so $P > 0$ means absorbing"
                ),
            ]
        )

    triangle_view(tri_ref.value, tri_theta.value, tri_i.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Leading, lagging and the sign of $Q$

    All signs below use the **load convention**: current is measured flowing into the element, and
    $S = \tilde V\tilde I^*$ is the power it absorbs.

    | Element | Current vs. voltage | $\theta$ | $Q$ | Power factor | Mnemonic |
    |:---|:---|:---|:---|:---|:---|
    | Resistor | in phase | $0$ | $0$ | unity | |
    | Inductor, motor, transformer magnetizing | lags | $> 0$ | $> 0$, absorbs | lagging | **ELI**: E before I in L |
    | Capacitor, lightly loaded cable or line | leads | $< 0$ | $< 0$, supplies | leading | **ICE**: I before E in C |

    Three statements that mean the same thing: "the load is inductive", "the load has a lagging power factor",
    and "the load absorbs reactive power". Most loads (motors, transformers, fluorescent ballasts) are
    inductive, which is why the grid needs sources of $Q$.

    **Generators flip the language.** With the **generator convention** (current measured out of the machine),
    a generator whose current lags its terminal voltage is delivering positive $Q$ to the grid. "Lagging
    power factor" on a generator therefore means **supplying** vars (overexcited), and "leading" means
    **absorbing** vars (underexcited). Check which convention a data source uses before trusting a sign.
    pandapower and PyPSA both report load $Q$ as positive when absorbed and generator $Q$ as positive when
    injected, matching these two conventions.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Conservation of complex power

    In any circuit, the complex power delivered by the sources equals the sum of the complex powers absorbed
    by all the other elements. This follows from KCL and KVL (it is Tellegen's theorem), and it holds for $P$
    and $Q$ **separately**. It does **not** hold for apparent power: $|S|$ values do not add, because the
    $S$ values point in different directions.

    The circuit: a 240 V RMS source feeds a short feeder ($Z_\text{line} = 0.15 + j0.40\ \Omega$). At the load
    end are three elements in parallel: a motor modeled as $Z_m = 6 + j4.5\ \Omega$, a heater
    $R_h = 16\ \Omega$, and a capacitor whose size you choose (0 means disconnected).

    For each element: series element $S = |\tilde I|^2 Z$; shunt element $S = |\tilde V|^2/Z^*$.
    """)
    return


@app.cell
def _():
    cons_cap = mo.ui.slider(0, 400, step=10, value=150, label="Capacitor C (µF), 0 = off", show_value=True)
    return (cons_cap,)


@app.cell(hide_code=True)
def _(cons_cap, pf_label):
    def solve_feeder(c_uf: float) -> dict[str, complex]:
        """Solve the section D feeder and return the complex power of every element.

        Args:
            c_uf: Capacitance at the load bus in microfarads; 0 disconnects it.

        Returns:
            Mapping of element name to absorbed complex power (VA), plus 'source' (delivered)
            and 'V_load' (the load-bus voltage phasor, V).
        """
        w = 2 * np.pi * 60
        Vs = 240.0 + 0j
        Z_line, Z_m, R_h = 0.15 + 0.40j, 6 + 4.5j, 16.0
        Y_shunt = 1 / Z_m + 1 / R_h + 1j * w * c_uf * 1e-6
        Z_total = Z_line + 1 / Y_shunt
        I = Vs / Z_total
        V_load = Vs - I * Z_line
        out = {
            "feeder": abs(I) ** 2 * Z_line,
            "motor": abs(V_load) ** 2 / np.conj(Z_m),
            "heater": abs(V_load) ** 2 / R_h + 0j,
            # Capacitor admittance jωC, so S = |V|^2 conj(Y) = -j ωC |V|^2.
            "capacitor": abs(V_load) ** 2 * np.conj(1j * w * c_uf * 1e-6),
            "source": Vs * np.conj(I),
            "V_load": V_load,
        }
        return out

    def conservation_view(c_uf: float) -> mo.Html:
        """Bar chart and table of P and Q for every element of the feeder.

        Args:
            c_uf: Capacitance at the load bus in microfarads.

        Returns:
            The rendered view.
        """
        res = solve_feeder(c_uf)
        base = solve_feeder(0.0)
        elements = ["feeder", "motor", "heater", "capacitor"]
        total = sum(res[e] for e in elements)
        fig = go.Figure()
        names = elements + ["sum of elements", "source"]
        vals = [res[e] for e in elements] + [total, res["source"]]
        fig.add_bar(x=names, y=[v.real / 1e3 for v in vals], name="P (kW)", marker_color=PALETTE[0])
        fig.add_bar(x=names, y=[v.imag / 1e3 for v in vals], name="Q (kvar)", marker_color=PALETTE[1])
        fig.update_layout(barmode="group", title="Complex power by element", margin=dict(t=50))
        fig.update_yaxes(title="kW or kvar", zeroline=True, zerolinecolor="gray")
        table = pl.DataFrame(
            {
                "element": names,
                "P (W)": [round(v.real, 1) for v in vals],
                "Q (var)": [round(v.imag, 1) for v in vals],
                "|S| (VA)": [round(abs(v), 1) for v in vals],
            }
        )
        sum_abs = sum(abs(res[e]) for e in elements)
        loss_change = 100 * (res["feeder"].real / base["feeder"].real - 1)
        note = (
            f"The sum of element powers is {fmt_rect(total, 1)} VA and the source delivers "
            f"{fmt_rect(res['source'], 1)} VA (difference {abs(total - res['source']):.1e} VA). Apparent powers "
            f"do not add: the elements' |S| values sum to {sum_abs:.0f} VA but the source's |S| is "
            f"{abs(res['source']):.0f} VA. "
        )
        if c_uf > 0:
            note += (
                f"The capacitor supplies {-res['capacitor'].imag:.0f} var, offsetting part of the motor's "
                f"{res['motor'].imag:.0f} var, so the source provides {res['source'].imag:.0f} var instead of "
                f"{base['source'].imag:.0f} var. Feeder losses change by {loss_change:+.1f}% and the load voltage "
                f"moves from {abs(base['V_load']):.1f} V to {abs(res['V_load']):.1f} V."
            )
        else:
            note += "Add a capacitor and watch the source's Q fall while P barely moves."
        return mo.vstack(
            [
                cons_cap,
                mo.hstack([show_chart(fig, 380), table], widths=[0.55, 0.45]),
                stat_row(
                    [
                        (fmt_rect(res["source"] / 1e3, 3), "source S (kVA)"),
                        (pf_label(res["source"]), "source power factor"),
                        (f"{abs(res['V_load']):.1f} V", "load voltage"),
                        (f"{res['feeder'].real:.0f} W", "feeder loss"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**conservation of complex power**: $\sum S_\text{sources} = \sum S_\text{elements}$, for $P$ "
                    r"and $Q$ separately &ensp;|&ensp; **feeder loss** $|I|^2R$ &ensp;|&ensp; "
                    r"**reactive loss** $|I|^2X$: the feeder absorbs vars too"
                ),
            ]
        )

    conservation_view(cons_cap.value)
    return (solve_feeder,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Power factor correction

    A plant with an inductive load draws current $|I| = P / (|V|\,\text{pf})$. At a low power factor the
    utility's wires and transformers carry extra current that does no work, and losses scale with $|I|^2$.
    Adding a **shunt capacitor** at the load supplies some of the load's $Q$ locally, so less $Q$ has to come
    through the network. $P$ is unchanged.

    To raise the power factor from $\text{pf}_1$ to $\text{pf}_2$ at constant $P$:

    $$Q_C = P\,(\tan\theta_1 - \tan\theta_2), \qquad \theta_k = \cos^{-1}(\text{pf}_k).$$

    A capacitor $C$ across voltage $|V|$ has susceptance $B = \omega C$ and supplies $Q_C = \omega C|V|^2$, so

    $$C = \frac{Q_C}{\omega |V|^2}.$$

    The line current drops in proportion to $\text{pf}_1/\text{pf}_2$, and losses by the square of that ratio.

    The view uses a single-phase 240 V, 60 Hz load. (The checkpoint does the three-phase version.)
    """)
    return


@app.cell
def _():
    pfc_p = mo.ui.slider(5, 50, step=1, value=20, label="Load P (kW)", show_value=True)
    pfc_pf1 = mo.ui.slider(0.60, 0.95, step=0.01, value=0.75, label="Existing pf (lagging)", show_value=True)
    pfc_pf2 = mo.ui.slider(0.80, 1.00, step=0.01, value=0.95, label="Target pf (lagging)", show_value=True)
    return pfc_p, pfc_pf1, pfc_pf2


@app.cell(hide_code=True)
def _(add_power_triangle, pfc_p, pfc_pf1, pfc_pf2):
    def capacitor_kvar(p_kw: float, pf_old: float, pf_new: float) -> float:
        """Capacitor reactive power needed to raise a lagging power factor at constant P.

        Args:
            p_kw: Real power of the load in kW.
            pf_old: Existing lagging power factor.
            pf_new: Target lagging power factor.

        Returns:
            Required capacitor output in kvar (zero if no correction is needed).
        """
        return max(p_kw * (np.tan(np.arccos(pf_old)) - np.tan(np.arccos(pf_new))), 0.0)

    def pf_correction_view(p_kw: float, pf1: float, pf2: float) -> mo.Html:
        """Size a capacitor for a single-phase load and show the effect on the power triangle.

        Args:
            p_kw: Load real power in kW.
            pf1: Existing lagging power factor.
            pf2: Target lagging power factor.

        Returns:
            The rendered view.
        """
        V, w = 240.0, 2 * np.pi * 60
        q1 = p_kw * np.tan(np.arccos(pf1))
        qc = capacitor_kvar(p_kw, pf1, pf2)
        q2 = q1 - qc
        c_uf = qc * 1e3 / (w * V**2) * 1e6
        i1 = p_kw * 1e3 / (V * pf1)
        i2 = np.hypot(p_kw, q2) * 1e3 / V
        loss_cut = 100 * (1 - (i2 / i1) ** 2)

        fig = make_subplots(
            1, 2, column_widths=[0.45, 0.55],
            subplot_titles=("Power triangle before (dashed) and after", "Capacitor size needed vs. target pf"),
        )
        add_power_triangle(fig, complex(p_kw, q1), "gray", "before", row=1, col=1, dash="dash")
        add_power_triangle(fig, complex(p_kw, q2), PALETTE[2], "after", row=1, col=1)
        fig.add_scatter(
            x=[p_kw * 1.04, p_kw * 1.04], y=[q1, q2], mode="lines+markers",
            line=dict(color=PALETTE[3], width=4), marker=dict(symbol="triangle-down", size=[0, 12]),
            name="capacitor Q", row=1, col=1,
        )
        fig.update_xaxes(range=[0, 55], title="P (kW)", row=1, col=1)
        fig.update_yaxes(range=[-5, 70], title="Q (kvar)", row=1, col=1)

        targets = np.linspace(max(pf1, 0.6), 1.0, 200)
        kvars = [capacitor_kvar(p_kw, pf1, t) for t in targets]
        fig.add_scatter(
            x=targets, y=kvars, mode="lines", line=dict(color=PALETTE[3], width=2.5),
            showlegend=False, row=1, col=2,
        )
        fig.add_scatter(
            x=[max(pf2, pf1)], y=[qc], mode="markers", marker=dict(color="black", size=12),
            showlegend=False, row=1, col=2,
        )
        fig.update_xaxes(title="target power factor", range=[0.6, 1.0], row=1, col=2)
        fig.update_yaxes(title="Q_C (kvar)", row=1, col=2)

        if pf2 <= pf1:
            note = (
                f"The target {pf2:.2f} is not above the existing {pf1:.2f}, so no capacitor is needed. "
                "Raise the target."
            )
        else:
            last = capacitor_kvar(p_kw, 0.95, 1.0)
            prev = capacitor_kvar(p_kw, 0.90, 0.95)
            note = (
                f"Raising {p_kw} kW from pf {pf1:.2f} to {pf2:.2f} takes {qc:.2f} kvar, a {c_uf:.0f} µF capacitor at "
                f"240 V. Line current falls from {i1:.1f} A to {i2:.1f} A, and I²R losses in the supply fall by "
                f"{loss_cut:.1f}%. The curve steepens near unity: going from 0.95 to 1.00 needs {last:.2f} kvar, "
                f"compared with {prev:.2f} kvar from 0.90 to 0.95, because tan(cos⁻¹ pf) gets steeper as pf "
                "approaches 1, while the current saved per step shrinks (current goes as 1/pf). That trade-off "
                "is why correction targets are commonly set near 0.95 rather than 1.0."
            )
        return mo.vstack(
            [
                mo.hstack([pfc_p, pfc_pf1, pfc_pf2], justify="start", wrap=True),
                show_chart(fig, 420),
                stat_row(
                    [
                        (f"{qc:.2f} kvar", "capacitor Q_C"),
                        (f"{c_uf:.0f} µF", "capacitance at 240 V"),
                        (f"{i1:.1f} → {i2:.1f} A", "line current"),
                        (f"{loss_cut:.1f}%", "loss reduction"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**power factor correction**: adding shunt capacitance to supply $Q$ locally &ensp;|&ensp; "
                    r"$Q_C = \omega C |V|^2$ &ensp;|&ensp; **kvar**: thousand var"
                ),
            ]
        )

    pf_correction_view(pfc_p.value, pfc_pf1.value, pfc_pf2.value)
    return (capacitor_kvar,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Capacitor output falls with the square of voltage

    A capacitor is a fixed susceptance $B = \omega C$. Its reactive output is

    $$Q_C = B\,|V|^2 ,$$

    so a bank rated at $Q_\text{rated}$ at 1.0 pu delivers $Q_\text{rated}|V|^2$ at other voltages. During a
    voltage sag, exactly when reactive support is needed, a capacitor bank delivers less. A STATCOM (a power
    electronic var source) at its current limit delivers $Q = |V|\,I_\text{max}$, which falls only linearly.
    This difference is one reason voltage-stability studies distinguish static from dynamic reactive
    resources. A line's own shunt charging behaves like a capacitor: its $Q = b|V|^2$ is the same formula with
    the line's $b$ (week 6).
    """)
    return


@app.cell
def _():
    bus_v = mo.ui.slider(0.80, 1.10, step=0.01, value=0.90, label="Bus voltage |V| (pu)", show_value=True)
    return (bus_v,)


@app.cell(hide_code=True)
def _(bus_v):
    def cap_voltage_view(v_pu: float) -> mo.Html:
        """Compare capacitor and STATCOM reactive output as bus voltage changes.

        Args:
            v_pu: Bus voltage magnitude in pu.

        Returns:
            The rendered view.
        """
        q_rated = 10.0  # Mvar at 1.0 pu
        vs = np.linspace(0.7, 1.15, 200)
        fig = go.Figure()
        fig.add_scatter(x=vs, y=q_rated * vs**2, name="capacitor bank, Q = B V²", line=dict(color=PALETTE[0], width=2.5))
        fig.add_scatter(x=vs, y=q_rated * vs, name="STATCOM at current limit, Q = V I_max", line=dict(color=PALETTE[2], width=2.5))
        fig.add_hline(y=q_rated, line=dict(color="gray", dash="dash"), annotation_text="nameplate at 1.0 pu")
        fig.add_scatter(
            x=[v_pu, v_pu], y=[q_rated * v_pu**2, q_rated * v_pu], mode="markers",
            marker=dict(size=12, color="black"), showlegend=False,
        )
        fig.add_vline(x=v_pu, line=dict(color="gray", dash="dot"))
        fig.update_xaxes(title="|V| (pu)")
        fig.update_yaxes(title="Q delivered (Mvar)")
        q_cap, q_stat = q_rated * v_pu**2, q_rated * v_pu
        note = (
            f"At {v_pu:.2f} pu a {q_rated:.0f} Mvar bank delivers {q_cap:.2f} Mvar, "
            f"{100 * (q_cap / q_rated - 1):+.1f}% of nameplate. A STATCOM of the same rating at its current limit "
            f"delivers {q_stat:.2f} Mvar ({100 * (q_stat / q_rated - 1):+.1f}%)."
        )
        if v_pu < 1:
            note += " The capacitor's shortfall grows faster than the voltage drop that caused it."
        return mo.vstack(
            [
                bus_v,
                show_chart(fig, 360),
                stat_row(
                    [
                        (f"{q_cap:.2f} Mvar", "capacitor output"),
                        (f"{q_stat:.2f} Mvar", "STATCOM output"),
                        (f"{q_rated - q_cap:+.2f} Mvar", "capacitor shortfall vs. nameplate"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**susceptance** $B = \omega C$ (S or pu) &ensp;|&ensp; **STATCOM**: static synchronous "
                    r"compensator, an inverter that injects controllable $Q$ &ensp;|&ensp; **nameplate**: rating "
                    r"at 1.0 pu voltage"
                ),
            ]
        )

    cap_voltage_view(bus_v.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Verification in pandapower

    A 13.8 kV feeder, 4 km long ($r = 0.3$, $x = 0.4\ \Omega$/km), serves a 4 MW load at 0.85 lagging. The
    capacitor is sized with the section E formula to reach 0.98 at the load. pandapower solves the full AC
    power flow with and without it.

    **Sign convention.** pandapower's shunt `q_mvar` is the reactive power **absorbed** at 1.0 pu (load
    convention), so a capacitor bank is entered with a **negative** value. The power flow then scales it by
    $|V|^2$, which lets us check $Q = BV^2$ directly.

    This cell does not depend on any widget, so it runs once.
    """)
    return


@app.cell
def _(capacitor_kvar):
    def feeder_case(with_cap: bool, q_cap_mvar: float) -> dict[str, float]:
        """Run the 13.8 kV feeder in pandapower and collect the quantities to compare.

        Args:
            with_cap: Whether the shunt capacitor is in service.
            q_cap_mvar: Capacitor rating in Mvar at 1.0 pu (positive number).

        Returns:
            Line current (A), line losses (kW), load-bus voltage (pu), grid P and Q (MW, Mvar),
            and the capacitor's delivered Q (Mvar, positive when supplying).
        """
        net = pp.create_empty_network()
        b0 = pp.create_bus(net, vn_kv=13.8)
        b1 = pp.create_bus(net, vn_kv=13.8)
        pp.create_ext_grid(net, b0, vm_pu=1.0)
        pp.create_line_from_parameters(
            net, b0, b1, length_km=4.0, r_ohm_per_km=0.3, x_ohm_per_km=0.4, c_nf_per_km=0.0, max_i_ka=0.5,
        )
        pp.create_load(net, b1, p_mw=4.0, q_mvar=4.0 * np.tan(np.arccos(0.85)))
        pp.create_shunt(net, b1, q_mvar=-q_cap_mvar, p_mw=0.0, in_service=with_cap)
        pp.runpp(net, numba=False)
        return {
            "line current (A)": float(net.res_line.i_ka.iloc[0] * 1e3),
            "line losses (kW)": float(net.res_line.pl_mw.iloc[0] * 1e3),
            "load voltage (pu)": float(net.res_bus.vm_pu.iloc[1]),
            "grid P (MW)": float(net.res_ext_grid.p_mw.iloc[0]),
            "grid Q (Mvar)": float(net.res_ext_grid.q_mvar.iloc[0]),
            "capacitor Q delivered (Mvar)": float(-net.res_shunt.q_mvar.iloc[0]) if with_cap else 0.0,
        }

    pp_qcap = capacitor_kvar(4000.0, 0.85, 0.98) / 1e3
    pp_without = feeder_case(False, pp_qcap)
    pp_with = feeder_case(True, pp_qcap)
    pl.DataFrame(
        {
            "quantity": list(pp_without),
            "without capacitor": [round(v, 4) for v in pp_without.values()],
            "with capacitor": [round(v, 4) for v in pp_with.values()],
        }
    )
    return pp_qcap, pp_with, pp_without


@app.cell(hide_code=True)
def _(pp_qcap, pp_with, pp_without):
    _v = pp_with["load voltage (pu)"]
    _q_pred = pp_qcap * _v**2
    _i_ratio_hand = 0.85 / 0.98
    _i_ratio_pp = pp_with["line current (A)"] / pp_without["line current (A)"]
    _loss_ratio_pp = pp_with["line losses (kW)"] / pp_without["line losses (kW)"]
    _q_load = 4.0 * np.tan(np.arccos(0.85))
    _pf_after = 4.0 / abs(complex(4.0, _q_load - pp_with["capacitor Q delivered (Mvar)"]))
    mo.vstack(
        [
            stat_row(
                [
                    (f"{pp_qcap:.4f} Mvar", "capacitor rating (hand formula)"),
                    (f"{pp_with['capacitor Q delivered (Mvar)']:.4f} Mvar", "delivered (pandapower)"),
                    (f"{_q_pred:.4f} Mvar", "rating × |V|² (hand)"),
                    (f"{_i_ratio_pp:.4f} vs {_i_ratio_hand:.4f}", "current ratio: pandapower vs pf₁/pf₂"),
                ]
            ),
            mo.md(
                f"""
    - The capacitor delivers {pp_with['capacitor Q delivered (Mvar)']:.4f} Mvar at {_v:.4f} pu, and
      $Q_\\text{{rated}}|V|^2$ = {_q_pred:.4f} Mvar: they agree to
      {abs(pp_with['capacitor Q delivered (Mvar)'] - _q_pred):.1e} Mvar, confirming $Q = BV^2$.
    - Because the bus is below 1.0 pu, the bank delivers {100 * (_v**2 - 1):+.1f}% versus nameplate, and the
      power factor seen at the load bus is {_pf_after:.4f} rather than the 0.98 the hand sizing assumed.
      Sizing at nameplate voltage overstates what a capacitor delivers at a low-voltage bus.
    - Line current falls by the ratio {_i_ratio_pp:.4f}; the constant-voltage estimate is
      pf₁/pf₂ = {_i_ratio_hand:.4f}. Two effects separate them: the load voltage rises from
      {pp_without['load voltage (pu)']:.4f} to {_v:.4f} pu, so the same 4 MW needs less current, while the
      capacitor's shortfall leaves more Q uncancelled than designed. Here the net result is a ratio
      {"below" if _i_ratio_pp < _i_ratio_hand else "above"} the estimate.
    - Line losses fall to {100 * _loss_ratio_pp:.1f}% of their original value, and the grid supplies
      {pp_with['grid Q (Mvar)']:.3f} Mvar instead of {pp_without['grid Q (Mvar)']:.3f} Mvar.
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. Market and operations connection

    **Reactive power is not priced in the energy market.** Market clearing engines in US ISOs and RTOs
    solve a DC (or linearized AC) OPF whose variables are real-power injections and flows. An LMP is in
    $/MWh and has energy, congestion and loss components; there is no $/Mvarh component. Reactive power is
    instead secured through other mechanisms:

    - **Interconnection requirements.** FERC's pro forma interconnection agreements require generators to be
      able to operate over a power factor range at the point of interconnection, typically 0.95 leading to
      0.95 lagging. FERC Order 827 (2016) extended this requirement to newly interconnecting non-synchronous
      generators such as wind and solar plants.
    - **Reactive supply and voltage control service.** Transmission providers pay for generator reactive
      capability under a cost-based ancillary service (Schedule 2 of the pro forma open access tariff).
    - **Retail tariffs.** Many utility tariffs for large commercial and industrial customers include a power
      factor adjustment or bill demand in kVA, which is what a plant's correction capacitors pay for.

    **Why it still shows up in prices.** Thermal ratings limit current, so they are effectively MVA limits:
    a line rated $|S|_\text{max}$ carrying $Q$ can carry at most $P = \sqrt{|S|_\text{max}^2 - Q^2}$. On long
    or heavily loaded paths the binding limit is often voltage rather than heat, because on high $X/R$
    lines the voltage drop is approximately $\Delta V \approx (RP + XQ)/|V| \approx XQ/|V|$. Reactive
    support near the receiving end (capacitors, SVCs, STATCOMs, generators) raises the voltage-limited
    transfer capability. The market sees these limits indirectly, as interface or path limits computed
    offline, and they appear in the congestion component of the LMP.

    The table shows the real-power headroom on a 100 MVA line as its reactive flow grows.
    """)
    return


@app.cell
def _():
    _s_max = 100.0
    _q = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 60.0])
    pl.DataFrame(
        {
            "Q flow (Mvar)": _q,
            "max P (MW)": np.round(np.sqrt(_s_max**2 - _q**2), 2),
            "P headroom lost (MW)": np.round(_s_max - np.sqrt(_s_max**2 - _q**2), 2),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** A load has $\tilde V = 240\angle 0°$ V and $\tilde I = 20\angle{-36.87°}$ A (RMS). Find its
    reactive power $Q$ in var.
    """)
    return


@app.cell
def _():
    ex1 = answer_box("Q (var)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _S = polar(240, 0) * np.conj(polar(20, -36.87))
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _S.imag, unit="var", hint="S = V I*: conjugate the current first."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\tilde I^* = 20\angle 36.87°$, so $S = 240 \times 20\angle(0° + 36.87°) = {fmt(_S, 1)}$ VA
    $= {fmt_rect(_S, 1)}$ VA. $Q = {_S.imag:.0f}$ var, positive: the current lags and the load absorbs
    reactive power. The power factor is $\cos 36.87° = {np.cos(np.deg2rad(36.87)):.3f}$ lagging.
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
    **Exercise 2.** A 10 kW load operates at 0.8 power factor **leading**. What is its $Q$ in kvar, with the
    load-convention sign?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("Q (kvar)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _q = -10 * np.tan(np.arccos(0.8))
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _q, unit="kvar", hint="Leading means capacitive. What sign does Q have?"),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $|S| = P/\text{{pf}} = 10/0.8 = {10 / 0.8:.1f}$ kVA and $|Q| = \sqrt{{|S|^2 - P^2}} = {abs(_q):.1f}$ kvar.
    Leading means the current leads the voltage (capacitive), so the load supplies vars: $Q = {_q:.1f}$ kvar.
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
    **Exercise 3.** A capacitor bank is rated 50 kvar at 480 V. How many kvar does it deliver when the bus
    voltage sags to 456 V?
    """)
    return


@app.cell
def _():
    ex3 = answer_box("Q delivered (kvar)")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3):
    _q = 50 * (456 / 480) ** 2
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _q, unit="kvar", hint="Q = B V², and B is fixed."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $456/480 = {456 / 480:.2f}$ pu, so $Q = 50 \times {456 / 480:.2f}^2 = {_q:.3f}$ kvar, a
    {100 * (1 - _q / 50):.2f}% shortfall for a {100 * (1 - 456 / 480):.0f}% voltage sag.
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
    **Exercise 4.** A line has a thermal rating of 100 MVA. It is carrying 30 Mvar of reactive flow. What is the
    most real power it can carry, in MW?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("P max (MW)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4):
    _p = np.sqrt(100**2 - 30**2)
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _p, unit="MW", hint="|S|² = P² + Q²."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $P_\text{{max}} = \sqrt{{100^2 - 30^2}} = {_p:.2f}$ MW. The 30 Mvar costs {100 - _p:.2f} MW of transfer
    capability, which a DC OPF that ignores $Q$ would not see unless the rating were derated.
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
    **Exercise 5.** A plant raises its power factor from 0.70 to 0.95 at constant $P$ and constant voltage. By
    what percentage do the $I^2R$ losses in its supply transformer fall?
    """)
    return


@app.cell
def _():
    ex5 = answer_box("Loss reduction (%)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5):
    _cut = 100 * (1 - (0.70 / 0.95) ** 2)
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _cut, unit="%", hint="|I| is proportional to 1/pf at fixed P and V."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Current scales by $0.70/0.95 = {0.70 / 0.95:.4f}$, so losses scale by ${0.70 / 0.95:.4f}^2 =
    {(0.70 / 0.95) ** 2:.4f}$, a reduction of {_cut:.1f}%.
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
    **Exercise 6 (concept).** A transmission operator asks a wind plant to run at "0.95 leading" at the point
    of interconnection during light-load hours. Is the plant supplying or absorbing reactive power? Why might
    the operator want that at light load?
    """)
    return


@app.cell(hide_code=True)
def _():
    _q_per_mw = np.tan(np.arccos(0.95))
    mo.accordion(
        {
            "Solution": mo.md(
                rf"""
    For a generator (generator convention), lagging means supplying vars and **leading means absorbing vars**,
    so the plant is absorbing reactive power, $\tan(\cos^{{-1}}0.95) = {_q_per_mw:.3f}$ Mvar per MW.

    At light load, long transmission lines carry little current, so their series reactive loss $|I|^2X$ is
    small while their shunt charging $b|V|^2$ is unchanged. The lines become net sources of vars and voltages
    rise. Absorbing vars at generators pulls voltages back inside limits. The same plant may be asked to run
    lagging (supplying vars) at peak load, when series losses dominate and voltages sag.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: size a capacitor bank

    A plant draws **500 kW** at **0.80 power factor lagging** from a **480 V line-to-line, 60 Hz** three-phase
    supply. Size a capacitor bank to raise the power factor to **0.95 lagging**.

    Three-phase circuits are week 3's topic; you need only two facts here:

    1. $P$ and $Q$ are totals for the three phases, so $Q_C = P(\tan\theta_1 - \tan\theta_2)$ applies directly.
    2. The bank is **wye-connected**: three equal capacitors, each across a line-to-neutral voltage
       $V_\text{LN} = V_\text{LL}/\sqrt3$, each supplying one third of $Q_C$. So
       $Q_C/3 = \omega C V_\text{LN}^2$, which gives $C = Q_C/(\omega V_\text{LL}^2)$ per phase.

    Complete `my_capacitor_bank`. It returns a tuple `(kvar, microfarads)`: the bank's total kvar and the
    capacitance of **each** of the three wye-connected capacitors. The check accepts 0.1% error on each.
    """)
    return


@app.cell
def _():
    def my_capacitor_bank(
        p_kw: float, pf_old: float, pf_new: float, v_ll: float, f_hz: float
    ) -> tuple[float, float] | None:
        """Size a wye-connected three-phase capacitor bank for power factor correction.

        Args:
            p_kw: Three-phase real power of the load in kW.
            pf_old: Existing lagging power factor.
            pf_new: Target lagging power factor.
            v_ll: Line-to-line RMS voltage in volts.
            f_hz: System frequency in Hz.

        Returns:
            (total bank kvar, capacitance per phase in µF), or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: Q_C = P (tan(acos pf_old) - tan(acos pf_new)); C = Q_C / (2 pi f V_LL^2).
        return None

    return (my_capacitor_bank,)


@app.cell(hide_code=True)
def _(my_capacitor_bank):
    checkpoint_load = {"p_kw": 500.0, "pf_old": 0.80, "pf_new": 0.95, "v_ll": 480.0, "f_hz": 60.0}
    _p, _pf1, _pf2, _vll, _f = checkpoint_load.values()
    _ref_kvar = _p * (np.tan(np.arccos(_pf1)) - np.tan(np.arccos(_pf2)))
    _ref_uf = _ref_kvar * 1e3 / (2 * np.pi * _f * _vll**2) * 1e6
    _i1 = _p * 1e3 / (np.sqrt(3) * _vll * _pf1)
    _i2 = _p * 1e3 / (np.sqrt(3) * _vll * _pf2)
    _yours = my_capacitor_bank(**checkpoint_load)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_capacitor_bank` above."), kind="neutral")
    else:
        _kvar, _uf = (float(x) for x in _yours)
        _ok = np.isclose(_kvar, _ref_kvar, rtol=1e-3) and np.isclose(_uf, _ref_uf, rtol=1e-3)
        _out = mo.callout(
            mo.md(
                f"**Pass.** {_kvar:.2f} kvar and {_uf:.1f} µF per phase match the reference. The line current "
                f"falls from {_i1:.1f} A to {_i2:.1f} A, and I²R losses upstream fall by "
                f"{100 * (1 - (_i2 / _i1) ** 2):.1f}%."
                if _ok
                else f"**Not yet.** You returned {_kvar:.3f} kvar and {_uf:.3f} µF; at least one is more than 0.1% "
                "off. Check that kvar is in kvar (not var), that you used V_LL² for a wye bank, and ω = 2πf."
            ),
            kind="success" if _ok else "danger",
        )
    mo.vstack([pl.DataFrame({k: [v] for k, v in checkpoint_load.items()}), _out])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_capacitor_bank(p_kw, pf_old, pf_new, v_ll, f_hz):
        q_kvar = p_kw * (np.tan(np.arccos(pf_old)) - np.tan(np.arccos(pf_new)))
        omega = 2 * np.pi * f_hz
        c_farad = q_kvar * 1e3 / (omega * v_ll**2)   # per phase, wye-connected
        return q_kvar, c_farad * 1e6
    ```
    For a **delta**-connected bank each capacitor sees the full $V_\text{LL}$, so it needs one third of the
    wye capacitance for the same kvar: $C_\Delta = Q_C / (3\omega V_\text{LL}^2)$. Banks at low voltage are
    often delta-connected for this reason.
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
    | Schaum's Electric Circuits (Nahvi & Edminister) | AC power: instantaneous and average power, reactive power, complex power and the power triangle, power factor improvement |
    | Schaum's Electric Power Systems (Nasar) | Basic concepts: complex power, power factor correction; reactive power and voltage control |
    | Mohan, *Electric Power Systems: A First Course* | Fundamental concepts: real and reactive power, power factor and its correction |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Fundamentals: instantaneous power, complex power, network equations; power flows: control of reactive power and voltage |

    **Next week:** balanced three-phase circuits, wye and delta connections, the per-phase equivalent, and
    ideal transformers.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'circuits',
                10,
                'Sections 10.1 to 10.4 (power in the time domain, average and reactive power): 4 solved problems',
                'Instantaneous power view',
            ),
            (
                'circuits',
                10,
                'Sections 10.7 (complex power, apparent power, and power triangle) and 10.8 (parallel-connected networks): 4 solved problems; draw the triangle for each',
                'Power triangle and conservation views',
            ),
            (
                'circuits',
                10,
                'Section 10.9 (power factor improvement): 3 solved problems',
                'PF correction view and checkpoint',
            ),
            (
                'basic_circuits',
                15,
                'Complex power and power factor correction sections: 4 problems, including one where the capacitor is sized in microfarads',
                'PF correction view and checkpoint',
            ),
            (
                'trig',
                10,
                'Optional: 2 problems on products of sines and cosines; use one to split v(t) i(t) into an average and a double-frequency term',
                'Instantaneous power view',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
