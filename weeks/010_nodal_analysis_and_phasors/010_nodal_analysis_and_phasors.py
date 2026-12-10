import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 1: Nodal analysis, phasors, impedance")

with app.setup:
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots

    from powersys.phasor import fmt, fmt_rect, polar
    from powersys.plotting import PALETTE, phasor_diagram
    from powersys.powerflow import build_ybus
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 1: Nodal analysis, phasors, impedance and admittance

    **Phase 1, Circuits.** Time budget: 5 to 6 hours.

    This week builds the two ideas that everything else in the course rests on:

    1. **Nodal analysis in matrix form.** Kirchhoff's current law at every node gives a linear system
       $\mathbf{G}\,\mathbf{v} = \mathbf{i}$. In AC circuits the same matrix becomes the bus admittance
       matrix $\mathbf{Y}_\text{bus}$, which is the core of power flow (weeks 7 and 8), and its imaginary
       part is the $\mathbf{B}$ matrix you already use in DC OPF.
    2. **Phasors.** A sinusoid at a fixed frequency is fully described by an amplitude and a phase angle,
       so it can be carried around as one complex number. Inductors and capacitors then become complex
       impedances, and AC circuits are solved with the same linear algebra as resistive ones.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises at the end. Each exercise has an answer box that checks your number
    and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Nodal analysis, $\mathbf{G}\mathbf{v}=\mathbf{i}$, stamping | Y-bus construction |
    | B | Sinusoids, Euler's formula, phasors | Every AC quantity in the course |
    | C | Impedance of R, L, C; leading and lagging | Power factor (week 2), line models (week 6) |
    | D | Admittance $Y = G + jB$ | DC power flow, $P = B\theta$ |
    | E | AC nodal analysis with complex $\mathbf{Y}$ | Power flow (weeks 7 and 8) |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. Nodal analysis in matrix form

    Pick a reference node (ground, voltage 0) and let $v_k$ be the voltage of node $k$ relative to it.
    Kirchhoff's current law says the current leaving each node through its resistors equals the current
    injected into it by sources:

    $$\sum_{m \text{ adjacent to } k} \frac{v_k - v_m}{R_{km}} + \frac{v_k}{R_{k0}} = i_k .$$

    Writing conductances $g = 1/R$ and collecting terms gives $\mathbf{G}\mathbf{v} = \mathbf{i}$ with a
    simple pattern you can fill in by inspection, called **stamping**:

    - **Diagonal** $G_{kk}$: sum of the conductances of every element touching node $k$ (including to ground).
    - **Off-diagonal** $G_{km}$: minus the conductance connecting $k$ and $m$ (zero if none).

    A resistor between nodes $k$ and $m$ adds $+g$ to $G_{kk}$ and $G_{mm}$ and $-g$ to $G_{km}$ and $G_{mk}$.
    A resistor from $k$ to ground only adds $+g$ to $G_{kk}$. This is exactly how the Y-bus is assembled,
    one branch at a time.

    The circuit below has three nodes, a 2 A current source into node 1, and resistors
    $R_{12}=4$, $R_{23}=2$, $R_{20}=8$, $R_{30}=4$ ohms. The switch adds a fifth resistor
    $R_{13}$. Watch which four entries of $\mathbf{G}$ change.
    """)
    return


@app.cell
def _():
    def stamp_conductance(n_node: int, elements: list[tuple[int, int, float]]) -> np.ndarray:
        """Build the nodal conductance matrix from (k, m, R) tuples; m = 0 means ground.

        Nodes are labeled 1..n_node; ground is 0.

        Args:
            n_node: Number of nodes, not counting ground.
            elements: One (k, m, R) tuple per resistor: its two nodes and its resistance in ohms.

        Returns:
            The n_node x n_node conductance matrix in siemens.
        """
        G = np.zeros((n_node, n_node))
        for k, m, R in elements:
            g = 1.0 / R
            if k:
                G[k - 1, k - 1] += g
            if m:
                G[m - 1, m - 1] += g
            if k and m:
                G[k - 1, m - 1] -= g
                G[m - 1, k - 1] -= g
        return G

    return (stamp_conductance,)


@app.cell
def _():
    add_r13 = mo.ui.switch(label="Add R13 between nodes 1 and 3")
    r13_ohm = mo.ui.slider(1, 20, step=1, value=5, label="R13 (ohm)", show_value=True)
    return add_r13, r13_ohm


@app.cell(hide_code=True)
def _(add_r13, r13_ohm, stamp_conductance):
    def nodal_view(with_r13: bool, r13: float) -> mo.Html:
        """Conductance matrix and node voltages of the three-node circuit, with or without R13.

        Args:
            with_r13: Whether the resistor between nodes 1 and 3 is connected.
            r13: Its resistance in ohms.

        Returns:
            The view.
        """
        base = [(1, 2, 4.0), (2, 3, 2.0), (2, 0, 8.0), (3, 0, 4.0)]
        elements = base + ([(1, 3, float(r13))] if with_r13 else [])
        G0 = stamp_conductance(3, base)
        G = stamp_conductance(3, elements)
        i_inj = np.array([2.0, 0.0, 0.0])
        v = np.linalg.solve(G, i_inj)
        changed = ~np.isclose(G, G0)

        labels = ["node 1", "node 2", "node 3"]
        text = [[f"{G[r, c]:+.3f}" for c in range(3)] for r in range(3)]
        z = np.where(changed, 1.0, 0.0)
        heat = go.Figure(
            go.Heatmap(
                z=z,
                x=labels,
                y=labels,
                text=text,
                texttemplate="%{text}",
                textfont=dict(size=16),
                colorscale=[[0, "#EEF3F8"], [1, "#E69F00"]],
                zmin=0,
                zmax=1,
                showscale=False,
                hovertemplate="G[%{y}, %{x}] = %{text} S<extra></extra>",
            )
        )
        heat.update_yaxes(autorange="reversed")
        heat.update_layout(title="G matrix (siemens); orange = changed by R13", margin=dict(t=50))

        bars = go.Figure(
            go.Bar(
                x=labels,
                y=v,
                marker_color=PALETTE[0],
                text=[f"{x:.3f} V" for x in v],
                textposition="outside",
            )
        )
        bars.update_yaxes(title="Node voltage (V)", range=[0, 1.2 * v.max()])
        bars.update_layout(title="Solution v = G⁻¹ i", margin=dict(t=50))

        note = (
            f"With R13 = {r13} ohm in place, a second path from node 1 to node 3 appears, so node 1 no longer "
            f"has to push all 2 A through R12. Its voltage drops from the base case, and only the four entries "
            f"(1,1), (3,3), (1,3), (3,1) of G changed."
            if with_r13
            else "Base case: node 1 reaches node 3 only through node 2. Turn on the switch to add R13."
        )
        return mo.vstack(
            [
                mo.hstack([add_r13, r13_ohm], justify="start", gap=2),
                mo.hstack([show_chart(heat, 340), show_chart(bars, 340)], widths="equal"),
                stat_row([(f"{x:.3f} V", f"v{k + 1}") for k, x in enumerate(v)]),
                mo.md(note),
                terms(
                    "**conductance** $g = 1/R$ in siemens (S) &ensp;|&ensp; **reference node**: ground, "
                    "voltage 0 &ensp;|&ensp; **stamping**: adding one element's contribution to G"
                ),
            ]
        )

    nodal_view(add_r13.value, r13_ohm.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Why the matrix is the important object.** $\mathbf{G}$ depends only on the network. Injections
    $\mathbf{i}$ can change every interval while $\mathbf{G}$ stays fixed, so you factor it once and reuse it.
    Its inverse is the matrix of **sensitivities**: entry $(G^{-1})_{km}$ is the voltage change at node $k$
    per ampere injected at node $m$. In DC power flow the same object, $\mathbf{B}^{-1}$, maps injections to
    angles, and multiplying by branch susceptances gives the PTDF matrix (week 7).

    Two properties to notice, both of which carry over to the Y-bus:

    - $\mathbf{G}$ is **symmetric** (resistors are reciprocal) and **sparse** (a node only touches its neighbors).
    - Without any element to ground, each row sums to zero and $\mathbf{G}$ is singular. Some reference must be
      fixed. In power flow this is the role of the **slack bus**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Sinusoids and phasors

    ### Trig you need, in one place

    - Angles in code are **radians**: $\pi$ rad $= 180°$. Power engineers quote degrees, so convert with
      `np.deg2rad` and `np.rad2deg`.
    - A point on the **unit circle** at angle $\theta$ is $(\cos\theta, \sin\theta)$.
    - **Euler's formula** joins the two: $e^{j\theta} = \cos\theta + j\sin\theta$. Engineers write $j$ for
      $\sqrt{-1}$ because $i$ is current.
    - A complex number has a **rectangular** form $a + jb$ and a **polar** form $|z|\angle\theta = |z|e^{j\theta}$.
      Going from rectangular to polar uses $|z| = \sqrt{a^2+b^2}$ and $\theta = \operatorname{atan2}(b, a)$.
      Use `atan2` (or `np.angle`), never `atan(b/a)`, which loses the quadrant when $a < 0$.
    - Multiplying complex numbers **multiplies magnitudes and adds angles**. Dividing divides magnitudes and
      subtracts angles. This is why polar form is natural for impedance.

    ### From a sinusoid to a phasor

    A voltage $v(t) = V_m \cos(\omega t + \phi)$ can be written as the real part of a rotating complex number:

    $$v(t) = \operatorname{Re}\left\{ V_m e^{j\phi} \, e^{j\omega t} \right\}.$$

    Every voltage and current in a linear circuit driven at one frequency $\omega$ shares the same
    $e^{j\omega t}$ factor, so we drop it and keep only the **phasor** $\tilde V = V_m e^{j\phi}$.
    Power engineers almost always use **RMS** magnitude, $|\tilde V| = V_m/\sqrt{2}$, so a 120 V outlet has
    peak value 170 V. This course uses RMS phasors unless stated otherwise.

    The figure below makes the dropped factor visible. The arrows rotate counterclockwise at $\omega$; the
    **horizontal coordinate of each tip is the instantaneous value** shown on the right. Move the time slider
    to rotate, and change the current's phase to see what "lagging" means.
    """)
    return


@app.cell
def _():
    wt_deg = mo.ui.slider(0, 360, step=5, value=40, label="ωt (degrees)", show_value=True)
    phi_v = mo.ui.slider(-180, 180, step=5, value=0, label="Voltage phase φv (deg)", show_value=True)
    phi_i = mo.ui.slider(-180, 180, step=5, value=-40, label="Current phase φi (deg)", show_value=True)
    return phi_i, phi_v, wt_deg


@app.cell(hide_code=True)
def _(phi_i, phi_v, wt_deg):
    def rotating_phasor_view(wt: float, pv: float, pi_: float) -> mo.Html:
        """Rotating voltage and current phasors beside the waveforms they trace.

        Args:
            wt: Angle omega t in degrees.
            pv: Voltage phase angle in degrees.
            pi_: Current phase angle in degrees.

        Returns:
            The view.
        """
        Vm, Im = 1.0, 0.7
        V = polar(Vm, pv)
        I = polar(Im, pi_)
        rot = np.exp(1j * np.deg2rad(wt))
        theta = np.linspace(0, 360, 361)

        fig = make_subplots(
            1,
            2,
            column_widths=[0.42, 0.58],
            subplot_titles=("Rotating phasors at ωt", "Instantaneous values over one cycle"),
        )
        circle = np.exp(1j * np.deg2rad(theta))
        fig.add_scatter(
            x=circle.real, y=circle.imag, mode="lines", line=dict(color="lightgray", dash="dash"),
            showlegend=False, hoverinfo="skip", row=1, col=1,
        )
        for label, z, color in [("v", V * rot, PALETTE[0]), ("i", I * rot, PALETTE[1])]:
            fig.add_annotation(
                x=z.real, y=z.imag, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowwidth=3, arrowcolor=color, text="",
            )
            fig.add_scatter(
                x=[z.real, z.real], y=[z.imag, 0], mode="lines", line=dict(color=color, dash="dot"),
                showlegend=False, hoverinfo="skip", row=1, col=1,
            )
            fig.add_scatter(
                x=[z.real], y=[0], mode="markers", marker=dict(color=color, size=11),
                name=f"{label}(t) = Re{{·}}", row=1, col=1,
            )
        fig.update_xaxes(range=[-1.2, 1.2], title="Real", row=1, col=1)
        fig.update_yaxes(range=[-1.2, 1.2], title="Imag", scaleanchor="x", scaleratio=1, row=1, col=1)

        for label, mag, ph, color in [("v(t)", Vm, pv, PALETTE[0]), ("i(t)", Im, pi_, PALETTE[1])]:
            fig.add_scatter(
                x=theta, y=mag * np.cos(np.deg2rad(theta + ph)), mode="lines",
                line=dict(color=color, width=2.5), name=label, row=1, col=2,
            )
            fig.add_scatter(
                x=[wt], y=[mag * np.cos(np.deg2rad(wt + ph))], mode="markers",
                marker=dict(color=color, size=11), showlegend=False, row=1, col=2,
            )
        fig.add_vline(x=wt, line=dict(color="gray", dash="dash"), row=1, col=2)
        fig.update_xaxes(title="ωt (degrees)", range=[0, 360], dtick=90, row=1, col=2)
        fig.update_yaxes(range=[-1.15, 1.15], row=1, col=2)

        diff = (pv - pi_ + 180) % 360 - 180
        if abs(diff) < 1e-9:
            rel = "Current is **in phase** with voltage: peaks line up, as in a resistor."
        elif diff > 0:
            rel = (
                f"Current **lags** voltage by {diff:.0f}°: the current arrow trails the voltage arrow as they rotate "
                f"counterclockwise, and each current peak arrives {diff:.0f}° of ωt after the voltage peak. "
                "Inductive loads behave like this."
            )
        else:
            rel = (
                f"Current **leads** voltage by {-diff:.0f}°: the current arrow is ahead in the rotation and its peaks "
                "come first. Capacitive loads behave like this."
            )
        return mo.vstack(
            [
                mo.hstack([wt_deg, phi_v, phi_i], justify="start", wrap=True),
                show_chart(fig, 400),
                stat_row(
                    [
                        (fmt(V, 2), "Voltage phasor (peak)"),
                        (fmt(I, 2), "Current phasor (peak)"),
                        (f"{diff:+.0f}°", "φv − φi (power factor angle)"),
                    ]
                ),
                mo.md(rel),
                terms(
                    r"**phasor**: the complex amplitude $V_m e^{j\phi}$ with $e^{j\omega t}$ dropped "
                    r"&ensp;|&ensp; **lag**: reaches its peak later &ensp;|&ensp; "
                    r"**power factor angle** $\theta = \phi_v - \phi_i$, positive when current lags"
                ),
            ]
        )

    rotating_phasor_view(wt_deg.value, phi_v.value, phi_i.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Two different angles, often confused.** The phasor angle $\phi_v$ of a bus voltage is measured against
    a system-wide reference (the slack bus, angle 0). It is the $\theta_i$ in DC power flow, and differences
    between buses drive real power. The **power factor angle** $\theta = \phi_v - \phi_i$ is measured between
    the voltage and current *at one place* and says how reactive the load is. A bus can have voltage angle
    $-12°$ and power factor angle $+25°$ at the same time; the two numbers answer different questions.

    Phasor arithmetic in numpy is ordinary complex arithmetic:
    """)
    return


@app.cell
def _():
    # v(t) = 170 cos(377 t + 30 deg) volts  ->  RMS phasor
    V_example = polar(170 / np.sqrt(2), 30)
    # i(t) = 10 cos(377 t - 15 deg) amps  ->  RMS phasor
    I_example = polar(10 / np.sqrt(2), -15)
    Z_seen = V_example / I_example  # Ohm's law with phasors
    mo.md(
        f"""
    | Quantity | Polar | Rectangular |
    |:---|:---|:---|
    | $\\tilde V$ | {fmt(V_example, 2, "V")} | {fmt_rect(V_example, 2, "V")} |
    | $\\tilde I$ | {fmt(I_example, 3, "A")} | {fmt_rect(I_example, 3, "A")} |
    | $Z = \\tilde V/\\tilde I$ | {fmt(Z_seen, 2, "Ω")} | {fmt_rect(Z_seen, 2, "Ω")} |

    The angle of $Z$ is $30° - (-15°) = 45°$: dividing subtracts angles. A positive impedance angle means
    the current lags, so this load is inductive with equal resistance and reactance.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Impedance of R, L and C

    Differentiating a phasor multiplies it by $j\omega$, so each element's voltage and current phasors are
    related by a complex number, the **impedance** $Z = \tilde V / \tilde I$ in ohms:

    | Element | Time domain | Impedance | Angle | Current vs. voltage |
    |:---|:---|:---|:---|:---|
    | Resistor | $v = Ri$ | $R$ | $0°$ | in phase |
    | Inductor | $v = L\,di/dt$ | $j\omega L = jX_L$ | $+90°$ | lags by 90° |
    | Capacitor | $i = C\,dv/dt$ | $\dfrac{1}{j\omega C} = -jX_C$ | $-90°$ | leads by 90° |

    Impedances in series add; admittances in parallel add. A general impedance is $Z = R + jX$ with
    **reactance** $X$: positive for inductive, negative for capacitive.

    Mnemonic: **ELI the ICE man**. In an inductor (L), voltage E comes before current I (ELI); in a
    capacitor (C), current I comes before voltage E (ICE).

    Use the controls to build a load, then read off the phasors and the frequency response. A 120 V RMS
    source at angle 0 drives it.
    """)
    return


@app.cell
def _():
    element = mo.ui.dropdown(
        ["R only", "L only", "C only", "Series RL", "Series RC", "Series RLC"],
        value="Series RL",
        label="Load",
    )
    r_ohm = mo.ui.slider(0.5, 50, step=0.5, value=10, label="R (Ω)", show_value=True)
    l_mh = mo.ui.slider(1, 200, step=1, value=50, label="L (mH)", show_value=True)
    c_uf = mo.ui.slider(10, 1000, step=10, value=200, label="C (µF)", show_value=True)
    f_hz = mo.ui.slider(10, 200, step=1, value=60, label="Frequency (Hz)", show_value=True)
    return c_uf, element, f_hz, l_mh, r_ohm


@app.cell(hide_code=True)
def _(c_uf, element, f_hz, l_mh, r_ohm):
    def impedance(kind: str, R: float, L: float, C: float, f: float | np.ndarray) -> complex | np.ndarray:
        """Impedance of a single element or a series combination.

        Args:
            kind: 'R only', 'L only', 'C only', 'Series RL', 'Series RC' or 'Series RLC'.
            R: Resistance in ohms.
            L: Inductance in henries.
            C: Capacitance in farads.
            f: Frequency in Hz, scalar or array.

        Returns:
            The complex impedance in ohms, with the shape of ``f``.
        """
        w = 2 * np.pi * np.asarray(f, dtype=float)
        zr = R if "R" in kind.split()[-1] or kind == "R only" else 0.0
        zl = 1j * w * L if ("L" in kind.split()[-1] or kind == "L only") else 0.0
        zc = 1 / (1j * w * C) if ("C" in kind.split()[-1] or kind == "C only") else 0.0
        return zr + zl + zc + 0j * w

    def impedance_view(kind: str, R: float, L_mh: float, C_uf: float, f: float) -> mo.Html:
        """Phasor diagram and frequency sweep for the selected element combination at 120 V.

        Args:
            kind: Element label from the dropdown.
            R: Resistance in ohms.
            L_mh: Inductance in millihenries.
            C_uf: Capacitance in microfarads.
            f: Frequency in Hz.

        Returns:
            The view.
        """
        L, C = L_mh * 1e-3, C_uf * 1e-6
        Z = complex(impedance(kind, R, L, C, f))
        V = 120.0 + 0j
        I = V / Z
        theta = np.degrees(np.angle(Z))

        # Phasor diagram: scale current so both arrows are visible; labels carry the true values.
        scale = 1.0 / abs(I)
        pd_fig = phasor_diagram(
            {f"V = {fmt(V, 1, 'V')}": V / 120, f"I = {fmt(I, 2, 'A')} (scaled)": 0.8 * I * scale},
            title="Phasors (current scaled to fit)",
            limit=1.15,
            size=360,
        )

        freqs = np.logspace(1, np.log10(400), 300)
        zmag = np.abs(impedance(kind, R, L, C, freqs))
        fr = go.Figure()
        fr.add_scatter(x=freqs, y=zmag, mode="lines", line=dict(color=PALETTE[2], width=2.5), name="|Z(f)|")
        fr.add_scatter(x=[f], y=[abs(Z)], mode="markers", marker=dict(size=12, color=PALETTE[1]), name="now")
        if kind == "Series RLC":
            f0 = 1 / (2 * np.pi * np.sqrt(L * C))
            fr.add_vline(x=f0, line=dict(color="gray", dash="dash"),
                         annotation_text=f"resonance {f0:.1f} Hz", annotation_position="top")
        fr.update_xaxes(type="log", title="Frequency (Hz)")
        fr.update_yaxes(type="log", title="|Z| (Ω)")
        fr.update_layout(title="Impedance magnitude vs. frequency", showlegend=False, margin=dict(t=50))

        if abs(theta) < 0.5:
            story = "The load is **resistive** at this frequency: current is in phase with voltage."
        elif theta > 0:
            story = (
                f"The load is **inductive** (X > 0): current **lags** voltage by {theta:.1f}°. "
                "Raise the frequency and the inductor's reactance ωL grows, so the lag grows."
            )
        else:
            story = (
                f"The load is **capacitive** (X < 0): current **leads** voltage by {-theta:.1f}°. "
                "Raise the frequency and the capacitor's reactance 1/(ωC) shrinks."
            )
        if kind == "Series RLC":
            story += (
                " For the series RLC, the inductive and capacitive reactances cancel at resonance, where |Z| = R "
                "and the current peaks."
            )
        return mo.vstack(
            [
                mo.hstack([element, f_hz], justify="start", gap=2),
                mo.hstack([r_ohm, l_mh, c_uf], justify="start", wrap=True),
                mo.hstack([show_chart(pd_fig), show_chart(fr, 360)], widths=[0.45, 0.55]),
                stat_row(
                    [
                        (fmt_rect(Z, 2), "Z = R + jX (Ω)"),
                        (fmt(Z, 2), "Z polar (Ω)"),
                        (fmt(I, 2), "I (A RMS)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**reactance** $X$: imaginary part of $Z$ &ensp;|&ensp; $X_L = \omega L$, "
                    r"$X_C = 1/(\omega C)$ &ensp;|&ensp; $\omega = 2\pi f$ rad/s &ensp;|&ensp; "
                    r"**resonance**: $\omega_0 = 1/\sqrt{LC}$"
                ),
            ]
        )

    impedance_view(element.value, r_ohm.value, l_mh.value, c_uf.value, f_hz.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Admittance: $Y = G + jB$

    Admittance is the reciprocal of impedance, in siemens: $Y = 1/Z = G + jB$. Multiplying top and bottom
    by the conjugate:

    $$Y = \frac{1}{R + jX} = \frac{R - jX}{R^2 + X^2}
    \quad\Longrightarrow\quad
    G = \frac{R}{R^2 + X^2}, \qquad B = \frac{-X}{R^2 + X^2}.$$

    Things to internalize:

    - $G$ is **not** $1/R$ and $B$ is **not** $-1/X$ unless the other part is zero. Each depends on both $R$ and $X$.
    - For a **series** inductive branch ($X > 0$) the susceptance $B$ is **negative**. A **shunt** capacitor has
      positive susceptance $B = \omega C$. Both signs appear when a Y-bus is stamped: series branches contribute negative $B$, shunt capacitors positive.
    - A transmission line's shunt charging susceptance $b$ comes from its capacitance (week 5). It is an
      **independent parameter**, not derived from the series $x$.
    - A shunt element with susceptance $B$ at voltage $V$ supplies reactive power $Q = B V^2$. That is why a
      capacitor bank's output falls with the square of voltage, just when you need it most.

    Transmission lines have $X/R$ ratios of roughly 5 to 15. Move the slider and watch $B$ approach $-1/X$
    and $G$ shrink toward zero. That limit is the first step of the DC power flow derivation.
    """)
    return


@app.cell
def _():
    xr_ratio = mo.ui.slider(
        steps=[0.25, 0.5, 1, 2, 3, 5, 8, 10, 12, 15, 20, 30],
        value=10,
        label="X/R ratio",
        show_value=True,
    )
    return (xr_ratio,)


@app.cell(hide_code=True)
def _(xr_ratio):
    def admittance_view(ratio: float) -> mo.Html:
        """G and B of a series branch against its X/R ratio, with X fixed at 0.1 pu.

        Args:
            ratio: The X/R ratio to mark on the curves.

        Returns:
            The view.
        """
        X = 0.1  # per unit, held fixed
        ratios = np.logspace(np.log10(0.25), np.log10(30), 200)
        R = X / ratios
        G = R / (R**2 + X**2)
        B = -X / (R**2 + X**2)
        r_now = X / ratio
        g_now = r_now / (r_now**2 + X**2)
        b_now = -X / (r_now**2 + X**2)
        err = 100 * (b_now - (-1 / X)) / (-1 / X)

        fig = go.Figure()
        fig.add_scatter(x=ratios, y=G, name="G (conductance)", line=dict(color=PALETTE[0], width=2.5))
        fig.add_scatter(x=ratios, y=-B, name="−B (magnitude of susceptance)", line=dict(color=PALETTE[1], width=2.5))
        fig.add_hline(y=1 / X, line=dict(color="gray", dash="dash"), annotation_text="1/X (DC power flow value)")
        fig.add_scatter(x=[ratio, ratio], y=[g_now, -b_now], mode="markers",
                        marker=dict(size=12, color="black"), showlegend=False)
        fig.add_vrect(x0=5, x1=15, fillcolor=PALETTE[2], opacity=0.08, line_width=0,
                      annotation_text="typical HV lines", annotation_position="top left")
        fig.update_xaxes(type="log", title="X/R")
        fig.update_yaxes(title="per unit (X = 0.1 pu fixed)")
        return mo.vstack(
            [
                xr_ratio,
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{r_now:.4f}", "R (pu)"),
                        (f"{g_now:.3f}", "G (pu)"),
                        (f"{b_now:.3f}", "B (pu)"),
                        (f"{err:+.1f}%", "B vs. −1/X"),
                    ]
                ),
                mo.md(
                    f"At X/R = {ratio}, using $B \\approx -1/X$ is off by {abs(err):.1f}% and $G$ is "
                    f"{100 * g_now / abs(b_now):.0f}% of $|B|$. "
                    + (
                        "Close enough that DC power flow ignores R entirely."
                        if ratio >= 5
                        else "Here R matters and the DC approximation would be poor (think distribution feeders)."
                    )
                ),
                terms(
                    r"**conductance** $G$ and **susceptance** $B$: real and imaginary parts of $Y$, in siemens or "
                    r"per unit &ensp;|&ensp; **pu**: per unit, a normalized value (week 4)"
                ),
            ]
        )

    admittance_view(xr_ratio.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. AC nodal analysis: your first Y-bus

    Replace each conductance with a complex admittance and section A carries over unchanged:
    $\mathbf{Y}\,\tilde{\mathbf{V}} = \tilde{\mathbf{I}}$. The stamping rule is identical:
    a branch with series admittance $y$ between buses $k$ and $m$ adds $+y$ to $Y_{kk}$ and $Y_{mm}$, and
    $-y$ to $Y_{km}$ and $Y_{mk}$; a shunt element at bus $k$ adds to $Y_{kk}$ only.

    The three-bus network below uses per-unit values. A generator at bus 1 is modeled as an internal EMF
    $E = 1.05\angle 0°$ behind a reactance $j0.25$, converted to its Norton equivalent (current source
    $E/Z$ in parallel with admittance $1/Z$). Loads at buses 2 and 3 are fixed impedances. Real power flow
    problems specify loads in MW and Mvar instead, which makes the equations nonlinear (week 7), but the
    matrix is the same.

    Turn on the shunt capacitor at bus 3 and watch the voltage profile.
    """)
    return


@app.cell
def _():
    three_bus_lines = pl.DataFrame(
        {
            "from_bus": [0, 1, 0],
            "to_bus": [1, 2, 2],
            "r": [0.02, 0.03, 0.02],
            "x": [0.10, 0.15, 0.12],
            "b": [0.0, 0.0, 0.0],
        }
    )
    E_gen, Z_gen = polar(1.05, 0.0), 0.25j
    # Constant-impedance loads, as admittances: Y = conj(S) / |V|^2 at nominal voltage.
    Y_load = np.array([0.0, 0.5 - 0.2j, 0.8 - 0.5j])
    three_bus_lines
    return E_gen, Y_load, Z_gen, three_bus_lines


@app.cell
def _():
    cap_on = mo.ui.switch(label="Shunt capacitor at bus 3", value=False)
    cap_b = mo.ui.slider(0.0, 1.0, step=0.05, value=0.4, label="Capacitor susceptance B (pu)", show_value=True)
    return cap_b, cap_on


@app.cell(hide_code=True)
def _(E_gen, Y_load, Z_gen, cap_b, cap_on, three_bus_lines):
    def solve_three_bus(b_cap: float) -> tuple[np.ndarray, np.ndarray]:
        """Solve the three-bus AC nodal equations with a shunt capacitor at bus 3.

        Args:
            b_cap: Capacitor susceptance in per unit (0 for no capacitor).

        Returns:
            The Y-bus and the complex bus voltages, both in per unit.
        """
        shunt = Y_load.copy()
        shunt[0] += 1 / Z_gen
        shunt[2] += 1j * b_cap
        Y = build_ybus(3, three_bus_lines, shunt_y=shunt)
        I_inj = np.array([E_gen / Z_gen, 0, 0])
        return Y, np.linalg.solve(Y, I_inj)

    def ac_nodal_view(on: bool, b: float) -> mo.Html:
        """Bus voltage magnitudes of the three-bus system with and without the capacitor.

        Args:
            on: Whether the capacitor at bus 3 is in service.
            b: Capacitor susceptance in per unit.

        Returns:
            The view.
        """
        _, V0 = solve_three_bus(0.0)
        Y, V = solve_three_bus(b if on else 0.0)
        q_cap = (b if on else 0.0) * abs(V[2]) ** 2

        fig = go.Figure()
        buses = ["bus 1", "bus 2", "bus 3"]
        fig.add_bar(x=buses, y=np.abs(V0), name="no capacitor", marker_color="lightgray")
        fig.add_bar(x=buses, y=np.abs(V), name="current setting", marker_color=PALETTE[0],
                    text=[f"{x:.4f}" for x in np.abs(V)], textposition="outside")
        fig.add_hrect(y0=0.95, y1=1.05, fillcolor=PALETTE[2], opacity=0.08, line_width=0,
                      annotation_text="typical ±5% band", annotation_position="top left")
        fig.update_yaxes(title="|V| (pu)", range=[0.7, 1.12])
        fig.update_layout(barmode="group")

        ymat = pl.DataFrame(
            {"": buses} | {buses[c]: [fmt_rect(Y[r, c], 3) for r in range(3)] for c in range(3)}
        )
        return mo.vstack(
            [
                mo.hstack([cap_on, cap_b], justify="start", gap=2),
                mo.hstack(
                    [show_chart(fig, 360), mo.vstack([mo.md("**Y-bus (pu)**"), ymat])],
                    widths=[0.5, 0.5],
                ),
                stat_row(
                    [(fmt(V[k], 4), f"V{k + 1} (pu)") for k in range(3)]
                    + [(f"{q_cap:.3f}", "Capacitor Q = B|V|² (pu)")]
                ),
                mo.md(
                    "The capacitor injects reactive power, which raises nearby voltages, most of all at bus 3. "
                    f"Its output is {q_cap:.3f} pu rather than the nameplate {b if on else 0:.2f} pu because "
                    f"|V3| is {abs(V[2]):.3f}, not 1.0. Only $Y_{{33}}$ changed when you flipped the switch."
                    if on
                    else "The heavier, more inductive load at bus 3 has pulled its voltage well below 1 pu. "
                    "Turn on the capacitor."
                ),
                terms(
                    r"**Y-bus**: bus admittance matrix &ensp;|&ensp; **Norton equivalent**: a source "
                    r"$E$ behind $Z$ is the same as a current $E/Z$ in parallel with $1/Z$ &ensp;|&ensp; "
                    r"**shunt**: connected from a bus to ground"
                ),
            ]
        )

    ac_nodal_view(cap_on.value, cap_b.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Market connection: from $\mathbf{Y}$ to $\mathbf{B}$ to shift factors

    You already use the imaginary part of this matrix. Drop resistances (so $G = 0$, $B_{km} = -1/x_{km}$),
    drop shunts, and set all voltage magnitudes to 1 pu. The real-power part of
    $\mathbf{Y}\tilde{\mathbf{V}} = \tilde{\mathbf{I}}$ collapses to $\mathbf{P} = \mathbf{B}'\boldsymbol\theta$,
    where $\mathbf{B}'$ is built with exactly the stamping rule above using $1/x$ in place of $g$.
    Remove the slack row and column, invert, and multiply by branch susceptances: that is the PTDF matrix.
    Week 7 does this derivation carefully and checks the approximation against the full AC solution.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** $v(t) = 170\cos(377t - 30°)$ V. What is the RMS magnitude of its phasor, in volts?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("RMS magnitude (V)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, 170 / np.sqrt(2), unit="V", hint="RMS is peak divided by √2."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        r"""
    $|\tilde V| = 170/\sqrt 2 = 120.2$ V, and the phasor is $120.2\angle -30°$ V. The frequency
    $\omega = 377$ rad/s $= 2\pi \cdot 60$ is not part of the phasor; it is shared by every quantity in the circuit.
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
    **Exercise 2.** A coil has $R = 10\ \Omega$ and $L = 50$ mH, at 60 Hz. What is the impedance angle, in
    degrees? Does the current lead or lag the voltage? (Check your answer with the section C widget afterward.)
    """)
    return


@app.cell
def _():
    ex2 = answer_box("Impedance angle (degrees)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _x = 2 * np.pi * 60 * 0.05
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, np.degrees(np.arctan2(_x, 10)), unit="°", hint="X_L = ωL, angle = atan2(X, R)."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $X_L = \omega L = 2\pi(60)(0.05) = {_x:.2f}\ \Omega$, so $Z = 10 + j{_x:.2f}$ Ω and
    $\angle Z = \operatorname{{atan2}}({_x:.2f}, 10) = {np.degrees(np.arctan2(_x, 10)):.2f}°$.
    The angle is positive, so the load is inductive and the current **lags** (ELI).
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
    **Exercise 3.** A branch has $Z = 2 + j10\ \Omega$. Find its susceptance $B$ in siemens. Then compare
    with $-1/X$.
    """)
    return


@app.cell
def _():
    ex3 = answer_box("B (S)")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3):
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, -10 / 104, hint="B = −X / (R² + X²). Mind the sign."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        r"""
    $R^2 + X^2 = 4 + 100 = 104$. $G = 2/104 = 0.01923$ S and $B = -10/104 = -0.09615$ S.
    The shortcut $-1/X = -0.1$ S is off by 4%, because $X/R = 5$ is at the low end of the transmission range.
    In numpy: `1 / (2 + 10j)` gives `(0.01923-0.09615j)`.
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
    **Exercise 4.** In the section A circuit (without $R_{13}$), how many amperes flow from node 2 to ground
    through $R_{20}$? Use the solved voltages, or solve the matrix by hand.
    """)
    return


@app.cell
def _():
    ex4 = answer_box("Current through R20 (A)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4, stamp_conductance):
    _G = stamp_conductance(3, [(1, 2, 4.0), (2, 3, 2.0), (2, 0, 8.0), (3, 0, 4.0)])
    _v = np.linalg.solve(_G, [2.0, 0.0, 0.0])
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _v[1] / 8.0, unit="A", hint="I = v2 / R20."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Solving gives $v_2 = {_v[1]:.4f}$ V, so $i_{{20}} = v_2 / 8 = {_v[1] / 8:.4f}$ A. The rest,
    ${2 - _v[1] / 8:.4f}$ A, continues through $R_{{23}}$ and leaves through $R_{{30}}$
    ($v_3/4 = {_v[2] / 4:.4f}$ A). The two ground currents sum to the 2 A injected, as KCL requires.
    A shortcut without the matrix: $R_{{23}} + R_{{30}} = 6\ \Omega$ in parallel with $R_{{20}} = 8\ \Omega$
    is a current divider, giving $2 \cdot 6/14 = 0.857$ A.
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
    **Exercise 5 (concept).** A new line is built between buses 4 and 9 of a 100-bus system. How many entries
    of the 100 × 100 Y-bus change? If the line has shunt charging, does that change the count?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    Four: $Y_{44}$, $Y_{99}$, $Y_{49}$ and $Y_{94}$. Shunt charging adds $jb/2$ to the two diagonal entries
    only, so the count stays at four. This locality is why an outage changes the Y-bus (and the PTDFs)
    through a low-rank update, which is what makes LODFs cheap to compute.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: write your own Y-bus builder

    Complete `my_build_ybus` below. It receives the number of buses and a polars DataFrame of branches with
    columns `from_bus`, `to_bus` (0-based), `r`, `x` (series impedance, pu) and `b` (**total** shunt
    charging susceptance, pu, split half at each end). Return the complex `n × n` Y-bus.

    The check compares your matrix with the course reference on a four-bus test network with line charging.
    """)
    return


@app.cell
def _():
    def my_build_ybus(n_bus: int, branches: pl.DataFrame) -> np.ndarray | None:
        """Bus admittance matrix from a branch table.

        Args:
            n_bus: Number of buses.
            branches: Table with columns from_bus, to_bus (0-based), r, x and b (total charging), in per unit.

        Returns:
            The n_bus x n_bus complex Y-bus, or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: loop over branches.iter_rows(named=True); compute y = 1 / (r + 1j * x);
        # stamp +y on both diagonals, -y on both off-diagonals, then add 1j * b / 2 to both diagonals.
        return None

    return (my_build_ybus,)


@app.cell(hide_code=True)
def _(my_build_ybus):
    checkpoint_branches = pl.DataFrame(
        {
            "from_bus": [0, 0, 1, 1, 2],
            "to_bus": [1, 2, 2, 3, 3],
            "r": [0.01, 0.02, 0.015, 0.01, 0.025],
            "x": [0.08, 0.12, 0.10, 0.06, 0.15],
            "b": [0.10, 0.08, 0.06, 0.04, 0.12],
        }
    )
    _ref = build_ybus(4, checkpoint_branches)
    _yours = my_build_ybus(4, checkpoint_branches)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_build_ybus` above."), kind="neutral")
    else:
        _err = float(np.max(np.abs(np.asarray(_yours) - _ref)))
        _out = mo.callout(
            mo.md(
                f"**Pass.** Your Y-bus matches the reference (max abs difference {_err:.2e})."
                if _err < 1e-10
                else f"**Not yet.** Max abs difference is {_err:.3e}. Check the shunt split and off-diagonal signs."
            ),
            kind="success" if _err < 1e-10 else "danger",
        )
    mo.vstack([checkpoint_branches, _out])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_build_ybus(n_bus, branches):
        Y = np.zeros((n_bus, n_bus), dtype=complex)
        for br in branches.iter_rows(named=True):
            k, m = br["from_bus"], br["to_bus"]
            y = 1 / (br["r"] + 1j * br["x"])
            Y[k, k] += y + 1j * br["b"] / 2
            Y[m, m] += y + 1j * br["b"] / 2
            Y[k, m] -= y
            Y[m, k] -= y
        return Y
    ```
    Self-check: with no shunt charging, every row of Y sums to zero. With charging, row $k$ sums to
    $j\sum b/2$ over the lines touching bus $k$.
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
    | Schaum's Electric Circuits (Nahvi & Edminister) | Analysis methods (node-voltage method, matrix form); sinusoidal steady-state analysis; phasors, impedance and admittance |
    | Schaum's Differential Equations (Bronson & Costa) | Complex numbers and Euler's formula (appendix-level review), useful before week 11 |
    | Mohan, *Electric Power Systems: A First Course* | Fundamental concepts: phasor representation, impedance |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Fundamentals: phasors, instantaneous power; network equations (nodal analysis, bus admittance matrix) |
    | Optional: Schaum's Trigonometry | Radian measure, unit circle, polar form of complex numbers |

    **Next week:** complex power $S = \tilde V \tilde I^*$, the power triangle, and power factor correction.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                "circuits",
                4,
                "Sections 4.3 (matrices and determinants) and 4.4 (node voltage method): 4 solved problems. "
                "Write each as G v = i before solving, and check with np.linalg.solve",
                "Section A, exercise 4",
            ),
            (
                "basic_circuits",
                4,
                "Nodal analysis section: 3 problems with three or more nodes, including one with a resistor "
                "that is not grounded",
                "Section A stamping rule",
            ),
            (
                "circuits",
                6,
                "Sections 6.3 (sinusoidal functions), 6.4 (time shift and phase shift) and 6.6 (RMS values): "
                "3 solved problems",
                "Section B, exercise 1",
            ),
            (
                "circuits",
                9,
                "Sections 9.2 to 9.4 (element responses, phasors, impedance and admittance): 6 solved problems, "
                "including at least 2 that ask for G and B",
                "Sections C and D, exercises 2 and 3",
            ),
            (
                "circuits",
                9,
                "Section 9.7 (node voltage method): 2 solved problems, solved as Y V = I",
                "Section E and the checkpoint",
            ),
            (
                "basic_circuits",
                11,
                "If the polar-form arithmetic in section B felt slow: 6 problems converting between rectangular "
                "and polar form and multiplying and dividing phasors",
                "Section B",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
