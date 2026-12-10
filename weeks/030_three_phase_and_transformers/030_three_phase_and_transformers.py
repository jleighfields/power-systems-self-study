import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 3: Balanced three-phase and ideal transformers")

with app.setup:
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots

    from powersys.phasor import abc_to_012, fmt, fmt_rect, polar
    from powersys.plotting import PALETTE, phasor_diagram
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 3: Balanced three-phase circuits and ideal transformers

    **Phase 1, Circuits.** Time budget: 5 to 6 hours.

    Every bulk power system is three-phase. Three sinusoidal voltages of equal size, 120° apart, deliver
    constant total power with less conductor than three separate single-phase circuits. When the three
    phases are balanced, the whole system can be solved one phase at a time, which is why one-line diagrams,
    power flow, PyPSA and market models all work with a single "per-phase equivalent". This week builds that
    reduction and then adds the ideal transformer, the device that lets one network run at many voltage levels.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises at the end. Each exercise has an answer box that checks your number
    and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Balanced abc set, phase sequence, $V_\text{LL} = \sqrt3 V_\text{LN}\angle 30°$ | Voltage ratings on every one-line diagram |
    | B | Wye and delta connections; line and phase quantities | Load and transformer connections |
    | C | Constant instantaneous power | Why generators and motors are three-phase |
    | D | Neutral current and unbalance | Symmetrical components and faults (week 10) |
    | E | Per-phase equivalent, $Z_Y = Z_\Delta/3$, $P = \sqrt3 V_\text{LL} I_L\cos\theta$ | Per unit (week 4), power flow (weeks 7 and 8) |
    | F | Mutual inductance, ideal transformer, impedance referral $a^2 Z$ | Per unit, transformer models (weeks 4 and 9), PyPSA clustering |
    | G | Wye-delta 30° phase shift | Transformer models in the Y-bus (week 9) |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. The balanced abc set and phase sequence

    A **balanced** three-phase set has three phasors of equal magnitude, 120° apart. With phase $a$ as the
    reference and **positive (abc) sequence**:

    $$\tilde V_{an} = V\angle 0°, \qquad \tilde V_{bn} = V\angle{-120°}, \qquad \tilde V_{cn} = V\angle{+120°}.$$

    **Phase sequence** is the order in which the phases reach their positive peaks: $a$, then $b$, then $c$.
    Swapping any two wires reverses it (acb, negative sequence), which reverses the rotation of a three-phase
    motor. The three phasors sum to zero, and so do the three instantaneous voltages at every instant.

    **Line-to-line voltages** are differences of phase voltages: $\tilde V_{ab} = \tilde V_{an} - \tilde V_{bn}$.
    For a balanced abc set,

    $$\tilde V_{ab} = \sqrt3\,\tilde V_{an}\angle 30°,$$

    so the line-to-line voltage is $\sqrt3$ times larger and leads by 30°.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(
        f"""
    **Voltage ratings of three-phase equipment and buses are line-to-line** unless stated otherwise. A "480 V"
    system has 480 V between lines and {480 / np.sqrt(3):.1f} V from line to neutral; a 230 kV bus has
    {230 / np.sqrt(3):.1f} kV from each phase to ground.

    The view rotates the set with time. Turn on the line-to-line voltages to see the √3 and the 30°.
    """
    )
    return


@app.cell
def _():
    def add_phasor_arrow(fig: go.Figure, tip: complex, color: str, tail: complex = 0j, width: float = 3.0) -> None:
        """Draw one arrow from tail to tip in the first subplot of a figure.

        Args:
            fig: Figure to draw into (modified in place).
            tip: Arrow head position.
            color: Arrow color.
            tail: Arrow tail position.
            width: Arrow line width in pixels.
        """
        fig.add_annotation(
            x=tip.real, y=tip.imag, ax=tail.real, ay=tail.imag, xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowwidth=width, arrowcolor=color, text="",
        )

    return (add_phasor_arrow,)


@app.cell
def _():
    abc_wt = mo.ui.slider(0, 360, step=5, value=0, label="ωt (degrees)", show_value=True)
    abc_ll = mo.ui.switch(label="Show line-to-line voltages", value=False)
    abc_seq = mo.ui.dropdown(["abc (positive)", "acb (negative)"], value="abc (positive)", label="Phase sequence")
    return abc_ll, abc_seq, abc_wt


@app.cell(hide_code=True)
def _(abc_ll, abc_seq, abc_wt, add_phasor_arrow):
    def three_phase_view(wt: float, show_ll: bool, seq: str) -> mo.Html:
        """Rotating three-phase phasors and their waveforms, with optional line-to-line voltages.

        Args:
            wt: Rotation angle ωt in degrees.
            show_ll: Whether to draw the line-to-line voltages.
            seq: "abc (positive)" or "acb (negative)".

        Returns:
            The rendered view.
        """
        v_ln = 480 / np.sqrt(3)
        shift = -120 if seq.startswith("abc") else 120
        angles = {"a": 0.0, "b": float(shift), "c": float(-shift)}
        phase = {k: polar(v_ln, ang) for k, ang in angles.items()}
        rot = polar(1.0, wt)
        ll = {"ab": phase["a"] - phase["b"], "bc": phase["b"] - phase["c"], "ca": phase["c"] - phase["a"]}
        colors = {"a": PALETTE[0], "b": PALETTE[1], "c": PALETTE[2], "ab": PALETTE[5], "bc": PALETTE[4], "ca": PALETTE[3]}

        fig = make_subplots(
            1, 2, column_widths=[0.42, 0.58],
            subplot_titles=("Phasors at ωt (RMS volts)", "Instantaneous voltages"),
        )
        lim = 520 if show_ll else 330
        tips = [phase[k] * rot for k in "abc"]
        fig.add_scatter(
            x=[t.real for t in tips + tips[:1]], y=[t.imag for t in tips + tips[:1]], mode="lines",
            line=dict(color="lightgray", dash="dot"), showlegend=False, hoverinfo="skip", row=1, col=1,
        )
        for k in "abc":
            z = phase[k] * rot
            add_phasor_arrow(fig, z, colors[k])
            fig.add_scatter(
                x=[z.real], y=[z.imag], mode="text", text=[f"V{k}n"], textposition="top center",
                textfont=dict(color=colors[k], size=14), showlegend=False, row=1, col=1,
            )
        if show_ll:
            for k, z0 in ll.items():
                z = z0 * rot
                add_phasor_arrow(fig, z, colors[k], width=2)
                fig.add_scatter(
                    x=[z.real], y=[z.imag], mode="text", text=[f"V{k}"], textposition="bottom center",
                    textfont=dict(color=colors[k], size=13), showlegend=False, row=1, col=1,
                )
        fig.update_xaxes(range=[-lim, lim], title="Real", row=1, col=1)
        fig.update_yaxes(range=[-lim, lim], title="Imag", scaleanchor="x", scaleratio=1, row=1, col=1)

        t = np.linspace(0, 360, 361)
        waves = {k: np.sqrt(2) * np.abs(phase[k]) * np.cos(np.deg2rad(t + angles[k])) for k in "abc"}
        for k in "abc":
            fig.add_scatter(
                x=t, y=waves[k], name=f"v{k}n(t)", line=dict(color=colors[k], width=2.5), row=1, col=2,
            )
        if show_ll:
            ab_ang = np.angle(ll["ab"], deg=True)
            fig.add_scatter(
                x=t, y=np.sqrt(2) * abs(ll["ab"]) * np.cos(np.deg2rad(t + ab_ang)), name="vab(t)",
                line=dict(color=colors["ab"], width=2, dash="dash"), row=1, col=2,
            )
        total = sum(waves.values())
        fig.add_scatter(
            x=t, y=total, name="va + vb + vc", line=dict(color="black", width=1.5, dash="dot"), row=1, col=2,
        )
        fig.add_vline(x=wt, line=dict(color="gray", dash="dash"), row=1, col=2)
        fig.update_xaxes(title="ωt (degrees)", range=[0, 360], dtick=60, row=1, col=2)
        fig.update_yaxes(title="volts", row=1, col=2)

        ratio = abs(ll["ab"]) / abs(phase["a"])
        lead = float(np.angle(ll["ab"] / phase["a"], deg=True))
        order = "a, b, c" if seq.startswith("abc") else "a, c, b"
        note = (
            f"In {seq.split()[0]} sequence the peaks arrive in the order {order}, 120° of ωt apart. "
            f"|Vab| / |Van| = {ratio:.4f} (that is √3) and Vab is {abs(lead):.0f}° "
            f"{'ahead of' if lead > 0 else 'behind'} Van. The three phase voltages sum to "
            f"{np.max(np.abs(total)):.1e} V at every instant (dotted black line)."
        )
        if not seq.startswith("abc"):
            note += " Reversing the sequence flips the sign of the 30° shift, a fact week 10 relies on."
        return mo.vstack(
            [
                mo.hstack([abc_wt, abc_ll, abc_seq], justify="start", gap=2, wrap=True),
                show_chart(fig, 420),
                stat_row(
                    [
                        (f"{abs(phase['a']):.1f} V", "|V_LN| (RMS)"),
                        (f"{abs(ll['ab']):.1f} V", "|V_LL| (RMS)"),
                        (f"{ratio:.4f}", "|V_LL| / |V_LN|"),
                        (f"{lead:+.0f}°", "∠Vab − ∠Van"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**line-to-neutral (phase) voltage** $V_\text{LN}$ &ensp;|&ensp; **line-to-line voltage** "
                    r"$V_\text{LL}$ &ensp;|&ensp; **phase sequence**: order of positive peaks &ensp;|&ensp; "
                    r"**balanced**: equal magnitudes, 120° apart"
                ),
            ]
        )

    three_phase_view(abc_wt.value, abc_ll.value, abc_seq.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Wye and delta connections

    Three loads (or windings, or source phases) can be connected two ways:

    - **Wye (Y, star):** one end of each element joins a common **neutral** point; the other ends go to
      lines $a$, $b$, $c$. Each element sees a line-to-neutral voltage and carries its line current.
    - **Delta ($\Delta$):** the elements form a triangle between pairs of lines. Each element sees a
      line-to-line voltage, and each line current is the difference of two element currents.

    For a balanced abc set:

    | Connection | Phase (element) voltage | Phase (element) current | Relation |
    |:---|:---|:---|:---|
    | Wye | $V_\text{LN}$ | $I_L$ | $V_\text{LL} = \sqrt3 V_\text{LN}\angle 30°$, $I_\text{phase} = I_L$ |
    | Delta | $V_\text{LL}$ | $I_\Delta$ | $I_L = \sqrt3 I_\Delta\angle{-30°}$, $V_\text{phase} = V_\text{LL}$ |

    The code below checks the delta current relation on a 480 V delta load: KCL at line $a$ gives
    $\tilde I_a = \tilde I_{ab} - \tilde I_{ca}$.
    """)
    return


@app.cell
def _():
    # 480 V abc system with V_an as the reference, delta load Z = 30 ∠ 25° ohm per phase.
    V_an_b = polar(480 / np.sqrt(3), 0.0)
    V_bn_b, V_cn_b = V_an_b * polar(1, -120), V_an_b * polar(1, 120)
    Z_delta_b = polar(30.0, 25.0)
    I_ab_b = (V_an_b - V_bn_b) / Z_delta_b
    I_ca_b = (V_cn_b - V_an_b) / Z_delta_b
    I_a_b = I_ab_b - I_ca_b
    pl.DataFrame(
        {
            "quantity": ["V_ab", "I_ab (in the delta element)", "I_ca", "I_a = I_ab − I_ca (line)", "I_a / I_ab"],
            "value": [fmt(V_an_b - V_bn_b, 2, "V"), fmt(I_ab_b, 3, "A"), fmt(I_ca_b, 3, "A"), fmt(I_a_b, 3, "A"),
                      fmt(I_a_b / I_ab_b, 4)],
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The last row is $\sqrt3\angle{-30°}$: the line current is $\sqrt3$ times the delta element current and
    lags it by 30°.

    ## C. Instantaneous three-phase power is constant

    Week 2 showed that single-phase power pulses at twice line frequency between $0$ and $2P$ (for a resistive
    load). Each phase of a balanced three-phase load does the same, but the three pulses are 120° apart
    in time at $2\omega$, which is 240° of their own cycle, and they cancel:

    $$p_a + p_b + p_c = 3|V_\text{LN}||I_L|\cos\theta + |V_\text{LN}||I_L|\left[\cos(2\omega t - \theta)
    + \cos(2\omega t - 240° - \theta) + \cos(2\omega t + 240° - \theta)\right] = 3|V_\text{LN}||I_L|\cos\theta .$$

    A generator delivering constant electrical power sees constant torque on its shaft, and a three-phase
    motor produces smooth torque. A single-phase machine of the same rating sees torque pulsing at 120 Hz.
    Unbalance brings the pulsation back. Use the slider to make phase $a$ heavier or lighter than the others.
    """)
    return


@app.cell
def _():
    pw_theta = mo.ui.slider(-60, 60, step=5, value=30, label="Power factor angle θ (deg)", show_value=True)
    pw_unbal = mo.ui.slider(-50, 50, step=5, value=0, label="Phase a current change (%)", show_value=True)
    return pw_theta, pw_unbal


@app.cell(hide_code=True)
def _(pw_theta, pw_unbal):
    def power_sum_view(theta_deg: float, unbal_pct: float) -> mo.Html:
        """Plot per-phase and total instantaneous power for a wye load.

        Args:
            theta_deg: Power factor angle in degrees, positive when current lags.
            unbal_pct: Percentage change of phase a current magnitude relative to b and c.

        Returns:
            The rendered view.
        """
        V, I = 277.0, 50.0
        wt = np.linspace(0, 2 * np.pi, 721)
        offsets = {"a": 0.0, "b": -2 * np.pi / 3, "c": 2 * np.pi / 3}
        scale = {"a": 1 + unbal_pct / 100, "b": 1.0, "c": 1.0}
        th = np.deg2rad(theta_deg)
        p = {
            k: (np.sqrt(2) * V * np.cos(wt + offsets[k])) * (np.sqrt(2) * I * scale[k] * np.cos(wt + offsets[k] - th))
            for k in "abc"
        }
        total = p["a"] + p["b"] + p["c"]
        deg = np.degrees(wt)
        fig = go.Figure()
        for k, color in zip("abc", PALETTE[:3], strict=True):
            fig.add_scatter(x=deg, y=p[k] / 1e3, name=f"p{k}(t)", line=dict(color=color, width=2))
        fig.add_scatter(x=deg, y=total / 1e3, name="pa + pb + pc", line=dict(color="black", width=3.5))
        fig.update_xaxes(title="ωt (degrees)", range=[0, 360], dtick=60)
        fig.update_yaxes(title="kW", range=[-12, 52])

        ripple = float(total.max() - total.min())
        single_ripple = float(p["b"].max() - p["b"].min())
        p_avg = float(np.mean(total[:-1]))
        if unbal_pct == 0:
            note = (
                f"Balanced: the total is flat at {p_avg / 1e3:.2f} kW = 3·|V_LN|·|I|·cos θ "
                f"(ripple {ripple:.1e} W), while each phase alone swings by {single_ripple / 1e3:.1f} kW."
            )
        else:
            note = (
                f"Phase a carries {100 + unbal_pct:.0f}% of the current in b and c. The total now ripples by "
                f"{ripple / 1e3:.2f} kW peak to peak at 2ω around {p_avg / 1e3:.2f} kW. A generator feeding this "
                "load sees a pulsating torque, one reason utilities limit load unbalance."
            )
        return mo.vstack(
            [
                mo.hstack([pw_theta, pw_unbal], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{p_avg / 1e3:.2f} kW", "average total P"),
                        (f"{ripple / 1e3:.3f} kW", "total ripple (peak to peak)"),
                        (f"{single_ripple / 1e3:.2f} kW", "one phase's ripple (phase b)"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**instantaneous power** $p(t) = v(t)i(t)$ &ensp;|&ensp; **ripple**: peak-to-peak variation "
                    r"&ensp;|&ensp; **unbalance**: unequal phase magnitudes or spacing"
                ),
            ]
        )

    power_sum_view(pw_theta.value, pw_unbal.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Neutral current and unbalance

    In a wye load with a neutral wire, KCL at the neutral point gives
    $\tilde I_n = \tilde I_a + \tilde I_b + \tilde I_c$. For a balanced set the three currents close into a
    triangle when drawn head to tail, so $\tilde I_n = 0$. This is why transmission circuits carry three
    conductors and no neutral current in normal operation, and why the per-phase equivalent can draw a
    neutral that carries nothing.

    Unbalance breaks the triangle. Week 10 decomposes any unbalanced set into three balanced ones, the
    **symmetrical components**: positive sequence (abc), negative sequence (acb), and zero sequence (three
    equal phasors in phase). Only the zero-sequence part flows in the neutral: $\tilde I_n = 3\tilde I_0$.
    The bar chart previews that decomposition using `powersys.phasor.abc_to_012`.
    """)
    return


@app.cell
def _():
    nb_ib = mo.ui.slider(40, 160, step=5, value=100, label="|Ib| (% of |Ia|)", show_value=True)
    nb_ic = mo.ui.slider(40, 160, step=5, value=70, label="|Ic| (% of |Ia|)", show_value=True)
    nb_shift = mo.ui.slider(-30, 30, step=5, value=0, label="Extra angle on Ic (deg)", show_value=True)
    return nb_ib, nb_ic, nb_shift


@app.cell(hide_code=True)
def _(nb_ib, nb_ic, nb_shift):
    def neutral_view(ib_pct: float, ic_pct: float, ic_shift: float) -> mo.Html:
        """Draw the phase currents head to tail, the neutral current, and the sequence components.

        Args:
            ib_pct: Magnitude of Ib as a percentage of Ia.
            ic_pct: Magnitude of Ic as a percentage of Ia.
            ic_shift: Extra angle added to Ic in degrees.

        Returns:
            The rendered view.
        """
        I_mag, theta = 100.0, 30.0
        Ia = polar(I_mag, -theta)
        Ib = polar(I_mag * ib_pct / 100, -120 - theta)
        Ic = polar(I_mag * ic_pct / 100, 120 - theta + ic_shift)
        In = Ia + Ib + Ic
        seq = abc_to_012([Ia, Ib, Ic])
        lim = 230
        fig = phasor_diagram(
            {"Ia": Ia, "Ib": Ib, "Ic": Ic}, chain=True, limit=lim, size=400,
            title="Ia, Ib, Ic head to tail; black = In",
        )
        if abs(In) > 1e-6:
            phasor_diagram({"In = Ia + Ib + Ic": In}, colors=["black"], limit=lim, size=400, fig=fig)
            fig.update_layout(title="Ia, Ib, Ic head to tail; black = In")

        bars = go.Figure(
            go.Bar(
                x=["zero I0", "positive I1", "negative I2"], y=np.abs(seq),
                marker_color=[PALETTE[6], PALETTE[0], PALETTE[1]],
                text=[f"{v:.1f} A" for v in np.abs(seq)], textposition="outside",
            )
        )
        bars.update_yaxes(title="A (RMS)", range=[0, 1.25 * max(np.abs(seq).max(), 1)])
        bars.update_layout(title="Symmetrical components (week 10 preview)", margin=dict(t=50))

        balanced = ib_pct == 100 and ic_pct == 100 and ic_shift == 0
        if balanced:
            note = (
                f"Balanced: the chain closes on itself and In = {abs(In):.1e} A. Only the positive-sequence "
                f"component is present ({abs(seq[1]):.1f} A, the phase current)."
            )
        else:
            note = (
                f"The chain no longer closes; the gap is In = {fmt(In, 1, 'A')}. It equals 3·I0 = "
                f"{fmt(3 * seq[0], 1, 'A')}. Negative sequence is {abs(seq[2]):.1f} A "
                f"({100 * abs(seq[2]) / abs(seq[1]):.1f}% of positive sequence); it does not flow in the neutral "
                "but heats rotating machines, which is why generator protection limits it."
            )
        return mo.vstack(
            [
                mo.hstack([nb_ib, nb_ic, nb_shift], justify="start", wrap=True),
                mo.hstack([show_chart(fig), show_chart(bars, 400)], widths=[0.5, 0.5]),
                stat_row(
                    [
                        (f"{abs(In):.2f} A", "|In|"),
                        (f"{abs(seq[0]):.2f} A", "|I0|"),
                        (f"{abs(seq[1]):.2f} A", "|I1|"),
                        (f"{abs(seq[2]):.2f} A", "|I2|"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**neutral current** $\tilde I_n$ &ensp;|&ensp; **symmetrical components**: zero, positive, "
                    r"negative sequence sets &ensp;|&ensp; $\tilde I_n = 3\tilde I_0$"
                ),
            ]
        )

    neutral_view(nb_ib.value, nb_ic.value, nb_shift.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. The per-phase equivalent

    In a balanced system every phase is a copy of phase $a$ rotated by $\pm120°$. So:

    1. Convert every delta element to an equivalent wye. For balanced impedances, $Z_Y = Z_\Delta / 3$.
       (A delta of impedances $Z_\Delta$ draws the same line currents as a wye of $Z_\Delta/3$.) Delta sources
       convert with $\tilde V_{an} = \tilde V_{ab} / (\sqrt3\angle 30°)$.
    2. Connect all neutrals with an ideal wire. It carries no current (section D), so adding it changes nothing.
    3. Solve the single-phase circuit for phase $a$ using line-to-neutral voltages.
    4. Get phases $b$ and $c$ by shifting by $-120°$ and $+120°$, and get totals by multiplying by three.

    Three-phase complex power:

    $$S_{3\phi} = 3\,\tilde V_{an}\tilde I_a^*, \qquad |S_{3\phi}| = \sqrt3\,|V_\text{LL}|\,|I_L|, \qquad
    P_{3\phi} = \sqrt3\,|V_\text{LL}|\,|I_L|\cos\theta .$$

    **Watch the angle.** $\theta$ is the angle between the **phase** voltage and **phase** current of the load
    (the impedance angle), not between $\tilde V_{ab}$ and $\tilde I_a$, which differ by an extra 30°. The
    $\sqrt3$ comes from $3 V_\text{LN} = \sqrt3 V_\text{LL}$, not from any angle.

    This per-phase reduction is what a one-line diagram is. PyPSA and pandapower store three-phase ratings and
    line-to-line voltages, but solve the per-phase (positive-sequence) network.

    The code below solves the section B delta load both ways.
    """)
    return


@app.cell
def _():
    V_LL_e = 480.0
    Z_delta_e = polar(30.0, 25.0)
    _V_an = polar(V_LL_e / np.sqrt(3), 0.0)
    _V_ab = _V_an * np.sqrt(3) * polar(1, 30)
    # Direct: element currents in the delta, then KCL for the line current.
    _I_ab = _V_ab / Z_delta_e
    _I_a_direct = _I_ab - _I_ab * polar(1, 120)  # I_ca is I_ab shifted by +120° in abc sequence
    _S_direct = 3 * _V_ab * np.conj(_I_ab)
    # Per-phase wye equivalent.
    _Z_Y = Z_delta_e / 3
    _I_a_wye = _V_an / _Z_Y
    _S_wye = 3 * _V_an * np.conj(_I_a_wye)
    _theta = np.angle(Z_delta_e)
    _P_formula = np.sqrt(3) * V_LL_e * abs(_I_a_wye) * np.cos(_theta)
    pl.DataFrame(
        {
            "method": ["direct delta (3 V_ab I_ab*)", "per-phase wye (3 V_an I_a*)", "√3 V_LL I_L cos θ"],
            "I_a (A)": [fmt(_I_a_direct, 3), fmt(_I_a_wye, 3), f"{abs(_I_a_wye):.3f}"],
            "S or P (kVA, kW)": [fmt_rect(_S_direct / 1e3, 3), fmt_rect(_S_wye / 1e3, 3), f"{_P_formula / 1e3:.3f}"],
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Mutual inductance and the ideal transformer

    Two coils that share magnetic flux are **coupled**. A changing current in one induces a voltage in the
    other through the **mutual inductance** $M$. In phasor form, with both currents entering the dotted
    terminals,

    $$\tilde V_1 = j\omega L_1\tilde I_1 + j\omega M\tilde I_2, \qquad
    \tilde V_2 = j\omega M\tilde I_1 + j\omega L_2\tilde I_2 .$$

    **Dot convention.** The dots mark terminals of the same instantaneous polarity. If one current enters a
    dot and the other leaves a dot, the $M$ terms change sign. The **coupling coefficient**
    $k = M/\sqrt{L_1 L_2}$ is between 0 and 1.

    **The ideal transformer** is the limit $k = 1$, no winding resistance, and $L_1, L_2 \to \infty$ with
    $L_1/L_2 = (N_1/N_2)^2$. With turns ratio $a = N_1/N_2$, current $\tilde I_1$ into the primary dot and
    $\tilde I_2$ out of the secondary dot:

    $$\frac{\tilde V_1}{\tilde V_2} = a, \qquad \frac{\tilde I_1}{\tilde I_2} = \frac1a, \qquad
    \tilde V_1\tilde I_1^* = \tilde V_2\tilde I_2^* .$$

    It changes voltage and current levels and passes complex power through unchanged. A load $Z_L$ on the
    secondary looks, from the primary, like

    $$Z_\text{in} = \frac{\tilde V_1}{\tilde I_1} = \frac{a\tilde V_2}{\tilde I_2/a} = a^2 Z_L .$$

    This is **impedance referral**: moving an impedance across a transformer multiplies it by the square of the
    turns ratio. Real transformers add series leakage impedance and a shunt magnetizing branch (week 9).

    The table checks the ideal limit numerically: a coupled-coil pair with $k = 1$, $a = 10$, and a
    $4 + j3\ \Omega$ load, for growing $L_1$. The last column is the relative distance from $a^2 Z_L$.
    """)
    return


@app.cell
def _():
    def coupled_coil_input(L1: float, a: float, z_load: complex, k: float = 1.0, f_hz: float = 60.0) -> complex:
        """Input impedance of two coupled coils with a load on the secondary.

        Secondary current leaves the dotted terminal into the load, so V2 = Z_L I2 and
        Z_in = jωL1 + (ωM)^2 / (Z_L + jωL2).

        Args:
            L1: Primary self-inductance in henries.
            a: Turns ratio N1/N2, so L2 = L1 / a^2.
            z_load: Load impedance on the secondary in ohms.
            k: Coupling coefficient.
            f_hz: Frequency in Hz.

        Returns:
            Impedance seen at the primary terminals in ohms.
        """
        w = 2 * np.pi * f_hz
        L2 = L1 / a**2
        M = k * np.sqrt(L1 * L2)
        return 1j * w * L1 + (w * M) ** 2 / (z_load + 1j * w * L2)

    _L1s = [0.1, 1.0, 10.0, 100.0, 1000.0]
    _a, _zl = 10.0, 4 + 3j
    _target = _a**2 * _zl
    _z = [coupled_coil_input(L, _a, _zl) for L in _L1s]
    mo.vstack(
        [
            mo.md(f"Target: $a^2 Z_L$ = {fmt_rect(_target, 1)} Ω."),
            pl.DataFrame(
                {
                    "L1 (H)": _L1s,
                    "Z_in (Ω)": [fmt_rect(z, 2) for z in _z],
                    "|Z_in − a²Z_L| / |a²Z_L|": [f"{abs(z - _target) / abs(_target):.2e}" for z in _z],
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Market connection.** PyPSA-Eur maps every line to a common voltage (380 kV) before clustering. A line at
    $V_\text{line}$ with impedance $Z$ is replaced by $Z\,(V_\text{cluster}/V_\text{line})^2$: the same
    $a^2$ rule, applied as if an ideal transformer sat at each end. The per-unit system (week 4) builds this
    into the normalization, so in per unit an ideal transformer disappears from the network altogether. That
    is why PyPSA can specify transformer `r` and `x` in per unit on `s_nom` with no turns ratio in sight.

    The view applies 2400 V to the primary and lets you choose the turns ratio and the secondary load.
    """)
    return


@app.cell
def _():
    tx_a = mo.ui.slider(1, 20, step=0.5, value=10, label="Turns ratio a = N1/N2", show_value=True)
    tx_r = mo.ui.slider(0.5, 10, step=0.5, value=4, label="Load R (Ω)", show_value=True)
    tx_x = mo.ui.slider(-5, 5, step=0.5, value=3, label="Load X (Ω)", show_value=True)
    return tx_a, tx_r, tx_x


@app.cell(hide_code=True)
def _(tx_a, tx_r, tx_x):
    def transformer_view(a: float, r: float, x: float) -> mo.Html:
        """Ideal transformer: voltages, currents and the load impedance referred to the primary.

        Args:
            a: Turns ratio N1/N2.
            r: Load resistance on the secondary in ohms.
            x: Load reactance on the secondary in ohms.

        Returns:
            The rendered view.
        """
        V1 = 2400.0 + 0j
        Z_L = complex(r, x)
        V2 = V1 / a
        I2 = V2 / Z_L
        I1 = I2 / a
        Z_in = a**2 * Z_L
        S1, S2 = V1 * np.conj(I1), V2 * np.conj(I2)

        fig = make_subplots(
            1, 3, column_widths=[0.5, 0.25, 0.25],
            subplot_titles=("|Z| seen from the primary = a²|Z_L|", "Voltage (V)", "Current (A)"),
        )
        a_grid = np.linspace(1, 20, 200)
        fig.add_scatter(
            x=a_grid, y=a_grid**2 * abs(Z_L), mode="lines", line=dict(color=PALETTE[0], width=2.5),
            showlegend=False, row=1, col=1,
        )
        fig.add_scatter(
            x=[a], y=[abs(Z_in)], mode="markers", marker=dict(color="black", size=12), showlegend=False, row=1, col=1,
        )
        fig.update_xaxes(title="a", row=1, col=1)
        fig.update_yaxes(title="Ω (log scale)", type="log", row=1, col=1)
        fig.add_bar(
            x=["primary", "secondary"], y=[abs(V1), abs(V2)], marker_color=[PALETTE[0], PALETTE[5]],
            text=[f"{abs(V1):.0f}", f"{abs(V2):.0f}"], textposition="outside", showlegend=False, row=1, col=2,
        )
        fig.add_bar(
            x=["primary", "secondary"], y=[abs(I1), abs(I2)], marker_color=[PALETTE[1], PALETTE[4]],
            text=[f"{abs(I1):.1f}", f"{abs(I2):.1f}"], textposition="outside", showlegend=False, row=1, col=3,
        )
        fig.update_yaxes(range=[0, 1.2 * abs(V1)], row=1, col=2)
        fig.update_yaxes(range=[0, 1.2 * abs(I2)], row=1, col=3)

        note = (
            f"With a = {a:g}, the secondary sits at {abs(V2):.1f} V and the load draws {abs(I2):.1f} A. The primary "
            f"carries only {abs(I1):.2f} A, because a {a:g}:1 step-down transformer trades voltage for current. "
            f"From the primary the {fmt_rect(Z_L, 1)} Ω load looks like {fmt_rect(Z_in, 1)} Ω: same angle "
            f"({np.angle(Z_L, deg=True):.1f}°), magnitude multiplied by a² = {a**2:g}. Complex power is the same on "
            f"both sides: {fmt_rect(S1 / 1e3, 2)} kVA versus {fmt_rect(S2 / 1e3, 2)} kVA."
        )
        return mo.vstack(
            [
                mo.hstack([tx_a, tx_r, tx_x], justify="start", wrap=True),
                show_chart(fig, 380),
                stat_row(
                    [
                        (fmt_rect(Z_in, 1), "Z_in = a² Z_L (Ω)"),
                        (fmt(V2, 1), "V2 (V)"),
                        (fmt(I1, 2), "I1 (A)"),
                        (fmt(I2, 2), "I2 (A)"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**turns ratio** $a = N_1/N_2$ &ensp;|&ensp; **referral**: $Z' = a^2 Z$ moving toward the "
                    r"higher-voltage side &ensp;|&ensp; **step-down**: $a > 1$, secondary voltage lower"
                ),
            ]
        )

    transformer_view(tx_a.value, tx_r.value, tx_x.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. The wye-delta 30° phase shift

    A three-phase transformer is three single-phase transformers (or one core with three legs). If one side is
    wired in wye and the other in delta, each delta winding sits across a **line-to-line** voltage while its
    partner wye winding produces a **line-to-neutral** voltage. Section A showed those differ by 30°, so the
    line voltages on the two sides are shifted by 30°, not only scaled.

    In North America the ANSI/IEEE labeling convention fixes the direction: for positive-sequence quantities
    the high-voltage side **leads** the low-voltage side by 30°, whichever side is the delta. A typical
    generator step-up transformer is delta on the generator side (13.8 kV) and grounded wye on the
    transmission side (230 kV). The code below follows one winding through the transformer.
    """)
    return


@app.cell
def _():
    _V_LL_lv, _V_LL_hv = 13.8e3, 230e3
    _Van_lv = polar(_V_LL_lv / np.sqrt(3), 0.0)
    _Vbn_lv = _Van_lv * polar(1, -120)
    # The delta winding on the LV side spans lines a and b; its wye partner on the HV side
    # produces V_AN. Turns ratio = (HV winding voltage) / (LV winding voltage).
    _n = (_V_LL_hv / np.sqrt(3)) / _V_LL_lv
    _VAN_hv = _n * (_Van_lv - _Vbn_lv)
    # The same wiring with a negative-sequence (acb) set.
    _Vbn_neg = _Van_lv * polar(1, 120)
    _VAN_neg = _n * (_Van_lv - _Vbn_neg)
    pl.DataFrame(
        {
            "sequence": ["positive (abc)", "negative (acb)"],
            "LV V_an (kV)": [fmt(_Van_lv / 1e3, 3), fmt(_Van_lv / 1e3, 3)],
            "HV V_AN (kV)": [fmt(_VAN_hv / 1e3, 3), fmt(_VAN_neg / 1e3, 3)],
            "HV angle − LV angle (deg)": [
                float(np.angle(_VAN_hv / _Van_lv, deg=True)),
                float(np.angle(_VAN_neg / _Van_lv, deg=True)),
            ],
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The positive-sequence HV voltage leads by 30° and the negative-sequence one lags by 30°. Three
    consequences show up later:

    - **Week 9:** a phase-shifting element enters the Y-bus as a complex turns ratio $a\angle 30°$, which makes
      the Y-bus non-symmetric. For balanced power flow the shift is often dropped, because a 30° rotation of
      every voltage on one side of every wye-delta transformer does not change any power flow.
    - **Week 10:** negative-sequence quantities shift the other way, and zero-sequence currents cannot pass a
      delta winding at all (they circulate inside it), which shapes ground-fault currents.
    - **Paralleling:** two transformers can only be paralleled if their phase shifts match.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** A distribution feeder is rated 13.8 kV. What is its line-to-neutral voltage in kV?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("V_LN (kV)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _v = 13.8 / np.sqrt(3)
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _v, unit="kV", hint="Three-phase ratings are line-to-line."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $V_\text{{LN}} = 13.8/\sqrt3 = {_v:.3f}$ kV. This is the voltage a single-phase transformer on the feeder
    connects across, line to neutral.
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
    **Exercise 2.** Each element of a balanced delta load carries 10 A. What is the line current magnitude?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("|I_L| (A)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _i = 10 * np.sqrt(3)
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _i, unit="A", hint="I_a = I_ab − I_ca, two phasors 120° apart."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $|\tilde I_L| = \sqrt3 \times 10 = {_i:.2f}$ A, lagging the element current $\tilde I_{{ab}}$ by 30° in abc
    sequence. In numpy: `abs(polar(10, 0) - polar(10, 120))` gives {abs(polar(10, 0) - polar(10, 120)):.2f}.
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
    **Exercise 3.** A three-phase motor draws 50 A from a 480 V (line-to-line) supply at 0.85 power factor
    lagging. What real power does it consume, in kW?
    """)
    return


@app.cell
def _():
    ex3 = answer_box("P (kW)")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3):
    _p = np.sqrt(3) * 480 * 50 * 0.85 / 1e3
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _p, unit="kW", hint="P = √3 V_LL I_L cos θ."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $P = \sqrt3 \times 480 \times 50 \times 0.85 = {_p * 1e3:.0f}$ W $= {_p:.2f}$ kW. Per phase:
    ${480 / np.sqrt(3):.1f} \times 50 \times 0.85 = {_p / 3:.2f}$ kW, times three. Using $3 V_\text{{LL}} I_L$ (forgetting that
    the phase voltage is $V_\text{{LL}}/\sqrt3$) would overstate the answer by a factor of $\sqrt3$.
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
    **Exercise 4.** A balanced delta load has $Z_\Delta = 12 + j9\ \Omega$ per phase on a 208 V (line-to-line)
    supply. Find the line current magnitude using the per-phase wye equivalent.
    """)
    return


@app.cell
def _():
    ex4 = answer_box("|I_L| (A)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4):
    _zy = (12 + 9j) / 3
    _i = (208 / np.sqrt(3)) / abs(_zy)
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _i, unit="A", hint="Z_Y = Z_Δ / 3 and use the line-to-neutral voltage."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $Z_Y = (12 + j9)/3 = {fmt_rect(_zy, 0)}\ \Omega$, $|Z_Y| = {abs(_zy):.0f}\ \Omega$.
    $V_\text{{LN}} = 208/\sqrt3 = {208 / np.sqrt(3):.2f}$ V, so $|I_L| = {208 / np.sqrt(3):.2f}/{abs(_zy):.0f} =
    {_i:.2f}$ A. Check through the delta: element current $208/15 = {208 / 15:.2f}$ A, times $\sqrt3$ is
    {208 / 15 * np.sqrt(3):.2f} A.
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
    **Exercise 5.** A 2400/240 V ideal transformer has a $2\ \Omega$ resistor on its 240 V side. What resistance
    does the 2400 V source see?
    """)
    return


@app.cell
def _():
    ex5 = answer_box("Referred resistance (Ω)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5):
    _a = 2400 / 240
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _a**2 * 2, unit="Ω", hint="Z' = a² Z with a = N1/N2."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $a = 2400/240 = {_a:.0f}$, so $Z' = {_a:.0f}^2 \times 2 = {_a**2 * 2:.0f}\ \Omega$. Check by power: the resistor
    draws $240^2/2 = {240**2 / 2 / 1e3:.1f}$ kW, and $2400^2/{_a**2 * 2:.0f} = {2400**2 / (_a**2 * 2) / 1e3:.1f}$ kW.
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
    **Exercise 6 (concept).** A substation has a 138/13.8 kV wye-wye transformer. A second transformer is to be
    added in parallel to share the load. The only spare unit available has the same ratings and impedance but
    is wired wye-delta. Can it be paralleled with the first? What happens if it is?
    """)
    return


@app.cell(hide_code=True)
def _():
    _dv = abs(polar(1.0, 30.0) - 1.0)
    _z_leak = 0.1  # pu per transformer; distribution substation transformers are commonly 0.05 to 0.12 pu
    mo.accordion(
        {
            "Solution": mo.md(
                rf"""
    No. Both units would see the same 138 kV voltages, but the wye-delta unit's 13.8 kV output is rotated 30°
    relative to the wye-wye unit's. Connecting the two outputs together places a voltage difference of
    $|1\angle 30° - 1\angle 0°| = 2\sin 15° = {_dv:.3f}$ pu across the two leakage impedances in series. With
    {_z_leak} pu each, the circulating current is ${_dv:.3f}/{2 * _z_leak:.1f} = {_dv / (2 * _z_leak):.1f}$ times
    rated current with no load connected, and protection would trip the units. Parallel transformers must
    match in voltage ratio, phase shift and phase sequence.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: a delta load through its per-phase equivalent

    A balanced, positive-sequence (abc) source with **4160 V line-to-line** feeds a balanced **delta** load of
    $Z_\Delta = 24 + j18\ \Omega$ per phase. Take $\tilde V_{an}$ as the reference at 0°.

    Complete `my_delta_load`. It returns a tuple `(I_a, S_total)`: the line current phasor in phase $a$ (A, as a
    complex number) and the total three-phase complex power absorbed by the load (VA, complex). Use the per-phase
    wye equivalent. The check compares with a reference computed directly from the delta currents, to a
    relative tolerance of $10^{-6}$.
    """)
    return


@app.cell
def _():
    def my_delta_load(v_ll: float, z_delta: complex) -> tuple[complex, complex] | None:
        """Line current and total complex power of a balanced delta load.

        Args:
            v_ll: Line-to-line RMS voltage in volts; V_an is the 0° reference.
            z_delta: Impedance of each delta element in ohms.

        Returns:
            (phase-a line current phasor in A, total three-phase complex power in VA),
            or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: Z_Y = z_delta / 3, V_an = v_ll / sqrt(3) at 0°, I_a = V_an / Z_Y, S = 3 V_an conj(I_a).
        return None

    return (my_delta_load,)


@app.cell(hide_code=True)
def _(my_delta_load):
    checkpoint_vll, checkpoint_zd = 4160.0, 24 + 18j
    # Reference straight from the delta, independent of the wye conversion.
    _V_an = polar(checkpoint_vll / np.sqrt(3), 0.0)
    _V_ab = _V_an - _V_an * polar(1, -120)
    _V_ca = _V_an * polar(1, 120) - _V_an
    _I_ab, _I_ca = _V_ab / checkpoint_zd, _V_ca / checkpoint_zd
    _ref_I = _I_ab - _I_ca
    _ref_S = 3 * _V_ab * np.conj(_I_ab)
    _yours = my_delta_load(checkpoint_vll, checkpoint_zd)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_delta_load` above."), kind="neutral")
    else:
        _I, _S = (complex(x) for x in _yours)
        _ok = abs(_I - _ref_I) <= 1e-6 * abs(_ref_I) and abs(_S - _ref_S) <= 1e-6 * abs(_ref_S)
        _out = mo.callout(
            mo.md(
                f"**Pass.** I_a = {fmt(_I, 3, 'A')} and S = {fmt_rect(_S / 1e3, 2)} kVA match the reference. "
                f"Power factor {np.cos(np.angle(_S)):.3f} lagging; √3·V_LL·|I_L| = "
                f"{np.sqrt(3) * checkpoint_vll * abs(_I) / 1e3:.2f} kVA equals |S|."
                if _ok
                else f"**Not yet.** You returned I_a = {fmt(_I, 3, 'A')} and S = {fmt_rect(_S / 1e3, 2)} kVA. "
                "Check Z_Y = Z_Δ/3, that you used the line-to-neutral voltage, and the conjugate in S."
            ),
            kind="success" if _ok else "danger",
        )
    mo.vstack(
        [
            pl.DataFrame({"V_LL (V)": [checkpoint_vll], "Z_delta (Ω)": [fmt_rect(checkpoint_zd, 1)]}),
            _out,
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _zy = (24 + 18j) / 3
    _van = 4160 / np.sqrt(3)
    _s = 3 * _van * np.conj(_van / _zy)
    mo.accordion(
        {
            "Reference solution": mo.md(
                rf"""
    ```python
    def my_delta_load(v_ll, z_delta):
        z_y = z_delta / 3
        v_an = v_ll / np.sqrt(3) + 0j
        i_a = v_an / z_y
        s_total = 3 * v_an * np.conj(i_a)
        return i_a, s_total
    ```
    $Z_Y$ = {fmt_rect(_zy, 0)} Ω ({fmt(_zy, 0)}), $V_\text{{LN}}$ = {_van:.1f} V, so $|I_a|$ = {_van / abs(_zy):.1f} A
    lagging by {np.angle(_zy, deg=True):.2f}°, and $S$ = {_s.real / 1e3:.0f} kW + j{_s.imag / 1e3:.0f} kvar.
    Self-check: $|S| = \sqrt3\,V_\text{{LL}}|I_L|$, and the angle of $S$ equals the angle of $Z_\Delta$.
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
    | Schaum's Electric Circuits (Nahvi & Edminister) | Polyphase circuits: balanced wye and delta, line and phase quantities, the single-line (per-phase) equivalent, three-phase power; mutual inductance and transformers: dot convention, coupled coils, the ideal transformer |
    | Schaum's Electric Power Systems (Nasar) | Basic concepts: three-phase circuits and power; transformers: equivalent circuits and three-phase connections |
    | Mohan, *Electric Power Systems: A First Course* | Fundamental concepts: three-phase circuits, per-phase analysis; transformers in power systems: ideal transformer, phase shift in wye-delta transformers |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Fundamentals: balanced three-phase circuits, power in balanced three-phase circuits; power transformers: the ideal transformer, three-phase transformer connections and phase shift |
    | Optional: Schaum's Electric Machines and Electromechanics | Transformers: ideal and practical models, three-phase connections |

    **Next week:** the per-unit system, base changes, and one-line diagrams.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'circuits',
                11,
                'Sections 11.4 to 11.9 (wye and delta systems, balanced delta load, Y-Δ equivalence, single-line equivalent): 6 solved problems',
                'Line vs phase quantities and the checkpoint',
            ),
            (
                'circuits',
                11,
                'Section 11.12 (three-phase power): 2 solved problems',
                'Constant three-phase power view',
            ),
            (
                'basic_circuits',
                17,
                'Balanced Y circuit, balanced Δ load and power sections: 4 problems',
                'Per-phase equivalent',
            ),
            (
                'circuits',
                14,
                'Sections 14.4 (dot rule), 14.8 (ideal transformer) and 14.10 (reflected impedance): 4 solved problems',
                'Ideal transformer view',
            ),
            (
                'basic_circuits',
                16,
                'Ideal transformer section: 3 problems with impedance referral',
                'Ideal transformer view',
            ),
            (
                'trig',
                9,
                'Optional: use the addition and subtraction formulas (sections 9.1 and 9.2) to show cos θ + cos(θ − 120°) + cos(θ + 120°) = 0',
                'Neutral current view',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
