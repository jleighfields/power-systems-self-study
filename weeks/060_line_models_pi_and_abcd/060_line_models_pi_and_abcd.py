import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 6: Line models, the pi model and ABCD parameters")

with app.setup:
    import logging

    import marimo as mo
    import numpy as np
    import pandapower as pp
    import pandas as pd  # only for PyPSA's busmap argument
    import plotly.graph_objects as go
    import polars as pl
    import pypsa
    from plotly.subplots import make_subplots

    from powersys.phasor import fmt, fmt_rect
    from powersys.plotting import PALETTE
    from powersys.powerflow import build_ybus, newton_raphson
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms

    logging.getLogger("pypsa").setLevel(logging.WARNING)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 6: Line models, the pi model and ABCD parameters

    **Phase 2, Power systems.** Time budget: 5 to 6 hours.

    Week 5 produced per-kilometer parameters $z = r + j\omega L$ and $y = j\omega C$. This week turns them into
    a model of a whole line between two buses. A network model (PyPSA, pandapower, MATPOWER, a market model)
    represents every line as a **lumped pi circuit**: one series impedance and two shunt admittances. That
    is exact only if the line is short or the lumped values are corrected for the distributed nature of the
    line. We derive the exact solution, quantify when the simple pi model is good enough, and use it to
    explain three operating facts: the Ferranti voltage rise on lightly loaded lines, surge impedance
    loading, and the power-angle curve behind both DC power flow and transient stability.

    **How to use this notebook.** Read a section, move the controls until the figure matches your intuition,
    then do the exercises. Each exercise has an answer box that checks your number and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Two-port ABCD form; short, nominal-pi and exact long-line models | Y-bus entries of a line (week 7) |
    | B | How long a line can be before nominal pi breaks down | Trusting network data |
    | C | Ferranti effect on an open-ended line | Voltage control, shunt reactors |
    | D | Surge impedance loading and the voltage profile under load | Line loadability |
    | E | Power-angle curve, voltage regulation | DC power flow (week 7), stability (week 14) |
    | F | pandapower check: its lines are nominal pi | Verifying tools |
    | G | PyPSA line units and network clustering | PyPSA-Eur models |
    """)
    return


@app.cell
def _():
    # 345 kV line with a two-conductor bundle, close to the week 5 checkpoint geometry.
    REF_LINE = {"kv": 345.0, "r_ohm_per_km": 0.044, "x_ohm_per_km": 0.368, "c_nf_per_km": 11.67, "f_hz": 60.0}
    z_km = REF_LINE["r_ohm_per_km"] + 1j * REF_LINE["x_ohm_per_km"]
    y_km = 1j * 2 * np.pi * REF_LINE["f_hz"] * REF_LINE["c_nf_per_km"] * 1e-9
    v_ln_kv = REF_LINE["kv"] / np.sqrt(3)  # sending-end phase voltage used throughout
    return REF_LINE, v_ln_kv, y_km, z_km


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. Two-port models of a line

    Any linear, passive circuit between a sending end (S) and a receiving end (R) can be written in
    **ABCD** (transmission) form, per phase:

    $$\begin{bmatrix} V_S \\ I_S \end{bmatrix} = \begin{bmatrix} A & B \\ C & D \end{bmatrix}
    \begin{bmatrix} V_R \\ I_R \end{bmatrix}, \qquad AD - BC = 1 .$$

    $A$ and $D$ are dimensionless, $B$ is in ohms and $C$ in siemens. The determinant is 1 for any
    reciprocal network, and $A = D$ for a symmetric one. Cascading two sections multiplies their
    matrices, which is how a long line is built from many short pieces.

    | Model | When (60 Hz overhead) | Circuit | $A = D$ | $B$ | $C$ |
    |:---|:---|:---|:---|:---|:---|
    | Short | up to about 80 km | series $Z = z\ell$ | $1$ | $Z$ | $0$ |
    | Medium (nominal pi) | about 80 to 250 km | $Z$ with $Y/2$ at each end, $Y = y\ell$ | $1 + \tfrac{ZY}{2}$ | $Z$ | $Y\left(1 + \tfrac{ZY}{4}\right)$ |
    | Long (distributed) | above about 250 km | exact solution | $\cosh\gamma\ell$ | $Z_c\sinh\gamma\ell$ | $\sinh(\gamma\ell)/Z_c$ |

    **The long-line solution.** Take a slice $dx$ of line. KVL and KCL give $dV/dx = zI$ and $dI/dx = yV$,
    so $d^2V/dx^2 = zy\,V$: a second-order linear ODE (week 11) with solutions $e^{\pm\gamma x}$, where

    $$\gamma = \sqrt{zy} = \alpha + j\beta \ \ \text{(propagation constant, 1/km)}, \qquad
    Z_c = \sqrt{z/y} \ \ \text{(characteristic impedance, Ω)} .$$

    Measuring $x$ from the receiving end and applying $V(0) = V_R$, $I(0) = I_R$:

    $$V(x) = V_R\cosh\gamma x + Z_c I_R \sinh\gamma x, \qquad I(x) = \frac{V_R}{Z_c}\sinh\gamma x + I_R\cosh\gamma x .$$

    Setting $x = \ell$ gives the long-line ABCD row in the table. $\beta$ sets the wavelength
    $2\pi/\beta$, about 5000 km at 60 Hz for an overhead line (week 5: waves travel at nearly $c$).

    **The exact (equivalent) pi.** A network model wants a pi circuit. Matching the exact ABCD to the
    pi form gives series and shunt values with **correction factors**:

    $$Z' = Z\,\frac{\sinh\gamma\ell}{\gamma\ell}, \qquad \frac{Y'}{2} = \frac{Y}{2}\,\frac{\tanh(\gamma\ell/2)}{\gamma\ell/2} .$$

    Both factors tend to 1 as $\gamma\ell \to 0$, which recovers the nominal pi. The code below implements
    all three models.
    """)
    return


@app.cell
def _():
    def abcd_short(z: complex, length_km: float) -> np.ndarray:
        """ABCD matrix of the short-line model (series impedance only).

        Args:
            z: Series impedance per km in ohms.
            length_km: Line length in km.

        Returns:
            2 x 2 complex ABCD matrix (B in ohms, C in siemens).
        """
        return np.array([[1, z * length_km], [0, 1]], dtype=complex)

    def abcd_nominal_pi(z: complex, y: complex, length_km: float) -> np.ndarray:
        """ABCD matrix of the nominal pi model (total Z in series, Y/2 at each end).

        Args:
            z: Series impedance per km in ohms.
            y: Shunt admittance per km in siemens.
            length_km: Line length in km.

        Returns:
            2 x 2 complex ABCD matrix.
        """
        Z, Y = z * length_km, y * length_km
        a = 1 + Z * Y / 2
        return np.array([[a, Z], [Y * (1 + Z * Y / 4), a]], dtype=complex)

    def abcd_long(z: complex, y: complex, length_km: float) -> np.ndarray:
        """ABCD matrix of the exact distributed-parameter (long-line) model.

        Args:
            z: Series impedance per km in ohms.
            y: Shunt admittance per km in siemens.
            length_km: Line length in km.

        Returns:
            2 x 2 complex ABCD matrix.
        """
        gl = np.sqrt(z * y) * length_km
        zc = np.sqrt(z / y)
        return np.array([[np.cosh(gl), zc * np.sinh(gl)], [np.sinh(gl) / zc, np.cosh(gl)]], dtype=complex)

    def exact_pi(z: complex, y: complex, length_km: float) -> tuple[complex, complex]:
        """Series impedance and total shunt admittance of the equivalent pi of a long line.

        Args:
            z: Series impedance per km in ohms.
            y: Shunt admittance per km in siemens.
            length_km: Line length in km.

        Returns:
            (Z' in ohms, Y' in siemens), where Y'/2 sits at each end.
        """
        Z, Y = z * length_km, y * length_km
        gl = np.sqrt(z * y) * length_km
        return Z * np.sinh(gl) / gl, Y * np.tanh(gl / 2) / (gl / 2)

    def voltage_profile(
        z: complex, y: complex, length_km: float, v_r: complex, i_r: complex, n: int = 201
    ) -> tuple[np.ndarray, np.ndarray]:
        """Voltage phasor along a line from the distributed-parameter solution.

        Args:
            z: Series impedance per km in ohms.
            y: Shunt admittance per km in siemens.
            length_km: Line length in km.
            v_r: Receiving-end phase voltage (kV).
            i_r: Receiving-end current (kA), flowing out of the line into the load.
            n: Number of points.

        Returns:
            (distance from the sending end in km, voltage phasors in kV).
        """
        x = np.linspace(0, length_km, n)  # measured from the receiving end
        gamma, zc = np.sqrt(z * y), np.sqrt(z / y)
        v = v_r * np.cosh(gamma * x) + zc * i_r * np.sinh(gamma * x)
        return length_km - x, v

    return abcd_long, abcd_nominal_pi, abcd_short, exact_pi, voltage_profile


@app.cell
def _(REF_LINE, abcd_long, y_km, z_km):
    _gamma, _zc = np.sqrt(z_km * y_km), np.sqrt(z_km / y_km)
    _M = abcd_long(z_km, y_km, 300.0)
    mo.md(
        f"""
    **The reference line.** A {REF_LINE["kv"]:.0f} kV line with $z$ = {fmt_rect(z_km, 3)} Ω/km and
    $y$ = j{y_km.imag * 1e6:.3f} µS/km has $\\gamma$ = {_gamma.real:.3e} + j{_gamma.imag:.3e} per km
    (attenuation $\\alpha$ in nepers/km, phase constant $\\beta$ in rad/km), so a wavelength of
    {2 * np.pi / _gamma.imag:.0f} km and a quarter wavelength of {np.pi / 2 / _gamma.imag:.0f} km.
    $Z_c$ = {fmt(_zc, 1, "Ω")}, close to real because $r \\ll x$. At 300 km its exact ABCD matrix is
    $A = D =$ {fmt(_M[0, 0], 4)}, $B =$ {fmt(_M[0, 1], 2, "Ω")}, $C =$ {fmt(_M[1, 0] * 1e3, 4, "mS")}, and
    $AD - BC =$ {fmt_rect(_M[0, 0] * _M[1, 1] - _M[0, 1] * _M[1, 0], 12)}.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. How long before nominal pi breaks down?

    The nominal pi lumps the total series impedance and shunt admittance. Its error is the distance of the
    correction factors from 1. Move the length slider: the left panel shows the error of the nominal-pi
    series impedance and shunt admittance relative to the exact pi; the right panel shows the no-load
    receiving-end voltage $|V_R| = |V_S|/|A|$ of each model with the sending end held at 1.0 pu.
    """)
    return


@app.cell
def _():
    len_compare = mo.ui.slider(10, 800, step=10, value=300, label="Line length (km)", show_value=True)
    return (len_compare,)


@app.cell(hide_code=True)
def _(abcd_long, abcd_nominal_pi, abcd_short, exact_pi, len_compare, y_km, z_km):
    def model_compare_view(length: float) -> mo.Html:
        """Nominal-pi parameter errors and no-load receiving voltage of the three line models.

        Args:
            length: Line length in km.

        Returns:
            The view.
        """
        lengths = np.linspace(10, 800, 160)
        z_err, y_err, v_nom, v_ex = [], [], [], []
        for ln in lengths:
            Zp, Yp = exact_pi(z_km, y_km, ln)
            z_err.append(100 * (abs(z_km * ln) / abs(Zp) - 1))
            y_err.append(100 * (abs(y_km * ln) / abs(Yp) - 1))
            v_nom.append(1 / abs(abcd_nominal_pi(z_km, y_km, ln)[0, 0]))
            v_ex.append(1 / abs(abcd_long(z_km, y_km, ln)[0, 0]))
        Zp, Yp = exact_pi(z_km, y_km, length)
        ez = 100 * (abs(z_km * length) / abs(Zp) - 1)
        ey = 100 * (abs(y_km * length) / abs(Yp) - 1)
        vn = 1 / abs(abcd_nominal_pi(z_km, y_km, length)[0, 0])
        ve = 1 / abs(abcd_long(z_km, y_km, length)[0, 0])

        fig = make_subplots(1, 2, subplot_titles=("Nominal pi vs. exact pi (error, %)",
                                                  "No-load receiving voltage (pu)"))
        fig.add_scatter(x=lengths, y=z_err, name="series |Z| error", line=dict(color=PALETTE[0], width=2.5),
                        row=1, col=1)
        fig.add_scatter(x=lengths, y=y_err, name="shunt |Y| error", line=dict(color=PALETTE[2], width=2.5),
                        row=1, col=1)
        fig.add_scatter(x=[length, length], y=[ez, ey], mode="markers", marker=dict(size=11, color="black"),
                        showlegend=False, row=1, col=1)
        fig.add_scatter(x=lengths, y=np.ones_like(lengths), name="short line", line=dict(color="gray", dash="dot"),
                        row=1, col=2)
        fig.add_scatter(x=lengths, y=v_nom, name="nominal pi", line=dict(color=PALETTE[1], width=2.5), row=1, col=2)
        fig.add_scatter(x=lengths, y=v_ex, name="exact", line=dict(color=PALETTE[3], width=2.5, dash="dash"),
                        row=1, col=2)
        fig.add_scatter(x=[length, length], y=[vn, ve], mode="markers", marker=dict(size=11, color="black"),
                        showlegend=False, row=1, col=2)
        for col in (1, 2):
            fig.add_vrect(x0=80, x1=250, fillcolor=PALETTE[4], opacity=0.07, line_width=0, row=1, col=col)
        fig.update_xaxes(title="Length (km)")
        fig.update_yaxes(title="%", row=1, col=1)
        fig.update_yaxes(title="|V_R| (pu)", row=1, col=2)

        mats = {
            "short": abcd_short(z_km, length),
            "nominal pi": abcd_nominal_pi(z_km, y_km, length),
            "exact": abcd_long(z_km, y_km, length),
        }
        table = pl.DataFrame(
            {
                "model": list(mats),
                "A = D": [fmt(m[0, 0], 4) for m in mats.values()],
                "B (Ω)": [fmt(m[0, 1], 2) for m in mats.values()],
                "C (mS)": [fmt(m[1, 0] * 1e3, 4) for m in mats.values()],
            }
        )
        return mo.vstack(
            [
                len_compare,
                show_chart(fig, 380),
                mo.hstack(
                    [
                        table,
                        stat_row(
                            [
                                (f"{ez:+.2f}%", "Nominal-pi |Z| error"),
                                (f"{ey:+.2f}%", "Nominal-pi |Y| error"),
                                (f"{vn:.4f} / {ve:.4f}", "No-load |V_R|: nominal / exact"),
                            ]
                        ),
                    ],
                    widths=[0.5, 0.5],
                ),
                mo.md(
                    f"At {length:.0f} km the nominal pi overstates the series impedance by {ez:.2f}% and "
                    f"understates the shunt admittance by {abs(ey):.2f}%: the exact correction shrinks $Z$ and "
                    f"grows $Y$. The errors grow roughly with the square of length, because the correction "
                    f"factors are $1 + (\\gamma\\ell)^2/6$ and $1 - (\\gamma\\ell)^2/12$ to first order. "
                    f"The no-load receiving voltage is {vn:.4f} pu with nominal pi and {ve:.4f} pu exactly. "
                    "The shaded band is the conventional medium-line range; past it, use the exact pi in any "
                    "study where voltage matters."
                ),
                terms(
                    r"**ABCD**: two-port transmission parameters &ensp;|&ensp; **nominal pi**: lumped $Z = z\ell$, "
                    r"$Y = y\ell$ &ensp;|&ensp; **exact pi**: lumped values corrected by $\sinh(\gamma\ell)/\gamma\ell$ "
                    r"and $\tanh(\gamma\ell/2)/(\gamma\ell/2)$ &ensp;|&ensp; $\gamma$: propagation constant"
                ),
            ]
        )

    model_compare_view(len_compare.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. The Ferranti effect

    With the receiving end open ($I_R = 0$), the profile solution reduces to $V(x) = V_R\cosh\gamma x$, so
    $V_S = V_R\cosh\gamma\ell$ and the receiving end sits **above** the sending end. For a lossless line
    $\cosh(j\beta\ell) = \cos\beta\ell$ and

    $$\frac{V_R}{V_S} = \frac{1}{\cos\beta\ell},$$

    which grows without bound as $\ell$ approaches a quarter wavelength. The physics: the line's shunt
    capacitance draws a leading charging current through the series inductance, and a leading current
    through an inductance raises voltage along the way (ELI the ICE man from week 1). The sending-end source
    absorbs the charging reactive power. Move the slider; the sending end is held at 345 kV.
    """)
    return


@app.cell
def _():
    ferranti_len = mo.ui.slider(0, 1000, step=10, value=400, label="Line length (km)", show_value=True)
    return (ferranti_len,)


@app.cell(hide_code=True)
def _(REF_LINE, abcd_long, ferranti_len, v_ln_kv, voltage_profile, y_km, z_km):
    def ferranti_view(length: float) -> mo.Html:
        """Voltage profile along an open-ended line and the receiving voltage against length.

        Args:
            length: Line length in km.

        Returns:
            The view.
        """
        beta = np.sqrt(z_km * y_km).imag
        fig = make_subplots(1, 2, subplot_titles=("Voltage along the open line", "Receiving-end voltage vs. length"))
        if length > 0:
            M = abcd_long(z_km, y_km, length)
            v_r = v_ln_kv / M[0, 0]
            dist, v = voltage_profile(z_km, y_km, length, v_r, 0.0)
            i_s = M[1, 0] * v_r  # kA, charging current drawn from the sending source
            q_s = (3 * v_ln_kv * np.conj(i_s)).imag + 0.0  # Mvar delivered by the sending source
        else:
            v_r, dist, v, q_s = v_ln_kv + 0j, np.array([0.0]), np.array([v_ln_kv]), -0.0
        fig.add_scatter(x=dist, y=np.abs(v) / v_ln_kv, name="|V(x)|", line=dict(color=PALETTE[0], width=3),
                        row=1, col=1)
        fig.update_xaxes(title="Distance from sending end (km)", range=[0, max(length, 10)], row=1, col=1)
        fig.update_yaxes(title="|V| (pu of sending end)", row=1, col=1)

        lengths = np.linspace(0, 1000, 201)
        exact = [1 / abs(abcd_long(z_km, y_km, ln)[0, 0]) if ln > 0 else 1.0 for ln in lengths]
        lossless = 1 / np.cos(beta * lengths)
        fig.add_scatter(x=lengths, y=exact, name="exact (with r)", line=dict(color=PALETTE[3], width=2.5),
                        row=1, col=2)
        fig.add_scatter(x=lengths, y=lossless, name="lossless 1/cos(βℓ)", line=dict(color="gray", dash="dash"),
                        row=1, col=2)
        fig.add_scatter(x=[length], y=[abs(v_r) / v_ln_kv], mode="markers", marker=dict(size=12, color=PALETTE[1]),
                        showlegend=False, row=1, col=2)
        fig.update_xaxes(title="Length (km)", row=1, col=2)
        fig.update_yaxes(title="|V_R| / |V_S|", range=[0.9, 5], row=1, col=2)

        rise = abs(v_r) / v_ln_kv
        return mo.vstack(
            [
                ferranti_len,
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{rise:.4f} pu", "|V_R| / |V_S|"),
                        (f"{rise * REF_LINE['kv']:.1f} kV", "Receiving end (L-L)"),
                        (f"{np.rad2deg(beta * length):.1f}°", "βℓ"),
                        (f"{-q_s:.0f} Mvar", "Charging absorbed by the sending source"),
                    ]
                ),
                mo.md(
                    f"A {length:.0f} km open line ({np.rad2deg(beta * length):.1f}° of electrical length) "
                    f"raises the receiving end to {rise:.4f} times the sending voltage, "
                    f"{rise * REF_LINE['kv']:.1f} kV for 345 kV sent. The sending source absorbs "
                    f"{-q_s:.0f} Mvar of line charging. Utilities limit this with shunt reactors at line "
                    "ends, switched in at light load, and energize long lines from the stronger end. The rise is "
                    "close to quadratic in length for moderate lengths, since $1/\\cos\\beta\\ell \\approx "
                    "1 + (\\beta\\ell)^2/2$."
                ),
                terms(
                    r"**Ferranti effect**: voltage rise along a lightly loaded line &ensp;|&ensp; "
                    r"$\beta$: phase constant, rad/km &ensp;|&ensp; **electrical length**: $\beta\ell$ in degrees; "
                    r"a quarter wavelength is 90°"
                ),
            ]
        )

    ferranti_view(ferranti_len.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Surge impedance loading

    Terminate a lossless line in a resistor equal to $Z_c$. Then $I_R = V_R/Z_c$ and the profile becomes
    $V(x) = V_R(\cos\beta x + j\sin\beta x)$: the magnitude is **flat** along the whole line. The reactive
    power generated by the shunt capacitance ($\omega C V^2$ per km) exactly balances the reactive power
    absorbed by the series inductance ($\omega L I^2$ per km), because $V/I = \sqrt{L/C}$ everywhere. The
    power delivered in that state is the **surge impedance loading**, $\text{SIL} = V_{LL}^2/Z_c$.

    - Below SIL the line generates net reactive power and voltage rises toward the receiving end (the
      Ferranti effect is the zero-load extreme).
    - Above SIL the line absorbs net reactive power and voltage sags toward the receiving end.

    The view holds the sending end at 345 kV and terminates the line in a resistive load sized to draw a
    chosen fraction of SIL at rated voltage (the power actually drawn changes with the receiving voltage).
    Gray curves show fixed reference loadings.
    """)
    return


@app.cell
def _():
    sil_frac = mo.ui.slider(0.0, 2.0, step=0.05, value=1.0, label="Load (fraction of SIL)", show_value=True)
    sil_len = mo.ui.slider(100, 800, step=50, value=400, label="Line length (km)", show_value=True)
    return sil_frac, sil_len


@app.cell(hide_code=True)
def _(REF_LINE, abcd_long, sil_frac, sil_len, v_ln_kv, voltage_profile, y_km, z_km):
    def loaded_line(k: float, length: float) -> dict:
        """Solve the reference line with a resistive load sized to k times SIL at rated voltage.

        Args:
            k: Load as a fraction of SIL.
            length: Line length in km.

        Returns:
            Distances, voltage profile (kV), receiving voltage and current, and sending-end power.
        """
        zc_mag = abs(np.sqrt(z_km / y_km))
        sil = REF_LINE["kv"] ** 2 / zc_mag
        M = abcd_long(z_km, y_km, length)
        if k > 0:
            z_load = REF_LINE["kv"] ** 2 / (k * sil)  # ohms per phase, wye
            v_r = v_ln_kv / (M[0, 0] + M[0, 1] / z_load)
            i_r = v_r / z_load
        else:
            v_r, i_r = v_ln_kv / M[0, 0], 0j
        dist, v = voltage_profile(z_km, y_km, length, v_r, i_r)
        i_s = M[1, 0] * v_r + M[1, 1] * i_r
        return {
            "sil": sil,
            "dist": dist,
            "v": v,
            "v_r": v_r,
            "p_r": (3 * v_r * np.conj(i_r)).real,
            "s_s": 3 * v_ln_kv * np.conj(i_s),
        }

    def sil_view(k: float, length: float) -> mo.Html:
        """Voltage profile along a loaded line for a load expressed as a fraction of SIL.

        Args:
            k: Load as a fraction of SIL.
            length: Line length in km.

        Returns:
            The view.
        """
        fig = go.Figure()
        for kref in (0.0, 0.5, 1.5):
            ref = loaded_line(kref, length)
            fig.add_scatter(x=ref["dist"], y=np.abs(ref["v"]) / v_ln_kv, name=f"{kref} × SIL",
                            line=dict(color="lightgray", width=1.5, dash="dot"))
        sol = loaded_line(k, length)
        fig.add_scatter(x=sol["dist"], y=np.abs(sol["v"]) / v_ln_kv, name=f"{k} × SIL (now)",
                        line=dict(color=PALETTE[0], width=3))
        fig.add_hline(y=1.0, line=dict(color="gray", width=1))
        fig.update_xaxes(title="Distance from sending end (km)")
        fig.update_yaxes(title="|V| (pu of sending end)")
        vr = abs(sol["v_r"]) / v_ln_kv
        q_s = sol["s_s"].imag
        attenuation = np.exp(-np.sqrt(z_km * y_km).real * length)
        if q_s < 0:
            q_note = (f"The line is a net source of reactive power: {-q_s:.0f} Mvar flows back into the "
                      "sending source.")
        else:
            q_note = (f"The line is a net consumer of reactive power: the sending source supplies {q_s:.0f} Mvar "
                      "even though the load is purely resistive.")
        return mo.vstack(
            [
                mo.hstack([sil_frac, sil_len], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{sol['sil']:.0f} MW", "SIL"),
                        (f"{sol['p_r']:.0f} MW", "Power delivered"),
                        (f"{vr:.4f} pu", "|V_R|"),
                        (f"{q_s:+.0f} Mvar", "Q supplied at sending end"),
                    ]
                ),
                mo.md(
                    f"With a load sized at {k} × SIL on a {length:.0f} km line, the receiving end settles at "
                    f"{vr:.4f} pu and the load draws {sol['p_r']:.0f} MW. {q_note} At 1 × SIL a lossless line "
                    "would hold a flat profile. This line's resistance attenuates the traveling wave by "
                    f"$e^{{-\\alpha\\ell}}$ = {attenuation:.3f} over {length:.0f} km, so even at SIL the receiving "
                    "end sags a few percent; the gray curves bend upward below SIL and downward above it. Heavily loaded long lines therefore need reactive support (series capacitors, "
                    "SVCs, synchronous condensers) and lightly loaded ones need shunt reactors. SIL is a "
                    "reference loading, not a thermal limit: short lines can carry several times SIL, long "
                    "lines are limited by voltage and stability well before their thermal rating."
                ),
                terms(
                    r"**SIL**: surge impedance loading, $V_{LL}^2/Z_c$ &ensp;|&ensp; "
                    r"**natural loading**: another name for SIL &ensp;|&ensp; positive $Q$ at the sending end "
                    r"means the source supplies reactive power to the line"
                ),
            ]
        )

    sil_view(sil_frac.value, sil_len.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Power-angle curve and voltage regulation

    For a lossless short line of reactance $X$ between voltages $V_1\angle\delta$ and $V_2\angle 0$, the real
    power transferred is

    $$P = \frac{V_1 V_2}{X}\sin\delta .$$

    Two consequences you already use. With $\delta$ small, $\sin\delta \approx \delta$ and $V \approx 1$ pu,
    giving $P \approx \delta/X$: the **DC power flow** equation behind PTDFs and DC OPF. And $P$ has a
    maximum $V_1V_2/X$ at $\delta = 90°$, the **steady-state stability limit**; week 14's equal-area criterion
    asks how close to it a machine can operate and still survive a fault. For the full line model, the
    receiving-end power from the ABCD constants is

    $$P_R = \frac{|V_S||V_R|}{|B|}\cos(\theta_B - \delta) - \frac{|A||V_R|^2}{|B|}\cos(\theta_B - \theta_A),$$

    with $A = |A|\angle\theta_A$ and $B = |B|\angle\theta_B$. Both ends are held at 345 kV below.
    """)
    return


@app.cell
def _():
    pa_delta = mo.ui.slider(0, 180, step=1, value=30, label="Angle δ (degrees)", show_value=True)
    pa_len = mo.ui.slider(50, 600, step=10, value=300, label="Line length (km)", show_value=True)
    return pa_delta, pa_len


@app.cell(hide_code=True)
def _(REF_LINE, abcd_long, pa_delta, pa_len, y_km, z_km):
    def power_angle_view(delta_deg: float, length: float) -> mo.Html:
        """Power-angle curves for the lossless, DC-linearized and exact line models.

        Args:
            delta_deg: Angle between sending and receiving voltages in degrees.
            length: Line length in km.

        Returns:
            The view.
        """
        v = REF_LINE["kv"]
        X = z_km.imag * length
        M = abcd_long(z_km, y_km, length)
        A, B = M[0, 0], M[0, 1]
        d = np.linspace(0, 180, 361)
        dr = np.deg2rad(d)

        def exact_pr(delta_rad: np.ndarray) -> np.ndarray:
            """Receiving-end power of the exact model with both ends at rated voltage.

            Args:
                delta_rad: Power angle(s) in radians.

            Returns:
                Three-phase receiving-end power in MW.
            """
            return (v * v / abs(B) * np.cos(np.angle(B) - delta_rad)
                    - abs(A) * v**2 / abs(B) * np.cos(np.angle(B) - np.angle(A)))

        p_lossless = v**2 / X * np.sin(dr)
        p_dc = v**2 / X * dr
        fig = go.Figure()
        fig.add_scatter(x=d, y=p_lossless, name="lossless V²/X sin δ", line=dict(color=PALETTE[0], width=2.5))
        fig.add_scatter(x=d, y=exact_pr(dr), name="exact long line (receiving end)",
                        line=dict(color=PALETTE[3], width=2.5, dash="dash"))
        fig.add_scatter(x=d, y=p_dc, name="DC approximation V²δ/X", line=dict(color="gray", dash="dot"))
        now = np.deg2rad(delta_deg)
        p_now_ll = v**2 / X * np.sin(now)
        p_now_ex = float(exact_pr(np.array(now)))
        p_now_dc = v**2 / X * now
        fig.add_scatter(x=[delta_deg] * 3, y=[p_now_ll, p_now_ex, p_now_dc], mode="markers",
                        marker=dict(size=11, color="black"), showlegend=False)
        fig.update_xaxes(title="δ (degrees)", dtick=30)
        fig.update_yaxes(title="P (MW)", range=[0, 1.25 * v**2 / X])
        dc_err = 100 * (p_now_dc / p_now_ll - 1) if delta_deg > 0 else 0.0
        # Angles at which the DC (linear) approximation overstates the lossless power by 2% and 10%.
        grid = np.deg2rad(np.linspace(0.5, 89.5, 179))
        rel = grid / np.sin(grid) - 1
        d2, d10 = np.rad2deg(np.interp([0.02, 0.10], rel, grid))
        return mo.vstack(
            [
                mo.hstack([pa_delta, pa_len], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{p_now_ll:.0f} MW", "Lossless P"),
                        (f"{p_now_ex:.0f} MW", "Exact model P_R"),
                        (f"{dc_err:+.1f}%", "DC approximation error"),
                        (f"{v**2 / X:.0f} MW", "P_max = V²/X"),
                    ]
                ),
                mo.md(
                    f"On a {length:.0f} km line ($X$ = {X:.1f} Ω) at δ = {delta_deg}°, the lossless formula "
                    f"gives {p_now_ll:.0f} MW and the exact model delivers {p_now_ex:.0f} MW at the receiving "
                    f"end. The DC approximation is off by {dc_err:+.1f}%. Its error, $\\delta/\\sin\\delta - 1$, "
                    f"stays below 2% up to δ = {d2:.0f}° and reaches 10% at δ = {d10:.0f}°, so it is accurate at "
                    "small angles and poor near the 90° peak. The exact curve differs from the lossless one because of resistance and "
                    "because the shunt capacitance makes $|B|$ smaller than $X$ on a long line, which "
                    "raises the transfer limit slightly. Lengthen the line and watch $P_\\max$ fall as $1/\\ell$: "
                    "this is why long lines are stability-limited."
                ),
                terms(
                    r"**power angle** $\delta$: angle between the two end voltages &ensp;|&ensp; "
                    r"**steady-state stability limit**: $P_\max = V_1V_2/X$ &ensp;|&ensp; "
                    r"**DC approximation**: $\sin\delta\approx\delta$, $|V| = 1$, $r = 0$"
                ),
            ]
        )

    power_angle_view(pa_delta.value, pa_len.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Voltage regulation

    **Voltage regulation** compares the receiving-end voltage at no load with that at full load, both with
    the same sending-end voltage:

    $$\text{VR} = \frac{|V_{R,\text{NL}}| - |V_{R,\text{FL}}|}{|V_{R,\text{FL}}|} \times 100\%, \qquad
    |V_{R,\text{NL}}| = \frac{|V_S|}{|A|} .$$

    The worked example below uses the reference line at 250 km delivering 300 MW at 0.95 power factor lagging
    with 345 kV at the receiving end. It computes the required sending-end voltage with the exact ABCD
    matrix, then removes the load.
    """)
    return


@app.cell
def _(REF_LINE, abcd_long, abcd_nominal_pi, y_km, z_km):
    def voltage_regulation(M: np.ndarray, v_r_ln: float, p_mw: float, pf: float) -> dict[str, float]:
        """Sending-end voltage and voltage regulation for a load at a given receiving voltage.

        Args:
            M: Line ABCD matrix.
            v_r_ln: Receiving-end phase voltage in kV (angle 0).
            p_mw: Three-phase load in MW.
            pf: Lagging power factor.

        Returns:
            Mapping with v_s_kv_ll (sending line-to-line kV), v_r_nl_kv_ll (no-load receiving kV) and vr_pct.
        """
        s_phase = p_mw * (1 + 1j * np.tan(np.arccos(pf))) / 3  # MVA per phase
        i_r = np.conj(s_phase / v_r_ln)  # kA
        v_s = M[0, 0] * v_r_ln + M[0, 1] * i_r
        v_nl = abs(v_s) / abs(M[0, 0])
        return {
            "v_s_kv_ll": abs(v_s) * np.sqrt(3),
            "v_r_nl_kv_ll": v_nl * np.sqrt(3),
            "vr_pct": 100 * (v_nl - v_r_ln) / v_r_ln,
        }

    _vr_ex = voltage_regulation(abcd_long(z_km, y_km, 250.0), REF_LINE["kv"] / np.sqrt(3), 300.0, 0.95)
    _vr_nom = voltage_regulation(abcd_nominal_pi(z_km, y_km, 250.0), REF_LINE["kv"] / np.sqrt(3), 300.0, 0.95)
    mo.md(
        f"""
    With the exact model, holding 345 kV at the receiving end requires {_vr_ex["v_s_kv_ll"]:.1f} kV at the
    sending end. Removing the load with that sending voltage gives {_vr_ex["v_r_nl_kv_ll"]:.1f} kV at the
    receiving end, so VR = {_vr_ex["vr_pct"]:.2f}%. The nominal pi gives VR = {_vr_nom["vr_pct"]:.2f}%. On a
    long line the Ferranti rise adds to the regulation: the no-load receiving voltage
    ({_vr_ex["v_r_nl_kv_ll"]:.1f} kV) is above the sending voltage ({_vr_ex["v_s_kv_ll"]:.1f} kV), so VR is
    larger than the full-load drop from sending to receiving end alone would suggest.
    """
    )
    return (voltage_regulation,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Verification: pandapower lines are nominal pi

    `pandapower.create_line_from_parameters` takes $r$, $x$ and $c$ per km and a length, and the power flow
    uses the **lumped nominal pi** with $Z = z\ell$ and $Y = y\ell$. To confirm this and to measure what it
    costs, the cell below builds a single 345 kV line in pandapower for lengths from 50 to 600 km with a 250
    MW, 25 Mvar load at the receiving end and the sending end held at 1.0 pu. It compares pandapower's
    receiving-end voltage with two solutions from the course Newton-Raphson solver: one with the nominal pi
    and one with the exact pi. The sweep runs once when the notebook starts; it does not depend on any slider.
    """)
    return


@app.cell
def _(REF_LINE, exact_pi, y_km, z_km):
    def two_bus_vr(z_ser: complex, y_sh: complex, p_mw: float, q_mvar: float, s_base: float = 100.0) -> complex:
        """Receiving-end voltage (pu) of a pi-model line feeding a PQ load from a 1.0 pu slack.

        Args:
            z_ser: Series impedance in ohms.
            y_sh: Total shunt admittance in siemens, split half at each end.
            p_mw: Load real power in MW.
            q_mvar: Load reactive power in Mvar.
            s_base: Power base in MVA.

        Returns:
            Complex receiving-end voltage in per unit.
        """
        z_base = REF_LINE["kv"] ** 2 / s_base
        br = pl.DataFrame({"from_bus": [0], "to_bus": [1], "r": [(z_ser / z_base).real],
                           "x": [(z_ser / z_base).imag], "b": [0.0]})
        # Shunt admittance can be complex for the exact pi, so add it as bus shunts rather than branch b.
        Y = build_ybus(2, br, shunt_y=np.array([y_sh / 2, y_sh / 2]) * z_base)
        res = newton_raphson(Y, np.array([0.0, -(p_mw + 1j * q_mvar) / s_base]), np.ones(2, dtype=complex),
                             ["slack", "pq"])
        return res.V[1]

    def pandapower_vr(length: float, p_mw: float, q_mvar: float) -> complex:
        """Receiving-end voltage (pu) of the reference line modeled in pandapower.

        Args:
            length: Line length in km.
            p_mw: Load real power in MW.
            q_mvar: Load reactive power in Mvar.

        Returns:
            Complex receiving-end voltage in per unit.
        """
        net = pp.create_empty_network(f_hz=REF_LINE["f_hz"], sn_mva=100.0)
        b0 = pp.create_bus(net, vn_kv=REF_LINE["kv"])
        b1 = pp.create_bus(net, vn_kv=REF_LINE["kv"])
        pp.create_ext_grid(net, b0, vm_pu=1.0, va_degree=0.0)
        pp.create_line_from_parameters(net, b0, b1, length_km=length, r_ohm_per_km=REF_LINE["r_ohm_per_km"],
                                       x_ohm_per_km=REF_LINE["x_ohm_per_km"], c_nf_per_km=REF_LINE["c_nf_per_km"],
                                       max_i_ka=2.0)
        pp.create_load(net, b1, p_mw=p_mw, q_mvar=q_mvar)
        pp.runpp(net, numba=False, max_iteration=30)
        return net.res_bus.vm_pu[b1] * np.exp(1j * np.deg2rad(net.res_bus.va_degree[b1]))

    _rows = []
    for _ln in np.arange(50.0, 601.0, 50.0):
        _v_pp = pandapower_vr(_ln, 250.0, 25.0)
        _v_nom = two_bus_vr(z_km * _ln, y_km * _ln, 250.0, 25.0)
        _v_ex = two_bus_vr(*exact_pi(z_km, y_km, _ln), 250.0, 25.0)
        _rows.append(
            {
                "length_km": _ln,
                "pandapower |V_R|": abs(_v_pp),
                "nominal pi |V_R|": abs(_v_nom),
                "exact |V_R|": abs(_v_ex),
                "|pp - nominal|": abs(_v_pp - _v_nom),
                "pp - exact (% of |V|)": 100 * (abs(_v_pp) - abs(_v_ex)) / abs(_v_ex),
                "angle pp - exact (deg)": np.rad2deg(np.angle(_v_pp) - np.angle(_v_ex)),
            }
        )
    pp_sweep = pl.DataFrame(_rows)
    return (pp_sweep,)


@app.cell(hide_code=True)
def _(pp_sweep):
    _fig = make_subplots(1, 2, subplot_titles=("|V_R| (pu)", "pandapower minus exact"),
                         specs=[[{}, {"secondary_y": True}]])
    for _col, _color, _dash in [("pandapower |V_R|", PALETTE[0], "solid"), ("nominal pi |V_R|", PALETTE[1], "dot"),
                                ("exact |V_R|", PALETTE[3], "dash")]:
        _fig.add_scatter(x=pp_sweep["length_km"], y=pp_sweep[_col], name=_col, mode="lines+markers",
                         line=dict(color=_color, dash=_dash, width=2.5), row=1, col=1)
    _fig.add_scatter(x=pp_sweep["length_km"], y=pp_sweep["pp - exact (% of |V|)"], name="magnitude error (%)",
                     mode="lines+markers", line=dict(color=PALETTE[1], width=2.5), row=1, col=2)
    _fig.add_scatter(x=pp_sweep["length_km"], y=pp_sweep["angle pp - exact (deg)"], name="angle error (deg)",
                     mode="lines+markers", line=dict(color=PALETTE[2], width=2.5, dash="dot"), row=1, col=2,
                     secondary_y=True)
    _fig.update_xaxes(title="Length (km)")
    _fig.update_yaxes(title="%", row=1, col=2)
    _fig.update_yaxes(title="degrees", row=1, col=2, secondary_y=True)
    _match = float(pp_sweep["|pp - nominal|"].max())
    _worst = pp_sweep.filter(pl.col("length_km") == pp_sweep["length_km"].max())
    _at300 = pp_sweep.filter(pl.col("length_km") == 300.0)
    mo.vstack(
        [
            show_chart(_fig, 380),
            mo.callout(
                mo.md(
                    f"pandapower matches the course nominal-pi solution to {_match:.1e} pu at every length, "
                    "which confirms it uses lumped parameters. Against the exact model its receiving-end "
                    f"magnitude is off by {_at300['pp - exact (% of |V|)'][0]:+.3f}% at 300 km and "
                    f"{_worst['pp - exact (% of |V|)'][0]:+.2f}% at {_worst['length_km'][0]:.0f} km, with an angle "
                    f"error of {_worst['angle pp - exact (deg)'][0]:+.2f}°."
                ),
                kind="success" if _match < 1e-6 else "danger",
            ),
            mo.md(
                "For long lines in pandapower (or PyPSA, which also uses a lumped pi), either enter the "
                "exact-pi values as the line parameters, or split the line into sections of 100 km or less "
                "joined by intermediate buses; the nominal-pi error falls with the square of section length."
            ),
            pp_sweep,
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. PyPSA lines and network clustering

    **Units.** A PyPSA `Line` takes `r` and `x` in **ohms** and `g` and `b` in **siemens**, all as totals for
    the line (not per km), plus `length` in km and `s_nom` in MVA. Internally PyPSA converts to per unit
    on a 1 MVA base with $x_\text{pu} = x/v_\text{nom}^2$ and $b_\text{pu} = b\,v_\text{nom}^2$, where
    $v_\text{nom}$ is the nominal voltage of `bus0` (week 4). Like pandapower, PyPSA uses the lumped pi.

    **Clustering.** PyPSA-Eur reduces thousands of buses to tens or hundreds by mapping each bus to a
    cluster (`busmap`) and aggregating. The line rules in `pypsa.clustering.spatial.aggregatelines` are:

    1. **Length.** Each aggregated line gets length
       $\ell_\text{new} = \texttt{line\_length\_factor} \times d_\text{haversine}$ between the two cluster
       centroids. PyPSA-Eur uses `line_length_factor = 1.25` to account for routing detours. Each original
       line's impedance is first rescaled by $f_\ell = \ell_\text{new}/\ell_\text{orig}$, so the original
       routed lengths are replaced by the crow-flies estimate.
    2. **Voltage referral.** The cluster bus takes the **highest** nominal voltage among its members,
       $V_\text{cl}$. An impedance in ohms at voltage $V_\ell$ is referred to $V_\text{cl}$ by
       $(V_\text{cl}/V_\ell)^2$, which preserves its per-unit value (week 4). Admittances are referred by the
       inverse factor.
    3. **Parallel combination.** Lines joining the same pair of clusters are in parallel, so their
       admittances add:

    $$x_\text{eq} = \Big(\sum_\ell \frac{1}{f_\ell\, x_\ell\, (V_\text{cl}/V_\ell)^2}\Big)^{-1}, \quad
    r_\text{eq} \text{ likewise}, \quad b_\text{eq} = \sum_\ell f_\ell\, b_\ell\,(V_\ell/V_\text{cl})^2,
    \quad g_\text{eq} \text{ likewise}, \quad s_\text{nom,eq} = \sum_\ell s_{\text{nom},\ell}.$$

    **Why PyPSA-Eur maps to 380 kV first.** The European transmission grid mixes 220, 300 and 380 kV lines
    joined by transformers inside substations. Before clustering, PyPSA-Eur's simplification step
    (`simplify_network_to_380`) moves every line to 380 kV and removes the transformers, so the clustered
    model has one voltage level, no transformer branches, and a single per-unit scale. It preserves each
    line's **thermal capacity** `s_nom` by assigning the 380 kV line type and adjusting `num_parallel`,
    rather than referring the original impedance; the impedance of a former 220 kV line therefore changes,
    which is one of the approximations of the reduced model.

    **Worked example.** Two corridors connect substation A to substation B: a 220 kV line (150 km) and a
    380 kV line (170 km), with illustrative 50 Hz European parameters. Each substation has a 220 kV and a
    380 kV bus. Clustering maps both A buses to cluster A and both B buses to cluster B.
    """)
    return


@app.cell
def _():
    corridor_lines = pl.DataFrame(
        {
            "line": ["L220", "L380"],
            "v_kv": [220.0, 380.0],
            "length_km": [150.0, 170.0],
            "r_ohm_per_km": [0.08, 0.03],
            "x_ohm_per_km": [0.40, 0.32],
            "c_nf_per_km": [9.0, 12.0],
            "s_nom_mva": [300.0, 1500.0],
        }
    )
    # Bus coordinates in degrees (x = longitude, y = latitude), as PyPSA expects.
    corridor_buses = {"A220": (10.00, 50.00, 220.0), "A380": (10.05, 50.02, 380.0),
                      "B220": (11.50, 50.60, 220.0), "B380": (11.45, 50.55, 380.0)}
    LINE_LENGTH_FACTOR = 1.25

    def build_corridor_network(with_transformers: bool) -> pypsa.Network:
        """Four-bus, two-voltage network of the clustering example.

        Args:
            with_transformers: Add near-ideal 380/220 kV transformers inside each substation, a slack
                generator at A380 and a 500 MW load at B380, so a linear power flow can run.

        Returns:
            The PyPSA network.
        """
        n = pypsa.Network()
        for name, (lon, lat, v) in corridor_buses.items():
            n.add("Bus", name, x=lon, y=lat, v_nom=v)
        for row in corridor_lines.iter_rows(named=True):
            sub = row["line"][1:]  # "220" or "380"
            ln = row["length_km"]
            n.add("Line", row["line"], bus0=f"A{sub}", bus1=f"B{sub}", length=ln, s_nom=row["s_nom_mva"],
                  r=row["r_ohm_per_km"] * ln, x=row["x_ohm_per_km"] * ln,
                  b=2 * np.pi * 50.0 * row["c_nf_per_km"] * 1e-9 * ln)
        if with_transformers:
            # x is per unit on s_nom; 1e-4 pu on 1000 MVA is close enough to ideal for this comparison.
            n.add("Transformer", "TA", bus0="A380", bus1="A220", x=1e-4, s_nom=1000.0)
            n.add("Transformer", "TB", bus0="B380", bus1="B220", x=1e-4, s_nom=1000.0)
            n.add("Generator", "G", bus="A380", control="Slack")
            n.add("Load", "D", bus="B380", p_set=500.0)
        return n

    return LINE_LENGTH_FACTOR, build_corridor_network, corridor_lines


@app.cell
def _(LINE_LENGTH_FACTOR, build_corridor_network, corridor_lines):
    # PyPSA's clustering.
    _n = build_corridor_network(with_transformers=False)
    _busmap = pd.Series({"A220": "A", "A380": "A", "B220": "B", "B380": "B"})
    _clustered = _n.cluster.spatial.get_clustering_from_busmap(_busmap, line_length_factor=LINE_LENGTH_FACTOR).n
    _cl = _clustered.lines.iloc[0]
    _v_cl = float(_clustered.buses.v_nom.max())

    # The same aggregation by hand, from the formulas above.
    # Clustered bus positions are the mean of their members' coordinates; the new line length is the
    # great-circle (haversine) distance between them times the length factor. 6371 km is the mean Earth
    # radius, the value PyPSA uses.
    _xy = _n.buses[["x", "y"]].groupby(_busmap).mean().loc[["A", "B"]].to_numpy()
    _lon, _lat = np.radians(_xy[:, 0]), np.radians(_xy[:, 1])
    _h = np.sin((_lat[1] - _lat[0]) / 2) ** 2 + np.cos(_lat[0]) * np.cos(_lat[1]) * np.sin((_lon[1] - _lon[0]) / 2) ** 2
    _new_len = LINE_LENGTH_FACTOR * 2 * 6371.0 * np.arcsin(np.sqrt(_h))
    _L = corridor_lines
    _f = _new_len / _L["length_km"].to_numpy()
    _ref = (_v_cl / _L["v_kv"].to_numpy()) ** 2  # impedance referral factor to the cluster voltage
    _x = _L["x_ohm_per_km"].to_numpy() * _L["length_km"].to_numpy()
    _r = _L["r_ohm_per_km"].to_numpy() * _L["length_km"].to_numpy()
    _b = 2 * np.pi * 50.0 * _L["c_nf_per_km"].to_numpy() * 1e-9 * _L["length_km"].to_numpy()
    _hand = {
        "length (km)": _new_len,
        "x (Ω)": 1 / np.sum(1 / (_f * _x * _ref)),
        "r (Ω)": 1 / np.sum(1 / (_f * _r * _ref)),
        "b (µS)": np.sum(_f * _b / _ref) * 1e6,
        "s_nom (MVA)": float(_L["s_nom_mva"].sum()),
    }
    _pypsa = {
        "length (km)": float(_cl["length"]),
        "x (Ω)": float(_cl["x"]),
        "r (Ω)": float(_cl["r"]),
        "b (µS)": float(_cl["b"]) * 1e6,
        "s_nom (MVA)": float(_cl["s_nom"]),
    }
    clustering_check = pl.DataFrame(
        {"quantity": list(_hand), "by hand": list(_hand.values()), "PyPSA clustering": list(_pypsa.values())}
    ).with_columns((pl.col("PyPSA clustering") / pl.col("by hand") - 1).abs().alias("relative difference"))
    _haversine = _new_len / LINE_LENGTH_FACTOR
    mo.vstack(
        [
            mo.md(
                f"The cluster voltage is {_v_cl:.0f} kV. The centroids are {_haversine:.1f} km apart, so the "
                f"aggregated line is {LINE_LENGTH_FACTOR} × {_haversine:.1f} = {_new_len:.1f} km long, "
                f"and the original lines are rescaled by length factors {_f[0]:.3f} (L220) and {_f[1]:.3f} "
                f"(L380). Referred to {_v_cl:.0f} kV, the 220 kV line's {_x[0]:.0f} Ω of reactance becomes "
                f"{_x[0] * _ref[0]:.0f} Ω (times $({_v_cl:.0f}/220)^2$ = {_ref[0]:.3f}) before length rescaling."
            ),
            clustering_check,
            mo.callout(
                mo.md(
                    f"Largest relative difference between the hand formulas and PyPSA: "
                    f"{float(clustering_check['relative difference'].max()):.1e}."
                ),
                kind="success" if float(clustering_check["relative difference"].max()) < 1e-9 else "danger",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Is the referral electrically exact?** The length rescaling is a modeling choice, but the voltage
    referral and parallel combination should reproduce the original network exactly. The check below
    removes the length rescaling (factor 1 for each line), builds a two-bus network with the hand-computed
    equivalent at 380 kV, and runs PyPSA's linear power flow (`lpf`) on both it and the original four-bus
    network with near-ideal transformers. A 500 MW transfer from A to B should produce the same angle
    difference in both.
    """)
    return


@app.cell
def _(build_corridor_network, corridor_lines):
    _orig = build_corridor_network(with_transformers=True)
    _orig.lpf()
    _theta = _orig.buses_t.v_ang.iloc[0]
    _flows = _orig.lines_t.p0.iloc[0]

    _L = corridor_lines
    _ref = (380.0 / _L["v_kv"].to_numpy()) ** 2
    _x_ohm = _L["x_ohm_per_km"].to_numpy() * _L["length_km"].to_numpy()
    _x_eq = 1 / np.sum(1 / (_x_ohm * _ref))
    _x220_ref, _x380 = _x_ohm[0] * _ref[0], _x_ohm[1] * _ref[1]
    _eq = pypsa.Network()
    _eq.add("Bus", "A", v_nom=380.0)
    _eq.add("Bus", "B", v_nom=380.0)
    _eq.add("Line", "Leq", bus0="A", bus1="B", x=_x_eq, r=0.0, s_nom=1800.0)
    _eq.add("Generator", "G", bus="A", control="Slack")
    _eq.add("Load", "D", bus="B", p_set=500.0)
    _eq.lpf()
    _theta_eq = _eq.buses_t.v_ang.iloc[0]

    _d_orig = float(_theta["A380"] - _theta["B380"])
    _d_eq = float(_theta_eq["A"] - _theta_eq["B"])
    _rel = abs(_d_orig / _d_eq - 1)
    mo.vstack(
        [
            stat_row(
                [
                    (f"{np.rad2deg(_d_orig):.4f}°", "θ_A − θ_B, original four-bus"),
                    (f"{np.rad2deg(_d_eq):.4f}°", "θ_A − θ_B, two-bus equivalent"),
                    (f"{_flows['L220']:.1f} MW", "Flow on the 220 kV line"),
                    (f"{_flows['L380']:.1f} MW", "Flow on the 380 kV line"),
                ]
            ),
            mo.callout(
                mo.md(
                    f"The angle differences agree to a relative {_rel:.1e} (the remainder is the small "
                    f"transformer reactance). The equivalent reactance is {_x_eq:.2f} Ω at 380 kV. Of the "
                    f"500 MW, the 220 kV line carries {_flows['L220']:.1f} MW "
                    f"({100 * _flows['L220'] / 500:.0f}%), even though its reactance in ohms is similar to the "
                    f"380 kV line's: referred to 380 kV it is {_x220_ref / _x380:.1f} times larger."
                ),
                kind="success" if _rel < 1e-3 else "danger",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Market connection

    In a clustered PyPSA-Eur model, the PTDFs of the aggregated network come from $x_\text{eq}$, which was
    built by referral, parallel combination and crow-flies rescaling. The rescaling changes total corridor
    impedance and therefore how flow divides between parallel corridors, while `s_nom` is summed regardless
    of how the flow would actually split. An aggregated corridor can therefore look less congested than the
    underlying lines. PyPSA-Eur derates lines with `s_max_pu` (0.7 in its default configuration) as an
    approximation to N-1 security; the aggregation effect described here is a further reason not to read
    clustered line loadings literally.

    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise. Use the reference line of section A
    ($z = 0.044 + j0.368$ Ω/km, $c = 11.67$ nF/km, 60 Hz, 345 kV) unless stated otherwise.

    **Exercise 1.** For a 200 km section of the reference line, what is $|A|$ of the nominal pi model?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("|A| (nominal pi)")
    return (ex1,)


@app.cell(hide_code=True)
def _(abcd_long, abcd_nominal_pi, ex1, y_km, z_km):
    _A = abcd_nominal_pi(z_km, y_km, 200.0)[0, 0]
    _Z, _Y = z_km * 200, y_km * 200
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, abs(_A), hint="A = 1 + ZY/2 with Z = zℓ and Y = yℓ."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $Z = {fmt_rect(_Z, 2)}$ Ω and $Y = j{_Y.imag * 1e3:.4f}$ mS, so $ZY/2 = {fmt_rect(_Z * _Y / 2, 5)}$ and
    $A = {fmt_rect(_A, 5)}$, $|A| = {abs(_A):.5f}$. The exact value is
    $|\cosh\gamma\ell| = {abs(abcd_long(z_km, y_km, 200.0)[0, 0]):.5f}$. $|A| < 1$ means the no-load
    receiving voltage $|V_S|/|A|$ exceeds the sending voltage: the Ferranti rise is already
    {100 * (1 / abs(_A) - 1):.2f}% at 200 km.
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
    **Exercise 2.** Treat a 400 km section of the reference line as lossless ($r = 0$). With 345 kV at
    the sending end and the receiving end open, what is the receiving-end line-to-line voltage in kV?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("V_R (kV, L-L)")
    return (ex2,)


@app.cell(hide_code=True)
def _(REF_LINE, ex2, y_km, z_km):
    _beta = np.sqrt(z_km.imag * y_km.imag)  # lossless: gamma = sqrt(jx * jb) = j sqrt(x b)
    _bl = _beta * 400.0
    _vr = REF_LINE["kv"] / np.cos(_bl)
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _vr, unit="kV", hint="β = ω√(LC) = √(x b) per km; V_R = V_S / cos(βℓ)."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\beta = \sqrt{{x\,b}} = \sqrt{{{z_km.imag} \times {y_km.imag:.4e}}} = {_beta:.4e}$ rad/km, so
    $\beta\ell = {_bl:.4f}$ rad $= {np.rad2deg(_bl):.2f}°$. $V_R = 345/\cos({np.rad2deg(_bl):.2f}°) =
    {_vr:.1f}$ kV, a rise of {100 * (1 / np.cos(_bl) - 1):.1f}%.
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
    **Exercise 3.** A 60 km section of the reference line (short-line model) delivers 200 MW at 0.90 power
    factor lagging with 345 kV at the receiving end. What is the voltage regulation in percent?
    """)
    return


@app.cell
def _():
    ex3 = answer_box("VR (%)")
    return (ex3,)


@app.cell(hide_code=True)
def _(REF_LINE, abcd_short, ex3, voltage_regulation, z_km):
    _vr = voltage_regulation(abcd_short(z_km, 60.0), REF_LINE["kv"] / np.sqrt(3), 200.0, 0.90)
    _i = np.conj(200.0 * (1 + 1j * np.tan(np.arccos(0.9))) / 3 / (REF_LINE["kv"] / np.sqrt(3)))
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _vr["vr_pct"], unit="%", hint="Short line: A = 1, so V_R,NL = |V_S|."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Per phase, $V_R = 345/\sqrt3 = {REF_LINE["kv"] / np.sqrt(3):.2f}$ kV and
    $I_R = (S/3V_R)^* = {fmt(_i * 1e3, 1, "A")}$. With $Z = {fmt_rect(z_km * 60, 2)}$ Ω,
    $V_S = V_R + Z I_R$ has magnitude {_vr["v_s_kv_ll"] / np.sqrt(3):.2f} kV per phase
    ({_vr["v_s_kv_ll"]:.1f} kV line to line). For a short line $A = 1$, so the no-load receiving voltage
    equals $|V_S|$ and VR $= ({_vr["v_s_kv_ll"]:.1f} - 345)/345 = {_vr["vr_pct"]:.2f}\%$.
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
    **Exercise 4.** Using the lossless short-line formula, what is the maximum power in MW that 300 km of
    the reference line can transfer with both ends at 345 kV?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("P_max (MW)")
    return (ex4,)


@app.cell(hide_code=True)
def _(REF_LINE, ex4, z_km):
    _X = z_km.imag * 300.0
    _pmax = REF_LINE["kv"] ** 2 / _X
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _pmax, unit="MW", hint="P_max = V²/X with V in kV and X in ohms gives MW."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $X = {z_km.imag} \times 300 = {_X:.1f}\ \Omega$, so $P_\max = 345^2/{_X:.1f} = {_pmax:.0f}$ MW. Practical
    loading is held well below this to leave a stability margin (Glover's practical line-loadability
    curve, for example, assumes 35° across the line), and section E shows the exact model's limit is
    somewhat higher.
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
    **Exercise 5.** Two lines join the same two clusters: a 220 kV line with 60 Ω of reactance and a 380 kV
    line with 54.4 Ω. With no length rescaling, what is the equivalent reactance in ohms at 380 kV?
    """)
    return


@app.cell
def _():
    ex5 = answer_box("x_eq (Ω at 380 kV)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5):
    _x220_ref = 60.0 * (380 / 220) ** 2
    _x_eq = 1 / (1 / _x220_ref + 1 / 54.4)
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _x_eq, unit="Ω", hint="Refer the 220 kV ohms by (380/220)², then combine in parallel."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Referred to 380 kV the 220 kV line is $60 \times (380/220)^2 = {_x220_ref:.1f}\ \Omega$. In parallel with
    54.4 Ω: $x_\text{{eq}} = 1/(1/{_x220_ref:.1f} + 1/54.4) = {_x_eq:.2f}\ \Omega$. Without the referral you
    would get $1/(1/60 + 1/54.4) = {1 / (1 / 60 + 1 / 54.4):.2f}\ \Omega$ and overstate the 220 kV line's
    share of the flow.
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
    **Exercise 6 (concept).** Shunt reactors on long EHV lines are typically switched **in** overnight and
    **out** during the afternoon peak. Explain why using SIL, and say what would happen to voltages if the
    operator forgot to switch them out at peak.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    Overnight, load on the line is well below SIL, so the line's shunt capacitance generates more reactive
    power than its series inductance absorbs, and voltages rise along the line (the Ferranti effect in
    milder form). Shunt reactors absorb that surplus and hold voltage near nominal. At the afternoon peak
    the line may be near or above SIL; it then absorbs net reactive power and voltages sag. Leaving the
    reactors in would absorb still more reactive power and push voltages further down, reducing transfer
    capability and, in an AC-constrained market or a security assessment, binding voltage limits earlier
    than necessary.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: the exact long-line ABCD matrix

    Complete `my_abcd_long_line` so that, given per-km series impedance `z` (Ω/km, complex), per-km shunt
    admittance `y` (S/km, complex) and length (km), it returns the 2 × 2 complex ABCD matrix of the exact
    distributed-parameter model. The check compares your matrix with the reference on two lines (the
    reference line at 300 km and a 500 kV line at 450 km) and reports $AD - BC$ for your matrices.
    """)
    return


@app.cell
def _():
    def my_abcd_long_line(z: complex, y: complex, length_km: float) -> np.ndarray | None:
        """ABCD matrix of the exact long-line model.

        Args:
            z: Series impedance per km in ohms.
            y: Shunt admittance per km in siemens.
            length_km: Line length in km.

        Returns:
            2 x 2 complex array [[A, B], [C, D]], or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: gamma = sqrt(z y), Zc = sqrt(z / y); A = D = cosh(gamma l), B = Zc sinh(gamma l), C = sinh(gamma l) / Zc.
        return None

    return (my_abcd_long_line,)


@app.cell(hide_code=True)
def _(abcd_long, my_abcd_long_line, y_km, z_km):
    _cases = [
        (z_km, y_km, 300.0),
        (0.028 + 0.33j, 1j * 2 * np.pi * 60 * 13.0e-9, 450.0),
    ]
    _yours = [my_abcd_long_line(*c) for c in _cases]
    if any(m is None for m in _yours):
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_abcd_long_line` above."), kind="neutral")
    else:
        _errs, _dets = [], []
        for _c, _m in zip(_cases, _yours, strict=True):
            _m = np.asarray(_m, dtype=complex)
            _r = abcd_long(*_c)
            _errs.append(float(np.max(np.abs(_m - _r) / np.abs(_r))))
            _dets.append(_m[0, 0] * _m[1, 1] - _m[0, 1] * _m[1, 0])
        # np.max propagates NaN, so a NaN answer fails.
        _det_err = np.max([abs(d - 1) for d in _dets])
        _max_err = np.max(_errs)
        _ok = _max_err < 1e-9 and _det_err < 1e-9
        _out = mo.callout(
            mo.md(
                f"**Pass.** Your matrices match the reference (largest relative entry error {_max_err:.1e}) and "
                f"AD - BC = {fmt_rect(_dets[0], 10)} and {fmt_rect(_dets[1], 10)}."
                if _ok
                else f"**Not yet.** Largest relative entry error {_max_err:.2e}; AD - BC = "
                f"{fmt_rect(_dets[0], 6)} and {fmt_rect(_dets[1], 6)}. Check that B uses Zc (not 1/Zc) and that "
                "lengths multiply gamma, not Zc."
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
    def my_abcd_long_line(z, y, length_km):
        gl = np.sqrt(z * y) * length_km      # gamma * l, dimensionless
        zc = np.sqrt(z / y)                  # characteristic impedance, ohms
        return np.array([[np.cosh(gl), zc * np.sinh(gl)],
                         [np.sinh(gl) / zc, np.cosh(gl)]])
    ```
    $AD - BC = \cosh^2\gamma\ell - \sinh^2\gamma\ell = 1$ for any $\gamma\ell$, which is the reciprocity
    check. `np.sqrt` of a complex number returns the principal root (positive real part), which is the
    physically correct choice for both $\gamma$ (attenuating wave) and $Z_c$ (positive resistance).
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
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Transmission lines, steady-state operation: medium and long line approximations, ABCD parameters, differential equations of a long line, equivalent pi circuit, lossless lines and SIL, voltage profiles, steady-state stability limit, reactive compensation |
    | Mohan, *Electric Power Systems: A First Course* | Transmission line distributed-parameter representation; pi-circuit models; surge impedance loading; Ferranti effect |
    | Schaum's Electric Power Systems (Nasar) | Transmission line models: short, medium and long lines; solved ABCD and voltage regulation problems |
    | Schaum's Electric Circuits (Nahvi & Edminister) | Two-port networks: transmission (ABCD) parameters, cascading two-ports |
    | Schaum's Differential Equations (Bronson & Costa) | Second-order linear ODEs with constant coefficients (the line equation $V'' = \gamma^2 V$) |
    | PyPSA documentation and source | Line component units; `pypsa.clustering.spatial` aggregation strategies |

    **Next week:** the bus admittance matrix and AC power flow. Every line in the Y-bus is the pi circuit from
    this week; Newton-Raphson then solves the nonlinear power-flow equations and is checked against
    pandapower and PyPSA.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'nasar',
                4,
                'Sections 4.2 to 4.4 (short, medium and long lines): 6 solved problems, at least two long-line problems with hyperbolic functions',
                'Nominal vs exact pi view, Ferranti view',
            ),
            (
                'nasar',
                4,
                'Sections 4.5 (two-port network) and 4.6 (power flow on transmission lines): 4 solved problems',
                'ABCD checkpoint, power-angle view',
            ),
            (
                'circuits',
                13,
                'Section 13.10 (transmission parameters): 3 solved problems; transmission parameters are the ABCD parameters',
                'ABCD checkpoint',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
