import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 11: Second-order linear ODEs and damping")

with app.setup:
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots
    from scipy.integrate import solve_ivp

    from powersys.plotting import PALETTE
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 11: Second-order linear ODEs and damping

    **Phase 3, ODEs and dynamics.** Time budget: 5 to 6 hours.

    Phase 2 treated the grid as a sequence of steady states: a power flow is a snapshot. Phase 3 asks what
    happens between snapshots. After a fault clears or a generator trips, rotor angles and frequency swing
    before settling, and whether they settle is the stability question that ECE480A9's dynamics topics
    (reinforcement learning for frequency control, neural ODEs) build on. The mathematical object behind those
    swings is the second-order linear ODE, which this week develops from the first-order case up.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | First-order ODEs: RC and RL circuits, time constant | Exponential decay, governor and AGC lags (week 14) |
    | B | $m\ddot x + c\dot x + kx = 0$, characteristic roots, damping regimes | Reading eigenvalues as oscillation modes |
    | C | Forced response: step and sinusoidal inputs, resonance | Forced oscillations, transfer functions (week 12) |
    | D | Analytic solution vs `scipy.integrate.solve_ivp` | Simulating anything nonlinear (week 14) |
    | E | One second-order ODE as two first-order ODEs | State space and eigenvalues (week 13) |
    | F | Linearized swing equation; electromechanical modes | Small-signal stability, ECE480A9 |
    | G | RLC switching transient: energizing a capacitor bank | Switching overvoltages |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. First-order refresher: RC and RL circuits

    A first-order linear ODE with a constant input has the form

    $$\tau\,\frac{dx}{dt} + x = x_\infty \quad\Longrightarrow\quad x(t) = x_\infty + \big(x(0) - x_\infty\big)e^{-t/\tau}.$$

    The **time constant** $\tau$ sets the speed: after $\tau$ the remaining gap has shrunk to $e^{-1} = 36.8\%$,
    after $3\tau$ to $5.0\%$, after $5\tau$ to $0.7\%$. A tangent drawn at $t = 0$ reaches the final value at
    exactly $t = \tau$.

    | Circuit | ODE after a DC source $V_s$ is switched on | $\tau$ | Response |
    |:---|:---|:---|:---|
    | Series RC (capacitor voltage) | $RC\,\dot v_C + v_C = V_s$ | $RC$ | $v_C = V_s(1 - e^{-t/RC})$ |
    | Series RL (inductor current) | $\tfrac{L}{R}\,\dot i + i = V_s/R$ | $L/R$ | $i = \tfrac{V_s}{R}(1 - e^{-tR/L})$ |

    The capacitor resists changes in voltage and the inductor resists changes in current, so those are the
    quantities that are continuous at the switching instant.
    """)
    return


@app.cell
def _():
    fo_circuit = mo.ui.dropdown(["Series RC", "Series RL"], value="Series RC", label="Circuit")
    fo_r = mo.ui.slider(1, 100, step=1, value=20, label="R (Ω)", show_value=True)
    fo_c = mo.ui.slider(100, 5000, step=100, value=1000, label="C (µF)", show_value=True)
    fo_l = mo.ui.slider(10, 2000, step=10, value=400, label="L (mH)", show_value=True)
    return fo_c, fo_circuit, fo_l, fo_r


@app.cell(hide_code=True)
def _(fo_c, fo_circuit, fo_l, fo_r):
    def first_order_view(kind: str, r_ohm: float, c_uf: float, l_mh: float) -> mo.Html:
        """Step response of a series RC or RL circuit driven by a 10 V source.

        Args:
            kind: 'Series RC' or 'Series RL'.
            r_ohm: Resistance in ohms.
            c_uf: Capacitance in microfarads (RC only).
            l_mh: Inductance in millihenries (RL only).

        Returns:
            The rendered view.
        """
        vs = 10.0
        if kind == "Series RC":
            tau = r_ohm * c_uf * 1e-6
            final, qty, unit = vs, "Capacitor voltage v_C", "V"
        else:
            tau = l_mh * 1e-3 / r_ohm
            final, qty, unit = vs / r_ohm, "Inductor current i", "A"
        t = np.linspace(0, 6 * tau, 600)
        x = final * (1 - np.exp(-t / tau))

        fig = go.Figure()
        fig.add_scatter(x=t * 1e3, y=x, mode="lines", line=dict(color=PALETTE[0], width=3), name=qty)
        fig.add_scatter(x=[0, tau * 1e3], y=[0, final], mode="lines", line=dict(color=PALETTE[1], dash="dash"),
                        name="tangent at t = 0")
        for n, color in [(1, PALETTE[2]), (3, PALETTE[3]), (5, PALETTE[4])]:
            fig.add_scatter(x=[n * tau * 1e3], y=[final * (1 - np.exp(-n))], mode="markers+text",
                            marker=dict(size=11, color=color), text=[f"{n}τ: {100 * (1 - np.exp(-n)):.1f}%"],
                            textposition="bottom right", showlegend=False)
        fig.add_hline(y=final, line=dict(color="gray", dash="dot"))
        fig.update_xaxes(title="Time (ms)")
        fig.update_yaxes(title=f"{qty} ({unit})")
        fig.update_layout(title=f"{kind} step response, 10 V source", margin=dict(t=50))

        if kind == "Series RC":
            story = (
                f"τ = RC = {r_ohm} Ω × {c_uf} µF = {tau * 1e3:.1f} ms. The capacitor charges toward {final:.0f} V and "
                f"reaches 95% after 3τ = {3 * tau * 1e3:.1f} ms. Doubling R or C doubles τ: a larger capacitor holds "
                "more charge, and a larger resistor lets it in more slowly."
            )
        else:
            story = (
                f"τ = L/R = {l_mh} mH / {r_ohm} Ω = {tau * 1e3:.1f} ms. The current rises toward V/R = {final:.3f} A and "
                f"reaches 95% after 3τ = {3 * tau * 1e3:.1f} ms. Here a larger R makes the circuit faster (smaller τ) "
                "but lowers the final current."
            )
        sliders = [fo_r, fo_c] if kind == "Series RC" else [fo_r, fo_l]
        return mo.vstack(
            [
                mo.hstack([fo_circuit, *sliders], justify="start", wrap=True),
                show_chart(fig, 360),
                stat_row(
                    [
                        (f"{tau * 1e3:.1f} ms", "time constant τ"),
                        (f"{final:.3g} {unit}", "final value"),
                        (f"{-np.log(0.02) * tau * 1e3:.1f} ms", "time to within 2% (3.9τ)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**time constant** $\tau$: time for the gap to the final value to shrink by $e$ &ensp;|&ensp; "
                    r"**step response**: response to an input that switches from 0 to a constant at $t = 0$"
                ),
            ]
        )

    first_order_view(fo_circuit.value, fo_r.value, fo_c.value, fo_l.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. The second-order homogeneous ODE and its damping regimes

    A mass on a spring with a damper, and a series RLC circuit, obey the same equation:

    | Mechanical | Electrical (series RLC, charge $q$) |
    |:---|:---|
    | $m\ddot x + c\dot x + kx = 0$ | $L\ddot q + R\dot q + q/C = 0$ |
    | mass $m$ (inertia) | inductance $L$ |
    | damping $c$ (friction) | resistance $R$ |
    | stiffness $k$ (spring) | elastance $1/C$ |

    Dividing by the leading coefficient gives the **standard form**

    $$\ddot x + 2\zeta\omega_n\dot x + \omega_n^2 x = 0,
    \qquad \omega_n = \sqrt{k/m} = \frac{1}{\sqrt{LC}},
    \qquad \zeta = \frac{c}{2\sqrt{km}} = \frac{R}{2}\sqrt{\frac{C}{L}}.$$

    The **natural frequency** $\omega_n$ (rad/s) is how fast the system would oscillate with no damping. The
    **damping ratio** $\zeta$ is dimensionless: the actual damping divided by the damping that would just
    prevent oscillation.

    **Characteristic equation.** Guess $x = e^{st}$. Substituting gives $s^2 + 2\zeta\omega_n s + \omega_n^2 = 0$, so

    $$s_{1,2} = -\zeta\omega_n \pm \omega_n\sqrt{\zeta^2 - 1}.$$

    | Regime | $\zeta$ | Roots | Free response |
    |:---|:---|:---|:---|
    | Overdamped | $\zeta > 1$ | two negative real | $A e^{s_1 t} + B e^{s_2 t}$ |
    | Critically damped | $\zeta = 1$ | repeated, $-\omega_n$ | $(A + Bt)\,e^{-\omega_n t}$ |
    | Underdamped | $0 < \zeta < 1$ | complex pair $-\sigma \pm j\omega_d$ | $e^{-\sigma t}(A\cos\omega_d t + B\sin\omega_d t)$ |
    | Undamped | $\zeta = 0$ | $\pm j\omega_n$ | sustained oscillation |
    | Negatively damped | $\zeta < 0$ | right half-plane | growing oscillation (unstable) |

    with decay rate $\sigma = \zeta\omega_n$ and **damped frequency** $\omega_d = \omega_n\sqrt{1 - \zeta^2}$.
    In the complex plane an underdamped root sits at distance $\omega_n$ from the origin, at angle
    $\arccos\zeta$ from the negative real axis. Lines of constant $\zeta$ are therefore rays from the origin, and
    as $\zeta$ goes from 0 to 1 the roots slide along the circle $|s| = \omega_n$ until they meet on the real
    axis at $\zeta = 1$ and split.

    **Step-response metrics** for the underdamped case (input switches from 0 to 1, final value 1):
    peak time $t_p = \pi/\omega_d$, percent overshoot $\%OS = 100\,e^{-\pi\zeta/\sqrt{1-\zeta^2}}$, and 2%
    settling time $t_s \approx 4/(\zeta\omega_n)$, from $e^{-\sigma t_s} \approx 0.02$.
    """)
    return


@app.cell
def _():
    # Tolerance for treating zeta as exactly 1 (critical damping) in the closed-form solutions.
    CRIT_TOL = 1e-9

    def char_roots(zeta: float, wn: float) -> np.ndarray:
        """Roots of s^2 + 2 zeta wn s + wn^2 = 0.

        Args:
            zeta: Damping ratio.
            wn: Natural frequency in rad/s.

        Returns:
            Two complex roots, the one with the larger real part first.
        """
        d = wn * np.sqrt(complex(zeta**2 - 1))
        return np.array([-zeta * wn + d, -zeta * wn - d])

    def free_response(zeta: float, wn: float, x0: float, v0: float, t: np.ndarray) -> np.ndarray:
        """Closed-form solution of x'' + 2 zeta wn x' + wn^2 x = 0.

        Args:
            zeta: Damping ratio (any value except exactly -1).
            wn: Natural frequency in rad/s.
            x0: Initial value x(0).
            v0: Initial slope x'(0).
            t: Times in seconds.

        Returns:
            x(t).
        """
        sigma = zeta * wn
        if abs(zeta - 1) < CRIT_TOL:
            return np.exp(-wn * t) * (x0 + (v0 + wn * x0) * t)
        if abs(zeta) < 1:
            wd = wn * np.sqrt(1 - zeta**2)
            return np.exp(-sigma * t) * (x0 * np.cos(wd * t) + (v0 + sigma * x0) / wd * np.sin(wd * t))
        s1, s2 = char_roots(zeta, wn).real
        a = (v0 - s2 * x0) / (s1 - s2)
        return a * np.exp(s1 * t) + (x0 - a) * np.exp(s2 * t)

    def step_response(zeta: float, wn: float, t: np.ndarray) -> np.ndarray:
        """Unit step response of x'' + 2 zeta wn x' + wn^2 x = wn^2 u(t), starting at rest.

        Args:
            zeta: Damping ratio.
            wn: Natural frequency in rad/s.
            t: Times in seconds.

        Returns:
            x(t), which tends to 1 when the system is stable.
        """
        # The particular solution is the constant 1; the homogeneous part cancels it at t = 0.
        return 1.0 + free_response(zeta, wn, -1.0, 0.0, t)

    def percent_overshoot(zeta: float) -> float:
        """Percent overshoot of the unit step response.

        Args:
            zeta: Damping ratio.

        Returns:
            100 exp(-pi zeta / sqrt(1 - zeta^2)) for 0 <= zeta < 1, 0 for zeta >= 1, inf for zeta < 0.
        """
        if zeta >= 1:
            return 0.0
        if zeta < 0:
            return float("inf")
        return 100 * np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))

    def settling_time(t: np.ndarray, y: np.ndarray, final: float = 1.0, band: float = 0.02) -> float:
        """Time after which y stays within a band around its final value.

        Args:
            t: Times.
            y: Response samples.
            final: Final value.
            band: Half-width of the band as a fraction of the final value.

        Returns:
            Settling time, 0 if always inside the band, or nan if still outside at the last sample.
        """
        outside = np.flatnonzero(np.abs(y - final) > band * abs(final))
        if outside.size == 0:
            return 0.0
        if outside[-1] == len(t) - 1:
            return float("nan")
        return float(t[outside[-1] + 1])

    return char_roots, free_response, percent_overshoot, settling_time, step_response


@app.cell
def _():
    zeta_s = mo.ui.slider(-0.2, 2.0, step=0.01, value=0.2, label="Damping ratio ζ", show_value=True)
    wn_s = mo.ui.slider(0.5, 10, step=0.5, value=2.0, label="Natural frequency ωn (rad/s)", show_value=True)
    return wn_s, zeta_s


@app.cell(hide_code=True)
def _(char_roots, percent_overshoot, settling_time, step_response, wn_s, zeta_s):
    def damping_view(zeta: float, wn: float) -> mo.Html:
        """Characteristic roots on the s-plane beside the unit step response.

        Args:
            zeta: Damping ratio.
            wn: Natural frequency in rad/s.

        Returns:
            The rendered view.
        """
        roots = char_roots(zeta, wn)
        t = np.linspace(0, 15, 3001)
        y = step_response(zeta, wn, t)
        sigma = zeta * wn
        under = abs(zeta) < 1
        wd = wn * np.sqrt(1 - zeta**2) if under else 0.0
        po = percent_overshoot(zeta)
        ts_meas = settling_time(t, y)

        fig = make_subplots(1, 2, column_widths=[0.42, 0.58], horizontal_spacing=0.1,
                            subplot_titles=("Roots in the s-plane", "Unit step response"))
        # Root locus as zeta sweeps from 0 to 2 at this wn, for orientation.
        sweep = np.array([char_roots(z, wn) for z in np.linspace(0, 2, 401)])
        for b in range(2):
            fig.add_scatter(x=sweep[:, b].real, y=sweep[:, b].imag, mode="lines", line=dict(color="#CCCCCC", width=2),
                            hoverinfo="skip", showlegend=False, row=1, col=1)
        th = np.linspace(np.pi / 2, 3 * np.pi / 2, 200)
        fig.add_scatter(x=wn * np.cos(th), y=wn * np.sin(th), mode="lines", line=dict(color="gray", dash="dash", width=1),
                        name="|s| = ωn", hoverinfo="skip", row=1, col=1)
        reach = 1.3 * max(wn, float(np.max(np.abs(roots))))
        for z_ray in (0.05, 0.2, 0.5, 0.707):
            ang = np.arccos(z_ray)
            for sgn in (1, -1):
                fig.add_scatter(x=[0, -reach * np.cos(ang)], y=[0, sgn * reach * np.sin(ang)], mode="lines",
                                line=dict(color=PALETTE[5], width=1, dash="dot"), hoverinfo="skip", showlegend=False,
                                row=1, col=1)
            fig.add_annotation(x=-0.75 * reach * np.cos(ang), y=0.75 * reach * np.sin(ang), text=f"ζ={z_ray}",
                               showarrow=False, font=dict(size=10, color=PALETTE[5]), xref="x", yref="y")
        fig.add_scatter(x=roots.real, y=roots.imag, mode="markers", marker=dict(symbol="x", size=14, color=PALETTE[1]),
                        name="roots", hovertemplate="s = %{x:.3f} %{y:+.3f}j<extra></extra>", row=1, col=1)
        fig.add_vrect(x0=0, x1=0.35 * reach, fillcolor=PALETTE[1], opacity=0.07, line_width=0, row=1, col=1)
        fig.update_xaxes(title="Re s (1/s)", range=[-reach, 0.35 * reach], zeroline=True, row=1, col=1)
        fig.update_yaxes(title="Im s (rad/s)", range=[-reach, reach], zeroline=True, row=1, col=1)

        fig.add_scatter(x=t, y=y, mode="lines", line=dict(color=PALETTE[0], width=2.5), name="x(t)", row=1, col=2)
        if under and zeta > 1e-9:
            env = np.exp(-sigma * t) / np.sqrt(1 - zeta**2)
            for sgn in (1, -1):
                fig.add_scatter(x=t, y=1 + sgn * env, mode="lines", line=dict(color=PALETTE[3], dash="dash", width=1),
                                name="envelope", showlegend=sgn == 1, row=1, col=2)
        fig.add_hrect(y0=0.98, y1=1.02, fillcolor=PALETTE[2], opacity=0.15, line_width=0, row=1, col=2)
        y_top = 2.2 if zeta > 0 else 3.0
        fig.update_yaxes(title="x", range=[-0.2 if zeta > 0 else -1.0, y_top], row=1, col=2)
        fig.update_xaxes(title="Time (s)", row=1, col=2)
        fig.update_layout(margin=dict(t=50), legend=dict(orientation="h", y=-0.2))

        if abs(zeta - 1) < 1e-9:
            regime = "critically damped"
        elif zeta > 1:
            regime = "overdamped"
        elif abs(zeta) < 1e-9:
            regime = "undamped"
        elif zeta > 0:
            regime = "underdamped"
        else:
            regime = "negatively damped (unstable)"

        if regime == "overdamped":
            s_slow = roots[0].real
            story = (
                f"**{regime.capitalize()}.** Two real roots at {roots[0].real:.3f} and {roots[1].real:.3f} 1/s. There is no "
                f"oscillation and no overshoot. The slow root dominates: its time constant 1/|s| = {1 / abs(s_slow):.2f} s "
                f"sets the 2% settling time of {ts_meas:.2f} s. More damping makes the response slower, not faster."
            )
        elif regime == "critically damped":
            story = (
                f"**Critically damped.** A repeated root at -ωn = {-wn:.2f}. This is the fastest response without overshoot; "
                f"2% settling takes {ts_meas:.2f} s, which is {ts_meas * wn:.2f}/ωn."
            )
        elif regime == "underdamped":
            ts_txt = f"{ts_meas:.2f} s" if np.isfinite(ts_meas) else "more than 15 s"
            story = (
                f"**Underdamped.** Roots at {roots[0].real:.3f} ± j{abs(roots[0].imag):.3f}. The response oscillates at the "
                f"damped frequency ωd = {wd:.3f} rad/s ({wd / (2 * np.pi):.3f} Hz, period {2 * np.pi / wd:.2f} s) inside the "
                f"decay envelope $e^{{-{sigma:.3f}t}}$. It overshoots by {po:.1f}% at t = π/ωd = {np.pi / wd:.2f} s. The 2% "
                f"settling time measured from the curve is {ts_txt}, against the estimate 4/(ζωn) = {4 / sigma:.2f} s."
            )
        elif regime == "undamped":
            story = (
                f"**Undamped.** Roots on the imaginary axis at ±j{wn:.2f}. The response oscillates between 0 and 2 forever: "
                "nothing removes energy."
            )
        else:
            story = (
                f"**Negatively damped.** Roots at {roots[0].real:+.3f} ± j{abs(roots[0].imag):.3f}, in the right half-plane "
                f"(shaded). The oscillation grows as $e^{{{-sigma:.3f}t}}$. Physical friction cannot do this, but control "
                "systems can; exercise 6 describes how a fast voltage regulator can add negative damping to a generator."
            )
        return mo.vstack(
            [
                mo.hstack([zeta_s, wn_s], justify="start", gap=2),
                show_chart(fig, 420),
                stat_row(
                    [
                        (regime, "regime"),
                        (f"{wd:.3f} rad/s" if under else "none", "damped frequency ωd"),
                        (f"{po:.1f}%" if np.isfinite(po) else "unbounded", "overshoot"),
                        (f"{ts_meas:.2f} s" if np.isfinite(ts_meas) else "> 15 s", "2% settling time"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**$\omega_n$**: natural frequency &ensp;|&ensp; **$\zeta$**: damping ratio &ensp;|&ensp; "
                    r"**$\sigma = \zeta\omega_n$**: decay rate &ensp;|&ensp; **$\omega_d$**: damped frequency "
                    r"&ensp;|&ensp; **overshoot**: peak above the final value, in percent of the final value"
                ),
            ]
        )

    damping_view(zeta_s.value, wn_s.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Two things to take from the s-plane.** First, the real part of a root is the decay rate and the imaginary
    part is the oscillation frequency, so stability is a statement about the sign of the real parts. Second, the
    *angle* of a root (its $\zeta$ ray) fixes the overshoot and the number of visible oscillations, while its
    *distance* from the origin ($\omega_n$) only rescales time. Move $\omega_n$ with $\zeta$ fixed: the step
    response is the same curve compressed or stretched, and the overshoot does not change. This is why
    oscillation studies quote $\zeta$ and frequency separately.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Forced response: the particular solution

    With an input, $\ddot x + 2\zeta\omega_n\dot x + \omega_n^2x = \omega_n^2 u(t)$, the solution is a
    **particular solution** that matches the input plus a homogeneous solution whose two constants are chosen to
    meet the initial conditions:

    $$x(t) = x_p(t) + x_h(t).$$

    - **Step input** $u = 1$: try a constant, $x_p = 1$. The homogeneous part starts at $-1$ and decays; that is the
      step response of section B.
    - **Sinusoidal input** $u = \cos\omega t$: try $x_p = \operatorname{Re}\{X e^{j\omega t}\}$. Substituting gives,
      with frequency ratio $r = \omega/\omega_n$,

    $$X = \frac{1}{1 - r^2 + j2\zeta r},\qquad
    M = |X| = \frac{1}{\sqrt{(1 - r^2)^2 + (2\zeta r)^2}},\qquad \phi = \angle X .$$

    $M$ is the **amplitude ratio** (steady-state output amplitude per unit input amplitude). For
    $\zeta < 1/\sqrt2$ it peaks at $r = \sqrt{1 - 2\zeta^2}$ with height $1/(2\zeta\sqrt{1-\zeta^2})$:
    **resonance**. The homogeneous part dies out at rate $\zeta\omega_n$, leaving only $x_p$. This is the phasor
    method of week 1 applied to a mechanical or electrical second-order system, and week 12 will call $X$ the
    frequency response of a transfer function.

    The system below has $\omega_n = 2\pi$ rad/s (a 1 Hz natural frequency) and starts at rest.
    """)
    return


@app.cell
def _():
    zeta_f = mo.ui.slider(0.02, 1.0, step=0.01, value=0.1, label="Damping ratio ζ", show_value=True)
    f_force = mo.ui.slider(0.1, 3.0, step=0.05, value=0.8, label="Forcing frequency (Hz)", show_value=True)
    return f_force, zeta_f


@app.cell(hide_code=True)
def _(f_force, free_response, zeta_f):
    def forced_view(zeta: float, f_hz: float) -> mo.Html:
        """Amplitude-ratio curve and the time response to a cosine input from rest.

        Args:
            zeta: Damping ratio.
            f_hz: Forcing frequency in Hz.

        Returns:
            The rendered view.
        """
        wn = 2 * np.pi
        w = 2 * np.pi * f_hz
        r = w / wn
        X = 1 / (1 - r**2 + 2j * zeta * r)
        M, phi = abs(X), np.angle(X)
        t = np.linspace(0, 20, 4001)
        xp = M * np.cos(w * t + phi)
        # Homogeneous part cancels x_p(0) and x_p'(0) so the system starts at rest.
        xh = free_response(zeta, wn, -M * np.cos(phi), M * w * np.sin(phi), t)
        x = xp + xh

        f_grid = np.logspace(-1, np.log10(3), 400)
        r_grid = f_grid / (wn / (2 * np.pi))
        M_grid = 1 / np.sqrt((1 - r_grid**2) ** 2 + (2 * zeta * r_grid) ** 2)

        fig = make_subplots(1, 2, column_widths=[0.4, 0.6], horizontal_spacing=0.1,
                            subplot_titles=("Amplitude ratio M vs forcing frequency", "Response to cos(ωt) from rest"))
        fig.add_scatter(x=f_grid, y=M_grid, mode="lines", line=dict(color=PALETTE[0], width=2.5), name="M(f)", row=1, col=1)
        fig.add_scatter(x=[f_hz], y=[M], mode="markers", marker=dict(size=12, color=PALETTE[1]), name="now", row=1, col=1)
        has_peak = zeta < 1 / np.sqrt(2)
        if has_peak:
            r_pk = np.sqrt(1 - 2 * zeta**2)
            M_pk = 1 / (2 * zeta * np.sqrt(1 - zeta**2))
            fig.add_scatter(x=[r_pk], y=[M_pk], mode="markers", marker=dict(size=10, color=PALETTE[3], symbol="diamond"),
                            name="resonant peak", row=1, col=1)
        fig.update_xaxes(type="log", title="Forcing frequency (Hz)", row=1, col=1)
        fig.update_yaxes(type="log", title="M", row=1, col=1)

        fig.add_scatter(x=t, y=np.cos(w * t), mode="lines", line=dict(color="#BBBBBB", width=1), name="input cos(ωt)", row=1, col=2)
        fig.add_scatter(x=t, y=x, mode="lines", line=dict(color=PALETTE[0], width=2), name="x(t) total", row=1, col=2)
        fig.add_scatter(x=t, y=xp, mode="lines", line=dict(color=PALETTE[1], width=1.5, dash="dash"), name="x_p steady state",
                        row=1, col=2)
        fig.update_xaxes(title="Time (s)", row=1, col=2)
        fig.update_layout(margin=dict(t=50), legend=dict(orientation="h", y=-0.2))

        lag = -np.degrees(phi)
        if r < 0.7:
            where = "below resonance: the output follows the input nearly in phase with amplitude close to the static value 1"
        elif r <= 1.3:
            where = "near resonance: the amplitude is set almost entirely by the damping, and the lag passes through 90°"
        else:
            where = "above resonance: inertia dominates, the amplitude falls roughly as 1/r², and the lag approaches 180°"
        peak_txt = (
            f" The resonant peak for this ζ is M = {M_pk:.2f} at {r_pk:.3f} Hz."
            if has_peak
            else " With ζ ≥ 0.707 there is no resonant peak; M falls monotonically."
        )
        story = (
            f"Forcing at {f_hz:.2f} Hz (r = {r:.2f}) is {where}. Here M = {M:.3f} and the output lags the input by "
            f"{lag:.1f}°.{peak_txt} The start-up transient decays with time constant 1/(ζωn) = {1 / (zeta * wn):.2f} s; "
            "until it has gone, the total response is the forced oscillation plus a decaying oscillation at the damped "
            "natural frequency, which is why the early cycles look irregular."
        )
        return mo.vstack(
            [
                mo.hstack([zeta_f, f_force], justify="start", gap=2),
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{r:.2f}", "frequency ratio r"),
                        (f"{M:.3f}", "amplitude ratio M"),
                        (f"{lag:.1f}°", "phase lag"),
                        (f"{1 / (zeta * wn):.2f} s", "transient time constant"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**particular solution**: one solution that matches the input &ensp;|&ensp; "
                    r"**amplitude ratio** $M$: steady output amplitude over input amplitude &ensp;|&ensp; "
                    r"**resonance**: the peak in $M$ near $\omega_n$ when damping is light"
                ),
            ]
        )

    forced_view(zeta_f.value, f_force.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Power systems reading.** A forced oscillation is a periodic disturbance injected by some device, for example a
    control loop oscillating at a fixed frequency. If its frequency lands near a lightly damped electromechanical
    mode (section F), the grid amplifies it by the factor $M$, which is about $1/(2\zeta)$ at resonance. With
    $\zeta = 5\%$ that factor is 10. Locating the source of a forced oscillation from synchrophasor data is an
    active application of signal processing and ML.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Analytic solution vs `scipy.integrate.solve_ivp`

    Closed forms exist only for linear constant-coefficient equations. The swing equation in week 14 is
    nonlinear ($\sin\delta$), so it has to be integrated numerically. Before trusting a solver there, check it
    here, where the exact answer is known.

    `solve_ivp` integrates first-order systems $\dot{\mathbf y} = f(t, \mathbf y)$, so the second-order ODE is
    rewritten with $y_1 = x$, $y_2 = \dot x$ (section E develops this). The test problem is
    $\ddot x + 2\zeta\omega_n\dot x + \omega_n^2x = 0$ with $\zeta = 0.1$, $\omega_n = 2\pi$ rad/s, $x(0) = 1$,
    $\dot x(0) = 0$ over 10 s. The solver chooses its own step sizes to keep the estimated local error below
    `atol + rtol * |y|`; the markers show where it stepped.
    """)
    return


@app.cell
def _():
    def second_order_rhs(t: float, y: np.ndarray, zeta: float, wn: float) -> list[float]:
        """Right-hand side of x'' + 2 zeta wn x' + wn^2 x = 0 as a first-order system.

        Args:
            t: Time (unused; the system is time-invariant).
            y: State [x, x'].
            zeta: Damping ratio.
            wn: Natural frequency in rad/s.

        Returns:
            [x', x''].
        """
        return [y[1], -2 * zeta * wn * y[1] - wn**2 * y[0]]

    ivp_method = mo.ui.dropdown(["RK45", "RK23", "DOP853", "Radau", "LSODA"], value="RK45", label="Method")
    ivp_rtol = mo.ui.slider(steps=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10], value=1e-3, label="rtol", show_value=True)
    return ivp_method, ivp_rtol, second_order_rhs


@app.cell(hide_code=True)
def _(free_response, ivp_method, ivp_rtol, second_order_rhs):
    def solver_view(method: str, rtol: float) -> mo.Html:
        """Compare solve_ivp with the closed-form free response.

        Args:
            method: solve_ivp method name.
            rtol: Relative tolerance; atol is rtol / 1000.

        Returns:
            The rendered view.
        """
        zeta, wn, t_end = 0.1, 2 * np.pi, 10.0
        sol = solve_ivp(second_order_rhs, (0, t_end), [1.0, 0.0], method=method, rtol=rtol, atol=rtol * 1e-3,
                        args=(zeta, wn), dense_output=True)
        t = np.linspace(0, t_end, 2001)
        exact = free_response(zeta, wn, 1.0, 0.0, t)
        numeric = sol.sol(t)[0]
        err = np.abs(numeric - exact)
        n_steps = len(sol.t) - 1

        fig = make_subplots(2, 1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.08)
        fig.add_scatter(x=t, y=exact, mode="lines", line=dict(color=PALETTE[0], width=2.5), name="analytic", row=1, col=1)
        fig.add_scatter(x=t, y=numeric, mode="lines", line=dict(color=PALETTE[1], width=1.5, dash="dash"),
                        name="solve_ivp (dense output)", row=1, col=1)
        fig.add_scatter(x=sol.t, y=sol.y[0], mode="markers", marker=dict(color=PALETTE[1], size=6),
                        name="solver steps", row=1, col=1)
        fig.add_scatter(x=t, y=np.maximum(err, 1e-17), mode="lines", line=dict(color=PALETTE[3]), name="|error|", row=2, col=1)
        fig.update_yaxes(title="x", row=1, col=1)
        fig.update_yaxes(title="|error|", type="log", exponentformat="e", row=2, col=1)
        fig.update_xaxes(title="Time (s)", row=2, col=1)
        fig.update_layout(margin=dict(t=30), legend=dict(orientation="h", y=1.08))

        return mo.vstack(
            [
                mo.hstack([ivp_method, ivp_rtol], justify="start", gap=2),
                show_chart(fig, 460),
                stat_row(
                    [
                        (f"{n_steps}", "solver steps"),
                        (f"{sol.nfev}", "function evaluations"),
                        (f"{err.max():.2e}", "max |error|"),
                        (f"{t_end / n_steps * 1e3:.1f} ms", "mean step size"),
                    ]
                ),
                mo.md(
                    f"{method} with rtol = {rtol:g} takes {n_steps} steps over {t_end:.0f} s, i.e. about "
                    f"{n_steps / (t_end * wn * np.sqrt(1 - zeta**2) / (2 * np.pi)):.1f} steps per oscillation period, "
                    f"and the largest error is {err.max():.2e}. "
                    + (
                        "At this loose tolerance the error is visible on the plot and grows with time as phase errors "
                        "accumulate. Tighten rtol and watch the step count rise and the error fall."
                        if err.max() > 1e-3
                        else "The error is far below anything visible. The cost is the number of function evaluations, "
                        "which matters when the right-hand side is a large network model or a neural network."
                    )
                ),
                terms(
                    r"**rtol / atol**: relative and absolute local error tolerances &ensp;|&ensp; **dense output**: "
                    r"interpolant between steps &ensp;|&ensp; **implicit method** (Radau): solves an equation at each "
                    r"step, which keeps stiff problems stable at large steps"
                ),
            ]
        )

    solver_view(ivp_method.value, ivp_rtol.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **ECE480A9 connection: neural ODEs.** A neural ODE replaces the hand-written right-hand side $f(t, \mathbf y)$
    with a neural network and trains it by integrating through a solver like this one. The solver's tolerance is
    then part of the model: a loose tolerance makes training cheap but adds error that the network may learn to
    compensate. Checking a solver against a known analytic case, as above, is the same habit applied there.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. One second-order ODE as two first-order ODEs

    With the state $\mathbf y = [x,\ \dot x]^\top$, the standard form becomes

    $$
    \dot{\mathbf y} = \underbrace{\begin{bmatrix} 0 & 1 \\ -\omega_n^2 & -2\zeta\omega_n \end{bmatrix}}_{\mathbf{A}}\mathbf y .
    $$

    The eigenvalues of $\mathbf A$ solve $\det(s\mathbf I - \mathbf A) = s^2 + 2\zeta\omega_n s + \omega_n^2 = 0$:
    exactly the characteristic roots of section B. Week 13 generalizes this. A power system with many
    generators is a large $\mathbf A$ matrix, and each complex eigenvalue pair is one oscillation mode with its own
    $\omega_n$ and $\zeta$. The phase plane plots $\dot x$ against $x$: underdamped trajectories spiral into the
    origin, overdamped ones approach it without circling.
    """)
    return


@app.cell
def _(char_roots, free_response):
    _rows = []
    _fig = go.Figure()
    _t = np.linspace(0, 12, 2000)
    for _c, _zeta in enumerate([0.1, 0.5, 1.5]):
        _A = np.array([[0.0, 1.0], [-1.0, -2 * _zeta]])  # wn = 1 rad/s
        _eig = np.sort_complex(np.linalg.eigvals(_A))
        _roots = np.sort_complex(char_roots(_zeta, 1.0))
        _rows.append(
            {
                "zeta": _zeta,
                "eigenvalues of A": ", ".join(f"{e.real:.4f}{e.imag:+.4f}j" for e in _eig),
                "characteristic roots": ", ".join(f"{s.real:.4f}{s.imag:+.4f}j" for s in _roots),
                "max difference": float(np.max(np.abs(_eig - _roots))),
            }
        )
        _x = free_response(_zeta, 1.0, 1.0, 0.0, _t)
        _v = np.gradient(_x, _t)
        _fig.add_scatter(x=_x, y=_v, mode="lines", line=dict(color=PALETTE[_c], width=2.5), name=f"ζ = {_zeta}")
    _fig.add_scatter(x=[1.0], y=[0.0], mode="markers", marker=dict(size=10, color="black"), name="start (1, 0)")
    _fig.update_xaxes(title="x", zeroline=True)
    _fig.update_yaxes(title="dx/dt", zeroline=True, scaleanchor="x", scaleratio=1)
    _fig.update_layout(title="Phase plane, ωn = 1 rad/s", margin=dict(t=50))
    mo.vstack([pl.DataFrame(_rows).with_columns(pl.col("max difference").map_elements(lambda v: f"{v:.1e}", return_dtype=pl.String)),
               show_chart(_fig, 420)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Power systems: the linearized swing equation

    A synchronous generator's rotor angle $\delta$ (electrical radians, relative to a synchronously rotating
    reference) obeys Newton's second law for rotation, written in per unit:

    $$\frac{2H}{\omega_s}\,\ddot\delta = P_m - P_e(\delta) - D\,\dot\delta,
    \qquad P_e = \frac{EV}{X}\sin\delta,$$

    with inertia constant $H$ (seconds of rated output stored as kinetic energy), synchronous speed
    $\omega_s = 2\pi \cdot 60$ rad/s, mechanical power $P_m$, and damping coefficient $D$. For small deviations
    $\Delta\delta$ around the operating angle $\delta_0$, $\sin(\delta_0 + \Delta\delta) \approx \sin\delta_0 + \cos\delta_0\,\Delta\delta$,
    and the equilibrium terms cancel:

    $$\frac{2H}{\omega_s}\,\Delta\ddot\delta + D\,\Delta\dot\delta + K_s\,\Delta\delta = 0,
    \qquad K_s = \frac{EV}{X}\cos\delta_0 .$$

    This is $m\ddot x + c\dot x + kx = 0$ with $m = 2H/\omega_s$, $c = D$, $k = K_s$. So

    $$\omega_n = \sqrt{\frac{\omega_s K_s}{2H}},\qquad \zeta = \frac{D}{2}\sqrt{\frac{\omega_s}{2HK_s}} .$$

    $K_s$ is the **synchronizing power coefficient**, the slope of the power-angle curve: it is the spring.
    Inertia $H$ is the mass. $D$ here is per electrical rad/s; machine data usually quote
    $D_\text{pu} = \omega_s D$ (per unit power per per-unit speed), which the slider below uses.

    The resulting **electromechanical modes** are typically 0.1 to 2 Hz: roughly 0.7 to 2 Hz for one plant
    swinging against the rest of the system (a local mode, which is what this single-machine model has) and
    0.1 to 0.8 Hz for groups of plants swinging against each other across a weak tie (inter-area modes).
    Grid operators watch the damping ratio of these modes. A damping ratio of **about 5% or more is a common
    rule of thumb** for acceptable small-signal damping; it is a planning guideline, not a physical threshold.

    The view uses $E = 1.1$ pu behind $X = 0.5$ pu to an infinite bus at $V = 1.0$ pu, and starts the rotor
    $5°$ away from equilibrium.
    """)
    return


@app.cell
def _():
    sw_h = mo.ui.slider(1.0, 10.0, step=0.5, value=4.0, label="Inertia H (s)", show_value=True)
    sw_d = mo.ui.slider(-5.0, 40.0, step=0.5, value=5.0, label="Damping D_pu", show_value=True)
    sw_p = mo.ui.slider(0.1, 2.1, step=0.05, value=0.8, label="Loading P0 (pu)", show_value=True)
    return sw_d, sw_h, sw_p


@app.cell(hide_code=True)
def _(char_roots, free_response, sw_d, sw_h, sw_p):
    def swing_view(H: float, d_pu: float, p0: float) -> mo.Html:
        """Small-signal rotor-angle mode of a generator on an infinite bus.

        Args:
            H: Inertia constant in seconds.
            d_pu: Damping in per unit power per per-unit speed.
            p0: Pre-disturbance electrical power in per unit.

        Returns:
            The rendered view.
        """
        E, V, X, ws = 1.1, 1.0, 0.5, 2 * np.pi * 60
        p_max = E * V / X
        delta0 = np.arcsin(p0 / p_max)
        Ks = p_max * np.cos(delta0)
        m, c = 2 * H / ws, d_pu / ws
        wn = np.sqrt(Ks / m)
        zeta = c / (2 * np.sqrt(m * Ks))
        roots = char_roots(zeta, wn)
        t = np.linspace(0, 10, 3001)
        ddelta = free_response(zeta, wn, 5.0, 0.0, t)  # degrees: the ODE is linear, so units carry through
        under = abs(zeta) < 1
        fd = wn * np.sqrt(1 - zeta**2) / (2 * np.pi) if under else 0.0

        fig = make_subplots(1, 2, column_widths=[0.4, 0.6], horizontal_spacing=0.1,
                            subplot_titles=("Mode in the s-plane", "Rotor-angle deviation Δδ(t)"))
        reach = 1.3 * max(wn, float(np.max(np.abs(roots))))
        for z_ray, color, name in [(0.05, PALETTE[1], "ζ = 5% ray"), (0.0, "gray", "ζ = 0")]:
            ang = np.arccos(z_ray)
            fig.add_scatter(x=[0, -reach * np.cos(ang), None, 0, -reach * np.cos(ang)],
                            y=[0, reach * np.sin(ang), None, 0, -reach * np.sin(ang)], mode="lines",
                            line=dict(color=color, dash="dash", width=1.5), name=name, row=1, col=1)
        fig.add_scatter(x=roots.real, y=roots.imag, mode="markers", marker=dict(symbol="x", size=14, color=PALETTE[0]),
                        name="mode", row=1, col=1)
        fig.update_xaxes(title="Re s (1/s)", range=[-0.6 * reach, 0.3 * reach], zeroline=True, row=1, col=1)
        fig.update_yaxes(title="Im s (rad/s)", range=[-reach, reach], row=1, col=1)
        fig.add_scatter(x=t, y=ddelta, mode="lines", line=dict(color=PALETTE[0], width=2.5), name="Δδ (deg)", row=1, col=2)
        if under and zeta > 0:
            env = 5.0 * np.exp(-zeta * wn * t) / np.sqrt(1 - zeta**2)
            fig.add_scatter(x=np.concatenate([t, [None], t]), y=np.concatenate([env, [None], -env]), mode="lines",
                            line=dict(color=PALETTE[3], dash="dot", width=1), name="envelope", row=1, col=2)
        fig.update_xaxes(title="Time (s)", row=1, col=2)
        fig.update_yaxes(title="Δδ (degrees)", range=[-8, 8] if zeta >= 0 else None, row=1, col=2)
        fig.update_layout(margin=dict(t=50), legend=dict(orientation="h", y=-0.2))

        if zeta < 0:
            verdict = (
                "The damping ratio is negative: the oscillation grows and the generator would lose synchronism "
                "unless a controller (a power system stabilizer) restores positive damping."
            )
        elif abs(zeta) < 1e-9:
            verdict = "With D = 0 the mode is undamped: the rotor would swing indefinitely after any disturbance."
        elif zeta < 0.05:
            verdict = (
                f"ζ = {100 * zeta:.1f}% is below the 5% rule of thumb. The amplitude halves only every "
                f"{np.log(2) / (zeta * wn):.1f} s, so a planner would ask for more damping, "
                "typically from a power system stabilizer."
            )
        elif zeta < 1:
            verdict = (
                f"ζ = {100 * zeta:.1f}% meets the 5% rule of thumb; the amplitude halves every "
                f"{np.log(2) / (zeta * wn):.2f} s."
            )
        else:
            verdict = f"ζ = {zeta:.2f} ≥ 1: overdamped, no oscillation. Real machines are far from this."
        story = (
            f"At P0 = {p0:.2f} pu the rotor sits at δ0 = {np.degrees(delta0):.1f}° on a power-angle curve with peak "
            f"{p_max:.1f} pu, so the synchronizing coefficient is K_s = {Ks:.3f} pu/rad. With H = {H:.1f} s the undamped "
            f"natural frequency is {wn / (2 * np.pi):.2f} Hz"
            + (f" and the damped mode oscillates at {fd:.2f} Hz. " if under else ". ")
            + verdict
            + " Raise P0 toward the maximum and K_s shrinks: the spring weakens, the mode slows, and at P0 = "
            f"{p_max:.1f} pu it vanishes, which is the steady-state stability limit."
        )
        return mo.vstack(
            [
                mo.hstack([sw_h, sw_d, sw_p], justify="start", wrap=True),
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{np.degrees(delta0):.1f}°", "operating angle δ0"),
                        (f"{Ks:.3f}", "K_s (pu/rad)"),
                        (f"{wn / (2 * np.pi):.2f} Hz", "natural frequency fn"),
                        (f"{100 * zeta:.1f}%", "damping ratio ζ"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**inertia constant** $H$: stored kinetic energy at rated speed divided by rating (s) &ensp;|&ensp; "
                    r"**synchronizing coefficient** $K_s = dP_e/d\delta$ &ensp;|&ensp; **infinite bus**: a bus whose "
                    r"voltage and frequency do not change &ensp;|&ensp; **local mode**: one plant against the system"
                ),
            ]
        )

    swing_view(sw_h.value, sw_d.value, sw_p.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Market and operations reading.** Inertia $H$ sits under the square root in $\omega_n$ and in $\zeta$. As
    inverter-based resources displace synchronous machines, system inertia falls, which raises mode frequencies
    and changes damping, and also makes the frequency fall faster after a generator trip (week 14). Fast frequency
    response and synthetic inertia products exist because of this equation. In ECE480A9, reinforcement learning
    for frequency response trains a controller against a simulator built on the full nonlinear version of this
    equation.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. An RLC switching transient: energizing a capacitor bank

    Closing a breaker onto a discharged capacitor bank connects it to the source through the source inductance:
    a series RLC circuit driven by the 60 Hz voltage. The bank here is on a 13.8 kV system (peak phase voltage
    $V_m = 13.8\sqrt{2/3}$ kV), with source inductance $L = 2$ mH and bank capacitance $C = 50\ \mu$F per phase.
    Its natural frequency $1/(2\pi\sqrt{LC})$ is several times 60 Hz, so over the first few milliseconds the
    source looks nearly constant and the capacitor voltage follows the **step response** of section B: with
    light damping it overshoots to almost twice the source voltage.

    Two practical controls appear as widgets: a **pre-insertion resistor** (adding $R$ raises
    $\zeta = \tfrac{R}{2}\sqrt{C/L}$) and the **closing instant** (closing at a voltage zero means there is no
    step to respond to; controlled switching devices do this). The full AC case is integrated with `solve_ivp`
    using the state $[v_C,\ i]$: $C\dot v_C = i$ and $L\,\dot i = v_s(t) - Ri - v_C$.
    """)
    return


@app.cell
def _():
    cap_r = mo.ui.slider(0.2, 20.0, step=0.2, value=0.6, label="Series resistance R (Ω)", show_value=True)
    cap_close = mo.ui.dropdown(["voltage peak", "voltage zero"], value="voltage peak", label="Breaker closes at")
    return cap_close, cap_r


@app.cell(hide_code=True)
def _(cap_close, cap_r, step_response):
    def switching_view(r_ohm: float, close_at: str) -> mo.Html:
        """Capacitor-bank energization transient, solve_ivp vs the step approximation.

        Args:
            r_ohm: Series resistance in ohms.
            close_at: 'voltage peak' or 'voltage zero'.

        Returns:
            The rendered view.
        """
        L, C, f = 2e-3, 50e-6, 60.0
        vm = 13.8e3 * np.sqrt(2 / 3)
        w = 2 * np.pi * f
        theta = 0.0 if close_at == "voltage peak" else -np.pi / 2
        wn = 1 / np.sqrt(L * C)
        zeta = r_ohm / 2 * np.sqrt(C / L)

        def rhs(t: float, y: np.ndarray) -> list[float]:
            """State derivative [dv_C/dt, di/dt] for the series RLC with an AC source.

            Args:
                t: Time in seconds.
                y: State [v_C, i].

            Returns:
                Derivatives.
            """
            vs = vm * np.cos(w * t + theta)
            return [y[1] / C, (vs - r_ohm * y[1] - y[0]) / L]

        t = np.linspace(0, 0.025, 5001)
        sol = solve_ivp(rhs, (0, t[-1]), [0.0, 0.0], method="DOP853", rtol=1e-9, atol=1e-6, t_eval=t)
        vc, i = sol.y
        v_step = vm * np.cos(theta) * step_response(zeta, wn, t)

        fig = go.Figure()
        fig.add_scatter(x=t * 1e3, y=vm * np.cos(w * t + theta) / 1e3, mode="lines",
                        line=dict(color="#BBBBBB", width=1.5), name="source voltage")
        fig.add_scatter(x=t * 1e3, y=vc / 1e3, mode="lines", line=dict(color=PALETTE[0], width=2.5),
                        name="capacitor voltage (solve_ivp, AC source)")
        fig.add_scatter(x=t * 1e3, y=v_step / 1e3, mode="lines", line=dict(color=PALETTE[1], width=1.5, dash="dash"),
                        name="step approximation (source frozen at closing value)")
        fig.add_hline(y=2 * vm / 1e3, line=dict(color="gray", dash="dot"), annotation_text="2 × Vm")
        fig.add_hline(y=-2 * vm / 1e3, line=dict(color="gray", dash="dot"))
        fig.update_xaxes(title="Time after closing (ms)")
        fig.update_yaxes(title="Voltage (kV)")
        fig.update_layout(title="Capacitor-bank energization", margin=dict(t=50), legend=dict(orientation="h", y=-0.25))

        peak_ratio = np.abs(vc).max() / vm
        i_peak = np.abs(i).max()
        # Compare first peaks: the step approximation is only meant to hold until the first peak of the ringing.
        first = t < (1.5 * np.pi / (wn * np.sqrt(1 - zeta**2)) if zeta < 1 else 1 / (4 * f))
        peak_step, peak_ac = v_step[first].max() / vm, vc[first].max() / vm
        story = (
            f"With R = {r_ohm:.1f} Ω the damping ratio is ζ = {zeta:.3f} and the transient rings at "
            f"{wn * np.sqrt(max(1 - zeta**2, 0)) / (2 * np.pi):.0f} Hz on top of the 60 Hz wave. "
            if zeta < 1
            else f"With R = {r_ohm:.1f} Ω the damping ratio is ζ = {zeta:.2f}, so the circuit is overdamped and does not ring. "
        )
        story += (
            f"The capacitor voltage peaks at {peak_ratio:.2f} times the source peak and the inrush current at "
            f"{i_peak / 1e3:.2f} kA. "
        )
        if close_at == "voltage peak" and zeta >= 1:
            story += (
                "With this much resistance the capacitor voltage rises to the source without overshoot; the resistor "
                "absorbs the energy that would otherwise ring between L and C."
            )
        elif close_at == "voltage peak":
            story += (
                f"For the first peak the step approximation predicts {peak_step:.2f} × Vm and the AC simulation gives "
                f"{peak_ac:.2f} × Vm. After that the two drift apart because the source does not stay at its peak. "
                "Increase R to see how a pre-insertion resistor trades a little energy loss for a lower overvoltage."
            )
        else:
            story += (
                "Closing at the voltage zero leaves almost no step for the circuit to respond to, so the overshoot "
                "nearly disappears even with little damping. This is the idea behind controlled (point-on-wave) switching."
            )
        return mo.vstack(
            [
                mo.hstack([cap_r, cap_close], justify="start", gap=2),
                show_chart(fig, 420),
                stat_row(
                    [
                        (f"{zeta:.3f}", "damping ratio ζ"),
                        (f"{wn / (2 * np.pi):.0f} Hz", "natural frequency fn"),
                        (f"{peak_ratio:.2f} × Vm", "peak capacitor voltage"),
                        (f"{i_peak / 1e3:.2f} kA", "peak inrush current"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**energization**: closing a breaker onto de-energized equipment &ensp;|&ensp; "
                    r"**pre-insertion resistor**: resistor in series for the first few milliseconds after closing "
                    r"&ensp;|&ensp; **inrush current**: the transient current at energization"
                ),
            ]
        )

    switching_view(cap_r.value, cap_close.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** An RC circuit has $R = 10\ \text{k}\Omega$ and $C = 100\ \mu$F and is switched onto a DC
    source at $t = 0$. How many seconds until the capacitor voltage reaches 95% of its final value?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("time to 95% (s)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _tau = 10e3 * 100e-6
    _t95 = -np.log(0.05) * _tau
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _t95, unit="s", hint="Solve 1 - exp(-t/τ) = 0.95 for t."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\tau = RC = 10^4 \cdot 10^{{-4}} = {_tau:.1f}$ s. Setting $e^{{-t/\tau}} = 0.05$ gives
    $t = \tau\ln 20 = {_t95:.3f}$ s, which is the "$3\tau$" rule of thumb made exact.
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
    **Exercise 2.** A system obeys $2\ddot x + 4\dot x + 50x = 0$. Find its damping ratio $\zeta$.
    """)
    return


@app.cell
def _():
    ex2 = answer_box("ζ")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _m, _c, _k = 2.0, 4.0, 50.0
    _wn = np.sqrt(_k / _m)
    _zeta = _c / (2 * np.sqrt(_k * _m))
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _zeta, hint="ζ = c / (2 sqrt(k m))."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Divide by $m = 2$: $\ddot x + 2\dot x + 25x = 0$, so $\omega_n^2 = 25$, $\omega_n = {_wn:.0f}$ rad/s, and
    $2\zeta\omega_n = 2$ gives $\zeta = {_zeta:.2f}$. Equivalently $\zeta = c/(2\sqrt{{km}}) = 4/(2\sqrt{{100}})$.
    The damped frequency is $\omega_d = {_wn * np.sqrt(1 - _zeta**2):.3f}$ rad/s.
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
    **Exercise 3.** What is the percent overshoot of the unit step response when $\zeta = 0.3$?
    """)
    return


@app.cell
def _():
    ex3 = answer_box("overshoot (%)")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3, percent_overshoot):
    _po = percent_overshoot(0.3)
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _po, unit="%", hint="%OS = 100 exp(-π ζ / sqrt(1 - ζ²))."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\%OS = 100\exp(-\pi \cdot 0.3/\sqrt{{1 - 0.09}}) = 100\exp({-np.pi * 0.3 / np.sqrt(0.91):.4f}) = {_po:.2f}\%$.
    Overshoot depends only on $\zeta$, not on $\omega_n$. Set $\zeta = 0.3$ in the section B view to confirm.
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
    **Exercise 4.** A series RLC circuit has $L = 0.1$ H and $C = 10\ \mu$F. What resistance, in ohms, makes it
    critically damped?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("R (Ω)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4):
    _r_crit = 2 * np.sqrt(0.1 / 10e-6)
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _r_crit, unit="Ω", hint="Set ζ = (R/2) sqrt(C/L) = 1."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\zeta = \tfrac{{R}}{{2}}\sqrt{{C/L}} = 1$ gives $R = 2\sqrt{{L/C}} = 2\sqrt{{0.1/10^{{-5}}}} = {_r_crit:.0f}\ \Omega$.
    The quantity $\sqrt{{L/C}}$ is the circuit's characteristic impedance; for a transmission line the same ratio
    of per-length $L$ and $C$ is the surge impedance from week 6. The natural frequency is
    $1/\sqrt{{LC}} = {1 / np.sqrt(0.1 * 10e-6):.0f}$ rad/s.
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
    **Exercise 5.** A 60 Hz generator has $H = 4$ s and operates with synchronizing coefficient
    $K_s = 1.2$ pu/rad. Neglecting damping, what is the natural frequency of its rotor-angle oscillation, in Hz?
    """)
    return


@app.cell
def _():
    ex5 = answer_box("fn (Hz)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5):
    _ws = 2 * np.pi * 60
    _wn = np.sqrt(_ws * 1.2 / (2 * 4.0))
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _wn / (2 * np.pi), unit="Hz", hint="ωn = sqrt(ωs Ks / (2H)), then divide by 2π."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\omega_n = \sqrt{{\omega_s K_s/(2H)}} = \sqrt{{{_ws:.1f} \cdot 1.2 / 8}} = {_wn:.3f}$ rad/s, so
    $f_n = \omega_n/(2\pi) = {_wn / (2 * np.pi):.3f}$ Hz, inside the 0.7 to 2 Hz range typical of local modes.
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
    **Exercise 6 (concept).** Friction and resistance always remove energy, so a physical mass-spring-damper
    cannot have $\zeta < 0$. Yet power system engineers analyze electromechanical modes with negative damping.
    Where can negative damping come from, and how does the linear ODE view expose it?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    In the swing equation, the "damping" term is whatever part of the electrical torque is proportional to speed
    deviation. Controls change it. A fast, high-gain automatic voltage regulator (excitation system) responds to the
    terminal voltage dip that accompanies a rotor swing, and the phase lag of the excitation loop can produce an
    electrical torque component that opposes the damping torque. The net coefficient on $\Delta\dot\delta$ can then be
    negative, so the roots cross into the right half-plane and oscillations grow. Power system stabilizers add a
    supplementary signal to the exciter to restore positive damping.

    The linear view exposes this because damping is the sign and size of one coefficient, and stability
    is the sign of the real part of the roots (eigenvalues in week 13). Small-signal stability studies compute
    those eigenvalues for the whole network model and report the frequency and damping ratio of each mode.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: natural frequency, damping ratio and overshoot

    Complete `my_second_order_metrics` below. It receives the coefficients of

    $$a_2\ddot x + a_1\dot x + a_0x = a_0\,u(t),$$

    a second-order system with unit DC gain driven by a unit step, and returns a tuple
    `(omega_n, zeta, percent_overshoot)`, with `omega_n` in rad/s and overshoot in percent (0 when $\zeta \ge 1$).

    The check compares your values with the reference formulas on six test systems, including a series RLC and two
    cases without overshoot, and shows the overshoot measured from a `solve_ivp` simulation of each step response
    as an independent check of the formula.
    """)
    return


@app.cell
def _():
    def my_second_order_metrics(a2: float, a1: float, a0: float) -> tuple[float, float, float] | None:
        """Natural frequency, damping ratio and overshoot of a2 x'' + a1 x' + a0 x = a0 u(t).

        Args:
            a2: Coefficient of x''.
            a1: Coefficient of x'.
            a0: Coefficient of x (and of the step input).

        Returns:
            (omega_n in rad/s, zeta, percent overshoot), or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: divide through by a2 and match to x'' + 2 zeta wn x' + wn^2 x = wn^2 u(t).
        return None

    return (my_second_order_metrics,)


@app.cell
def _(percent_overshoot):
    def second_order_metrics_reference(a2: float, a1: float, a0: float) -> tuple[float, float, float]:
        """Reference (omega_n, zeta, percent overshoot) for a2 x'' + a1 x' + a0 x = a0 u(t).

        Args:
            a2: Coefficient of x''.
            a1: Coefficient of x'.
            a0: Coefficient of x (and of the step input).

        Returns:
            Natural frequency in rad/s, damping ratio, and percent overshoot.
        """
        wn = np.sqrt(a0 / a2)
        zeta = a1 / (2 * np.sqrt(a0 * a2))
        return float(wn), float(zeta), float(percent_overshoot(zeta))

    def simulated_overshoot(a2: float, a1: float, a0: float) -> float:
        """Percent overshoot measured from a solve_ivp simulation of the unit step response.

        Args:
            a2: Coefficient of x''.
            a1: Coefficient of x'.
            a0: Coefficient of x (and of the step input).

        Returns:
            100 (max x - 1), floored at 0.
        """
        wn, zeta, _ = second_order_metrics_reference(a2, a1, a0)
        # Long enough for the first peak (pi / wd) and for a slow overdamped root to approach 1.
        t_end = 3 * np.pi / (wn * np.sqrt(1 - zeta**2)) if zeta < 1 else 20 / (wn * (zeta - np.sqrt(zeta**2 - 1)) + 1e-12)
        sol = solve_ivp(lambda t, y: [y[1], (a0 * (1 - y[0]) - a1 * y[1]) / a2], (0, t_end), [0.0, 0.0],
                        method="DOP853", rtol=1e-11, atol=1e-13, dense_output=True)
        x = sol.sol(np.linspace(0, t_end, 200001))[0]
        return float(max(100 * (x.max() - 1), 0.0))

    checkpoint_systems = pl.DataFrame(
        {
            "system": ["5% damping", "exercise 2", "moderate", "series RLC (L=0.1, R=20, C=10 µF)", "critical", "overdamped"],
            "a2": [1.0, 2.0, 0.5, 0.1, 1.0, 1.0],
            "a1": [0.2, 4.0, 3.0, 20.0, 6.0, 10.0],
            "a0": [4.0, 50.0, 8.0, 1e5, 9.0, 9.0],
        }
    )
    _ref = [second_order_metrics_reference(*r) for r in checkpoint_systems.select("a2", "a1", "a0").iter_rows()]
    checkpoint_reference = checkpoint_systems.with_columns(
        pl.Series("omega_n", [r[0] for r in _ref]),
        pl.Series("zeta", [r[1] for r in _ref]),
        pl.Series("overshoot % (formula)", [r[2] for r in _ref]),
        pl.Series("overshoot % (solve_ivp)", [simulated_overshoot(*r) for r in checkpoint_systems.select("a2", "a1", "a0").iter_rows()]),
    )
    return (checkpoint_reference,)


@app.cell(hide_code=True)
def _(checkpoint_reference, my_second_order_metrics):
    _rows = list(checkpoint_reference.select("a2", "a1", "a0").iter_rows())
    _answers = [my_second_order_metrics(*r) for r in _rows]
    _ref = checkpoint_reference.select("omega_n", "zeta", "overshoot % (formula)").to_numpy()
    _sim_gap = float((checkpoint_reference["overshoot % (formula)"] - checkpoint_reference["overshoot % (solve_ivp)"]).abs().max())
    if any(a is None for a in _answers):
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_second_order_metrics` above."), kind="neutral")
        _table = checkpoint_reference
    else:
        _yours = np.array(_answers, dtype=float)
        _ok_wz = np.allclose(_yours[:, :2], _ref[:, :2], rtol=1e-6, atol=1e-9)
        _ok_po = np.allclose(_yours[:, 2], _ref[:, 2], rtol=1e-6, atol=1e-6)
        _ok = bool(_ok_wz and _ok_po)
        _table = checkpoint_reference.with_columns(
            pl.Series("your omega_n", _yours[:, 0]), pl.Series("your zeta", _yours[:, 1]), pl.Series("your overshoot %", _yours[:, 2])
        )
        _out = mo.callout(
            mo.md(
                f"**Pass.** All {len(_rows)} systems match the reference ω_n, ζ and overshoot."
                if _ok
                else "**Not yet.** "
                + ("ω_n or ζ differ from the reference; check the normalization by a2. " if not _ok_wz else "")
                + ("The overshoot differs; remember it is 0 for ζ ≥ 1." if not _ok_po else "")
            ),
            kind="success" if _ok else "danger",
        )
    mo.vstack(
        [
            _table.with_columns(pl.selectors.float().round(4)),
            _out,
            mo.md(
                f"Independent check: the overshoot formula and the overshoot measured from the `solve_ivp` step responses "
                f"agree to within {_sim_gap:.1e} percentage points across all six systems."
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
    def my_second_order_metrics(a2, a1, a0):
        omega_n = np.sqrt(a0 / a2)                   # x'' + (a1/a2) x' + (a0/a2) x = (a0/a2) u
        zeta = a1 / (2 * np.sqrt(a0 * a2))           # 2 zeta omega_n = a1 / a2
        if zeta >= 1:
            overshoot = 0.0
        else:
            overshoot = 100 * np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))
        return omega_n, zeta, overshoot
    ```
    Self-check: the series RLC case gives $\omega_n = 1/\sqrt{LC} = 1000$ rad/s and $\zeta = (R/2)\sqrt{C/L} = 0.1$.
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
    | Schaum's Differential Equations (Bronson & Costa) | Linear differential equations: theory of solutions; second-order homogeneous equations with constant coefficients (characteristic equation); method of undetermined coefficients; applications to spring-mass systems and electrical circuits; reduction of linear equations to a first-order system |
    | Schaum's Electric Circuits (Nahvi & Edminister) | First-order circuits (RC, RL time constants); higher-order circuits and complex frequency (natural and step response of RLC circuits) |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Transient stability: the swing equation, synchronizing power coefficient, linearized model and natural frequency |
    | Mohan, *Electric Power Systems: A First Course* | Transient and dynamic stability of power systems (swing equation) |
    | Optional: Schaum's Feedback and Control Systems | Time response of second-order systems: percent overshoot, peak time, settling time |
    | Further reading: Kundur, *Power System Stability and Control* | Small-signal stability; electromechanical oscillation modes and power system stabilizers |

    **Next week:** Laplace transforms, partial fractions and transfer functions, which turn these ODEs into
    algebra and give the amplitude ratio $M$ of section C a name: the magnitude of the transfer function on the
    imaginary axis.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'odes',
                6,
                '2 solved problems on linear first-order equations',
                'First-order view',
            ),
            (
                'odes',
                7,
                'Electrical circuits section: 3 solved problems on RC and RL circuits',
                'First-order view',
            ),
            (
                'odes',
                9,
                '5 solved problems covering distinct real, repeated and complex roots',
                'Damping view',
            ),
            (
                'odes',
                11,
                '3 solved problems with step and sinusoidal forcing',
                'Forced response view',
            ),
            (
                'odes',
                14,
                'Electrical circuit problems section: 4 solved problems on series RLC circuits',
                'Damping view, capacitor energization view',
            ),
            (
                'circuits',
                12,
                'Section 12.10 (natural frequency and damping ratio): 3 solved problems',
                'Checkpoint',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
