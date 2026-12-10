import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 0: Math refresher for power systems")

with app.setup:
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots

    from powersys.phasor import fmt, fmt_rect, polar
    from powersys.plotting import PALETTE, phasor_diagram
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 0: Math refresher for power systems

    **Optional, before week 1.** Time budget: 2 to 3 hours.

    Power systems analysis uses a small set of mathematical tools over and over: angles in radians,
    complex numbers in two forms, a few trigonometric approximations, linear systems, and Newton's method.
    You have used most of them in optimization and statistics. This notebook refreshes the parts that are
    specific to AC circuits, with each idea tied to where it appears later in the course.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises at the end. Each exercise has an answer box that checks your number
    and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Radians and the unit circle | Sinusoids and phasors (week 1) |
    | B | Rectangular and polar complex numbers, `atan2` | Every phasor calculation |
    | C | Euler's formula, multiplication as rotate and scale | Impedance, $\tilde V = Z\tilde I$ (week 1) |
    | D | Complex conjugate | Complex power $S = \tilde V \tilde I^*$ (week 2) |
    | E | Small-angle approximation | DC power flow, $P_{ij} \approx (\theta_i-\theta_j)/x_{ij}$ (week 7) |
    | F | Linear systems; the inverse as a sensitivity matrix | Y-bus, PTDFs (weeks 1 and 7) |
    | G | Newton's method in one dimension | Newton-Raphson power flow (week 8) |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. Radians and the unit circle

    An angle in **radians** is the arc length it cuts on a circle of radius 1. A full turn is
    $2\pi$ rad $= 360°$, so

    $$\theta_\text{rad} = \theta_\text{deg}\cdot\frac{\pi}{180}.$$

    numpy's trigonometric functions take radians, while textbooks, one-line diagrams and PowerWorld quote
    degrees. Convert at the boundary with `np.deg2rad` and `np.rad2deg`. The silent bug to avoid is
    `np.cos(30)`, which is the cosine of 30 radians, not 30 degrees. Angular frequency is also in radians
    per second: $\omega = 2\pi f$, so a 60 Hz system turns at about 377 rad/s.

    The point at angle $\theta$ on the unit circle is $(\cos\theta, \sin\theta)$: the cosine is its
    horizontal shadow and the sine its vertical shadow. Three facts you will use repeatedly:

    - $\cos^2\theta + \sin^2\theta = 1$. In week 2 the same right triangle becomes the power triangle,
      $P^2 + Q^2 = |S|^2$.
    - $\cos(-\theta) = \cos\theta$ but $\sin(-\theta) = -\sin\theta$. The cosine cannot see the sign of the
      angle, so a power factor $\cos\theta$ alone does not say whether a load is inductive or capacitive;
      that is why power factors are quoted with "lagging" or "leading".
    - $\sin(\theta + 90°) = \cos\theta$. A 90° shift turns one function into the other. The current in an
      ideal inductor or capacitor is a 90° shifted copy of its voltage.

    Move the angle and watch the two projections trace out the cosine and sine curves.
    """)
    return


@app.cell
def _():
    circle_angle = mo.ui.slider(0, 360, step=5, value=150, label="θ (degrees)", show_value=True)
    return (circle_angle,)


@app.cell(hide_code=True)
def _(circle_angle):
    def unit_circle_view(theta_deg: float) -> mo.Html:
        """Unit circle with cosine and sine projections beside the two waveforms.

        Args:
            theta_deg: Angle in degrees.

        Returns:
            The rendered view.
        """
        th = np.deg2rad(theta_deg)
        c, s = np.cos(th), np.sin(th)
        sweep = np.linspace(0, 360, 361)
        sweep_rad = np.deg2rad(sweep)

        fig = make_subplots(
            1, 2, column_widths=[0.42, 0.58],
            subplot_titles=("Unit circle", "cos θ and sin θ over one turn"),
        )
        fig.add_scatter(
            x=np.cos(sweep_rad), y=np.sin(sweep_rad), mode="lines",
            line=dict(color="lightgray", dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=1,
        )
        arc = np.deg2rad(np.linspace(0, theta_deg, 60))
        fig.add_scatter(
            x=0.25 * np.cos(arc), y=0.25 * np.sin(arc), mode="lines", line=dict(color="gray"),
            showlegend=False, hoverinfo="skip", row=1, col=1,
        )
        fig.add_scatter(
            x=[0, c], y=[0, s], mode="lines", line=dict(color="black", width=2),
            name="radius (length 1)", row=1, col=1,
        )
        fig.add_scatter(
            x=[0, c], y=[0, 0], mode="lines", line=dict(color=PALETTE[0], width=6),
            name="cos θ (horizontal shadow)", row=1, col=1,
        )
        fig.add_scatter(
            x=[c, c], y=[0, s], mode="lines", line=dict(color=PALETTE[1], width=6),
            name="sin θ (vertical shadow)", row=1, col=1,
        )
        fig.add_scatter(
            x=[c], y=[s], mode="markers", marker=dict(size=12, color="black"),
            showlegend=False, row=1, col=1,
        )
        fig.update_xaxes(range=[-1.25, 1.25], title="Real (cos θ)", row=1, col=1)
        fig.update_yaxes(range=[-1.25, 1.25], title="Imag (sin θ)", scaleanchor="x", scaleratio=1, row=1, col=1)

        for fn, color in [(np.cos, PALETTE[0]), (np.sin, PALETTE[1])]:
            fig.add_scatter(
                x=sweep, y=fn(sweep_rad), mode="lines", line=dict(color=color, width=2.5),
                showlegend=False, row=1, col=2,
            )
            fig.add_scatter(
                x=[theta_deg], y=[fn(th)], mode="markers", marker=dict(color=color, size=11),
                showlegend=False, row=1, col=2,
            )
        fig.add_vline(x=theta_deg, line=dict(color="gray", dash="dash"), row=1, col=2)
        fig.update_xaxes(title="θ (degrees)", range=[0, 360], dtick=90, row=1, col=2)
        fig.update_yaxes(range=[-1.15, 1.15], row=1, col=2)

        if theta_deg % 90 == 0:
            where = "The point lies on an axis, so one of the two projections is zero."
        else:
            quadrant = int(theta_deg // 90) % 4 + 1
            sign_c = "positive" if c > 0 else "negative"
            sign_s = "positive" if s > 0 else "negative"
            where = (
                f"The point is in quadrant {quadrant}, so cos θ is {sign_c} and sin θ is {sign_s}."
            )
        note = (
            f"θ = {theta_deg}° = {th:.4f} rad = {theta_deg / 180:.4g}π. {where} "
            f"The Pythagorean identity holds at every angle: cos²θ + sin²θ = {c**2 + s**2:.6f}."
        )
        return mo.vstack(
            [
                circle_angle,
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{th:.4f}", "θ (rad)"),
                        (f"{c:+.4f}", "cos θ"),
                        (f"{s:+.4f}", "sin θ"),
                    ]
                ),
                mo.md(note),
                terms(
                    r"**radian**: arc length on the unit circle, $\pi$ rad $= 180°$ &ensp;|&ensp; "
                    r"**quadrant**: one of the four 90° sectors, counted counterclockwise from the positive "
                    r"real axis &ensp;|&ensp; $\omega = 2\pi f$: angular frequency in rad/s"
                ),
            ]
        )

    unit_circle_view(circle_angle.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Complex numbers: rectangular and polar form

    Engineers write $j = \sqrt{-1}$ because $i$ is reserved for current. A complex number has two
    equivalent descriptions:

    | Form | Written | Good for |
    |:---|:---|:---|
    | Rectangular | $z = a + jb$ | Addition and subtraction (KCL and KVL sums) |
    | Polar | $z = |z|\angle\theta = |z|e^{j\theta}$ | Multiplication and division (Ohm's law, power) |

    Converting between them:

    $$a = |z|\cos\theta,\quad b = |z|\sin\theta,
    \qquad |z| = \sqrt{a^2+b^2},\quad \theta = \operatorname{atan2}(b, a).$$

    **The `atan` trap.** The textbook formula $\theta = \tan^{-1}(b/a)$ only returns angles between $-90°$ and
    $+90°$. The points $(a, b)$ and $(-a, -b)$ have the same ratio $b/a$, so `atan` cannot tell them apart
    and is wrong by 180° whenever $a < 0$. `atan2(b, a)` looks at both signs and returns the correct angle in
    $(-180°, 180°]$. In numpy use `np.angle(z)` (radians) or `np.angle(z, deg=True)`, which call `atan2`.
    A current phasor at $-3 - j4$ A computed with `atan` would point the wrong way, and a power flow would
    report the flow in the wrong direction.

    Move $a$ into negative territory and watch the two answers separate.
    """)
    return


@app.cell
def _():
    cx_a = mo.ui.slider(-2, 2, step=0.1, value=-1.0, label="Real part a", show_value=True)
    cx_b = mo.ui.slider(-2, 2, step=0.1, value=1.0, label="Imaginary part b", show_value=True)
    return cx_a, cx_b


@app.cell(hide_code=True)
def _(cx_a, cx_b):
    def atan_view(a: float, b: float) -> mo.Html:
        """Compare atan(b/a) with atan2(b, a) for the point a + jb.

        Args:
            a: Real part.
            b: Imaginary part.

        Returns:
            The rendered view.
        """
        z = complex(a, b)
        controls = mo.hstack([cx_a, cx_b], justify="start", gap=2)
        # The table of the four quadrant cases does not depend on the sliders.
        cases = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        table = pl.DataFrame(
            {
                "quadrant": ["I", "II", "III", "IV"],
                "z": [fmt_rect(complex(x, y), 0) for x, y in cases],
                "atan(b/a) (deg)": [float(np.degrees(np.arctan(y / x))) for x, y in cases],
                "atan2(b, a) (deg)": [float(np.degrees(np.arctan2(y, x))) for x, y in cases],
            }
        )
        if abs(z) < 1e-9:
            return mo.vstack([controls, mo.md("At the origin the angle is undefined. Move either slider.")])

        true_deg = float(np.degrees(np.arctan2(b, a)))
        a_is_zero = bool(np.isclose(a, 0.0))
        naive_deg = None if a_is_zero else float(np.degrees(np.arctan(b / a)))
        arrows = {f"z = {fmt_rect(z, 2)}": z}
        if naive_deg is not None and not np.isclose(naive_deg, true_deg):
            arrows["direction reported by atan(b/a)"] = polar(abs(z), naive_deg)
        fig = phasor_diagram(arrows, colors=[PALETTE[0], PALETTE[1]], limit=3.0, size=380)

        if a_is_zero:
            story = (
                f"With a = 0 the ratio b/a is undefined and `atan` fails; `atan2` returns {true_deg:.1f}°, "
                "straight up or down the imaginary axis."
            )
            naive_text = "undefined"
        elif a > 0:
            story = (
                f"With a > 0 the point is in quadrant I or IV and both functions return {true_deg:.2f}°. "
                "This is the only case where the textbook formula is safe."
            )
            naive_text = f"{naive_deg:.2f}°"
        else:
            story = (
                f"With a < 0 the point is in quadrant II or III. `atan(b/a)` returns {naive_deg:.2f}° but the "
                f"true angle is {true_deg:.2f}°, a difference of {abs(true_deg - naive_deg):.0f}°. The orange arrow "
                "is the point atan believes you meant: the same magnitude, pointing the opposite way."
            )
            naive_text = f"{naive_deg:.2f}°"
        return mo.vstack(
            [
                controls,
                mo.hstack(
                    [show_chart(fig), mo.vstack([mo.md("**The four quadrant cases**"), table])],
                    widths=[0.5, 0.5],
                ),
                stat_row(
                    [
                        (f"{abs(z):.4f}", "|z|"),
                        (f"{true_deg:.2f}°", "atan2(b, a)"),
                        (naive_text, "atan(b/a)"),
                        (fmt(z, 3), "polar form"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**rectangular form** $a + jb$ &ensp;|&ensp; **polar form** $|z|\angle\theta$ &ensp;|&ensp; "
                    r"**atan2(b, a)**: two-argument arctangent, correct in all four quadrants"
                ),
            ]
        )

    atan_view(cx_a.value, cx_b.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The same conversions in code. `powersys.phasor.polar(mag, angle_deg)` builds a complex number from a
    magnitude and an angle in degrees, and `fmt` / `fmt_rect` print it in the two forms.
    """)
    return


@app.cell
def _():
    z_demo = -3 - 4j
    _rows = {
        "np.abs(z)": f"{np.abs(z_demo):.4f}",
        "np.angle(z, deg=True)": f"{np.angle(z_demo, deg=True):.4f}°",
        "np.degrees(np.arctan(b / a))": f"{np.degrees(np.arctan(z_demo.imag / z_demo.real)):.4f}° (wrong quadrant)",
        "polar(abs(z), angle) round trip": fmt_rect(polar(np.abs(z_demo), np.angle(z_demo, deg=True)), 4),
    }
    pl.DataFrame({"expression (z = -3 - j4)": list(_rows), "value": list(_rows.values())})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Euler's formula and multiplication as rotate and scale

    **Euler's formula** connects the exponential to the unit circle:

    $$e^{j\theta} = \cos\theta + j\sin\theta .$$

    So $|z|e^{j\theta}$ is the point at distance $|z|$ and angle $\theta$, and the exponent rules do the rest:

    $$z_1 z_2 = |z_1||z_2|\, e^{j(\theta_1+\theta_2)}, \qquad
    \frac{z_1}{z_2} = \frac{|z_1|}{|z_2|}\, e^{j(\theta_1-\theta_2)}.$$

    **Multiplying by $w$ scales by $|w|$ and rotates by $\angle w$.** Dividing scales by $1/|w|$ and rotates
    backward. Two special cases matter in circuits:

    - $j = e^{j90°}$, so multiplying by $j$ rotates by $+90°$ without changing length. That is the $j$ in an
      inductor's impedance $j\omega L$, and the reason its voltage leads its current by 90°.
    - $e^{j\omega t}$ has magnitude 1 and an angle that grows with time. Multiplying a phasor by it makes the
      phasor rotate; that is the rotating-phasor picture of week 1.

    Euler's formula also gives $\cos\theta = \operatorname{Re}\{e^{j\theta}\}$, which is why a sinusoid
    $V_m\cos(\omega t + \phi)$ can be carried as the single complex number $V_m e^{j\phi}$.

    The figure fixes $z = 1.2\angle 20°$. Choose $w$ and an operation.
    """)
    return


@app.cell
def _():
    w_mag = mo.ui.slider(0.5, 2.0, step=0.1, value=1.5, label="|w|", show_value=True)
    w_ang = mo.ui.slider(-180, 180, step=5, value=60, label="∠w (degrees)", show_value=True)
    w_op = mo.ui.dropdown(["z × w", "z ÷ w"], value="z × w", label="Operation")
    return w_ang, w_mag, w_op


@app.cell(hide_code=True)
def _(w_ang, w_mag, w_op):
    def rotate_scale_view(mag: float, ang: float, op: str) -> mo.Html:
        """Show complex multiplication or division as a rotation plus a scaling.

        Args:
            mag: Magnitude of w.
            ang: Angle of w in degrees.
            op: "z × w" or "z ÷ w".

        Returns:
            The rendered view.
        """
        z_mag, z_ang = 1.2, 20.0
        z = polar(z_mag, z_ang)
        w = polar(mag, ang)
        multiply = op == "z × w"
        result = z * w if multiply else z / w
        res_ang = float(np.angle(result, deg=True))
        fig = phasor_diagram(
            {"z": z, "w": w, op.replace("z", "result = z", 1): result},
            colors=[PALETTE[0], PALETTE[4], PALETTE[1]],
            show_unit_circle=True,
            limit=2.7,
            size=420,
        )
        if multiply:
            arith = (
                f"|z·w| = {z_mag} × {mag:.1f} = {abs(result):.3f} and ∠(z·w) = {z_ang:.0f}° + ({ang}°) = "
                f"{z_ang + ang:.0f}°"
            )
        else:
            arith = (
                f"|z/w| = {z_mag} ÷ {mag:.1f} = {abs(result):.3f} and ∠(z/w) = {z_ang:.0f}° − ({ang}°) = "
                f"{z_ang - ang:.0f}°"
            )
        if abs(z_ang + ang if multiply else z_ang - ang) > 180:
            arith += f", which is the same direction as {res_ang:.0f}° after wrapping into (−180°, 180°]"
        special = ""
        if np.isclose(mag, 1.0) and ang == 90 and multiply:
            special = " This w is exactly j: a pure 90° rotation, as in the impedance jωL."
        elif np.isclose(mag, 1.0):
            special = " With |w| = 1 the operation is a pure rotation."
        elif ang == 0:
            special = " With ∠w = 0 the operation is a pure scaling."
        return mo.vstack(
            [
                mo.hstack([w_op, w_mag, w_ang], justify="start", wrap=True),
                show_chart(fig),
                stat_row(
                    [
                        (fmt(z, 2), "z"),
                        (fmt(w, 2), "w"),
                        (fmt(result, 3), "result"),
                        (fmt_rect(result, 3), "result, rectangular"),
                    ]
                ),
                mo.md(arith + "." + special),
                terms(
                    r"**Euler's formula** $e^{j\theta} = \cos\theta + j\sin\theta$ &ensp;|&ensp; "
                    r"**magnitude** $|z|$ multiplies, **angle** $\angle z$ adds &ensp;|&ensp; "
                    r"dashed circle: $|z| = 1$"
                ),
            ]
        )

    rotate_scale_view(w_mag.value, w_ang.value, w_op.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. The complex conjugate, and why $S = \tilde V \tilde I^*$ uses it

    The **conjugate** of $z = a + jb = |z|\angle\theta$ is $z^* = a - jb = |z|\angle{-\theta}$: the mirror image
    across the real axis. Two identities do most of the work:

    - $z z^* = |z|^2$, a real number.
    - $1/z = z^*/|z|^2$. This is how week 1 derived $G = R/(R^2+X^2)$ and $B = -X/(R^2+X^2)$ from $Y = 1/Z$.

    **Preview of week 2.** Complex power is $S = \tilde V\tilde I^*$, not $\tilde V\tilde I$. With
    $\tilde V = |V|\angle\phi_v$ and $\tilde I = |I|\angle\phi_i$:

    $$\tilde V \tilde I^* = |V||I|\angle(\phi_v - \phi_i), \qquad \tilde V\tilde I = |V||I|\angle(\phi_v + \phi_i).$$

    The angle of the system reference is arbitrary: rotating every phasor by the same amount $\alpha$
    describes the same physical circuit. Under that rotation $\phi_v - \phi_i$ is unchanged but
    $\phi_v + \phi_i$ shifts by $2\alpha$. Only the conjugate version gives a power that does not depend on
    where you put zero degrees, and its angle is the power factor angle. The table rotates a voltage and
    current pair by three reference angles.
    """)
    return


@app.cell
def _():
    V_conj_demo = polar(120.0, 10.0)
    I_conj_demo = polar(5.0, -25.0)
    _alphas = [0.0, 40.0, -70.0]
    _rot = [polar(1.0, _a) for _a in _alphas]
    pl.DataFrame(
        {
            "reference rotation α (deg)": _alphas,
            "V": [fmt(V_conj_demo * _r, 1) for _r in _rot],
            "I": [fmt(I_conj_demo * _r, 2) for _r in _rot],
            "V·I (no conjugate)": [fmt(V_conj_demo * _r * I_conj_demo * _r, 1) for _r in _rot],
            "V·I* (complex power)": [fmt(V_conj_demo * _r * np.conj(I_conj_demo * _r), 1) for _r in _rot],
        }
    )
    return I_conj_demo, V_conj_demo


@app.cell(hide_code=True)
def _(I_conj_demo, V_conj_demo):
    _S = V_conj_demo * np.conj(I_conj_demo)
    mo.md(
        f"""
    The last column is identical in every row: {fmt(_S, 1)} VA, whose angle
    {np.angle(V_conj_demo, deg=True):.0f}° − ({np.angle(I_conj_demo, deg=True):.0f}°) =
    {np.angle(_S, deg=True):.0f}° is the voltage angle minus the current angle. The `V·I` column moves with
    every change of reference and has no physical meaning.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. The small-angle approximation

    Taylor series around zero, with $x$ in radians:

    $$\sin x = x - \frac{x^3}{6} + \cdots, \qquad \cos x = 1 - \frac{x^2}{2} + \cdots .$$

    For small $x$, $\sin x \approx x$ with relative error about $x^2/6$, and $\cos x \approx 1$ with error about
    $x^2/2$. Both errors grow with the square of the angle.

    **Where it is used.** The real power flowing over a lossless line from bus $i$ to bus $j$ is

    $$P_{ij} = \frac{|V_i||V_j|}{x_{ij}}\sin(\theta_i - \theta_j).$$

    DC power flow sets $|V| = 1$ pu and replaces $\sin(\theta_i-\theta_j)$ by $\theta_i - \theta_j$, giving the
    linear relation $P_{ij} = (\theta_i-\theta_j)/x_{ij}$ that DC OPF, PTDFs and LMP congestion components
    are built on. Week 7 derives this step by step. In normal operation the angle difference across a
    single transmission line is usually a few degrees and rarely more than a few tens of degrees, because the
    transfer $P_{ij}$ peaks at 90° and operators keep a wide margin below that point.

    The slider sets the angle difference. The shaded band marks 0° to 15°, a range that covers most single
    lines in normal operation.
    """)
    return


@app.cell
def _():
    small_angle = mo.ui.slider(0, 60, step=1, value=10, label="Angle difference θi − θj (degrees)", show_value=True)
    return (small_angle,)


@app.cell(hide_code=True)
def _(small_angle):
    def small_angle_view(angle_deg: float) -> mo.Html:
        """Plot sin x against x and the relative error of the small-angle approximations.

        Args:
            angle_deg: Angle in degrees at which to report the errors.

        Returns:
            The rendered view.
        """
        deg = np.linspace(0.1, 90, 400)
        x = np.deg2rad(deg)
        sin_err = 100 * (x - np.sin(x)) / np.sin(x)
        cos_err = 100 * (1 - np.cos(x)) / np.cos(x)
        xn = np.deg2rad(angle_deg)
        sin_err_now = 100 * (xn / np.sin(xn) - 1) if angle_deg > 0 else 0.0
        cos_err_now = 100 * (1 / np.cos(xn) - 1)

        fig = make_subplots(
            1, 2, subplot_titles=("sin x versus its approximation x", "Relative error of each approximation (%)")
        )
        fig.add_scatter(x=deg, y=np.sin(x), name="sin x", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=deg, y=x, name="x (radians)", line=dict(color=PALETTE[0], dash="dash"), row=1, col=1)
        fig.add_scatter(x=deg, y=np.cos(x), name="cos x", line=dict(color=PALETTE[2], width=2.5), row=1, col=1)
        fig.add_scatter(x=deg, y=np.ones_like(deg), name="1", line=dict(color=PALETTE[2], dash="dash"), row=1, col=1)
        fig.add_scatter(
            x=deg, y=sin_err, name="x / sin x − 1", line=dict(color=PALETTE[0], width=2.5),
            showlegend=False, row=1, col=2,
        )
        fig.add_scatter(
            x=deg, y=cos_err, name="1 / cos x − 1", line=dict(color=PALETTE[2], width=2.5),
            showlegend=False, row=1, col=2,
        )
        fig.add_scatter(
            x=[angle_deg, angle_deg], y=[sin_err_now, cos_err_now], mode="markers",
            marker=dict(size=11, color="black"), showlegend=False, row=1, col=2,
        )
        for col in (1, 2):
            fig.add_vrect(x0=0, x1=15, fillcolor=PALETTE[4], opacity=0.12, line_width=0, row=1, col=col)
            fig.add_vline(x=angle_deg, line=dict(color="gray", dash="dash"), row=1, col=col)
            fig.update_xaxes(title="angle (degrees)", range=[0, 90], dtick=15, row=1, col=col)
        fig.update_yaxes(range=[0, 1.6], row=1, col=1)
        fig.update_yaxes(type="log", range=[-3, 2.5], title="% error (log scale)", row=1, col=2)

        # Week 1 compared B with -1/X; at X/R = 5 the gap is 1 - X^2/(R^2 + X^2).
        xr = 5.0
        r_effect = 100 * (1 - 1 / (1 + 1 / xr**2))
        return mo.vstack(
            [
                small_angle,
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{xn:.4f}", "x (rad)"),
                        (f"{np.sin(xn):.4f}", "sin x"),
                        (f"{sin_err_now:.3f}%", "DC flow overstatement, x/sin x − 1"),
                        (f"{100 * (1 - np.cos(xn)):.3f}%", "1 − cos x"),
                    ]
                ),
                mo.md(
                    f"At {angle_deg}° the linear model overstates the lossless AC flow by {sin_err_now:.3f}%. "
                    f"For comparison, ignoring resistance on a line with X/R = {xr:.0f} changes the series "
                    f"susceptance by {r_effect:.1f}% (week 1, section D). Below about 15° the sine approximation "
                    "is a minor error in DC power flow; flat voltage magnitudes and neglected losses usually "
                    "matter more. Beyond that range the error grows with the square of the angle."
                ),
                terms(
                    r"**small-angle approximation**: $\sin x \approx x$, $\cos x \approx 1$, $x$ in radians "
                    r"&ensp;|&ensp; **DC power flow**: linearized real-power flow, $P_{ij} = (\theta_i-\theta_j)/x_{ij}$"
                ),
            ]
        )

    small_angle_view(small_angle.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Linear systems and the inverse as a sensitivity matrix

    Power system models reduce to $\mathbf{A}\mathbf{x} = \mathbf{b}$ again and again: nodal analysis
    ($\mathbf{Y}\tilde{\mathbf{V}} = \tilde{\mathbf{I}}$), DC power flow ($\mathbf{B}\boldsymbol\theta = \mathbf{P}$),
    and each Newton-Raphson step ($\mathbf{J}\,\Delta\mathbf{x} = -\mathbf{f}$).

    Two habits from numerical linear algebra:

    - **Solve, do not invert.** `np.linalg.solve(A, b)` factors $\mathbf{A}$ and back-substitutes. It is
      faster and more accurate than `np.linalg.inv(A) @ b`. When $\mathbf{A}$ stays fixed and $\mathbf{b}$
      changes many times, factor once with `scipy.linalg.lu_factor` and reuse the factors.
    - **Read the inverse as sensitivities.** By linearity $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$, so
      $\partial x_k/\partial b_m = (A^{-1})_{km}$. Column $m$ of the inverse is the response of every unknown
      to one unit of input at position $m$.

    **DC power flow example.** Three buses, bus 1 is the slack with angle fixed at 0, and line reactances
    $x_{12} = 0.10$, $x_{13} = 0.20$, $x_{23} = 0.25$ pu. Removing the slack row and column of $\mathbf{B}$
    leaves a $2\times 2$ system for $\theta_2, \theta_3$. Column $m$ of $\mathbf{B}^{-1}$ is how far each bus
    angle moves when 1 pu is injected at bus $m$ and withdrawn at the slack. Multiplying angles by line
    susceptances turns these into line flows; that product is the PTDF (shift factor) matrix you use in
    market work, derived in week 7.
    """)
    return


@app.cell
def _():
    dc_lines = [(1, 2, 0.10), (1, 3, 0.20), (2, 3, 0.25)]

    def build_b_reduced(lines: list[tuple[int, int, float]], n_bus: int, slack: int = 1) -> np.ndarray:
        """Assemble the DC power flow B matrix and drop the slack row and column.

        Args:
            lines: Tuples (from_bus, to_bus, x) with 1-based bus labels and reactance in pu.
            n_bus: Number of buses.
            slack: 1-based label of the slack bus.

        Returns:
            The reduced (n_bus - 1) x (n_bus - 1) susceptance matrix in pu.
        """
        B = np.zeros((n_bus, n_bus))
        for i, j, x in lines:
            B[i - 1, i - 1] += 1 / x
            B[j - 1, j - 1] += 1 / x
            B[i - 1, j - 1] -= 1 / x
            B[j - 1, i - 1] -= 1 / x
        keep = [k for k in range(n_bus) if k != slack - 1]
        return B[np.ix_(keep, keep)]

    b_reduced = build_b_reduced(dc_lines, 3)
    b_inverse = np.linalg.inv(b_reduced)
    b_reduced
    return b_inverse, b_reduced, dc_lines


@app.cell
def _(b_inverse, b_reduced):
    # Solve versus invert on one injection vector: same answer, different cost profile.
    _p = np.array([-1.0, -0.5])
    _theta_solve = np.linalg.solve(b_reduced, _p)
    _theta_inv = b_inverse @ _p
    mo.md(
        f"For $P = (-1.0, -0.5)$ pu, `solve` gives θ = {np.round(_theta_solve, 6)} rad and `inv @ P` gives "
        f"{np.round(_theta_inv, 6)} rad; the largest difference is {np.max(np.abs(_theta_solve - _theta_inv)):.1e}."
    )
    return


@app.cell
def _():
    inj_2 = mo.ui.slider(-2, 2, step=0.1, value=-1.0, label="Injection at bus 2, P2 (pu)", show_value=True)
    inj_3 = mo.ui.slider(-2, 2, step=0.1, value=-0.5, label="Injection at bus 3, P3 (pu)", show_value=True)
    return inj_2, inj_3


@app.cell(hide_code=True)
def _(b_inverse, dc_lines, inj_2, inj_3):
    def sensitivity_view(p2: float, p3: float) -> mo.Html:
        """Show the angle response theta = B^-1 P split into the contribution of each injection.

        Args:
            p2: Net injection at bus 2 in pu (negative for load).
            p3: Net injection at bus 3 in pu.

        Returns:
            The rendered view.
        """
        P = np.array([p2, p3])
        theta = np.concatenate([[0.0], b_inverse @ P])
        contrib = b_inverse * P  # column m is the contribution of injection m
        flows = [(theta[i - 1] - theta[j - 1]) / x for i, j, x in dc_lines]

        heat = go.Figure(
            go.Heatmap(
                z=b_inverse, x=["inject at bus 2", "inject at bus 3"], y=["θ2", "θ3"],
                text=[[f"{v:.4f}" for v in row] for row in b_inverse], texttemplate="%{text}",
                textfont=dict(size=16), colorscale=[[0, "#EEF3F8"], [1, PALETTE[5]]], showscale=False,
                hovertemplate="∂%{y}/∂P = %{text} rad/pu<extra></extra>",
            )
        )
        heat.update_yaxes(autorange="reversed")
        heat.update_layout(title="B⁻¹ (rad per pu): fixed by the network", margin=dict(t=50))

        bars = go.Figure()
        for m, (label, color) in enumerate([("from P2", PALETTE[0]), ("from P3", PALETTE[1])]):
            bars.add_bar(
                x=["θ2", "θ3"], y=np.degrees(contrib[:, m]), name=label, marker_color=color,
            )
        bars.add_scatter(
            x=["θ2", "θ3"], y=np.degrees(theta[1:]), mode="markers+text", name="total",
            marker=dict(color="black", size=12, symbol="diamond"),
            text=[f"{v:.2f}°" for v in np.degrees(theta[1:])], textposition="middle right",
        )
        bars.update_layout(barmode="relative", title="Bus angles split by source (degrees)", margin=dict(t=50))
        bars.update_yaxes(title="degrees")

        return mo.vstack(
            [
                mo.hstack([inj_2, inj_3], justify="start", gap=2),
                mo.hstack([show_chart(heat, 340), show_chart(bars, 340)], widths="equal"),
                stat_row(
                    [(f"{np.degrees(theta[k]):.3f}°", f"θ{k + 1}") for k in (1, 2)]
                    + [(f"{f:+.3f} pu", f"flow {i}→{j}") for (i, j, _), f in zip(dc_lines, flows, strict=True)]
                ),
                mo.md(
                    f"θ2 = {b_inverse[0, 0]:.4f}·P2 + {b_inverse[0, 1]:.4f}·P3 = {theta[1]:.4f} rad. "
                    "The heatmap never changes when you move the sliders: the sensitivities belong to the "
                    "network, not to the operating point. That is the reason PTDFs can be computed once per "
                    "topology and reused for every market interval. The line flows sum to the slack injection "
                    f"of {-(p2 + p3):+.2f} pu leaving bus 1 ({flows[0] + flows[1]:+.3f} pu on lines 1→2 and 1→3)."
                ),
                terms(
                    r"**slack bus**: reference with $\theta = 0$, absorbs the power balance &ensp;|&ensp; "
                    r"**sensitivity** $(B^{-1})_{km} = \partial\theta_k/\partial P_m$ &ensp;|&ensp; "
                    r"**injection**: generation minus load at a bus"
                ),
            ]
        )

    sensitivity_view(inj_2.value, inj_3.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. Newton's method in one dimension

    To solve $f(x) = 0$, replace $f$ by its tangent line at the current guess and jump to where the tangent
    crosses zero:

    $$x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)} .$$

    Near a root with $f'(x^\star) \ne 0$ the error roughly **squares** each step (quadratic convergence), so
    the number of correct digits about doubles per iteration. Far from a root, or where $f'$ is near zero, a
    step can overshoot badly.

    **Power-flow version.** Find the angle $\theta$ at which a lossless line with $|V_1| = |V_2| = 1$ pu and
    $x = 0.5$ pu carries a target power $P$:

    $$f(\theta) = P_\text{max}\sin\theta - P = 0, \qquad P_\text{max} = \frac{|V_1||V_2|}{x} = 2\ \text{pu},
    \qquad f'(\theta) = P_\text{max}\cos\theta .$$

    Newton-Raphson power flow in week 8 is exactly this update with a vector of mismatches and a Jacobian
    matrix in place of $f'$: $\mathbf{x}_{k+1} = \mathbf{x}_k - \mathbf{J}^{-1}\mathbf{f}(\mathbf{x}_k)$.
    Push $P$ past $P_\text{max}$ to see what non-convergence looks like.
    """)
    return


@app.cell
def _():
    def newton_iterates(p_target: float, theta0: float, n_iter: int, p_max: float = 2.0) -> np.ndarray:
        """Newton iterates for p_max * sin(theta) = p_target.

        Args:
            p_target: Target power in pu.
            theta0: Starting angle in radians.
            n_iter: Number of Newton steps.
            p_max: Peak of the power-angle curve in pu.

        Returns:
            Array of n_iter + 1 angles in radians, starting with theta0. Entries after a zero
            derivative are NaN.
        """
        thetas = [theta0]
        for _ in range(n_iter):
            th = thetas[-1]
            slope = p_max * np.cos(th)
            if np.isnan(th) or abs(slope) < 1e-12:
                thetas.append(np.nan)
            else:
                thetas.append(th - (p_max * np.sin(th) - p_target) / slope)
        return np.array(thetas)

    return (newton_iterates,)


@app.cell
def _():
    nr_target = mo.ui.slider(0.2, 2.4, step=0.1, value=1.5, label="Target transfer P (pu)", show_value=True)
    nr_start = mo.ui.slider(0, 80, step=5, value=0, label="Starting angle θ0 (deg)", show_value=True)
    nr_iters = mo.ui.slider(0, 8, step=1, value=1, label="Iterations shown", show_value=True)
    return nr_iters, nr_start, nr_target


@app.cell(hide_code=True)
def _(newton_iterates, nr_iters, nr_start, nr_target):
    def newton_view(p_target: float, theta0_deg: float, k: int) -> mo.Html:
        """Show Newton steps on the power-angle mismatch and the convergence history.

        Args:
            p_target: Target power in pu.
            theta0_deg: Starting angle in degrees.
            k: Number of iterations to draw.

        Returns:
            The rendered view.
        """
        p_max = 2.0
        n_max = 8
        all_iters = newton_iterates(p_target, np.deg2rad(theta0_deg), n_max, p_max)
        shown = all_iters[: k + 1]
        mismatch = p_max * np.sin(all_iters) - p_target

        grid = np.linspace(-90, 270, 721)
        fig = make_subplots(
            1, 2, column_widths=[0.6, 0.4],
            subplot_titles=("f(θ) = Pmax sin θ − P and the tangent steps", "|f(θk)| per iteration"),
        )
        fig.add_scatter(
            x=grid, y=p_max * np.sin(np.deg2rad(grid)) - p_target, mode="lines",
            line=dict(color=PALETTE[0], width=2.5), name="f(θ)", row=1, col=1,
        )
        fig.add_hline(y=0, line=dict(color="gray"), row=1, col=1)
        for i in range(k):
            a, b = shown[i], shown[i + 1]
            if np.isnan(a) or np.isnan(b):
                break
            fa = p_max * np.sin(a) - p_target
            # Tangent from (θk, f(θk)) down to its zero crossing at θk+1.
            fig.add_scatter(
                x=np.degrees([a, b]), y=[fa, 0.0], mode="lines",
                line=dict(color=PALETTE[1], width=2, dash="dash"), showlegend=False, row=1, col=1,
            )
            fig.add_scatter(
                x=np.degrees([b, b]), y=[0.0, p_max * np.sin(b) - p_target], mode="lines",
                line=dict(color="gray", width=1, dash="dot"), showlegend=False, row=1, col=1,
            )
        fig.add_scatter(
            x=np.degrees(shown), y=p_max * np.sin(shown) - p_target, mode="markers+text",
            marker=dict(color=PALETTE[1], size=10), text=[f"θ{i}" for i in range(len(shown))],
            textposition="top center", name="iterates", row=1, col=1,
        )
        fig.update_xaxes(title="θ (degrees)", range=[-90, 270], dtick=45, row=1, col=1)
        fig.update_yaxes(range=[-p_max - p_target - 0.2, p_max + 0.4], row=1, col=1)

        err = np.maximum(np.abs(mismatch), 1e-16)
        fig.add_scatter(
            x=np.arange(n_max + 1), y=err, mode="lines+markers", line=dict(color="lightgray"),
            marker=dict(color="lightgray", size=8), showlegend=False, row=1, col=2,
        )
        fig.add_scatter(
            x=np.arange(k + 1), y=err[: k + 1], mode="markers", marker=dict(color=PALETTE[1], size=10),
            showlegend=False, row=1, col=2,
        )
        fig.update_yaxes(type="log", range=[-16.5, 1], title="|mismatch| (pu)", row=1, col=2)
        fig.update_xaxes(title="iteration k", dtick=1, row=1, col=2)

        table = pl.DataFrame(
            {
                "k": list(range(k + 1)),
                "θk (deg)": [float(np.degrees(t)) for t in shown],
                "f(θk) (pu)": [float(v) for v in mismatch[: k + 1]],
            }
        )
        theta_k = shown[-1]
        if p_target > p_max:
            story = (
                f"P = {p_target:.1f} pu exceeds Pmax = {p_max:.1f} pu, so f(θ) never reaches zero and the iterates "
                "wander without settling. In AC power flow, a case that will not converge often means the "
                "requested transfer is beyond what the network can carry at the given voltages."
            )
            root_text = "none"
        else:
            root = np.arcsin(p_target / p_max)
            root_text = f"{np.degrees(root):.4f}°"
            dist = abs(theta_k - root)
            story = (
                f"After {k} iteration{'s' if k != 1 else ''}, θ{k} = {np.degrees(theta_k):.6f}°, "
                f"{np.degrees(dist):.2e}° from the root at {np.degrees(root):.4f}°. "
            )
            if k >= 2 and dist < 1e-2:
                story += (
                    "Compare consecutive entries in the mismatch column: once close, each one is roughly the "
                    "square of the previous one (scaled by a constant), which is quadratic convergence."
                )
            elif not np.isclose(np.sin(all_iters[-1]) * p_max, p_target, atol=1e-8):
                story += "Add iterations to watch it converge."
            else:
                story += "Add iterations to see the remaining steps."
        return mo.vstack(
            [
                mo.hstack([nr_target, nr_start, nr_iters], justify="start", wrap=True),
                show_chart(fig, 400),
                mo.hstack(
                    [
                        stat_row(
                            [
                                (f"{np.degrees(theta_k):.4f}°", f"θ{k}"),
                                (f"{abs(mismatch[k]):.2e}", "|f(θk)| (pu)"),
                                (root_text, "exact root, arcsin(P/Pmax)"),
                            ],
                            justify="start",
                        ),
                        table,
                    ],
                    widths=[0.55, 0.45],
                ),
                mo.md(story),
                terms(
                    r"**mismatch** $f(\theta)$: computed minus specified power &ensp;|&ensp; "
                    r"**Jacobian**: matrix of partial derivatives, the multivariable $f'$ &ensp;|&ensp; "
                    r"**quadratic convergence**: error$_{k+1} \approx C\cdot$error$_k^2$"
                ),
            ]
        )

    newton_view(nr_target.value, nr_start.value, nr_iters.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%
    unless stated otherwise. Solutions are collapsed under each exercise.

    **Exercise 1.** A current phasor is $\tilde I = -3 - j4$ A. What is its angle in degrees, in the range
    $(-180°, 180°]$?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("Angle of I (degrees)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _z = -3 - 4j
    _true = float(np.angle(_z, deg=True))
    _naive = float(np.degrees(np.arctan(_z.imag / _z.real)))
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _true, unit="°", hint="Both parts are negative: which quadrant is that?"),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    The point is in quadrant III. $\tan^{{-1}}(-4/-3) = \tan^{{-1}}(4/3) = {_naive:.2f}°$, which points into
    quadrant I, so subtract 180°: ${_naive:.2f}° - 180° = {_true:.2f}°$. In numpy,
    `np.angle(-3 - 4j, deg=True)` returns {_true:.2f} directly. The magnitude is {abs(_z):.0f} A.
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
    **Exercise 2.** Compute $(2\angle 30°)\,(3\angle{-75°}) \,/\, (1.5\angle{-20°})$. Enter the angle of the
    result in degrees.
    """)
    return


@app.cell
def _():
    ex2 = answer_box("Angle of the result (degrees)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _r = polar(2, 30) * polar(3, -75) / polar(1.5, -20)
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, float(np.angle(_r, deg=True)), unit="°", hint="Add angles when multiplying, subtract when dividing."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Magnitudes: $2 \times 3 / 1.5 = {abs(_r):.0f}$. Angles: $30° + (-75°) - (-20°) = {np.angle(_r, deg=True):.0f}°$.
    The result is ${fmt(_r, 2)}$, or ${fmt_rect(_r, 4)}$ in rectangular form. Doing this in rectangular form
    would take two complex multiplications and a division; in polar form it is three additions.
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
    **Exercise 3.** Two buses 20° apart are joined by a lossless line. By what percentage does the DC power
    flow approximation $\theta$ overstate the AC value $\sin\theta$? Enter a percentage.
    """)
    return


@app.cell
def _():
    ex3 = answer_box("Overstatement (%)")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3):
    _x = np.deg2rad(20)
    _err = 100 * (_x / np.sin(_x) - 1)
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _err, unit="%", hint="Convert 20° to radians first, then compute x / sin x − 1."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $x = 20 \cdot \pi/180 = {_x:.5f}$ rad and $\sin x = {np.sin(_x):.5f}$, so $x/\sin x - 1 = {_err:.2f}\%$.
    The Taylor estimate $x^2/6 = {100 * _x**2 / 6:.2f}\%$ is close, as expected for a small angle.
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
    **Exercise 4.** In the section F network, bus 2's load grows by 0.5 pu (its injection changes by
    $-0.5$ pu), with the extra power supplied by the slack. By how many degrees does $\theta_2$ change?
    Use the sensitivity matrix rather than re-solving.
    """)
    return


@app.cell
def _():
    ex4 = answer_box("Change in θ2 (degrees)")
    return (ex4,)


@app.cell(hide_code=True)
def _(b_inverse, b_reduced, ex4):
    _d = float(np.degrees(b_inverse[0, 0] * -0.5))
    _det = float(np.linalg.det(b_reduced))
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _d, unit="°", hint="Δθ2 = (B⁻¹)₂₂ · ΔP2, then convert radians to degrees."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    The reduced matrix is $\begin{{bmatrix}} {b_reduced[0, 0]:.0f} & {b_reduced[0, 1]:.0f} \\
    {b_reduced[1, 0]:.0f} & {b_reduced[1, 1]:.0f} \end{{bmatrix}}$ with determinant {_det:.0f}, so the
    $(2,2)$ entry of the inverse is ${b_reduced[1, 1]:.0f}/{_det:.0f} = {b_inverse[0, 0]:.5f}$ rad/pu.
    $\Delta\theta_2 = {b_inverse[0, 0]:.5f} \times (-0.5) = {np.deg2rad(_d):.5f}$ rad $= {_d:.3f}°$.
    The angle moves further from the slack, as a heavier load should.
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
    **Exercise 5.** Solve $2\sin\theta = 1$ with Newton's method from $\theta_0 = 0$ rad. Enter $\theta_2$, the
    value after two iterations, in radians. The check uses a tolerance of 0.02%, so carry at least five
    significant digits. (The section G widget with $P = 1.0$ shows the same iterates in degrees.)
    """)
    return


@app.cell
def _():
    ex5 = answer_box("θ2 (rad)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5, newton_iterates):
    _it = newton_iterates(1.0, 0.0, 2, p_max=2.0)
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, float(_it[2]), rel_tol=2e-4, unit="rad", hint="θ1 = θ0 − f(θ0)/f'(θ0) with f' = 2 cos θ."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $f(\theta) = 2\sin\theta - 1$, $f'(\theta) = 2\cos\theta$.

    - $\theta_1 = 0 - (0 - 1)/2 = {_it[1]:.6f}$.
    - $\theta_2 = {_it[1]:.6f} - \dfrac{{2\sin({_it[1]:.4f}) - 1}}{{2\cos({_it[1]:.4f})}} = {_it[2]:.6f}$.

    The exact root is $\pi/6 = {np.pi / 6:.6f}$. The error went from {abs(_it[0] - np.pi / 6):.1e} to
    {abs(_it[1] - np.pi / 6):.1e} to {abs(_it[2] - np.pi / 6):.1e}: each error is roughly a constant times
    the square of the one before.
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
    **Exercise 6 (concept).** A current phasor $\tilde I$ is multiplied by $j$. What happens to its magnitude
    and angle? Use the answer to explain why the voltage across an inductor, $\tilde V = j\omega L\,\tilde I$,
    leads the current by 90°.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    $j = 1\angle 90°$, so multiplying by $j$ leaves the magnitude unchanged and adds 90° to the angle.
    $\omega L$ is a positive real number that only scales. Therefore $\tilde V = j\omega L\,\tilde I$ has
    magnitude $\omega L|\tilde I|$ and angle $\angle\tilde I + 90°$: the voltage is 90° ahead of the current.
    In time, differentiation does the same thing, since $\frac{d}{dt}\cos\omega t = -\omega\sin\omega t =
    \omega\cos(\omega t + 90°)$. For a capacitor, $1/(j\omega C) = -j/(\omega C)$ rotates by $-90°$, so the
    current leads the voltage.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: a KCL phasor sum

    Kirchhoff's current law holds for phasors: the phasor currents entering a node sum to the phasor current
    leaving it. Magnitudes do **not** add, because the currents are out of phase.

    Complete `my_phasor_sum` below. It receives a list of `(magnitude, angle_degrees)` tuples and returns
    their complex sum as a Python or numpy complex number. Use only numpy (`np.cos`, `np.sin`,
    `np.deg2rad`), not `powersys.phasor.polar`.

    The check uses four branch currents flowing into a node; the sum is the current that must leave through
    the fifth branch. The figure draws the four currents head to tail and, once you return a value, your sum
    as an arrow from the origin. A correct sum ends exactly at the tip of the chain.
    """)
    return


@app.cell
def _():
    def my_phasor_sum(phasors: list[tuple[float, float]]) -> complex | None:
        """Sum phasors given in polar form.

        Args:
            phasors: Tuples (magnitude, angle in degrees).

        Returns:
            The complex sum, or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: for each (m, deg), convert to m * (cos(rad) + j sin(rad)) and add.
        return None

    return (my_phasor_sum,)


@app.cell(hide_code=True)
def _(my_phasor_sum):
    checkpoint_currents = [(12.0, 0.0), (8.0, -110.0), (5.0, 140.0), (3.5, 65.0)]
    _ref = complex(np.sum(polar([m for m, _ in checkpoint_currents], [a for _, a in checkpoint_currents])))
    _yours = my_phasor_sum(checkpoint_currents)
    _chain = {f"I{k + 1} = {m:g} ∠ {a:g}°": polar(m, a) for k, (m, a) in enumerate(checkpoint_currents)}
    _fig = phasor_diagram(_chain, chain=True, limit=16, size=420)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_phasor_sum` above."), kind="neutral")
    else:
        _yours = complex(_yours)
        phasor_diagram({"your sum": _yours}, colors=["black"], limit=16, size=420, fig=_fig)
        _err = abs(_yours - _ref)
        _out = mo.callout(
            mo.md(
                f"**Pass.** Your sum {fmt(_yours, 4, 'A')} matches the reference (abs difference {_err:.2e})."
                if _err < 1e-9
                else f"**Not yet.** Your sum is {fmt(_yours, 4, 'A')}; it is {_err:.3e} A from the reference. "
                "Check that you converted degrees to radians."
            ),
            kind="success" if _err < 1e-9 else "danger",
        )
    _table = pl.DataFrame(
        {
            "branch": [f"I{k + 1}" for k in range(len(checkpoint_currents))],
            "magnitude (A)": [m for m, _ in checkpoint_currents],
            "angle (deg)": [a for _, a in checkpoint_currents],
        }
    )
    mo.vstack([mo.hstack([_table, show_chart(_fig)], widths=[0.4, 0.6]), _out])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_phasor_sum(phasors):
        total = 0j
        for mag, deg in phasors:
            rad = np.deg2rad(deg)
            total += mag * (np.cos(rad) + 1j * np.sin(rad))
        return total
    ```
    A vectorized version: `m, a = np.array(phasors).T; return np.sum(m * np.exp(1j * np.deg2rad(a)))`.
    Self-check: the magnitude of the sum is much smaller than the arithmetic sum of the magnitudes, because
    the currents partly cancel.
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
    | Optional: Schaum's Trigonometry | Radian measure; trigonometric functions of a general angle and the unit circle; inverse trigonometric functions; complex numbers in polar form and De Moivre's theorem |
    | Schaum's Electric Circuits (Nahvi & Edminister) | The complex number system (appendix); sinusoidal steady-state analysis, for the conjugate and phasor products |
    | Schaum's Differential Equations (Bronson & Costa) | Matrices and linear systems (review chapter before systems of linear ODEs); complex exponentials in solutions of second-order ODEs |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Power flows: direct and iterative solutions of linear equations, Newton-Raphson for nonlinear equations; DC power flow |
    | Mohan, *Electric Power Systems: A First Course* | Review of basic electric circuit concepts (phasors, complex numbers); power flow chapter, Newton-Raphson |

    **Next week:** nodal analysis in matrix form, sinusoidal steady state, phasors, impedance and admittance.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'trig',
                1,
                'Sections 1.3 (measures of angles) and 1.7 (linear and angular velocity): 6 solved problems, converting between degrees and radians and between rpm, Hz and rad/s',
                'Radians and ω = 2πf',
            ),
            (
                'trig',
                2,
                'Sections 2.5 (quadrant signs) and 2.8 (points on a unit circle): 5 solved problems',
                'Unit circle view',
            ),
            (
                'trig',
                13,
                'Section 13.4 (principal-value range): 4 solved problems; for each, say which quadrant atan(b/a) would get wrong',
                'atan vs atan2 view',
            ),
            (
                'trig',
                15,
                'Sections 15.6 to 15.8 (polar form, multiplication and division in polar form, De Moivre): 8 solved problems, at least three with the angle in quadrant II or III',
                'Complex numbers and the checkpoint',
            ),
            (
                'calculus',
                47,
                '3 solved problems on Maclaurin series of sin x and cos x; bound the error at 15 degrees',
                'Small-angle view',
            ),
            (
                'calculus',
                21,
                "Newton's method section: 3 solved problems; record how many correct digits each iteration adds",
                "Newton's method view",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
