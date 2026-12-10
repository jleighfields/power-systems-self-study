import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 12: Laplace transforms and transfer functions")

with app.setup:
    import math

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots
    from scipy import integrate, signal
    from scipy.integrate import solve_ivp

    from powersys.plotting import PALETTE
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 12: Laplace transforms and transfer functions

    **Phase 3, ODEs and dynamics.** Time budget: 5 to 6 hours.

    Week 11 solved linear ODEs with characteristic roots. This week recasts the same work as algebra.
    The Laplace transform turns differentiation into multiplication by $s$, so a linear ODE with initial
    conditions becomes a rational function of $s$. Partial fractions split that function into simple
    pieces whose inverse transforms you read from a table. The denominator roots are the **poles**, and
    they are exactly the characteristic roots from week 11.

    The second half of the notebook uses the transfer function as a modeling language. Block diagrams,
    feedback, steady-state error and frequency response all follow from manipulating rational functions.
    The last section applies this to the **load-frequency control** loop of a power system and derives
    the steady-state frequency drop after a load step with one line of algebra.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises at the end.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Definition, transform pairs, properties | Every later section |
    | B | Solving an ODE with initial conditions | Simulation checks without a time stepper |
    | C | Partial fractions: distinct, repeated, complex poles | Inverse transforms by table lookup |
    | D | Transfer functions, poles and zeros | Reading dynamics off the s-plane (week 13 eigenvalues) |
    | E | Final value theorem | Steady-state frequency deviation (week 14) |
    | F | Block diagrams, feedback, P vs. PI control | Governor droop vs. AGC (week 14) |
    | G | Frequency response and Bode plots | Oscillation damping, controller tuning |
    | H | Load-frequency control loop | Primary frequency response, ECE480A9 RL for grid control |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. The Laplace transform

    For a function $f(t)$ defined for $t \ge 0$, the (one-sided) Laplace transform is

    $$F(s) = \mathcal{L}\{f(t)\} = \int_0^\infty f(t)\, e^{-st}\, dt ,$$

    where $s = \sigma + j\omega$ is a complex number. For real $s > 0$ you can read the integral as a
    weighted area: the kernel $e^{-st}$ discounts late times, the same way a discount rate weights future
    cash flows in a net present value. $F(s)$ is the "present value" of $f$ at discount rate $s$.
    The integral converges for $\operatorname{Re}(s)$ large enough to beat the growth of $f$ (the region
    of convergence); for the signals in this course that is never a practical issue.

    **Why it is useful.** Integrating by parts,

    $$\mathcal{L}\{f'(t)\} = \int_0^\infty f'(t) e^{-st} dt = \big[f e^{-st}\big]_0^\infty + s\int_0^\infty f e^{-st} dt
    = sF(s) - f(0).$$

    Differentiation becomes multiplication by $s$, with the initial condition appearing as an additive term.
    An ODE in $t$ becomes an algebraic equation in $s$.

    The view below computes the integral numerically for a few signals and compares it with the table
    entry. Move $s$ and watch the weighted area shrink as the discounting gets heavier.
    """)
    return


@app.cell
def _():
    def time_from_residues(r: np.ndarray, p: np.ndarray, t: np.ndarray, tol: float = 1e-6) -> np.ndarray:
        """Inverse Laplace transform of a strictly proper rational function from its residues.

        Follows the ordering of ``scipy.signal.residue``: for a pole repeated m times the
        residues are listed for the terms 1/(s-p), 1/(s-p)^2, ..., 1/(s-p)^m, and each term
        r/(s-p)^k inverts to r t^(k-1)/(k-1)! e^(pt).

        Args:
            r: Residues.
            p: Poles, with repeated poles adjacent.
            t: Time grid in seconds.
            tol: Distance below which two adjacent poles count as one repeated pole.

        Returns:
            f(t) on the grid. The imaginary parts of conjugate pairs cancel, so the real part is returned.
        """
        f = np.zeros(len(t), dtype=complex)
        start = 0
        for i in range(len(p)):
            if i > 0 and abs(p[i] - p[i - 1]) < tol:
                power = i - start
            else:
                start, power = i, 0
            f += r[i] * t**power / math.factorial(power) * np.exp(p[i] * t)
        return f.real

    return (time_from_residues,)


@app.cell
def _():
    lap_fn = mo.ui.dropdown(
        ["Unit step: 1", "Exponential: exp(-2t)", "Ramp: t", "Cosine: cos(3t)"],
        value="Exponential: exp(-2t)",
        label="f(t)",
    )
    lap_s = mo.ui.slider(0.2, 5, step=0.1, value=1.0, label="s (real, 1/s)", show_value=True)
    return lap_fn, lap_s


@app.cell(hide_code=True)
def _(lap_fn, lap_s):
    def laplace_integrand_view(kind: str, s: float) -> mo.Html:
        """Show f(t), the weighted integrand f(t)e^(-st) and F(s) for a real s.

        Args:
            kind: Label of the signal from the dropdown.
            s: Real value of the Laplace variable.

        Returns:
            The view.
        """
        table = {
            "Unit step: 1": (lambda t: np.ones_like(t), lambda x: 1 / x, r"1/s"),
            "Exponential: exp(-2t)": (lambda t: np.exp(-2 * t), lambda x: 1 / (x + 2), r"1/(s+2)"),
            "Ramp: t": (lambda t: t, lambda x: 1 / x**2, r"1/s^2"),
            "Cosine: cos(3t)": (lambda t: np.cos(3 * t), lambda x: x / (x**2 + 9), r"s/(s^2+9)"),
        }
        f, F, F_tex = table[kind]
        # Integrate to 40/s: the neglected tail is weighted by at most exp(-40) times polynomial growth.
        area, _ = integrate.quad(lambda t: f(t) * np.exp(-s * t), 0, 40 / s, limit=500)
        t = np.linspace(0, 6, 600)
        s_grid = np.linspace(0.2, 5, 200)

        fig = make_subplots(
            1, 2, subplot_titles=("f(t) and the weighted integrand f(t)e^(-st)", "F(s) along the real s axis")
        )
        fig.add_scatter(x=t, y=f(t), name="f(t)", line=dict(color="gray", dash="dash"), row=1, col=1)
        fig.add_scatter(
            x=t, y=f(t) * np.exp(-s * t), name="f(t) e^(-st)", fill="tozeroy",
            line=dict(color=PALETTE[0], width=2.5), row=1, col=1,
        )
        fig.add_scatter(x=s_grid, y=F(s_grid), name="F(s) from the table", line=dict(color=PALETTE[2], width=2.5), row=1, col=2)
        fig.add_scatter(
            x=[s], y=[area], mode="markers", marker=dict(size=12, color=PALETTE[1]),
            name="numerical integral", row=1, col=2,
        )
        fig.update_xaxes(title="t (s)", row=1, col=1)
        fig.update_xaxes(title="s", row=1, col=2)
        fig.update_yaxes(type="log", row=1, col=2)

        err = abs(area - F(s))
        return mo.vstack(
            [
                mo.hstack([lap_fn, lap_s], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{area:.5f}", "Numerical integral"),
                        (f"{F(s):.5f}", f"Table: {F_tex}"),
                        (f"{err:.1e}", "Absolute difference"),
                    ]
                ),
                mo.md(
                    f"At s = {s:.1f}, the shaded area under $f(t)e^{{-st}}$ is {area:.4f}, which matches the "
                    f"table entry ${F_tex}$ = {F(s):.4f}. Raising $s$ discounts later times more heavily, so the "
                    "area shrinks. For the cosine, the kernel damps the oscillation so that the positive and "
                    "negative lobes no longer cancel exactly."
                ),
                terms(
                    r"**kernel** $e^{-st}$: the weighting function &ensp;|&ensp; **region of convergence**: the "
                    r"values of $s$ for which the integral is finite &ensp;|&ensp; $u(t)$: the unit step, 0 for "
                    r"$t<0$ and 1 for $t \ge 0$"
                ),
            ]
        )

    laplace_integrand_view(lap_fn.value, lap_s.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Transform pairs and properties

    These cover nearly every problem in this course. All time functions are for $t \ge 0$.

    | $f(t)$ | $F(s)$ | | Property | Time domain | $s$ domain |
    |:---|:---|:---|:---|:---|:---|
    | $\delta(t)$ (impulse) | $1$ | | Linearity | $a f + b g$ | $aF + bG$ |
    | $u(t)$ (unit step) | $1/s$ | | First derivative | $f'(t)$ | $sF(s) - f(0)$ |
    | $t$ | $1/s^2$ | | Second derivative | $f''(t)$ | $s^2F(s) - s f(0) - f'(0)$ |
    | $t^n/n!$ | $1/s^{n+1}$ | | Integral | $\int_0^t f(\tau)d\tau$ | $F(s)/s$ |
    | $e^{-at}$ | $1/(s+a)$ | | Time shift (delay $T$) | $f(t-T)u(t-T)$ | $e^{-sT}F(s)$ |
    | $t\,e^{-at}$ | $1/(s+a)^2$ | | Frequency shift | $e^{-at}f(t)$ | $F(s+a)$ |
    | $\sin\omega t$ | $\omega/(s^2+\omega^2)$ | | Convolution | $(f * g)(t)$ | $F(s)G(s)$ |
    | $\cos\omega t$ | $s/(s^2+\omega^2)$ | | Initial value | $f(0^+)$ | $\lim_{s\to\infty} sF(s)$ |
    | $e^{-at}\sin\omega t$ | $\omega/((s+a)^2+\omega^2)$ | | Final value | $\lim_{t\to\infty} f(t)$ | $\lim_{s\to 0} sF(s)$ (if the limit exists) |
    | $e^{-at}\cos\omega t$ | $(s+a)/((s+a)^2+\omega^2)$ | | | | |

    The frequency-shift property is how the damped sinusoids arise: multiplying by $e^{-at}$ slides
    every pole left by $a$. The final value theorem needs a condition (section E): every pole of $sF(s)$
    must lie strictly in the left half-plane.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Solving an ODE with initial conditions

    Solve $y'' + 3y' + 2y = 4u(t)$ with $y(0) = 1$ and $y'(0) = 0$. This is a second-order system with a
    step input of size 4 that starts away from rest, so both the forcing and the initial state contribute.

    **Step 1: transform each term.** Using the derivative rules,

    $$\big[s^2 Y - s\,y(0) - y'(0)\big] + 3\big[sY - y(0)\big] + 2Y = \frac{4}{s}.$$

    **Step 2: substitute the initial conditions and collect $Y$.**

    $$(s^2 + 3s + 2)\,Y = \frac{4}{s} + s + 3
    \quad\Longrightarrow\quad
    Y(s) = \frac{s^2 + 3s + 4}{s\,(s+1)(s+2)} .$$

    The denominator $s^2 + 3s + 2 = (s+1)(s+2)$ is the characteristic polynomial from week 11; the extra
    factor $s$ comes from the step input.

    **Step 3: partial fractions.** Write $Y = A/s + B/(s+1) + C/(s+2)$ and find each coefficient by the
    **cover-up rule**: multiply by the factor and set $s$ to its root. For example
    $A = \left.\frac{s^2+3s+4}{(s+1)(s+2)}\right|_{s=0}$.

    **Step 4: invert term by term** using $1/(s+a) \to e^{-at}$. The cell below does steps 3 and 4 with
    `scipy.signal.residue` and checks the result against `solve_ivp`.
    """)
    return


@app.cell
def _():
    ode_num = [1.0, 3.0, 4.0]  # s^2 + 3s + 4
    ode_den = np.polymul([1.0, 0.0], np.polymul([1.0, 1.0], [1.0, 2.0]))  # s (s + 1)(s + 2)
    ode_r, ode_p, _ = signal.residue(ode_num, ode_den)
    ode_r, ode_p = ode_r.real, ode_p.real
    # Sort by pole, from 0 down to -2, so the coefficients read A, B, C.
    _order = np.argsort(-ode_p)
    ode_r, ode_p = ode_r[_order], ode_p[_order]

    ode_t = np.linspace(0, 6, 61)
    ode_laplace = ode_r[0] + ode_r[1] * np.exp(-ode_t) + ode_r[2] * np.exp(-2 * ode_t)
    _sol = solve_ivp(
        lambda t, x: [x[1], 4.0 - 3.0 * x[1] - 2.0 * x[0]],
        (0, 6), [1.0, 0.0], t_eval=ode_t, rtol=1e-10, atol=1e-12,
    )
    ode_max_err = float(np.max(np.abs(_sol.y[0] - ode_laplace)))
    ode_table = pl.DataFrame({"t (s)": ode_t, "Laplace solution": ode_laplace, "solve_ivp": _sol.y[0]})[::10]
    return ode_max_err, ode_p, ode_r, ode_table


@app.cell(hide_code=True)
def _(ode_max_err, ode_p, ode_r, ode_table):
    _A, _B, _C = ode_r
    mo.vstack(
        [
            mo.md(
                rf"""
    `signal.residue` returns residues {", ".join(f"{x:.4g}" for x in ode_r)} at poles
    {", ".join(f"{x:.4g}" for x in ode_p)}, so $A = {_A:.4g}$, $B = {_B:.4g}$, $C = {_C:.4g}$ and

    $$y(t) = {_A:.4g} {_B:+.4g}\,e^{{-t}} {_C:+.4g}\,e^{{-2t}}, \qquad t \ge 0.$$

    Check the initial conditions directly: $y(0) = {_A + _B + _C:.4g}$ and
    $y'(0) = {-_B - 2 * _C:.4g}$. The constant term {_A:.4g} is the steady state $4/2$ that the step
    drives the system to; the exponentials are the two modes, with time constants 1 s and 0.5 s.
    The largest difference from the `solve_ivp` solution on the grid is {ode_max_err:.1e}.
    """
            ),
            ode_table,
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Partial fractions by hand

    A rational function $F(s) = N(s)/D(s)$ with $\deg N < \deg D$ (strictly proper) splits into one term
    per pole. If $\deg N \ge \deg D$, divide first; the quotient gives impulses and their derivatives,
    which `residue` returns as `k`. Three cases cover everything.

    **1. Distinct real poles.** $F(s) = \sum_i \dfrac{r_i}{s - p_i}$ with
    $r_i = \left.(s - p_i)F(s)\right|_{s = p_i}$ (the cover-up rule). Each term inverts to $r_i e^{p_i t}$.

    **2. Repeated poles.** A pole $p$ of multiplicity $m$ contributes
    $\dfrac{r_1}{s-p} + \dfrac{r_2}{(s-p)^2} + \dots + \dfrac{r_m}{(s-p)^m}$. The highest-power coefficient
    comes from the cover-up rule with $(s-p)^m$; each lower one needs a derivative:
    $r_{m-k} = \frac{1}{k!}\frac{d^k}{ds^k}\big[(s-p)^m F(s)\big]_{s=p}$. The term $r/(s-p)^k$ inverts to
    $r\,\frac{t^{k-1}}{(k-1)!}e^{pt}$, which is why repeated roots in week 11 gave $t e^{pt}$.

    **3. Complex-conjugate poles.** For a real $F$, poles $\sigma \pm j\omega$ come in pairs with conjugate
    residues. By hand it is usually faster to complete the square and match the table:

    $$\frac{a s + b}{(s-\sigma)^2 + \omega^2} = a\,\frac{s-\sigma}{(s-\sigma)^2+\omega^2} +
    \frac{b + a\sigma}{\omega}\,\frac{\omega}{(s-\sigma)^2+\omega^2}
    \quad\longrightarrow\quad
    e^{\sigma t}\Big[a\cos\omega t + \frac{b + a\sigma}{\omega}\sin\omega t\Big].$$

    **Reading `scipy.signal.residue`.** It returns `r, p, k` with polynomials in descending powers of $s$.
    For a repeated pole, the residues are listed in ascending powers of $1/(s-p)$. For a complex pair it
    returns two complex residues $r$ and $\bar r$; the pair inverts to $2\,\mathrm{Re}(r e^{pt})$, which
    equals the cosine-sine form above.

    Pick a case below. The hand derivation is coded separately from `residue`, and both are compared
    against `scipy.signal.impulse`, which simulates the system instead of inverting it.
    """)
    return


@app.cell
def _():
    pf_case = mo.ui.dropdown(
        ["Distinct real poles", "Repeated pole", "Complex-conjugate poles"],
        value="Repeated pole",
        label="Case",
    )
    return (pf_case,)


@app.cell(hide_code=True)
def _(pf_case, time_from_residues):
    def partial_fraction_view(case: str) -> mo.Html:
        """Compare a hand partial-fraction expansion with scipy.signal.residue and a simulation.

        Args:
            case: Which of the three worked examples to show.

        Returns:
            The view.
        """
        examples = {
            "Distinct real poles": dict(
                num=[5.0, 7.0], den=np.polymul([1.0, 1.0], [1.0, 3.0]),
                F_tex=r"\dfrac{5s+7}{(s+1)(s+3)}",
                steps=(
                    r"Cover-up at $s=-1$: $(5(-1)+7)/(-1+3) = 1$. Cover-up at $s=-3$: "
                    r"$(5(-3)+7)/(-3+1) = 4$. So $F = \frac{1}{s+1} + \frac{4}{s+3}$."
                ),
                f_tex=r"e^{-t} + 4e^{-3t}",
                hand=lambda t: np.exp(-t) + 4 * np.exp(-3 * t),
            ),
            "Repeated pole": dict(
                num=[1.0, 3.0], den=np.polymul(np.polymul([1.0, 1.0], [1.0, 1.0]), [1.0, 2.0]),
                F_tex=r"\dfrac{s+3}{(s+1)^2(s+2)}",
                steps=(
                    r"Cover-up at $s=-2$: $(-2+3)/(-2+1)^2 = 1$. Highest power at $s=-1$: "
                    r"$(s+3)/(s+2)\,|_{s=-1} = 2$. Lower power: $\frac{d}{ds}\frac{s+3}{s+2} = "
                    r"\frac{-1}{(s+2)^2}$, which is $-1$ at $s=-1$. So "
                    r"$F = \frac{-1}{s+1} + \frac{2}{(s+1)^2} + \frac{1}{s+2}$."
                ),
                f_tex=r"-e^{-t} + 2t\,e^{-t} + e^{-2t}",
                hand=lambda t: -np.exp(-t) + 2 * t * np.exp(-t) + np.exp(-2 * t),
            ),
            "Complex-conjugate poles": dict(
                num=[2.0, 3.0], den=np.array([1.0, 2.0, 5.0]),
                F_tex=r"\dfrac{2s+3}{s^2+2s+5}",
                steps=(
                    r"Complete the square: $s^2+2s+5 = (s+1)^2 + 2^2$, so $\sigma=-1$, $\omega=2$. "
                    r"Write $2s+3 = 2(s+1) + 1$. Then "
                    r"$F = 2\frac{s+1}{(s+1)^2+4} + \frac{1}{2}\cdot\frac{2}{(s+1)^2+4}$."
                ),
                f_tex=r"e^{-t}\left(2\cos 2t + 0.5\sin 2t\right)",
                hand=lambda t: np.exp(-t) * (2 * np.cos(2 * t) + 0.5 * np.sin(2 * t)),
            ),
        }
        ex = examples[case]
        r, p, _ = signal.residue(ex["num"], ex["den"])
        t = np.linspace(0, 8, 400)
        f_hand = ex["hand"](t)
        f_res = time_from_residues(r, p, t)
        _, f_sim = signal.impulse((ex["num"], ex["den"]), T=t)
        zeros = np.roots(ex["num"])

        fig = make_subplots(1, 2, column_widths=[0.38, 0.62], subplot_titles=("Poles (x) and zeros (o)", "f(t)"))
        fig.add_scatter(
            x=p.real, y=p.imag, mode="markers", marker=dict(symbol="x", size=14, color=PALETTE[1]),
            name="poles", row=1, col=1,
        )
        fig.add_scatter(
            x=zeros.real, y=zeros.imag, mode="markers",
            marker=dict(symbol="circle-open", size=14, color=PALETTE[0], line=dict(width=2)),
            name="zeros", row=1, col=1,
        )
        fig.update_xaxes(range=[-4, 1], zeroline=True, zerolinecolor="gray", title="Re(s)", row=1, col=1)
        fig.update_yaxes(range=[-3, 3], zeroline=True, zerolinecolor="gray", title="Im(s)", row=1, col=1)
        fig.add_scatter(x=t, y=f_sim, name="signal.impulse (simulation)", line=dict(color="lightgray", width=8), row=1, col=2)
        fig.add_scatter(x=t, y=f_hand, name="hand expansion", line=dict(color=PALETTE[0], width=2.5), row=1, col=2)
        fig.add_scatter(x=t, y=f_res, name="from residue()", line=dict(color=PALETTE[1], dash="dot", width=2.5), row=1, col=2)
        fig.update_xaxes(title="t (s)", row=1, col=2)

        res_table = pl.DataFrame(
            {
                "pole p": [f"{z.real:+.4f} {z.imag:+.4f}j" for z in p],
                "residue r": [f"{z.real:+.4f} {z.imag:+.4f}j" for z in r],
            }
        )
        err_res = float(np.max(np.abs(f_hand - f_res)))
        err_sim = float(np.max(np.abs(f_hand - f_sim)))
        return mo.vstack(
            [
                pf_case,
                mo.md(f"$$F(s) = {ex['F_tex']}$$ {ex['steps']} Inverting term by term: $f(t) = {ex['f_tex']}$."),
                mo.hstack([show_chart(fig, 360), mo.vstack([mo.md("**`signal.residue` output**"), res_table])], widths=[0.72, 0.28]),
                stat_row(
                    [
                        (f"{err_res:.1e}", "Max |hand - residue|"),
                        (f"{err_sim:.1e}", "Max |hand - impulse sim|"),
                        (f"{len(p)}", "Number of poles"),
                    ]
                ),
                mo.md(
                    "The three curves coincide: the hand expansion, the expansion assembled from `residue`, and a "
                    "numerical simulation of the impulse response. The simulation agrees because the inverse "
                    "transform of $F(s)$ is the impulse response of a system whose transfer function is $F(s)$ "
                    "(section D)."
                ),
                terms(
                    r"**pole**: root of the denominator; each pole $p$ contributes a mode $e^{pt}$ &ensp;|&ensp; "
                    r"**zero**: root of the numerator; zeros set how much of each mode appears &ensp;|&ensp; "
                    r"**residue**: the coefficient of $1/(s-p)$"
                ),
            ]
        )

    partial_fraction_view(pf_case.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Transfer functions, poles and zeros

    For a linear time-invariant system at rest ($y$ and its derivatives zero at $t = 0$), the ratio of output
    to input transforms is independent of the input:

    $$G(s) = \frac{Y(s)}{U(s)} = \frac{b_m s^m + \dots + b_0}{s^n + a_{n-1}s^{n-1} + \dots + a_0}.$$

    For the ODE in section B, $G(s) = 1/(s^2+3s+2)$. Three facts make $G$ the central object:

    - The **impulse response** $g(t) = \mathcal{L}^{-1}\{G(s)\}$, because $\mathcal{L}\{\delta\} = 1$.
    - The response to any input is $Y = G U$, a convolution in time. A step input gives $Y = G(s)/s$.
    - The **poles** of $G$ are the characteristic roots. Each contributes a mode $e^{pt}$:
      $\operatorname{Re}(p)$ sets growth or decay and $\operatorname{Im}(p)$ sets the oscillation frequency.
      The **zeros** do not create modes; they change how much of each mode appears in the output.

    The view below has a pair of complex-conjugate poles $p = \sigma \pm j\omega_d$ and an optional zero $z$:

    $$G(s) = \frac{\omega_n^2\,(1 - s/z)}{(s-p)(s-\bar p)} = \frac{\omega_n^2\,(1 - s/z)}{s^2 - 2\sigma s + \omega_n^2},
    \qquad \omega_n^2 = \sigma^2 + \omega_d^2,$$

    scaled so that $G(0) = 1$ (a unit step settles at 1 when the system is stable). The damping ratio is
    $\zeta = -\sigma/\omega_n$, the same $\zeta$ as week 11.
    """)
    return


@app.cell
def _():
    pz_sigma = mo.ui.slider(-3, 1, step=0.1, value=-0.5, label="Pole real part σ (1/s)", show_value=True)
    pz_wd = mo.ui.slider(0, 6, step=0.1, value=3.0, label="Pole imaginary part ωd (rad/s)", show_value=True)
    pz_use_zero = mo.ui.switch(label="Add a zero", value=False)
    pz_zero = mo.ui.slider(
        steps=[-5, -4, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4, 5],
        value=-1,
        label="Zero location z",
        show_value=True,
    )
    return pz_sigma, pz_use_zero, pz_wd, pz_zero


@app.cell(hide_code=True)
def _(pz_sigma, pz_use_zero, pz_wd, pz_zero):
    def pole_zero_view(sig: float, wd: float, with_zero: bool, z: float) -> mo.Html:
        """Show the s-plane and the step and impulse responses of a complex pole pair with an optional zero.

        Args:
            sig: Real part of the poles.
            wd: Imaginary part of the upper pole.
            with_zero: Whether to include the zero.
            z: Zero location on the real axis.

        Returns:
            The view.
        """
        wn2 = sig**2 + wd**2
        gain = wn2 if wn2 > 1e-9 else 1.0  # a double pole at the origin has no finite DC gain to normalize
        den = np.array([1.0, -2 * sig, wn2])
        num = gain * np.array([-1 / z, 1.0]) if with_zero else np.array([gain])
        if sig < -1e-9:
            t_end = min(6 / abs(sig), 30.0)
        elif sig > 1e-9:
            t_end = 8.0
        else:
            t_end = 15.0
        t = np.linspace(0, t_end, 1500)
        _, y_step = signal.step((num, den), T=t)
        _, y_imp = signal.impulse((num, den), T=t)
        poles = np.roots(den)

        fig = make_subplots(
            1, 3, column_widths=[0.3, 0.35, 0.35],
            subplot_titles=("s-plane", "Step response", "Impulse response"),
        )
        fig.add_vrect(x0=-6, x1=0, fillcolor=PALETTE[2], opacity=0.07, line_width=0, row=1, col=1)
        fig.add_scatter(
            x=poles.real, y=poles.imag, mode="markers", marker=dict(symbol="x", size=14, color=PALETTE[1]),
            name="poles", row=1, col=1,
        )
        if with_zero:
            fig.add_scatter(
                x=[z], y=[0], mode="markers", name="zero",
                marker=dict(symbol="circle-open", size=14, color=PALETTE[0], line=dict(width=2)), row=1, col=1,
            )
        fig.update_xaxes(range=[-5.5, 5.5], zeroline=True, zerolinecolor="gray", title="Re(s)", row=1, col=1)
        fig.update_yaxes(range=[-6.5, 6.5], zeroline=True, zerolinecolor="gray", title="Im(s)", row=1, col=1)
        if sig < -1e-9 and wd > 0:
            env = np.exp(sig * t)
            fig.add_scatter(
                x=np.r_[t, np.nan, t], y=np.r_[1 + env, np.nan, 1 - env], mode="lines",
                line=dict(color="gray", dash="dot"), name="envelope 1 ± e^(σt)", row=1, col=2,
            )
        fig.add_scatter(x=t, y=y_step, name="step", line=dict(color=PALETTE[0], width=2.5), row=1, col=2)
        fig.add_scatter(x=t, y=y_imp, name="impulse", line=dict(color=PALETTE[3], width=2.5), row=1, col=3)
        fig.update_xaxes(title="t (s)", row=1, col=2)
        fig.update_xaxes(title="t (s)", row=1, col=3)

        zeta = -sig / np.sqrt(wn2) if wn2 > 1e-9 else float("nan")
        if sig < -1e-9:
            story = (
                f"Both poles are in the left half-plane (shaded), so the system is **stable**. The envelope "
                f"$e^{{\\sigma t}}$ shrinks by a factor of $e$ every {1 / abs(sig):.2f} s, and the step response "
                f"settles to within 2% in about $4/|\\sigma|$ = {4 / abs(sig):.1f} s. "
            )
            if wd > 0:
                overshoot = 100 * max(float(y_step.max()) - 1.0, 0.0)
                story += (
                    f"The imaginary part sets the ringing: $\\omega_d$ = {wd:.1f} rad/s, a period of "
                    f"{2 * np.pi / wd:.2f} s. The damping ratio is $\\zeta$ = {zeta:.3f} and the step overshoots "
                    f"by {overshoot:.1f}%."
                )
            else:
                story += "With $\\omega_d = 0$ the poles sit together on the real axis: a critically damped response with no oscillation."
        elif abs(sig) <= 1e-9:
            story = (
                "The poles are on the imaginary axis, so the system is **marginally stable**: the oscillation "
                "neither grows nor decays."
                if wd > 0
                else "A double pole at the origin is a double integrator: the step response grows like $t^2/2$."
            )
        else:
            story = (
                f"The poles are in the right half-plane, so the system is **unstable**: the envelope grows by a "
                f"factor of $e$ every {1 / sig:.2f} s, so even a bounded input such as a step produces an unbounded output."
            )
        if with_zero and z < 0:
            story += (
                f" The left-half-plane zero at s = {z} adds a scaled derivative of the response "
                "($G$ contains $1 - s/z$), which speeds the rise and adds overshoot, more so the closer the zero is to the origin."
            )
        elif with_zero:
            undershoot = 100 * max(-float(y_step[: len(t) // 3].min()), 0.0)
            story += (
                f" The right-half-plane zero at s = {z} makes the step response start in the wrong direction "
                f"(initial undershoot {undershoot:.1f}%). This is **non-minimum-phase** behavior. A hydro turbine "
                "is the standard power system example: opening the gate first lowers the power output, because "
                "the water column in the penstock takes time to accelerate."
            )
        return mo.vstack(
            [
                mo.hstack([pz_sigma, pz_wd], justify="start", gap=2),
                mo.hstack([pz_use_zero, pz_zero], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{sig:+.1f} ± j{wd:.1f}", "Poles"),
                        (f"{zeta:.3f}" if np.isfinite(zeta) else "n/a", "Damping ratio ζ"),
                        (f"{np.sqrt(wn2):.2f} rad/s", "Natural frequency ωn"),
                        (f"{2 * np.pi / wd:.2f} s" if wd > 0 else "none", "Oscillation period"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**damping ratio** $\zeta = -\sigma/\omega_n$ &ensp;|&ensp; **natural frequency** "
                    r"$\omega_n = |p|$ &ensp;|&ensp; **damped frequency** $\omega_d = \omega_n\sqrt{1-\zeta^2}$ "
                    r"&ensp;|&ensp; **non-minimum phase**: a zero in the right half-plane"
                ),
            ]
        )

    pole_zero_view(pz_sigma.value, pz_wd.value, pz_use_zero.value, pz_zero.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. The final value theorem

    If $f(t)$ settles to a constant, that constant is

    $$\lim_{t\to\infty} f(t) = \lim_{s\to 0} sF(s).$$

    The condition matters: every pole of $sF(s)$ must be strictly in the left half-plane. Otherwise $f(t)$
    oscillates forever or diverges, and the formula still returns a number that means nothing.

    For a step input of size $K$ into a stable $G$, $Y(s) = G(s)K/s$, so $y(\infty) = K\,G(0)$. The
    **DC gain** $G(0)$ is the steady-state output per unit of constant input. Section H uses exactly this to
    get the steady-state frequency deviation after a load step without simulating anything.

    Below, $G(s) = 1/(s^2 + a s + 4)$ with a step of size $K$. The theorem predicts $y(\infty) = K/4$ for
    any $a > 0$. Set $a \le 0$ to see the theorem's condition fail.
    """)
    return


@app.cell
def _():
    fvt_k = mo.ui.slider(0.5, 10, step=0.5, value=4.0, label="Step size K", show_value=True)
    fvt_a = mo.ui.slider(-1, 4, step=0.1, value=1.0, label="Damping coefficient a", show_value=True)
    return fvt_a, fvt_k


@app.cell(hide_code=True)
def _(fvt_a, fvt_k):
    def final_value_view(K: float, a: float) -> mo.Html:
        """Compare the final value theorem prediction with a simulated step response.

        Args:
            K: Step size.
            a: Coefficient of s in the denominator s^2 + a s + 4.

        Returns:
            The view.
        """
        den = [1.0, a, 4.0]
        poles = np.roots(den)
        stable = bool(np.all(poles.real < 0))
        # Simulate for about ten time constants of the slowest mode, capped at 120 s.
        t_end = min(max(12.0, 10 / (a / 2)), 120.0) if a > 0 else 20.0
        t = np.linspace(0, t_end, 3000)
        _, y = signal.step(([K], den), T=t)
        fvt = K / 4

        fig = go.Figure()
        fig.add_scatter(x=t, y=y, name="y(t), simulated", line=dict(color=PALETTE[0], width=2.5))
        fig.add_hline(y=fvt, line=dict(color=PALETTE[1], dash="dash"), annotation_text=f"K·G(0) = {fvt:.3f}")
        fig.update_xaxes(title="t (s)")
        fig.update_yaxes(title="y(t)")
        if not stable:
            fig.update_yaxes(range=[-3 * fvt - 1, 3 * fvt + 1])

        if stable:
            story = (
                f"The poles {poles[0]:.2f} and {poles[1]:.2f} are in the left half-plane, so the theorem applies. "
                f"It predicts {fvt:.4f}; the simulation ends at {y[-1]:.4f} after {t_end:.0f} s. Doubling K "
                "doubles the final value, because the system is linear and $G(0)$ does not depend on K. "
                "Changing a changes how the response gets there, not where it ends."
            )
        elif abs(a) < 1e-9:
            story = (
                f"With a = 0 the poles are at ±j2 on the imaginary axis. The response oscillates forever between "
                f"0 and {2 * fvt:.2f}. The formula still returns {fvt:.3f}, which is only the midpoint of the oscillation: "
                "the theorem's condition is violated, so its answer is meaningless."
            )
        else:
            story = (
                f"With a = {a:.1f} the poles {poles[0]:.2f} and {poles[1]:.2f} are in the right half-plane and the "
                f"response grows without bound. The formula still returns {fvt:.3f}, which is wrong. Always check "
                "pole locations before applying the final value theorem."
            )
        return mo.vstack(
            [
                mo.hstack([fvt_k, fvt_a], justify="start", gap=2),
                show_chart(fig, 340),
                stat_row(
                    [
                        (f"{fvt:.4f}", "Final value theorem K·G(0)"),
                        (f"{y[-1]:.4f}", f"Simulated y({t_end:.0f} s)"),
                        ("applies" if stable else "does not apply", "Theorem condition"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**DC gain** $G(0)$: steady-state output per unit constant input &ensp;|&ensp; "
                    r"**final value theorem**: $f(\infty) = \lim_{s\to0} sF(s)$ when all poles of $sF$ are in the open left half-plane"
                ),
            ]
        )

    final_value_view(fvt_k.value, fvt_a.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Block diagrams and feedback

    Transfer functions compose like multiplication. Blocks in **series** multiply ($G_1 G_2$), blocks in
    **parallel** add ($G_1 + G_2$). For a **negative feedback** loop with forward path $G$ and feedback path
    $H$, the error is $E = R - HY$ and $Y = GE$. Eliminating $E$:

    $$Y = G(R - HY) \quad\Longrightarrow\quad \frac{Y}{R} = \frac{G}{1 + GH}.$$

    The closed-loop poles are the roots of $1 + G(s)H(s) = 0$, which differ from the open-loop poles of $G$.
    That is how feedback changes dynamics, for better or worse.

    **Steady-state error.** With unity feedback ($H = 1$) and a controller $C(s)$ in front of a plant
    $G_p(s)$, the error transform is $E = R/(1 + C G_p)$. For a unit step $R = 1/s$ the final value theorem gives

    $$e_{ss} = \lim_{s\to 0} \frac{1}{1 + C(s)G_p(s)}.$$

    - **Proportional (P)** control, $C = K_p$: $e_{ss} = 1/(1 + K_p G_p(0))$. Raising $K_p$ shrinks the
      error but never removes it.
    - **Proportional-integral (PI)** control, $C = K_p + K_i/s$: $C(0)$ is infinite, so $e_{ss} = 0$. The
      integrator keeps pushing until the error is exactly zero.

    The same contrast appears in power system frequency control. A governor with droop is a
    proportional controller on frequency and leaves a steady-state frequency error. Automatic generation
    control (AGC) adds an integrator and removes it (week 14).

    The plant below is $G_p(s) = 2/\big((s+1)(s+2)\big)$, which has $G_p(0) = 1$.
    """)
    return


@app.cell
def _():
    fb_mode = mo.ui.dropdown(["P", "PI"], value="P", label="Controller")
    fb_kp = mo.ui.slider(0.2, 20, step=0.2, value=2.0, label="Kp", show_value=True)
    fb_ki = mo.ui.slider(0, 15, step=0.5, value=2.0, label="Ki (PI only)", show_value=True)
    return fb_ki, fb_kp, fb_mode


@app.cell(hide_code=True)
def _(fb_ki, fb_kp, fb_mode):
    def feedback_view(mode: str, kp: float, ki: float) -> mo.Html:
        """Closed-loop step response and poles for P or PI control of a second-order plant.

        Args:
            mode: "P" or "PI".
            kp: Proportional gain.
            ki: Integral gain, used only in PI mode.

        Returns:
            The view.
        """
        ng, dg = np.array([2.0]), np.array([1.0, 3.0, 2.0])  # plant 2 / ((s+1)(s+2))
        if mode == "P":
            nc, dc = np.array([kp]), np.array([1.0])
        else:
            nc, dc = np.array([kp, ki]), np.array([1.0, 0.0])
        cl_num = np.polymul(nc, ng)
        cl_den = np.polyadd(np.polymul(dc, dg), cl_num)
        err_num = np.polymul(dc, dg)
        poles = np.roots(cl_den)
        stable = bool(np.all(poles.real < -1e-9))
        t = np.linspace(0, 15 if stable else 8, 2000)
        _, y = signal.step((cl_num, cl_den), T=t)
        _, e = signal.step((err_num, cl_den), T=t)

        if mode == "P":
            e_fvt = 1 / (1 + kp)  # 1 / (1 + Kp Gp(0)) with Gp(0) = 1
        elif stable:
            e_fvt = 0.0
        else:
            e_fvt = float("nan")
        # Overshoot is measured against the closed-loop final value T(0), which is below 1 under P control.
        y_final = cl_num[-1] / cl_den[-1]
        overshoot = 100 * max(float(y.max()) / y_final - 1.0, 0.0) if stable else float("nan")

        fig = make_subplots(1, 2, column_widths=[0.65, 0.35], subplot_titles=("Closed-loop step response", "Closed-loop poles"))
        fig.add_scatter(x=t, y=np.ones_like(t), name="reference r(t)", line=dict(color="gray", dash="dash"), row=1, col=1)
        fig.add_scatter(x=t, y=y, name="output y(t)", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=t, y=e, name="error e(t)", line=dict(color=PALETTE[1], width=2), row=1, col=1)
        fig.update_xaxes(title="t (s)", row=1, col=1)
        if not stable:
            fig.update_yaxes(range=[-3, 4], row=1, col=1)
        fig.add_vrect(x0=-12, x1=0, fillcolor=PALETTE[2], opacity=0.07, line_width=0, row=1, col=2)
        fig.add_scatter(
            x=[-1, -2], y=[0, 0], mode="markers", name="open-loop poles",
            marker=dict(symbol="x", size=11, color="gray"), row=1, col=2,
        )
        fig.add_scatter(
            x=poles.real, y=poles.imag, mode="markers", name="closed-loop poles",
            marker=dict(symbol="x", size=14, color=PALETTE[1]), row=1, col=2,
        )
        fig.update_xaxes(range=[-6, 2], zeroline=True, zerolinecolor="gray", title="Re(s)", row=1, col=2)
        fig.update_yaxes(range=[-8, 8], zeroline=True, zerolinecolor="gray", title="Im(s)", row=1, col=2)

        if mode == "P":
            story = (
                f"Proportional control with $K_p$ = {kp:.1f} leaves a steady-state error of "
                f"$1/(1+K_p)$ = {e_fvt:.4f}; the simulation ends at {e[-1]:.4f}. Raising $K_p$ shrinks the error but "
                f"pushes the closed-loop poles apart vertically, so the response rings more (overshoot {overshoot:.1f}%). "
                "With this second-order plant, P control never goes unstable, but the error never reaches zero."
            )
        else:
            # Characteristic polynomial s^3 + 3s^2 + (2+2Kp)s + 2Ki; Routh: stable iff 3(2+2Kp) > 2Ki.
            ki_max = 3 * (1 + kp)
            if stable:
                story = (
                    f"The integrator drives the steady-state error to zero (simulation ends at {e[-1]:.1e}). "
                    f"The price is a third closed-loop pole and more oscillation as $K_i$ grows: overshoot is "
                    f"{overshoot:.1f}%. The Routh criterion for $s^3 + 3s^2 + (2+2K_p)s + 2K_i$ gives stability "
                    f"for $K_i$ < {ki_max:.1f} at this $K_p$."
                )
            else:
                story = (
                    f"$K_i$ = {ki:.1f} exceeds the Routh limit {ki_max:.1f} for $K_p$ = {kp:.1f}: a pair of "
                    "closed-loop poles has crossed into the right half-plane and the loop oscillates with growing "
                    "amplitude. Integral action that is too aggressive destabilizes the loop; AGC gains are kept "
                    "small for the same reason."
                )
        return mo.vstack(
            [
                mo.hstack([fb_mode, fb_kp, fb_ki], justify="start", gap=2),
                show_chart(fig, 360),
                stat_row(
                    [
                        (f"{e_fvt:.4f}" if np.isfinite(e_fvt) else "n/a", "Steady-state error (FVT)"),
                        (f"{e[-1]:.4f}", f"Error at t = {t[-1]:.0f} s"),
                        (f"{poles.real.max():+.3f}", "Largest closed-loop Re(p)"),
                        (f"{overshoot:.1f}%" if stable else "n/a", "Overshoot"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**open loop**: $C G_p$ without feedback &ensp;|&ensp; **closed loop**: $CG_p/(1+CG_p)$ "
                    r"&ensp;|&ensp; **steady-state error** $e_{ss}$: $\lim_{t\to\infty}[r(t)-y(t)]$ &ensp;|&ensp; "
                    r"**type 1 system**: one integrator in the loop, zero step error"
                ),
            ]
        )

    feedback_view(fb_mode.value, fb_kp.value, fb_ki.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. Frequency response and Bode plots

    Drive a stable system with $u(t) = \sin\omega t$. After the transient dies out, the output is a sinusoid
    at the same frequency, scaled by $|G(j\omega)|$ and shifted by $\angle G(j\omega)$:

    $$y_{ss}(t) = |G(j\omega)|\,\sin\big(\omega t + \angle G(j\omega)\big).$$

    This is the phasor idea from week 1: evaluate the transfer function on the imaginary axis $s = j\omega$
    and you get the complex gain for that frequency. A **Bode plot** shows $20\log_{10}|G(j\omega)|$ (dB)
    and $\angle G(j\omega)$ against $\log\omega$. For the standard second-order system
    $G = \omega_n^2/(s^2 + 2\zeta\omega_n s + \omega_n^2)$, a small $\zeta$ produces a **resonant peak**
    near $\omega_n$. Electromechanical oscillations in a power system show up the same way: lightly damped
    modes appear as peaks in the frequency response of the grid, which is how oscillation monitoring
    tools find them from measured data.

    Below, $\omega_n$ = 2 rad/s. Choose a damping ratio and an input frequency.
    """)
    return


@app.cell
def _():
    bode_zeta = mo.ui.slider(steps=[0.1, 0.2, 0.3, 0.5, 0.707, 1.0, 1.5], value=0.2, label="Damping ratio ζ", show_value=True)
    bode_w = mo.ui.slider(
        steps=[0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0], value=2.0, label="Input frequency ω (rad/s)", show_value=True
    )
    return bode_w, bode_zeta


@app.cell(hide_code=True)
def _(bode_w, bode_zeta):
    def bode_view(zeta: float, w_in: float) -> mo.Html:
        """Bode plot of a second-order system and its steady-state response to a sine input.

        Args:
            zeta: Damping ratio.
            w_in: Input frequency in rad/s.

        Returns:
            The view.
        """
        wn = 2.0
        num, den = [wn**2], [1.0, 2 * zeta * wn, wn**2]
        w = np.logspace(-1, 1.5, 400)
        _, H = signal.freqresp((num, den), w)
        _, H_in = signal.freqresp((num, den), [w_in])
        mag_db = 20 * np.log10(np.abs(H))
        phase = np.degrees(np.unwrap(np.angle(H)))
        g_in, ph_in = abs(H_in[0]), np.degrees(np.angle(H_in[0]))

        # Long enough for the transient (about 4/(zeta wn)) to die out, then three input periods.
        period = 2 * np.pi / w_in
        t_end = 1.5 * 4 / (zeta * wn) + 3 * period
        t = np.linspace(0, t_end, max(4000, int(80 * t_end / period)))
        u = np.sin(w_in * t)
        _, y, _ = signal.lsim((num, den), u, t)
        tail = t > t_end - 3 * period
        amp_measured = (y[tail].max() - y[tail].min()) / 2

        fig = make_subplots(
            2, 2, shared_xaxes="columns", column_widths=[0.5, 0.5], row_heights=[0.5, 0.5],
            specs=[[{}, {"rowspan": 2}], [{}, None]],
            subplot_titles=("Magnitude (dB)", "Steady state: last three input periods", "Phase (degrees)"),
        )
        fig.add_scatter(x=w, y=mag_db, line=dict(color=PALETTE[0], width=2.5), name="|G(jω)|", row=1, col=1)
        fig.add_scatter(x=[w_in], y=[20 * np.log10(g_in)], mode="markers", marker=dict(size=11, color=PALETTE[1]), showlegend=False, row=1, col=1)
        fig.add_scatter(x=w, y=phase, line=dict(color=PALETTE[2], width=2.5), name="∠G(jω)", row=2, col=1)
        fig.add_scatter(x=[w_in], y=[ph_in], mode="markers", marker=dict(size=11, color=PALETTE[1]), showlegend=False, row=2, col=1)
        fig.update_xaxes(type="log", row=1, col=1)
        fig.update_xaxes(type="log", title="ω (rad/s)", row=2, col=1)
        fig.add_scatter(x=t[tail] - t[tail][0], y=u[tail], name="input u(t)", line=dict(color="gray", dash="dash"), row=1, col=2)
        fig.add_scatter(x=t[tail] - t[tail][0], y=y[tail], name="output y(t)", line=dict(color=PALETTE[0], width=2.5), row=1, col=2)
        fig.update_xaxes(title="time within window (s)", row=1, col=2)

        peak_db = float(mag_db.max())
        story = (
            f"At ω = {w_in} rad/s the transfer function gives $|G(j\\omega)|$ = {g_in:.3f} "
            f"({20 * np.log10(g_in):+.1f} dB) and $\\angle G(j\\omega)$ = {ph_in:.1f}°. The simulated output "
            f"amplitude after the transient is {amp_measured:.3f}, and the output lags the input by "
            f"{-ph_in / 360 * period:.2f} s ({-ph_in:.0f}° of a {period:.2f} s period). "
        )
        if zeta < 0.707:
            story += (
                f"With ζ = {zeta}, the magnitude peaks at {peak_db:+.1f} dB near ω = {wn:.0f} rad/s: inputs near the "
                "natural frequency are amplified. Lower damping makes the peak taller and narrower."
            )
        else:
            story += f"With ζ = {zeta} there is no resonant peak; the gain falls off monotonically above $\\omega_n$."
        return mo.vstack(
            [
                mo.hstack([bode_zeta, bode_w], justify="start", gap=2),
                show_chart(fig, 440),
                stat_row(
                    [
                        (f"{g_in:.3f}", "|G(jω)| from G"),
                        (f"{amp_measured:.3f}", "Measured output amplitude"),
                        (f"{ph_in:.1f}°", "Phase ∠G(jω)"),
                        (f"{peak_db:+.1f} dB", "Peak magnitude"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**frequency response** $G(j\omega)$ &ensp;|&ensp; **dB**: $20\log_{10}$ of a magnitude ratio "
                    r"&ensp;|&ensp; **resonant peak**: maximum of $|G(j\omega)|$, present when $\zeta < 1/\sqrt2$"
                ),
            ]
        )

    bode_view(bode_zeta.value, bode_w.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## H. Power systems tie: the load-frequency control loop

    Week 14 derives these blocks from physics. Here they are taken as given so the focus stays on the transfer
    function algebra. All quantities are per-unit deviations from the operating point on the system base.

    - **Rotating mass and load.** The net power imbalance accelerates the machines:
      $2H\,\frac{d\Delta\omega}{dt} = \Delta P_m - \Delta P_L - D\,\Delta\omega$, so
      $\Delta\omega(s) = \dfrac{\Delta P_m(s) - \Delta P_L(s)}{2Hs + D}$. $H$ is the inertia constant (s) and
      $D$ is the load damping (load power drops with frequency because motors slow down).
    - **Governor and turbine.** $\Delta P_m(s) = \dfrac{1}{1+sT_g}\cdot\dfrac{1}{1+sT_t}\,\Delta P_{ref}(s)$,
      two first-order lags for the valve actuator and the steam or water path.
    - **Droop.** The governor's input is $\Delta P_{ref} = -\Delta\omega / R$. A droop of $R$ = 0.05 pu
      means a 5% frequency change moves the unit from zero to full output.

    The loop is a negative feedback with forward path $G = 1/(2Hs+D)$ (from net power to speed) and feedback
    path $H_{fb} = \frac{1}{R}\cdot\frac{1}{(1+sT_g)(1+sT_t)}$. With $\Delta P_L$ entering with a minus sign,

    $$\frac{\Delta\omega(s)}{\Delta P_L(s)} = \frac{-\,\frac{1}{2Hs+D}}{1 + \frac{1}{R}\,\frac{1}{(2Hs+D)(1+sT_g)(1+sT_t)}}
    = \frac{-(1+sT_g)(1+sT_t)}{(2Hs+D)(1+sT_g)(1+sT_t) + 1/R}.$$

    For a load step $\Delta P_L(s) = \Delta P_L/s$, the final value theorem gives

    $$\Delta\omega_{ss} = \lim_{s\to0} s\cdot\frac{-(1+sT_g)(1+sT_t)}{(2Hs+D)(1+sT_g)(1+sT_t)+1/R}\cdot\frac{\Delta P_L}{s}
    = \frac{-\Delta P_L}{D + 1/R}.$$

    $H$, $T_g$ and $T_t$ drop out: they shape the transient, not the destination. The quantity
    $\beta = D + 1/R$ is the **frequency response characteristic** (pu power per pu frequency). This is the
    P-control steady-state error from section F in power system clothing.
    """)
    return


@app.cell
def _():
    LFC_TG = 0.2  # governor time constant (s), a typical textbook value for a steam unit
    LFC_TT = 0.5  # turbine time constant (s)
    F0_HZ = 60.0

    def lfc_transfer(H: float, D: float, R: float, Tg: float, Tt: float) -> tuple[np.ndarray, np.ndarray]:
        """Closed-loop transfer function from load change to speed deviation, both in per unit.

        Args:
            H: Inertia constant (s).
            D: Load damping (pu power per pu frequency).
            R: Droop (pu frequency per pu power).
            Tg: Governor time constant (s).
            Tt: Turbine time constant (s).

        Returns:
            Numerator and denominator polynomial coefficients in descending powers of s.
        """
        lags = np.polymul([Tg, 1.0], [Tt, 1.0])
        den = np.polyadd(np.polymul([2 * H, D], lags), [1.0 / R])
        return -lags, den

    return F0_HZ, LFC_TG, LFC_TT, lfc_transfer


@app.cell(hide_code=True)
def _(F0_HZ, LFC_TG, LFC_TT, lfc_transfer):
    # Confirm the transfer function and the final value theorem with a state-space solve_ivp simulation.
    _H, _D, _R, _dPL = 5.0, 1.0, 0.05, 0.1

    def lfc_rhs(t: float, x: np.ndarray) -> list[float]:
        """Time-domain load-frequency model: speed, valve position and mechanical power deviations.

        Args:
            t: Time (s), unused because the model is time invariant.
            x: State [d_omega, d_valve, d_pmech] in per unit.

        Returns:
            Time derivatives of the state.
        """
        dw, dpv, dpm = x
        return [
            (dpm - _dPL - _D * dw) / (2 * _H),
            (-dw / _R - dpv) / LFC_TG,
            (dpv - dpm) / LFC_TT,
        ]

    _t = np.linspace(0, 40, 401)
    _sol = solve_ivp(lfc_rhs, (0, 40), [0.0, 0.0, 0.0], t_eval=_t, rtol=1e-10, atol=1e-12)
    _num, _den = lfc_transfer(_H, _D, _R, LFC_TG, LFC_TT)
    _, _y_tf = signal.step((_num * _dPL, _den), T=_t)
    _fvt = -_dPL / (_D + 1 / _R)
    mo.vstack(
        [
            mo.md(
                f"""
    **Check by simulation.** With H = {_H} s, D = {_D}, R = {_R}, $T_g$ = {LFC_TG} s, $T_t$ = {LFC_TT} s and a
    load step of {_dPL} pu, the state equations integrated by `solve_ivp` and the step response of the
    transfer function differ by at most {np.max(np.abs(_sol.y[0] - _y_tf)):.1e} pu over 40 s. Both end at
    {_sol.y[0, -1]:.6f} pu, and the final value theorem gives {_fvt:.6f} pu, which is
    {_fvt * F0_HZ:.4f} Hz on a {F0_HZ:.0f} Hz system.
    """
            ),
            stat_row(
                [
                    (f"{_fvt:.6f}", "FVT Δω_ss (pu)"),
                    (f"{_sol.y[0, -1]:.6f}", "solve_ivp at 40 s (pu)"),
                    (f"{_y_tf[-1]:.6f}", "signal.step at 40 s (pu)"),
                ]
            ),
        ]
    )
    return


@app.cell
def _():
    lfc_h = mo.ui.slider(2, 10, step=0.5, value=5.0, label="Inertia H (s)", show_value=True)
    lfc_r = mo.ui.slider(steps=[0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1], value=0.05, label="Droop R (pu)", show_value=True)
    lfc_d = mo.ui.slider(0, 2, step=0.25, value=1.0, label="Load damping D (pu)", show_value=True)
    lfc_dpl = mo.ui.slider(0.01, 0.2, step=0.01, value=0.1, label="Load step ΔP_L (pu)", show_value=True)
    return lfc_d, lfc_dpl, lfc_h, lfc_r


@app.cell(hide_code=True)
def _(F0_HZ, LFC_TG, LFC_TT, lfc_d, lfc_dpl, lfc_h, lfc_r, lfc_transfer):
    def lfc_view(H: float, R: float, D: float, dPL: float) -> mo.Html:
        """Frequency deviation after a load step, with and without governor droop.

        Args:
            H: Inertia constant (s).
            R: Droop (pu).
            D: Load damping (pu).
            dPL: Load step (pu).

        Returns:
            The view.
        """
        num, den = lfc_transfer(H, D, R, LFC_TG, LFC_TT)
        t = np.linspace(0, 30, 3000)
        _, dw = signal.step((num * dPL, den), T=t)
        # Without governors only the load damping responds: d_omega = -dPL / (2Hs + D).
        _, dw_free = signal.step(([-dPL], [2 * H, D]), T=t)
        fvt_hz = -dPL / (D + 1 / R) * F0_HZ
        nadir_hz = float(dw.min()) * F0_HZ
        t_nadir = float(t[np.argmin(dw)])
        poles = np.roots(den)

        fig = go.Figure()
        fig.add_scatter(x=t, y=F0_HZ + dw * F0_HZ, name="with droop control", line=dict(color=PALETTE[0], width=2.5))
        fig.add_scatter(x=t, y=F0_HZ + dw_free * F0_HZ, name="no governor (load damping only)", line=dict(color=PALETTE[1], dash="dot", width=2))
        fig.add_hline(y=F0_HZ + fvt_hz, line=dict(color=PALETTE[2], dash="dash"), annotation_text="final value theorem")
        fig.add_scatter(x=[t_nadir], y=[F0_HZ + nadir_hz], mode="markers", marker=dict(size=11, color="black"), name="nadir")
        fig.update_xaxes(title="t (s)")
        fig.update_yaxes(title="Frequency (Hz)", range=[F0_HZ + 2.2 * min(nadir_hz, fvt_hz), F0_HZ + 0.05])

        free_text = (
            f"Without governors (dotted), only load damping resists: frequency heads toward "
            f"{F0_HZ - dPL / D * F0_HZ:.2f} Hz, a deviation {(D + 1 / R) / D:.0f} times larger than with droop."
            if D > 0
            else "With D = 0 and no governors, nothing opposes the imbalance and frequency falls without limit."
        )
        return mo.vstack(
            [
                mo.hstack([lfc_h, lfc_r], justify="start", gap=2),
                mo.hstack([lfc_d, lfc_dpl], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{fvt_hz:+.4f} Hz", "Δf_ss = −ΔP_L/(D+1/R)"),
                        (f"{dw[-1] * F0_HZ:+.4f} Hz", "Simulated Δf at 30 s"),
                        (f"{nadir_hz:+.4f} Hz", f"Nadir at t = {t_nadir:.1f} s"),
                        (f"{poles.real.max():+.3f}", "Slowest closed-loop Re(p)"),
                    ]
                ),
                mo.md(
                    f"A load step of {dPL:.2f} pu settles at {fvt_hz:+.4f} Hz, as the final value theorem predicts. "
                    f"The frequency response characteristic is $\\beta = D + 1/R$ = {D + 1 / R:.1f} pu/pu. "
                    f"Change H and the transient changes (nadir {nadir_hz:+.4f} Hz) but the settling value does not. "
                    f"{free_text} The remaining error cannot be removed by droop alone; week 14 adds an integral "
                    "controller (AGC) to return frequency to 60 Hz."
                ),
                terms(
                    r"**droop** $R$: frequency change per unit change of governor output &ensp;|&ensp; **load damping** "
                    r"$D$: load sensitivity to frequency &ensp;|&ensp; **nadir**: lowest frequency reached &ensp;|&ensp; "
                    r"$\beta = D + 1/R$: frequency response characteristic"
                ),
            ]
        )

    lfc_view(lfc_h.value, lfc_r.value, lfc_d.value, lfc_dpl.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** Solve $y' + 4y = 8u(t)$ with $y(0) = 1$ by Laplace transform. What is $y(0.5)$?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("y(0.5)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    # Y = (1 + 8/s)/(s + 4) = (s + 8)/(s(s + 4)) = 2/s - 1/(s + 4).
    _r, _p, _ = signal.residue([1.0, 8.0], [1.0, 4.0, 0.0])
    _y05 = float(np.sum(_r * np.exp(_p * 0.5)).real)
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _y05, hint="Transform: sY - 1 + 4Y = 8/s."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $sY - 1 + 4Y = 8/s$, so $Y = \dfrac{{s + 8}}{{s(s+4)}}$. Cover-up: at $s=0$, $8/4 = 2$; at $s=-4$,
    $(-4+8)/(-4) = -1$. So $y(t) = 2 - e^{{-4t}}$ and $y(0.5) = 2 - e^{{-2}} = {_y05:.4f}$.
    `signal.residue([1, 8], [1, 4, 0])` returns residues {", ".join(f"{x.real:.4g}" for x in _r)} at poles
    {", ".join(f"{x.real:.4g}" for x in _p)}.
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
    **Exercise 2.** $Y(s) = \dfrac{10(s+2)}{s\,(s^2 + 4s + 8)}$. Check that the final value theorem applies,
    then find $\lim_{t\to\infty} y(t)$.
    """)
    return


@app.cell
def _():
    ex2 = answer_box("y(∞)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _poles = np.roots([1.0, 4.0, 8.0])
    _yinf = 10 * 2 / 8
    _t = np.linspace(0, 20, 2001)
    _, _y = signal.impulse(([10.0, 20.0], [1.0, 4.0, 8.0, 0.0]), T=_t)
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _yinf, hint="Multiply by s, then set s = 0."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $sY(s) = 10(s+2)/(s^2+4s+8)$ has poles at ${_poles[0].real:.0f} \pm j{abs(_poles[0].imag):.0f}$, both in the
    left half-plane, so the theorem applies: $y(\infty) = 10 \cdot 2 / 8 = {_yinf}$. Inverting $Y(s)$ numerically
    (`signal.impulse` on $Y$ treated as a transfer function) gives $y(20) = {_y[-1]:.4f}$.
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
    **Exercise 3.** $G(s) = \dfrac{1}{s^2 + 2s + 26}$. Find the damping ratio $\zeta$ of its poles. What is the
    period of the oscillation in its impulse response?
    """)
    return


@app.cell
def _():
    ex3 = answer_box("Damping ratio ζ")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3):
    _p = np.roots([1.0, 2.0, 26.0])[0]
    _zeta = -_p.real / abs(_p)
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _zeta, hint="Poles σ ± jωd; ζ = −σ/|p|."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $s^2 + 2s + 26 = (s+1)^2 + 25$, so the poles are ${_p.real:.0f} \pm j{abs(_p.imag):.0f}$. Then
    $\omega_n = |p| = \sqrt{{26}} = {abs(_p):.4f}$ rad/s and $\zeta = 1/\sqrt{{26}} = {_zeta:.4f}$. The impulse
    response is $\frac{{1}}{{5}}e^{{-t}}\sin 5t$, with period $2\pi/5 = {2 * np.pi / 5:.4f}$ s.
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
    **Exercise 4.** A plant $G_p(s) = \dfrac{4}{(s+1)(s+2)}$ is under unity-feedback proportional control with
    $K_p = 5$. What is the steady-state error to a unit step?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("Steady-state error")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4):
    _G0 = 4 / 2
    _ess = 1 / (1 + 5 * _G0)
    _cl_den = np.polyadd([1.0, 3.0, 2.0], [20.0])
    _, _y = signal.step(([20.0], _cl_den), T=np.linspace(0, 20, 2001))
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _ess, hint="e_ss = 1/(1 + Kp Gp(0))."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $G_p(0) = 4/2 = {_G0:.0f}$, so $e_{{ss}} = 1/(1 + 5 \cdot 2) = {_ess:.4f}$. The closed loop is
    $20/(s^2 + 3s + 22)$, whose step response ends at {_y[-1]:.4f}, an error of {1 - _y[-1]:.4f}. Adding an
    integrator (PI control) would remove the error.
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
    **Exercise 5.** A 60 Hz area has load damping $D = 1.5$ pu and all generators on droop $R = 0.04$ pu
    (both on the area base). The load increases by 0.05 pu. With governors only, what is the steady-state
    frequency deviation in hertz?
    """)
    return


@app.cell
def _():
    ex5 = answer_box("Δf_ss (Hz)")
    return (ex5,)


@app.cell(hide_code=True)
def _(F0_HZ, ex5):
    _beta = 1.5 + 1 / 0.04
    _df = -0.05 / _beta * F0_HZ
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _df, unit="Hz", hint="Δf_ss = −ΔP_L/(D + 1/R), times 60 Hz. Mind the sign."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\beta = D + 1/R = 1.5 + 25 = {_beta}$ pu/pu, so $\Delta f_{{ss}} = -0.05/{_beta} = {-0.05 / _beta:.6f}$ pu
    $= {_df:.4f}$ Hz. The governors pick up $\frac{{1/R}}{{\beta}}$ = {100 * 25 / _beta:.1f}% of the load
    change and the frequency-sensitive load absorbs the rest.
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
    **Exercise 6 (concept).** In the section H loop, a student doubles the inertia $H$ and expects a smaller
    steady-state frequency error. Is that right? What would actually make the steady-state error zero?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    No. $H$ appears only multiplied by $s$ in the closed-loop transfer function, so it vanishes when the final
    value theorem sets $s \to 0$. More inertia slows the frequency decline and raises the nadir, but the
    settling value is fixed by $\beta = D + 1/R$. To remove the error, the loop needs an integrator: a controller
    $K_i/s$ acting on the frequency error (or on the area control error in a multi-area system) makes
    $C(0)$ infinite and drives the steady-state deviation to zero. That is secondary control, or AGC.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: inverse Laplace transform by partial fractions

    Find $f(t) = \mathcal{L}^{-1}\{F(s)\}$ for

    $$F(s) = \frac{5s^2 + 23s + 38}{(s+1)(s^2 + 4s + 13)}.$$

    Do the expansion by hand (one real pole by cover-up, then complete the square for the quadratic), then
    complete `my_inverse_laplace` so that it returns your $f(t)$ evaluated on the time array `t`. Do not call
    `signal.residue` inside it; the point is to code the expression you derived. The check compares your
    function with the reference built from `scipy.signal.residue` on a grid from 0 to 6 s.
    """)
    return


@app.cell
def _():
    def my_inverse_laplace(t: np.ndarray) -> np.ndarray | None:
        """Return f(t) for the checkpoint F(s), evaluated on the array t.

        Args:
            t: Time grid in seconds.

        Returns:
            f(t) as an array, or None until implemented.
        """
        # Replace this with your implementation, for example
        # return A * np.exp(-t) + np.exp(-2 * t) * (B * np.cos(3 * t) + C * np.sin(3 * t))
        return None

    return (my_inverse_laplace,)


@app.cell(hide_code=True)
def _(my_inverse_laplace, time_from_residues):
    cp_num = [5.0, 23.0, 38.0]
    cp_den = np.polymul([1.0, 1.0], [1.0, 4.0, 13.0])
    cp_t = np.linspace(0, 6, 601)
    _r, _p, _ = signal.residue(cp_num, cp_den)
    cp_ref = time_from_residues(_r, _p, cp_t)
    _yours = my_inverse_laplace(cp_t)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_inverse_laplace` above."), kind="neutral")
        _fig = None
    else:
        _yours = np.asarray(_yours, dtype=float)
        _err = float(np.max(np.abs(_yours - cp_ref)))
        _ok = _err < 1e-6
        _out = mo.callout(
            mo.md(
                f"**Pass.** Your f(t) matches the reference (max abs difference {_err:.2e})."
                if _ok
                else f"**Not yet.** Max abs difference is {_err:.3e}. Check the residue at s = -1 and the "
                "coefficient of the sine term, (b + aσ)/ω."
            ),
            kind="success" if _ok else "danger",
        )
        _fig = go.Figure()
        _fig.add_scatter(x=cp_t, y=cp_ref, name="reference", line=dict(color="lightgray", width=8))
        _fig.add_scatter(x=cp_t, y=_yours, name="yours", line=dict(color=PALETTE[0], width=2.5))
        _fig.update_xaxes(title="t (s)")
    mo.vstack([_out] + ([show_chart(_fig, 300)] if _fig is not None else []))
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    Cover-up at $s = -1$: $\dfrac{5 - 23 + 38}{1 - 4 + 13} = \dfrac{20}{10} = 2$. Subtracting
    $2(s^2+4s+13)$ from the numerator leaves $3s^2 + 15s + 12 = (s+1)(3s+12)$, so

    $$F(s) = \frac{2}{s+1} + \frac{3s + 12}{(s+2)^2 + 9} = \frac{2}{s+1} + 3\,\frac{s+2}{(s+2)^2+9} + 2\,\frac{3}{(s+2)^2+9}.$$

    ```python
    def my_inverse_laplace(t):
        return 2 * np.exp(-t) + np.exp(-2 * t) * (3 * np.cos(3 * t) + 2 * np.sin(3 * t))
    ```
    Self-check: $f(0) = 2 + 3 = 5$, which equals the initial value theorem
    $\lim_{s\to\infty} sF(s) = 5$ (the ratio of leading coefficients).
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
    | Schaum's Differential Equations (Bronson & Costa) | The Laplace transform; inverse Laplace transforms (partial fractions); convolutions and the unit step function; solutions of linear differential equations with constant coefficients by Laplace transforms |
    | Optional: Schaum's Laplace Transforms | Transform tables and properties; inverse transforms; applications to ODEs |
    | Optional: Schaum's Feedback and Control Systems | Transfer functions and block diagram algebra; steady-state errors; Bode analysis |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Power system controls: load-frequency control, turbine-governor block diagrams |
    | Mohan, *Electric Power Systems: A First Course* | Interconnected operation and frequency regulation (control of real power) |
    | Schaum's Electric Circuits (Nahvi & Edminister) | The Laplace transform method for circuits; network functions, poles and zeros, frequency response |

    **Next week:** systems of linear ODEs in state-space form, the matrix exponential, and eigenvalue
    stability, ending with the small-signal stability of a generator on an infinite bus.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'odes',
                21,
                'Definition and properties sections: 4 solved problems',
                'Transform pairs and properties',
            ),
            (
                'odes',
                22,
                '5 solved problems, including at least two that need partial fractions with complex poles',
                'Partial fractions and the checkpoint',
            ),
            (
                'odes',
                23,
                '2 solved problems on the unit step function and translations',
                'Step inputs',
            ),
            (
                'odes',
                24,
                '4 solved problems solving initial-value problems by Laplace transform',
                'Solving an ODE by Laplace',
            ),
            (
                'circuits',
                16,
                'Sections 16.5 (initial-value and final-value theorems) and 16.6 (partial-fractions expansions): 4 solved problems',
                'Final value theorem, governor example',
            ),
            (
                'calculus',
                33,
                'Optional: 4 solved problems if partial fractions are rusty',
                'Partial fractions',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
