import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 13: State space and eigenvalue stability")

with app.setup:
    from collections.abc import Callable

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots
    from scipy import linalg, signal
    from scipy.integrate import solve_ivp

    from powersys.plotting import PALETTE
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 13: Systems of linear ODEs, state space and eigenvalue stability

    **Phase 3, ODEs and dynamics.** Time budget: 5 to 6 hours.

    Week 12 described a system by one transfer function from one input to one output. Real power systems
    have many interacting states (rotor angles, speeds, governor valves, exciter voltages), so the working
    representation is a set of first-order ODEs in matrix form:

    $$\dot{\mathbf{x}} = A\mathbf{x} + B\mathbf{u}, \qquad \mathbf{y} = C\mathbf{x} + D\mathbf{u}.$$

    Everything about the unforced behavior is in the **eigenvalues** and **eigenvectors** of $A$. The
    eigenvalues are the poles from week 12; the eigenvectors say which states move together in each mode.
    Small-signal stability studies of large grids (thousands of states) are exactly this computation applied
    to a linearized model.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises at the end.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | From an n-th order ODE to $\dot x = Ax + Bu$ | Simulation, controller design, neural ODEs |
    | B | Matrix exponential, modes and eigenvectors | Reading a response as a sum of modes |
    | C | Stability from eigenvalues; 2 × 2 phase portraits | Classifying equilibria |
    | D | Damping ratio and frequency of each mode | Oscillation damping criteria |
    | E | Linearization with the Jacobian | Small-signal models of nonlinear grids |
    | F | Small-signal stability of a machine on an infinite bus | Swing modes, steady-state stability limit (week 14) |
    | G | Participation factors | Locating which generators drive an oscillation |
    | H | Transfer function to and from state space | Connecting weeks 12 and 13 |
    | I | Learning $f$ in $\dot x = f(x)$ | ECE480A9 neural ODEs for power system dynamics |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. From an n-th order ODE to state space

    Any linear ODE of order $n$ can be rewritten as $n$ first-order equations by naming the output and its
    derivatives as states. For

    $$y^{(n)} + a_{n-1}y^{(n-1)} + \dots + a_1 y' + a_0 y = b_0 u,$$

    choose $x_1 = y,\ x_2 = y',\ \dots,\ x_n = y^{(n-1)}$. Then $\dot x_k = x_{k+1}$ for $k < n$, and the last
    equation is the ODE solved for $y^{(n)}$:

    $$
    \dot{\mathbf{x}} =
    \underbrace{\begin{bmatrix}
    0 & 1 & & \\
    & \ddots & \ddots & \\
    & & 0 & 1 \\
    -a_0 & -a_1 & \cdots & -a_{n-1}
    \end{bmatrix}}_{A\ \text{(companion form)}}\mathbf{x} +
    \begin{bmatrix} 0 \\ \vdots \\ 0 \\ b_0 \end{bmatrix} u,
    \qquad y = \begin{bmatrix} 1 & 0 & \cdots & 0 \end{bmatrix}\mathbf{x}.
    $$

    The characteristic polynomial of this $A$ is exactly the ODE's characteristic polynomial, so its
    eigenvalues are the week 11 characteristic roots and the week 12 poles.

    Why bother, when the scalar ODE already works? Numerical integrators (`solve_ivp`, every power system
    dynamics package) and machine-learning models of dynamics (neural ODEs) all expect first-order form.
    Multiple inputs and outputs fit without extra machinery, and the linear algebra of $A$ (eigenvalues,
    eigenvectors, controllability) becomes available.

    The cell below builds the companion matrix for $y''' + 4y'' + 6y' + 4y = u$ and checks its eigenvalues
    against the roots of the characteristic polynomial.
    """)
    return


@app.cell
def _():
    def companion_matrix(a: list[float]) -> np.ndarray:
        """Companion-form state matrix for y^(n) + a[n-1] y^(n-1) + ... + a[0] y = b0 u.

        Args:
            a: Coefficients [a0, a1, ..., a_{n-1}] in ascending order of derivative.

        Returns:
            The n × n matrix A with states [y, y', ..., y^(n-1)].
        """
        n = len(a)
        A = np.zeros((n, n))
        A[:-1, 1:] = np.eye(n - 1)
        A[-1, :] = -np.asarray(a, dtype=float)
        return A

    A3 = companion_matrix([4.0, 6.0, 4.0])
    A3_eig = np.sort_complex(np.linalg.eigvals(A3))
    A3_roots = np.sort_complex(np.roots([1.0, 4.0, 6.0, 4.0]))
    return A3, A3_eig, A3_roots, companion_matrix


@app.cell(hide_code=True)
def _(A3, A3_eig, A3_roots):
    _rows = r" \\ ".join(" & ".join(f"{v:g}" for v in row) for row in A3)
    mo.md(
        rf"""
    $$A = \begin{{bmatrix}} {_rows} \end{{bmatrix}}$$

    | | values |
    |:---|:---|
    | eigenvalues of $A$ (`np.linalg.eigvals`) | {", ".join(f"{z.real:+.4f}{z.imag:+.4f}j" for z in A3_eig)} |
    | roots of $s^3 + 4s^2 + 6s + 4$ (`np.roots`) | {", ".join(f"{z.real:+.4f}{z.imag:+.4f}j" for z in A3_roots)} |

    The largest difference is {np.max(np.abs(A3_eig - A3_roots)):.1e}. One real mode decays like $e^{{-2t}}$ and a
    complex pair produces a decaying oscillation at 1 rad/s.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. The matrix exponential, modes and eigenvectors

    For the scalar ODE $\dot x = ax$, the solution is $x(t) = e^{at}x(0)$. The matrix version is the same
    with the **matrix exponential**:

    $$\mathbf{x}(t) = e^{At}\mathbf{x}(0) + \int_0^t e^{A(t-\tau)}B\,\mathbf{u}(\tau)\,d\tau,
    \qquad e^{At} = I + At + \frac{(At)^2}{2!} + \cdots$$

    The series is the definition; it is not how you compute it (`scipy.linalg.expm` uses a scaled Pade
    approximation). The insight comes from diagonalizing. If $A$ has $n$ independent eigenvectors,
    $A = V\Lambda V^{-1}$ with $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$ and eigenvectors in
    the columns of $V$, then every power $A^k = V\Lambda^k V^{-1}$ and so

    $$e^{At} = V e^{\Lambda t} V^{-1}
    \quad\Longrightarrow\quad
    \mathbf{x}(t) = \sum_{i=1}^n c_i\, \mathbf{v}_i\, e^{\lambda_i t}, \qquad \mathbf{c} = V^{-1}\mathbf{x}(0).$$

    The free response is a sum of **modes**. Mode $i$ has a fixed shape $\mathbf{v}_i$ (which states move and in
    what proportion) and a time behavior $e^{\lambda_i t}$. The initial condition only sets how much of each
    mode is excited, through $c_i$. In the change of coordinates $\mathbf{z} = V^{-1}\mathbf{x}$, the system
    decouples into $n$ scalar equations $\dot z_i = \lambda_i z_i$.

    The cell below computes the free response of the section A system three ways.
    """)
    return


@app.cell
def _(A3):
    b3_x0 = np.array([1.0, 0.0, 0.0])
    b3_t = np.linspace(0, 6, 61)
    # Method 1: matrix exponential at each time.
    b3_expm = np.array([linalg.expm(A3 * t) @ b3_x0 for t in b3_t])
    # Method 2: eigen-decomposition, x(t) = V diag(exp(lambda t)) V^-1 x0.
    _lam, _V = np.linalg.eig(A3)
    _c = np.linalg.solve(_V, b3_x0)
    b3_modal = np.real(np.array([_V @ (_c * np.exp(_lam * t)) for t in b3_t]))
    # Method 3: numerical integration.
    b3_ivp = solve_ivp(lambda t, x: A3 @ x, (0, 6), b3_x0, t_eval=b3_t, rtol=1e-11, atol=1e-13).y.T
    b3_table = pl.DataFrame(
        {
            "method pair": ["expm vs eigen-decomposition", "expm vs solve_ivp"],
            "max |difference|": [
                float(np.max(np.abs(b3_expm - b3_modal))),
                float(np.max(np.abs(b3_expm - b3_ivp))),
            ],
        }
    )
    b3_table
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **See the modes.** Take $A = \begin{bmatrix} -1 & 1 \\ 0 & -3 \end{bmatrix}$, with eigenvalues $-1$ (slow)
    and $-3$ (fast). Each eigenvector is a straight-line path: start on it and the state slides toward the
    origin along that line. Start anywhere else and the trajectory is a blend. The fast mode dies first,
    so every trajectory bends onto the slow eigenvector before arriving. Move the starting point around the
    circle.
    """)
    return


@app.cell
def _():
    mode_angle = mo.ui.slider(0, 355, step=5, value=60, label="Initial condition angle (degrees)", show_value=True)
    return (mode_angle,)


@app.cell(hide_code=True)
def _(mode_angle):
    def mode_decomposition_view(angle_deg: float) -> mo.Html:
        """Show a 2-state trajectory and its split into two modal components.

        Args:
            angle_deg: Direction of the unit initial condition.

        Returns:
            The view.
        """
        A = np.array([[-1.0, 1.0], [0.0, -3.0]])
        lam, V = np.linalg.eig(A)
        order = np.argsort(-lam.real)  # slow mode first
        lam, V = lam[order].real, V[:, order].real
        x0 = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
        c = np.linalg.solve(V, x0)
        t = np.linspace(0, 5, 300)
        modes = [c[i] * np.outer(np.exp(lam[i] * t), V[:, i]) for i in range(2)]
        x = modes[0] + modes[1]

        fig = make_subplots(1, 2, column_widths=[0.45, 0.55], subplot_titles=("Phase plane", "x1(t) split into modes"))
        for i, color in enumerate([PALETTE[0], PALETTE[1]]):
            v = V[:, i] / np.linalg.norm(V[:, i])
            fig.add_scatter(
                x=[-1.3 * v[0], 1.3 * v[0]], y=[-1.3 * v[1], 1.3 * v[1]], mode="lines",
                line=dict(color=color, dash="dash"), name=f"eigenvector v{i + 1} (λ = {lam[i]:.0f})", row=1, col=1,
            )
        th = np.linspace(0, 2 * np.pi, 200)
        fig.add_scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="lightgray"), showlegend=False, hoverinfo="skip", row=1, col=1)
        fig.add_scatter(x=x[:, 0], y=x[:, 1], mode="lines", line=dict(color="black", width=2.5), name="trajectory", row=1, col=1)
        fig.add_scatter(x=[x0[0]], y=[x0[1]], mode="markers", marker=dict(size=11, color="black"), showlegend=False, row=1, col=1)
        fig.update_xaxes(range=[-1.4, 1.4], title="x1", row=1, col=1)
        fig.update_yaxes(range=[-1.4, 1.4], title="x2", scaleanchor="x", scaleratio=1, row=1, col=1)
        fig.add_scatter(x=t, y=x[:, 0], name="x1(t)", line=dict(color="black", width=2.5), row=1, col=2)
        fig.add_scatter(x=t, y=modes[0][:, 0], name="slow mode part, c1 v1 e^(-t)", line=dict(color=PALETTE[0], dash="dot"), row=1, col=2)
        fig.add_scatter(x=t, y=modes[1][:, 0], name="fast mode part, c2 v2 e^(-3t)", line=dict(color=PALETTE[1], dash="dot"), row=1, col=2)
        fig.update_xaxes(title="t (s)", row=1, col=2)

        if abs(c[1]) < 1e-9:
            story = "The start lies on the slow eigenvector, so only the slow mode is excited and the path is a straight line."
        elif abs(c[0]) < 1e-9:
            story = "The start lies on the fast eigenvector, so only the fast mode is excited and the path is a straight line."
        else:
            story = (
                f"The initial condition excites both modes, with weights $c_1$ = {c[0]:.3f} and $c_2$ = {c[1]:.3f}. "
                f"The fast part shrinks by a factor of $e$ every {1 / abs(lam[1]):.2f} s and the slow part every "
                f"{1 / abs(lam[0]):.2f} s, so after about one second the trajectory runs along the slow eigenvector."
            )
        return mo.vstack(
            [
                mode_angle,
                show_chart(fig, 400),
                stat_row([(f"{c[0]:+.3f}", "Slow mode weight c1"), (f"{c[1]:+.3f}", "Fast mode weight c2")]),
                mo.md(story),
                terms(
                    r"**mode**: a term $c_i\mathbf{v}_i e^{\lambda_i t}$ &ensp;|&ensp; **mode shape**: the eigenvector "
                    r"$\mathbf{v}_i$ &ensp;|&ensp; **modal coordinates** $\mathbf{z} = V^{-1}\mathbf{x}$, in which the system decouples"
                ),
            ]
        )

    mode_decomposition_view(mode_angle.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Stability from eigenvalues

    Since every free response is a sum of $e^{\lambda_i t}$ terms, the equilibrium $\mathbf{x} = 0$ is

    - **asymptotically stable** if every eigenvalue has $\operatorname{Re}(\lambda_i) < 0$;
    - **unstable** if any eigenvalue has $\operatorname{Re}(\lambda_i) > 0$;
    - **marginally stable** in the boundary case of simple eigenvalues on the imaginary axis.

    For a 2 × 2 matrix, the eigenvalues solve $\lambda^2 - \tau\lambda + \Delta = 0$ with trace
    $\tau = a_{11} + a_{22}$ and determinant $\Delta = a_{11}a_{22} - a_{12}a_{21}$. So the pair
    $(\tau, \Delta)$ classifies the equilibrium:

    | Region | Eigenvalues | Name |
    |:---|:---|:---|
    | $\Delta < 0$ | real, opposite signs | saddle (unstable) |
    | $\Delta > 0$, $\tau^2 > 4\Delta$ | real, same sign | node (stable if $\tau < 0$) |
    | $\Delta > 0$, $\tau^2 < 4\Delta$ | complex pair | spiral or focus (stable if $\tau < 0$) |
    | $\Delta > 0$, $\tau = 0$ | purely imaginary | center (marginal) |

    Set the four entries of $A$ below. The phase portrait shows the vector field $A\mathbf{x}$ as arrows and
    eight trajectories starting on a circle. The right panel places the current matrix on the trace-determinant
    plane; the parabola $\Delta = \tau^2/4$ separates nodes from spirals.
    """)
    return


@app.cell
def _():
    a11 = mo.ui.slider(-3, 3, step=0.1, value=0.0, label="a11", show_value=True)
    a12 = mo.ui.slider(-3, 3, step=0.1, value=1.0, label="a12", show_value=True)
    a21 = mo.ui.slider(-3, 3, step=0.1, value=-2.0, label="a21", show_value=True)
    a22 = mo.ui.slider(-3, 3, step=0.1, value=-0.5, label="a22", show_value=True)
    return a11, a12, a21, a22


@app.cell
def _():
    def classify_2x2(A: np.ndarray, tol: float = 1e-9) -> str:
        """Name the type of the equilibrium at the origin of x' = A x for a 2 × 2 matrix.

        Args:
            A: 2 × 2 state matrix.
            tol: Tolerance for treating the trace, determinant or discriminant as zero.

        Returns:
            A short description such as "stable spiral" or "saddle (unstable)".
        """
        tr, det = float(np.trace(A)), float(np.linalg.det(A))
        disc = tr**2 - 4 * det
        if det < -tol:
            return "saddle (unstable)"
        if abs(det) <= tol:
            return "degenerate (a zero eigenvalue: a line of equilibria)"
        if abs(tr) <= tol:
            return "center (marginally stable)"
        side = "stable" if tr < 0 else "unstable"
        if disc < -tol:
            return f"{side} spiral"
        if disc > tol:
            return f"{side} node"
        return f"{side} degenerate node (repeated eigenvalue)"

    def mode_table(lam: np.ndarray) -> pl.DataFrame:
        """Damping ratio, frequency and time constant of each eigenvalue.

        Conjugate pairs are listed once, by the member with positive imaginary part.

        Args:
            lam: Eigenvalues.

        Returns:
            Table with one row per real eigenvalue or complex pair.
        """
        rows = [z for z in lam if z.imag >= -1e-12]
        rows = sorted(rows, key=lambda z: -z.real)
        return pl.DataFrame(
            {
                "eigenvalue": [f"{z.real:+.4f} {'±' if abs(z.imag) > 1e-12 else '+'} j{abs(z.imag):.4f}" for z in rows],
                "sigma (1/s)": [float(z.real) for z in rows],
                "omega (rad/s)": [float(abs(z.imag)) for z in rows],
                "f (Hz)": [float(abs(z.imag)) / (2 * np.pi) for z in rows],
                "damping ratio": [float(-z.real / abs(z)) if abs(z) > 1e-12 else float("nan") for z in rows],
                "time constant (s)": [float(-1 / z.real) if z.real < -1e-12 else float("nan") for z in rows],
            }
        )

    return classify_2x2, mode_table


@app.cell(hide_code=True)
def _(a11, a12, a21, a22, classify_2x2):
    def matrix_2x2_view(m11: float, m12: float, m21: float, m22: float) -> mo.Html:
        """Eigenvalues, phase portrait and trace-determinant location for a 2 × 2 system.

        Args:
            m11: Entry (1, 1) of A.
            m12: Entry (1, 2) of A.
            m21: Entry (2, 1) of A.
            m22: Entry (2, 2) of A.

        Returns:
            The view.
        """
        A = np.array([[m11, m12], [m21, m22]])
        lam = np.linalg.eigvals(A)
        tr, det = float(np.trace(A)), float(np.linalg.det(A))
        kind = classify_2x2(A)
        box = 2.0

        fig = make_subplots(
            1, 3, column_widths=[0.27, 0.40, 0.33],
            subplot_titles=("Eigenvalues", "Phase portrait", "Trace-determinant plane"),
        )
        fig.add_vrect(x0=-5, x1=0, fillcolor=PALETTE[2], opacity=0.07, line_width=0, row=1, col=1)
        fig.add_scatter(
            x=lam.real, y=lam.imag, mode="markers", marker=dict(symbol="x", size=14, color=PALETTE[1]),
            name="eigenvalues", row=1, col=1,
        )
        fig.update_xaxes(range=[-4.5, 4.5], zeroline=True, zerolinecolor="gray", title="Re(λ)", row=1, col=1)
        fig.update_yaxes(range=[-4.5, 4.5], zeroline=True, zerolinecolor="gray", title="Im(λ)", row=1, col=1)

        # Vector field: unit-length arrows on a grid, drawn as one trace with None separators.
        g = np.linspace(-box, box, 13)
        X1, X2 = np.meshgrid(g, g)
        U = A[0, 0] * X1 + A[0, 1] * X2
        W = A[1, 0] * X1 + A[1, 1] * X2
        norm = np.hypot(U, W) + 1e-12
        L = 0.22
        xs, ys = [], []
        for x1, x2, u, w, n in zip(X1.ravel(), X2.ravel(), U.ravel(), W.ravel(), norm.ravel(), strict=True):
            xs += [x1, x1 + L * u / n, None]
            ys += [x2, x2 + L * w / n, None]
        fig.add_scatter(
            x=xs, y=ys, mode="lines+markers", line=dict(color="#B0B0B0", width=1),
            marker=dict(symbol="arrow", angleref="previous", size=[0, 7, 0] * (len(xs) // 3), color="#909090"),
            hoverinfo="skip", showlegend=False, row=1, col=2,
        )
        # Trajectories by repeated multiplication with the exact one-step transition matrix exp(A dt).
        dt, n_steps = 0.03, 400
        Phi = linalg.expm(A * dt)
        for k in range(8):
            x = 1.8 * np.array([np.cos(k * np.pi / 4 + 0.2), np.sin(k * np.pi / 4 + 0.2)])
            path = [x]
            for _ in range(n_steps):
                x = Phi @ x
                if np.max(np.abs(x)) > 1.3 * box:
                    break
                path.append(x)
            path = np.array(path)
            fig.add_scatter(
                x=path[:, 0], y=path[:, 1], mode="lines", line=dict(color=PALETTE[0], width=2),
                showlegend=False, hoverinfo="skip", row=1, col=2,
            )
            fig.add_scatter(
                x=[path[0, 0]], y=[path[0, 1]], mode="markers", marker=dict(size=6, color=PALETTE[0]),
                showlegend=False, hoverinfo="skip", row=1, col=2,
            )
        fig.update_xaxes(range=[-box, box], title="x1", row=1, col=2)
        fig.update_yaxes(range=[-box, box], title="x2", scaleanchor="x2", scaleratio=1, row=1, col=2)

        tau = np.linspace(-6, 6, 200)
        fig.add_scatter(x=tau, y=tau**2 / 4, mode="lines", line=dict(color="gray", dash="dash"), name="Δ = τ²/4", row=1, col=3)
        fig.add_hline(y=0, line=dict(color="gray", width=1), row=1, col=3)
        fig.add_vline(x=0, line=dict(color="gray", width=1), row=1, col=3)
        for txt, xx, yy in [
            ("saddle", 0, -3), ("stable<br>spiral", -1.6, 6.5), ("unstable<br>spiral", 1.6, 6.5),
            ("stable<br>node", -4.6, 2.2), ("unstable<br>node", 4.6, 2.2),
        ]:
            fig.add_annotation(x=xx, y=yy, text=txt, showarrow=False, font=dict(size=11, color="#555555"), row=1, col=3)
        fig.add_scatter(x=[tr], y=[det], mode="markers", marker=dict(size=13, color=PALETTE[1]), name="current A", row=1, col=3)
        fig.update_xaxes(range=[-6, 6], title="trace τ", row=1, col=3)
        fig.update_yaxes(range=[-5, 9], title="determinant Δ", row=1, col=3)

        if np.iscomplexobj(lam) and abs(lam[0].imag) > 1e-9:
            z = lam[np.argmax(lam.imag)]
            detail = (
                f"The eigenvalues are a complex pair {z.real:+.3f} ± j{abs(z.imag):.3f}: trajectories rotate with "
                f"angular frequency {abs(z.imag):.3f} rad/s (period {2 * np.pi / abs(z.imag):.2f} s) "
                + (
                    f"and the damping ratio is {-z.real / abs(z):.3f}"
                    + (" (negative, so the oscillation grows)." if z.real > 0 else ".")
                    if abs(z.real) > 1e-9
                    else "with constant amplitude, because the real part is zero."
                )
            )
        else:
            lr = np.sort(lam.real)
            detail = (
                f"The eigenvalues are real, {lr[0]:+.3f} and {lr[1]:+.3f}. Trajectories do not rotate; "
                "the eigenvector directions are the straight-line paths through the origin."
            )
        return mo.vstack(
            [
                mo.hstack([a11, a12, a21, a22], justify="start", wrap=True),
                show_chart(fig, 420),
                stat_row(
                    [
                        (kind, "Classification"),
                        (f"{tr:+.2f}", "Trace τ"),
                        (f"{det:+.2f}", "Determinant Δ"),
                        (f"{lam.real.max():+.3f}", "Largest Re(λ)"),
                    ]
                ),
                mo.md(f"Equilibrium type at the origin: **{kind}**. {detail}"),
                terms(
                    r"**trace** $\tau$: sum of eigenvalues &ensp;|&ensp; **determinant** $\Delta$: product of "
                    r"eigenvalues &ensp;|&ensp; **spiral**: complex eigenvalues &ensp;|&ensp; **saddle**: one growing and one "
                    r"decaying direction &ensp;|&ensp; **phase portrait**: trajectories drawn in state space"
                ),
            ]
        )

    matrix_2x2_view(a11.value, a12.value, a21.value, a22.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Things to try: set $a_{11} = a_{22} = 0$ and $a_{12} = -a_{21}$ for a center; make $a_{12}a_{21}$ large
    and positive for a saddle; move $a_{22}$ from $-3$ to $+3$ with $a_{12} = 1$, $a_{21} = -2$ and watch the
    point cross the vertical axis, where a stable spiral becomes unstable. That crossing, a complex pair moving
    into the right half-plane, is a **Hopf bifurcation**, and it is how poorly damped power system oscillations
    become growing ones when a controller adds negative damping.

    ## D. Damping ratio and frequency of each mode

    A complex pair $\lambda = \sigma \pm j\omega$ is one oscillatory mode with

    $$f = \frac{\omega}{2\pi}\ \text{Hz}, \qquad \zeta = \frac{-\sigma}{\sqrt{\sigma^2 + \omega^2}}, \qquad
    \text{amplitude time constant } 1/|\sigma|.$$

    The damping ratio is the cosine of the angle between the eigenvalue and the negative real axis, so lines of
    constant $\zeta$ are rays from the origin in the s-plane. Grid operators state small-signal criteria in this
    form: a minimum damping ratio for every electromechanical mode, typically a few percent. The helper
    `mode_table` used below lists these quantities. For the section A system:
    """)
    return


@app.cell
def _(A3, mode_table):
    mode_table(np.linalg.eigvals(A3))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Linearization with the Jacobian

    Most real dynamics are nonlinear: $\dot{\mathbf{x}} = f(\mathbf{x}, \mathbf{u})$. Near an equilibrium
    $(\mathbf{x}_0, \mathbf{u}_0)$ where $f(\mathbf{x}_0, \mathbf{u}_0) = 0$, a first-order Taylor expansion gives

    $$\Delta\dot{\mathbf{x}} \approx A\,\Delta\mathbf{x} + B\,\Delta\mathbf{u}, \qquad
    A = \left.\frac{\partial f}{\partial \mathbf{x}}\right|_{\mathbf{x}_0,\mathbf{u}_0}, \quad
    B = \left.\frac{\partial f}{\partial \mathbf{u}}\right|_{\mathbf{x}_0,\mathbf{u}_0}.$$

    The Hartman-Grobman theorem justifies the use: if no eigenvalue of $A$ lies on the imaginary axis, the
    nonlinear system near the equilibrium behaves qualitatively like the linear one. Stability of the
    linearization implies local stability of the nonlinear equilibrium, and the same holds for instability.

    **Pendulum with an applied torque.** $\ddot\theta = -\omega_0^2\sin\theta - c\,\dot\theta + u$. With states
    $x_1 = \theta$, $x_2 = \dot\theta$ and a constant torque $u_0 = \omega_0^2\sin\theta_0$, the pendulum rests at
    angle $\theta_0$. The Jacobian there is

    $$A = \begin{bmatrix} 0 & 1 \\ -\omega_0^2\cos\theta_0 & -c \end{bmatrix}.$$

    For $\theta_0 < 90°$, $\cos\theta_0 > 0$ and the restoring stiffness is positive: a stable spiral. For
    $\theta_0 > 90°$ the stiffness is negative and the equilibrium is a saddle; the pendulum is held above
    horizontal and any push tips it over. Section F shows that a synchronous generator obeys the same equation.

    The cell below checks the analytic Jacobian against a central finite-difference Jacobian, which is how
    you linearize a model too complex to differentiate by hand.
    """)
    return


@app.cell
def _():
    PEND_W0 = 2.0  # natural frequency at the bottom (rad/s)
    PEND_C = 0.3  # damping coefficient (1/s)

    def numerical_jacobian(f: Callable[[np.ndarray], np.ndarray], x0: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Central finite-difference Jacobian of f at x0.

        Args:
            f: Function from an n-vector to an n-vector.
            x0: Point at which to linearize.
            eps: Perturbation size.

        Returns:
            The n × n matrix of partial derivatives df_i/dx_j.
        """
        x0 = np.asarray(x0, dtype=float)
        J = np.zeros((len(x0), len(x0)))
        for j in range(len(x0)):
            dx = np.zeros_like(x0)
            dx[j] = eps
            J[:, j] = (np.asarray(f(x0 + dx)) - np.asarray(f(x0 - dx))) / (2 * eps)
        return J

    def pendulum_rhs(x: np.ndarray, theta0: float) -> np.ndarray:
        """Pendulum with the constant torque that makes theta0 an equilibrium.

        Args:
            x: State [theta (rad), theta_dot (rad/s)].
            theta0: Equilibrium angle (rad) that sets the applied torque.

        Returns:
            Time derivative of the state.
        """
        u0 = PEND_W0**2 * np.sin(theta0)
        return np.array([x[1], -(PEND_W0**2) * np.sin(x[0]) - PEND_C * x[1] + u0])

    _th0 = np.radians(30.0)
    _J_num = numerical_jacobian(lambda x: pendulum_rhs(x, _th0), np.array([_th0, 0.0]))
    _J_ana = np.array([[0.0, 1.0], [-(PEND_W0**2) * np.cos(_th0), -PEND_C]])
    mo.md(
        f"At $\\theta_0$ = 30°, the finite-difference and analytic Jacobians differ by at most "
        f"{np.max(np.abs(_J_num - _J_ana)):.1e}. Entry (2, 1) is $-\\omega_0^2\\cos\\theta_0$ = {_J_ana[1, 0]:.4f}."
    )
    return PEND_C, PEND_W0, numerical_jacobian, pendulum_rhs


@app.cell
def _():
    pend_theta0 = mo.ui.slider(0, 170, step=5, value=30, label="Operating angle θ0 (degrees)", show_value=True)
    pend_dev = mo.ui.slider(1, 90, step=1, value=10, label="Initial push Δθ (degrees)", show_value=True)
    return pend_dev, pend_theta0


@app.cell(hide_code=True)
def _(PEND_C, PEND_W0, classify_2x2, numerical_jacobian, pend_dev, pend_theta0, pendulum_rhs):
    def pendulum_view(theta0_deg: float, dev_deg: float) -> mo.Html:
        """Compare the nonlinear pendulum with its linearization about theta0.

        Args:
            theta0_deg: Equilibrium angle in degrees.
            dev_deg: Initial angular displacement from the equilibrium, in degrees.

        Returns:
            The view.
        """
        th0 = np.radians(theta0_deg)
        A = numerical_jacobian(lambda x: pendulum_rhs(x, th0), np.array([th0, 0.0]))
        lam = np.linalg.eigvals(A)
        kind = classify_2x2(A, tol=1e-6)
        t = np.linspace(0, 12, 600)
        dx0 = np.array([np.radians(dev_deg), 0.0])
        sol = solve_ivp(lambda _t, x: pendulum_rhs(x, th0), (0, 12), np.array([th0, 0.0]) + dx0, t_eval=t, rtol=1e-9, atol=1e-11)
        Phi = linalg.expm(A * (t[1] - t[0]))
        lin = [dx0]
        for _ in range(len(t) - 1):
            lin.append(Phi @ lin[-1])
        lin = np.array(lin)
        th_nl = np.degrees(sol.y[0])
        th_lin = theta0_deg + np.degrees(lin[:, 0])
        # Compare only while the linear prediction stays within one revolution, so a diverging saddle does not dominate.
        keep = np.abs(th_lin - theta0_deg) < 360
        gap = float(np.max(np.abs(th_nl[keep] - th_lin[keep])))

        fig = make_subplots(1, 2, subplot_titles=("θ(t)", "Phase plane (θ, dθ/dt)"))
        fig.add_scatter(x=t, y=th_nl, name="nonlinear (solve_ivp)", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=t[keep], y=th_lin[keep], name="linearized (expm)", line=dict(color=PALETTE[1], dash="dash", width=2.5), row=1, col=1)
        fig.add_hline(y=theta0_deg, line=dict(color="gray", dash="dot"), row=1, col=1)
        fig.update_xaxes(title="t (s)", row=1, col=1)
        fig.update_yaxes(title="θ (degrees)", row=1, col=1)
        fig.add_scatter(x=th_nl, y=np.degrees(sol.y[1]), mode="lines", line=dict(color=PALETTE[0], width=2), showlegend=False, row=1, col=2)
        fig.add_scatter(x=th_lin[keep], y=np.degrees(lin[keep, 1]), mode="lines", line=dict(color=PALETTE[1], dash="dash", width=2), showlegend=False, row=1, col=2)
        fig.update_xaxes(title="θ (degrees)", row=1, col=2)
        fig.update_yaxes(title="dθ/dt (deg/s)", row=1, col=2)

        if theta0_deg < 90:
            story = (
                f"At $\\theta_0$ = {theta0_deg}° the stiffness $\\omega_0^2\\cos\\theta_0$ = {-A[1, 0]:.3f} is positive and "
                f"the equilibrium is a **{kind}**. With a {dev_deg}° push the largest gap between the nonlinear and linear "
                f"angles is {gap:.2f}°. "
                + (
                    "The push is small enough that the linear model tracks the true motion closely."
                    if gap < 0.1 * dev_deg
                    else "The push is large enough that $\\sin\\theta$ is no longer close to its tangent line, so the "
                    "nonlinear oscillation runs at a different frequency and the two curves drift apart."
                )
            )
        elif theta0_deg == 90:
            story = "At exactly 90° the stiffness is zero: one eigenvalue is zero and the linearization cannot decide stability."
        else:
            story = (
                f"At $\\theta_0$ = {theta0_deg}° the stiffness is negative ({-A[1, 0]:.3f}) and the equilibrium is a "
                f"**{kind}**, with eigenvalues {lam.real.max():+.3f} and {lam.real.min():+.3f}. Any push grows, and "
                "the nonlinear pendulum leaves the equilibrium. "
                + (
                    f"After 12 s it has settled at {th_nl[-1]:.0f}°, a stable equilibrium ({180 - theta0_deg}° plus whole "
                    "turns) where the same torque is balanced with positive stiffness."
                    if abs(np.degrees(sol.y[1, -1])) < 5
                    else f"Pushed toward larger angles it goes over the top, and the constant torque keeps it spinning: "
                    f"after 12 s it has turned through {(th_nl[-1] - theta0_deg) / 360:.1f} revolutions and is still "
                    f"rotating at {np.degrees(sol.y[1, -1]):.0f} °/s. The generator analog is loss of synchronism "
                    "(pole slipping), covered in week 14."
                )
            )
        return mo.vstack(
            [
                mo.hstack([pend_theta0, pend_dev], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (", ".join(f"{z.real:+.3f}{z.imag:+.3f}j" for z in lam), "Eigenvalues of the Jacobian"),
                        (kind, "Classification"),
                        (f"{gap:.2f}°", "Max nonlinear vs. linear gap"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**Jacobian**: matrix of partial derivatives $\partial f_i/\partial x_j$ &ensp;|&ensp; "
                    r"**equilibrium**: a point where $f = 0$ &ensp;|&ensp; **small-signal**: valid for small deviations "
                    r"from the equilibrium"
                ),
            ]
        )

    pendulum_view(pend_theta0.value, pend_dev.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Small-signal stability of a machine on an infinite bus

    A synchronous generator with internal voltage $E$ behind reactance $X$, connected to an infinite bus (a
    large system with fixed voltage $V$ and frequency), delivers $P_e = P_{\max}\sin\delta$ with
    $P_{\max} = EV/X$, where $\delta$ is the rotor angle relative to the bus. Week 14 derives the
    **swing equation**; in state form with $\Delta\omega$ the per-unit speed deviation it is

    $$\dot\delta = \omega_s\,\Delta\omega, \qquad 2H\,\dot{\Delta\omega} = P_m - P_{\max}\sin\delta - D\,\Delta\omega,$$

    with $\omega_s = 2\pi f_0$ rad/s, inertia constant $H$ (s) and damping $D$ (pu). It is the pendulum of
    section E: mechanical power is the applied torque and electrical power is gravity. Linearizing at
    $\delta_0$ with $P_m = P_{\max}\sin\delta_0$:

    $$\begin{bmatrix}\Delta\dot\delta \\ \Delta\dot\omega\end{bmatrix} =
    \begin{bmatrix} 0 & \omega_s \\ -\dfrac{K_s}{2H} & -\dfrac{D}{2H}\end{bmatrix}
    \begin{bmatrix}\Delta\delta \\ \Delta\omega\end{bmatrix},
    \qquad K_s = \left.\frac{\partial P_e}{\partial\delta}\right|_{\delta_0} = \frac{EV}{X}\cos\delta_0 .$$

    $K_s$ is the **synchronizing coefficient**: the extra electrical power (pu per radian) that pulls the rotor
    back when it advances. The characteristic equation $\lambda^2 + \frac{D}{2H}\lambda + \frac{\omega_s K_s}{2H} = 0$ gives

    $$\omega_n = \sqrt{\frac{\omega_s K_s}{2H}}, \qquad \zeta = \frac{D}{4H\omega_n}.$$

    As loading rises, $\delta_0$ rises, $\cos\delta_0$ falls, $K_s$ shrinks and the swing mode slows down. At
    $\delta_0 = 90°$ (maximum power transfer) $K_s = 0$, and beyond it the equilibrium is a saddle. This is the
    **steady-state stability limit**. The data for this section are printed under the next code cell.
    """)
    return


@app.cell
def _():
    F0_HZ = 60.0
    W_S = 2 * np.pi * F0_HZ  # synchronous speed, electrical rad/s
    SMIB_H = 5.0
    SMIB_E, SMIB_V, SMIB_X = 1.1, 1.0, 0.5
    SMIB_PMAX = SMIB_E * SMIB_V / SMIB_X

    def smib_matrix(H: float, D: float, Pmax: float, delta0: float, ws: float) -> np.ndarray:
        """Linearized classical single-machine infinite-bus state matrix.

        States are the rotor angle deviation (rad) and the per-unit speed deviation.

        Args:
            H: Inertia constant (s).
            D: Damping (pu power per pu speed).
            Pmax: Peak of the power-angle curve, E V / X (pu).
            delta0: Operating rotor angle (rad).
            ws: Synchronous speed (electrical rad/s).

        Returns:
            The 2 × 2 matrix A.
        """
        Ks = Pmax * np.cos(delta0)
        return np.array([[0.0, ws], [-Ks / (2 * H), -D / (2 * H)]])

    def smib_rhs(t: float, x: np.ndarray, H: float, D: float, Pmax: float, Pm: float, ws: float) -> list[float]:
        """Nonlinear classical swing equation for a machine on an infinite bus.

        Args:
            t: Time (s), unused because the model is time invariant.
            x: State [delta (rad), speed deviation (pu)].
            H: Inertia constant (s).
            D: Damping (pu).
            Pmax: Peak of the power-angle curve (pu).
            Pm: Mechanical power (pu).
            ws: Synchronous speed (electrical rad/s).

        Returns:
            Time derivative of the state.
        """
        return [ws * x[1], (Pm - Pmax * np.sin(x[0]) - D * x[1]) / (2 * H)]

    mo.md(
        f"SMIB data: $E$ = {SMIB_E} pu, $V$ = {SMIB_V} pu, $X$ = {SMIB_X} pu (so $P_{{\\max}}$ = {SMIB_PMAX:.2f} pu), "
        f"$H$ = {SMIB_H} s, $f_0$ = {F0_HZ:.0f} Hz."
    )
    return F0_HZ, SMIB_H, SMIB_PMAX, W_S, smib_matrix, smib_rhs


@app.cell
def _():
    smib_delta0 = mo.ui.slider(5, 150, step=1, value=30, label="Operating angle δ0 (degrees)", show_value=True)
    smib_d = mo.ui.slider(0, 10, step=0.5, value=2.0, label="Damping D (pu)", show_value=True)
    return smib_d, smib_delta0


@app.cell(hide_code=True)
def _(SMIB_H, SMIB_PMAX, W_S, smib_d, smib_delta0, smib_matrix, smib_rhs):
    def smib_small_signal_view(delta0_deg: float, D: float) -> mo.Html:
        """Eigenvalue locus, power-angle curve and small-disturbance response of the SMIB system.

        Args:
            delta0_deg: Operating rotor angle in degrees.
            D: Damping (pu).

        Returns:
            The view.
        """
        d0 = np.radians(delta0_deg)
        A = smib_matrix(SMIB_H, D, SMIB_PMAX, d0, W_S)
        lam = np.linalg.eigvals(A)
        Pm = SMIB_PMAX * np.sin(d0)
        Ks = SMIB_PMAX * np.cos(d0)

        sweep = np.arange(1, 151)
        locus = np.array([np.linalg.eigvals(smib_matrix(SMIB_H, D, SMIB_PMAX, np.radians(a), W_S)) for a in sweep])

        fig = make_subplots(
            1, 3, column_widths=[0.3, 0.3, 0.4],
            subplot_titles=("Eigenvalue locus as δ0 rises", "Power-angle curve", "Response to a 2° rotor push"),
        )
        fig.add_scatter(
            x=locus.real.ravel(), y=locus.imag.ravel(), mode="markers",
            marker=dict(size=5, color=np.repeat(sweep, 2), colorscale="Viridis", showscale=False),
            name="δ0 from 1° to 150°", hovertemplate="Re %{x:.3f}<br>Im %{y:.3f}<extra></extra>", row=1, col=1,
        )
        fig.add_scatter(
            x=lam.real, y=lam.imag, mode="markers", marker=dict(symbol="x", size=15, color=PALETTE[1]),
            name="current δ0", row=1, col=1,
        )
        fig.update_xaxes(title="Re(λ)", zeroline=True, zerolinecolor="gray", row=1, col=1)
        fig.update_yaxes(title="Im(λ) (rad/s)", zeroline=True, zerolinecolor="gray", row=1, col=1)

        dd = np.linspace(0, np.pi, 200)
        fig.add_scatter(x=np.degrees(dd), y=SMIB_PMAX * np.sin(dd), name="P_e = Pmax sin δ", line=dict(color=PALETTE[0], width=2.5), row=1, col=2)
        fig.add_hline(y=Pm, line=dict(color="gray", dash="dash"), row=1, col=2)
        span = np.radians(np.array([-20.0, 20.0]))
        fig.add_scatter(
            x=delta0_deg + np.degrees(span), y=Pm + Ks * span, mode="lines",
            line=dict(color=PALETTE[1], width=2), name="slope K_s", row=1, col=2,
        )
        fig.add_scatter(x=[delta0_deg], y=[Pm], mode="markers", marker=dict(size=11, color="black"), showlegend=False, row=1, col=2)
        fig.update_xaxes(title="δ (degrees)", row=1, col=2)
        fig.update_yaxes(title="P (pu)", row=1, col=2)

        t = np.linspace(0, 5, 1000)
        push = np.radians(2.0)
        sol = solve_ivp(
            smib_rhs, (0, 5), [d0 + push, 0.0], t_eval=t, args=(SMIB_H, D, SMIB_PMAX, Pm, W_S), rtol=1e-9, atol=1e-11
        )
        Phi = linalg.expm(A * (t[1] - t[0]))
        lin = [np.array([push, 0.0])]
        for _ in range(len(t) - 1):
            lin.append(Phi @ lin[-1])
        lin = np.array(lin)
        keep = np.abs(lin[:, 0]) < np.pi
        fig.add_scatter(x=t, y=np.degrees(sol.y[0]), name="nonlinear", line=dict(color=PALETTE[0], width=2.5), row=1, col=3)
        fig.add_scatter(x=t[keep], y=delta0_deg + np.degrees(lin[keep, 0]), name="linearized", line=dict(color=PALETTE[1], dash="dash"), row=1, col=3)
        fig.update_xaxes(title="t (s)", row=1, col=3)
        fig.update_yaxes(title="δ (degrees)", row=1, col=3)

        if delta0_deg < 90:
            z = lam[np.argmax(lam.imag)]
            wn = np.sqrt(W_S * Ks / (2 * SMIB_H))
            f_swing = abs(z.imag) / (2 * np.pi)
            zeta = D / (4 * SMIB_H * wn)
            story = (
                f"At $\\delta_0$ = {delta0_deg}° the unit delivers $P_m$ = {Pm:.3f} pu with synchronizing coefficient "
                f"$K_s$ = {Ks:.3f} pu/rad. The swing mode has $\\omega_n$ = {wn:.2f} rad/s and damped frequency "
                f"{f_swing:.3f} Hz, "
                + (
                    "inside"
                    if 0.7 <= f_swing <= 2.0
                    else "below"
                    if f_swing < 0.7
                    else "above"
                )
                + " the 0.7 to 2 Hz range usually quoted for local modes, in which one machine swings against the "
                f"rest of the grid. Its damping ratio is {zeta:.4f}"
                + (", so the oscillation decays slowly. Raise D to damp it." if zeta < 0.05 else ".")
                + " Raise $\\delta_0$: $K_s$ shrinks, the eigenvalues slide down the imaginary axis toward the origin, "
                "and the oscillation slows."
            )
        elif delta0_deg == 90:
            story = "At 90° the power-angle curve is flat, $K_s = 0$ and one eigenvalue is zero: the steady-state stability limit."
        else:
            story = (
                f"Past 90° the slope of the power-angle curve is negative ($K_s$ = {Ks:.3f}), so an advance of the rotor "
                "lowers electrical output and the rotor accelerates further. The eigenvalues are real with one positive, "
                f"{lam.real.max():+.3f} 1/s: a saddle. The same $P_m$ = {Pm:.3f} pu can be delivered stably at "
                f"{180 - delta0_deg}°."
            )
        return mo.vstack(
            [
                mo.hstack([smib_delta0, smib_d], justify="start", gap=2),
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{Pm:.3f} pu", "P_m = Pmax sin δ0"),
                        (f"{Ks:+.3f}", "K_s (pu/rad)"),
                        (", ".join(f"{v.real:+.3f}{v.imag:+.2f}j" for v in lam), "Eigenvalues"),
                        (f"{abs(lam.imag).max() / (2 * np.pi):.3f} Hz", "Swing mode frequency"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**infinite bus**: a bus whose voltage and frequency do not change &ensp;|&ensp; **synchronizing "
                    r"coefficient** $K_s = \partial P_e/\partial\delta$ &ensp;|&ensp; **steady-state stability limit**: "
                    r"$\delta_0 = 90°$ for this model &ensp;|&ensp; $H$: stored kinetic energy at rated speed divided by rated power"
                ),
            ]
        )

    smib_small_signal_view(smib_delta0.value, smib_d.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. Participation factors

    With more than one machine, each mode involves several states. Two sets of eigenvectors answer two questions:

    - The **right eigenvector** $\mathbf{v}_i$ ($A\mathbf{v}_i = \lambda_i\mathbf{v}_i$) is the **mode shape**:
      it says how much each state moves when mode $i$ is excited, and with what relative phase.
    - The **left eigenvector** $\mathbf{w}_i$ ($\mathbf{w}_i A = \lambda_i \mathbf{w}_i$, a row vector) says how
      much each state's initial value excites mode $i$. With the normalization $\mathbf{w}_i\mathbf{v}_i = 1$,
      the rows of $W = V^{-1}$ are the left eigenvectors.

    The **participation factor** of state $k$ in mode $i$ combines both:

    $$p_{ki} = v_{ki}\,w_{ik}.$$

    It is dimensionless and independent of the units chosen for the states, and $\sum_k p_{ki} = 1$ for each mode.
    A large $|p_{ki}|$ means state $k$ both responds strongly to and strongly drives mode $i$, which tells you
    where to place a damping controller (a power system stabilizer) or which units to re-dispatch.

    **Two machines and an infinite bus.** Generators 1 and 2 each connect to the infinite bus through their own
    reactance and to each other through a tie of reactance $x_{12}$; the fixed data are printed under the next
    code cell, and $H_2$ is adjustable. The linearized model has four states $(\Delta\delta_1, \Delta\omega_1, \Delta\delta_2, \Delta\omega_2)$ and two
    swing modes. Move the tie reactance and the second machine's inertia.
    """)
    return


@app.cell
def _(W_S):
    def participation_factors(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Eigenvalues, right eigenvectors and participation factors of A.

        Args:
            A: State matrix.

        Returns:
            Eigenvalues, right eigenvectors (columns), and the matrix P with P[k, i] = v_ki w_ik,
            using left eigenvectors normalized so that W V = I.
        """
        lam, V = np.linalg.eig(A)
        W = np.linalg.inv(V)  # rows are left eigenvectors with w_i v_i = 1
        return lam, V, V * W.T

    TWO_MACHINE = dict(E1=1.1, E2=1.05, V=1.0, x1b=0.4, x2b=0.3, H1=6.0, D1=1.0, D2=1.0, d1_deg=40.0, d2_deg=30.0)

    def two_machine_matrix(x12: float, H2: float) -> np.ndarray:
        """Linearized classical model of two generators tied together and to an infinite bus.

        The fixed data (EMFs, bus voltage, reactances to the bus, H1, damping, operating angles) are in TWO_MACHINE.

        Args:
            x12: Reactance of the tie between the two generators (pu).
            H2: Inertia constant of generator 2 (s).

        Returns:
            The 4 × 4 matrix for states [d_delta1, d_omega1, d_delta2, d_omega2].
        """
        m = TWO_MACHINE
        E1, E2, V, H1, D1, D2 = m["E1"], m["E2"], m["V"], m["H1"], m["D1"], m["D2"]
        d1, d2 = np.radians(m["d1_deg"]), np.radians(m["d2_deg"])
        K10 = E1 * V / m["x1b"] * np.cos(d1)
        K20 = E2 * V / m["x2b"] * np.cos(d2)
        K12 = E1 * E2 / x12 * np.cos(d1 - d2)
        A = np.zeros((4, 4))
        A[0, 1] = A[2, 3] = W_S
        A[1, :] = [-(K10 + K12) / (2 * H1), -D1 / (2 * H1), K12 / (2 * H1), 0.0]
        A[3, :] = [K12 / (2 * H2), 0.0, -(K20 + K12) / (2 * H2), -D2 / (2 * H2)]
        return A

    _m = TWO_MACHINE
    mo.md(
        f"Two-machine data: $E_1$ = {_m['E1']} pu, $E_2$ = {_m['E2']} pu, $V$ = {_m['V']} pu; reactances to the bus "
        f"{_m['x1b']} pu and {_m['x2b']} pu; $H_1$ = {_m['H1']} s; $D_1 = D_2$ = {_m['D1']} pu; operating angles "
        f"{_m['d1_deg']:.0f}° and {_m['d2_deg']:.0f}° relative to the infinite bus."
    )
    return participation_factors, two_machine_matrix


@app.cell
def _():
    pf_x12 = mo.ui.slider(0.1, 2.0, step=0.05, value=0.5, label="Tie reactance x12 (pu)", show_value=True)
    pf_h2 = mo.ui.slider(1, 10, step=0.5, value=3.0, label="Generator 2 inertia H2 (s)", show_value=True)
    return pf_h2, pf_x12


@app.cell(hide_code=True)
def _(participation_factors, pf_h2, pf_x12, two_machine_matrix):
    def participation_view(x12: float, H2: float) -> mo.Html:
        """Participation factors and mode shapes of the two-machine system.

        Args:
            x12: Tie reactance (pu).
            H2: Inertia of generator 2 (s).

        Returns:
            The view.
        """
        A = two_machine_matrix(x12, H2)
        lam, V, P = participation_factors(A)
        idx = [i for i in np.argsort(lam.imag) if lam[i].imag > 0]  # one per pair, slow mode first
        states = ["Δδ1", "Δω1", "Δδ2", "Δω2"]
        labels = [f"mode {n + 1}: {lam[i].imag / (2 * np.pi):.2f} Hz" for n, i in enumerate(idx)]
        Pm = np.abs(P[:, idx])

        fig = make_subplots(
            1, 3, column_widths=[0.4, 0.3, 0.3],
            subplot_titles=("|participation factor|", "Mode 1 shape (speeds)", "Mode 2 shape (speeds)"),
        )
        fig.add_trace(
            go.Heatmap(
                z=Pm, x=labels, y=states, text=[[f"{v:.3f}" for v in row] for row in Pm], texttemplate="%{text}",
                colorscale=[[0, "#EEF3F8"], [1, PALETTE[0]]], zmin=0, zmax=0.5, showscale=False,
                hovertemplate="%{y} in %{x}: %{text}<extra></extra>",
            ),
            row=1, col=1,
        )
        fig.update_yaxes(autorange="reversed", row=1, col=1)
        shapes = []
        for n, i in enumerate(idx):
            sp = V[[1, 3], i]
            sp = sp / sp[np.argmax(np.abs(sp))]  # largest speed component becomes 1 at angle 0
            shapes.append(sp)
            for g, (z, color) in enumerate(zip(sp, [PALETTE[1], PALETTE[2]], strict=True)):
                fig.add_scatter(
                    x=[0, z.real], y=[0, z.imag], mode="lines+markers", line=dict(color=color, width=4),
                    marker=dict(size=[0, 10], color=color), name=f"G{g + 1} speed", showlegend=(n == 0),
                    row=1, col=2 + n,
                )
            fig.update_xaxes(range=[-1.2, 1.2], zeroline=True, zerolinecolor="gray", row=1, col=2 + n)
            fig.update_yaxes(range=[-1.2, 1.2], zeroline=True, zerolinecolor="gray", row=1, col=2 + n)

        def describe(n: int) -> str:
            sp = shapes[n]
            together = np.real(sp[0] * np.conj(sp[1])) > 0
            lead = "generator 1" if Pm[1, n] + Pm[0, n] > Pm[3, n] + Pm[2, n] else "generator 2"
            share = max(Pm[0, n] + Pm[1, n], Pm[2, n] + Pm[3, n])
            how = (
                "both machines swing together against the infinite bus"
                if together
                else "the two machines swing against each other"
            )
            return (
                f"In mode {n + 1} ({lam[idx[n]].imag / (2 * np.pi):.2f} Hz, damping ratio "
                f"{-lam[idx[n]].real / abs(lam[idx[n]]):.4f}), {how}; {lead} carries {100 * share:.0f}% of the participation."
            )

        return mo.vstack(
            [
                mo.hstack([pf_x12, pf_h2], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [(f"{lam[i].imag / (2 * np.pi):.3f} Hz", f"Mode {n + 1} frequency") for n, i in enumerate(idx)]
                    + [(f"{-lam[i].real / abs(lam[i]):.4f}", f"Mode {n + 1} damping ratio") for n, i in enumerate(idx)]
                ),
                mo.md(
                    f"{describe(0)} {describe(1)} A stiff tie (small $x_{{12}}$) raises the frequency of the mode in which "
                    "the machines oppose each other, because the tie's synchronizing power acts only on their angle "
                    "difference. A weak tie decouples the machines and each mode becomes one machine's local mode. "
                    "Lower $H_2$ and generator 2 takes over the faster mode."
                ),
                terms(
                    r"**right eigenvector**: mode shape &ensp;|&ensp; **left eigenvector**: mode excitability &ensp;|&ensp; "
                    r"**participation factor** $p_{ki} = v_{ki}w_{ik}$ &ensp;|&ensp; **inter-machine mode**: machines "
                    r"oscillating against each other"
                ),
            ]
        )

    participation_view(pf_x12.value, pf_h2.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## H. Transfer function to and from state space

    A state-space model gives a transfer function by transforming $\dot{\mathbf x} = A\mathbf x + B u$ with zero
    initial state: $s\mathbf X = A\mathbf X + BU$, so

    $$G(s) = C\,(sI - A)^{-1}B + D, \qquad \text{poles of } G = \text{roots of } \det(sI - A) = \text{eigenvalues of } A$$

    (unless a pole-zero cancellation hides a mode that the input cannot reach or the output cannot see). The
    reverse direction is not unique: any invertible change of state coordinates $\mathbf{x} = T\mathbf{z}$ gives
    $(T^{-1}AT,\ T^{-1}B,\ CT,\ D)$ with the same transfer function. `scipy.signal.tf2ss` returns one particular
    choice, the controllable canonical form.

    Below, the SMIB model of section F at $\delta_0$ = 30° and $D$ = 2 pu, with input $\Delta P_m$ and output
    $\Delta\delta$, goes to a transfer function and back.
    """)
    return


@app.cell
def _(SMIB_H, SMIB_PMAX, W_S, smib_matrix):
    h_A = smib_matrix(SMIB_H, 2.0, SMIB_PMAX, np.radians(30.0), W_S)
    h_B = np.array([[0.0], [1 / (2 * SMIB_H)]])  # mechanical power enters the speed equation
    h_C = np.array([[1.0, 0.0]])  # observe the rotor angle
    h_D = np.array([[0.0]])
    h_num, h_den = signal.ss2tf(h_A, h_B, h_C, h_D)
    # ss2tf pads the numerator to the denominator's length and leaves round-off in the padding. tf2ss warns about
    # any leading zero, so pass the numerator with the padding removed.
    h_num = np.where(np.abs(h_num) < 1e-9 * np.abs(h_num).max(), 0.0, h_num)
    h_A2, h_B2, h_C2, h_D2 = signal.tf2ss(np.trim_zeros(h_num[0], "f"), h_den)
    mo.md(
        rf"""
    `ss2tf` gives $G(s) = \dfrac{{{h_num[0, -1]:.4f}}}{{s^2 + {h_den[1]:.4f}\,s + {h_den[2]:.4f}}}$. The numerator is
    $\omega_s/(2H)$ = {W_S / (2 * SMIB_H):.4f} and the denominator coefficients are $D/(2H)$ and
    $\omega_s K_s/(2H)$, as derived in section F.

    `tf2ss` returns $A' = \begin{{bmatrix}} {h_A2[0, 0]:.4f} & {h_A2[0, 1]:.4f} \\ {h_A2[1, 0]:.4f} & {h_A2[1, 1]:.4f} \end{{bmatrix}}$,
    which differs from the original $A$, but its eigenvalues
    {", ".join(f"{z.real:+.4f}{z.imag:+.4f}j" for z in np.sort_complex(np.linalg.eigvals(h_A2)))} match those of $A$,
    {", ".join(f"{z.real:+.4f}{z.imag:+.4f}j" for z in np.sort_complex(np.linalg.eigvals(h_A)))}.
    The DC gain $G(0)$ = {h_num[0, -1] / h_den[2]:.4f} rad per pu of mechanical power equals $1/K_s$: in steady state
    an extra $\Delta P_m$ advances the rotor by $\Delta P_m/K_s$.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## I. Learning $f$ in $\dot x = f(x)$: the bridge to neural ODEs

    ECE480A9 pairs **neural ODEs** with power system dynamics. A neural ODE models $\dot{\mathbf x} = f_\theta(\mathbf x)$
    with a neural network $f_\theta$, integrates it with an ODE solver, and fits $\theta$ by comparing the integrated
    trajectories with measured ones (gradients come from backpropagating through the solver or from the adjoint
    method). Everything in this notebook is the special case where $f$ is linear, $f(\mathbf x) = A\mathbf x$.

    That special case can be fitted in closed form, which makes it a useful baseline. Sample trajectories, estimate
    $\dot{\mathbf x}$ by finite differences, and solve the least-squares problem
    $\min_A \sum_t \lVert \dot{\mathbf x}_t - A\mathbf x_t \rVert^2$. The eigenvalues of the fitted matrix are the
    identified modes. (Dynamic mode decomposition and the modal analysis of PMU ringdown data are refinements of
    this idea.) The cell below recovers the two-machine model of section G from three simulated disturbances.
    """)
    return


@app.cell
def _(two_machine_matrix):
    _A_true = two_machine_matrix(0.5, 3.0)
    _dt = 0.002
    _Phi = linalg.expm(_A_true * _dt)
    _rng = np.random.default_rng(0)
    _X, _Xdot = [], []
    for _ in range(3):
        _traj = [_rng.normal(scale=[0.05, 0.001, 0.05, 0.001])]
        for _k in range(1000):
            _traj.append(_Phi @ _traj[-1])
        _traj = np.array(_traj)
        # Central differences: x_dot at the interior samples.
        _Xdot.append((_traj[2:] - _traj[:-2]) / (2 * _dt))
        _X.append(_traj[1:-1])
    _X, _Xdot = np.vstack(_X), np.vstack(_Xdot)
    _A_hat = np.linalg.lstsq(_X, _Xdot, rcond=None)[0].T
    _lam_true = np.sort_complex(np.linalg.eigvals(_A_true))
    _lam_hat = np.sort_complex(np.linalg.eigvals(_A_hat))
    pl.DataFrame(
        {
            "true eigenvalue": [f"{z.real:+.4f} {z.imag:+.4f}j" for z in _lam_true],
            "identified from data": [f"{z.real:+.4f} {z.imag:+.4f}j" for z in _lam_hat],
            "|difference|": np.abs(_lam_true - _lam_hat),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The identified eigenvalues match to the accuracy of the finite differences. A neural ODE replaces the matrix
    with a network so it can represent the $\sin\delta$ nonlinearity and large disturbances, at the cost of losing
    this closed-form fit and the direct reading of modes. A useful habit when you get there: linearize the trained
    $f_\theta$ at an operating point with the Jacobian (section E) and compare its eigenvalues with the physics.

    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** $A = \begin{bmatrix} 0 & 1 \\ -10 & -2 \end{bmatrix}$. What is the damped frequency
    $\omega_d$ of its oscillatory mode, in rad/s?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("ωd (rad/s)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _lam = np.linalg.eigvals(np.array([[0.0, 1.0], [-10.0, -2.0]]))
    _wd = float(abs(_lam.imag).max())
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _wd, unit="rad/s", hint="Characteristic polynomial λ² + 2λ + 10."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\det(\lambda I - A) = \lambda^2 + 2\lambda + 10 = (\lambda + 1)^2 + 9$, so $\lambda = -1 \pm j3$ and
    $\omega_d = {_wd:.4f}$ rad/s. `np.linalg.eigvals` returns {", ".join(f"{z.real:+.4f}{z.imag:+.4f}j" for z in _lam)}.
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
    **Exercise 2.** A small-signal study reports an electromechanical mode at $\lambda = -0.5 \pm j6$. What is its
    damping ratio? Would it meet a 5% minimum damping criterion?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("Damping ratio ζ")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _z = 0.5 / np.hypot(0.5, 6.0)
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _z, hint="ζ = −σ / |λ|."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\zeta = 0.5/\sqrt{{0.5^2 + 6^2}} = {_z:.4f}$, or {100 * _z:.1f}%, which meets a 5% criterion. The mode
    oscillates at $6/(2\pi) = {6 / (2 * np.pi):.3f}$ Hz and its amplitude halves every $\ln 2/0.5 = {np.log(2) / 0.5:.2f}$ s.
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
    **Exercise 3.** Classify the origin for $A = \begin{bmatrix} 1 & 2 \\ 3 & -4 \end{bmatrix}$ and give its
    unstable eigenvalue (if any).
    """)
    return


@app.cell
def _():
    ex3 = answer_box("Unstable eigenvalue (1/s)")
    return (ex3,)


@app.cell(hide_code=True)
def _(classify_2x2, ex3):
    _A = np.array([[1.0, 2.0], [3.0, -4.0]])
    _lam = np.sort(np.linalg.eigvals(_A).real)
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _lam[-1], unit="1/s", hint="Trace −3, determinant −10."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\tau = -3$ and $\Delta = -4 - 6 = -10 < 0$, so the origin is a **{classify_2x2(_A)}**.
    $\lambda^2 + 3\lambda - 10 = (\lambda + 5)(\lambda - 2)$ gives $\lambda = {_lam[0]:.0f}$ and ${_lam[1]:.0f}$;
    the unstable one is ${_lam[1]:.0f}$.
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
    **Exercise 4.** For $A = \begin{bmatrix} -1 & 1 \\ 0 & -2 \end{bmatrix}$ and $\mathbf{x}(0) = (0, 1)$, find
    $x_1(1)$ using the modal expansion. Check with `scipy.linalg.expm`.
    """)
    return


@app.cell
def _():
    ex4 = answer_box("x1(1)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4):
    _x = linalg.expm(np.array([[-1.0, 1.0], [0.0, -2.0]])) @ np.array([0.0, 1.0])
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _x[0], hint="Eigenvectors (1, 0) for −1 and (1, −1) for −2."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    Eigenvalue $-1$ has eigenvector $(1, 0)$; eigenvalue $-2$ has eigenvector $(1, -1)$. Writing
    $(0, 1) = c_1(1, 0) + c_2(1, -1)$ gives $c_2 = -1$, $c_1 = 1$. So
    $\mathbf{{x}}(t) = e^{{-t}}(1, 0) - e^{{-2t}}(1, -1)$ and $x_1(1) = e^{{-1}} - e^{{-2}} = {_x[0]:.4f}$.
    `expm(A) @ x0` gives ({_x[0]:.4f}, {_x[1]:.4f}).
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
    **Exercise 5.** A 60 Hz generator with $H$ = 4 s and $P_{\max}$ = 2 pu operates at $\delta_0$ = 30° on an
    infinite bus. Neglecting damping, what is the frequency of its swing mode in hertz?
    """)
    return


@app.cell
def _():
    ex5 = answer_box("Swing mode frequency (Hz)")
    return (ex5,)


@app.cell(hide_code=True)
def _(W_S, ex5, smib_matrix):
    _Ks = 2.0 * np.cos(np.radians(30.0))
    _fn = np.sqrt(W_S * _Ks / (2 * 4.0)) / (2 * np.pi)
    _lam = np.linalg.eigvals(smib_matrix(4.0, 0.0, 2.0, np.radians(30.0), W_S))
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _fn, unit="Hz", hint="ωn = sqrt(ωs Ks / (2H)), then divide by 2π."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $K_s = 2\cos 30° = {_Ks:.4f}$ pu/rad and $\omega_s = 2\pi\cdot 60 = {W_S:.2f}$ rad/s.
    $\omega_n = \sqrt{{{W_S:.2f}\cdot{_Ks:.4f}/8}} = {2 * np.pi * _fn:.4f}$ rad/s, so $f_n = {_fn:.4f}$ Hz.
    The eigenvalues of the linearized matrix are {", ".join(f"{z.real:+.4f}{z.imag:+.4f}j" for z in _lam)}.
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
    **Exercise 6 (concept).** For the classical SMIB model, the same mechanical power $P_m < P_{\max}$ can be
    delivered at two rotor angles, $\delta_0$ and $180° - \delta_0$. Use the linearization to explain why only one
    is a usable operating point, and what that implies for the maximum power the line can carry in steady state.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    The entry $-K_s/(2H)$ of $A$ has $K_s = P_{\max}\cos\delta_0$. At the angle below 90°, $K_s > 0$: the
    determinant $\omega_s K_s/(2H)$ is positive and the trace $-D/(2H)$ is negative, so the equilibrium is a stable
    spiral (or a center if $D = 0$). At $180° - \delta_0$, $\cos$ changes sign, $K_s < 0$, the determinant is negative,
    and the equilibrium is a saddle: a small advance in angle reduces electrical power, so the rotor accelerates
    further. The steady-state limit is therefore $P_{\max} = EV/X$ at $\delta_0 = 90°$, where $K_s = 0$. In practice
    operators keep a margin well below it, because transient disturbances (week 14) need room to swing.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: linearize the SMIB swing equation

    Complete `my_smib_eigenvalues`. Given the inertia constant `H` (s), damping `D` (pu), peak power `Pmax`
    (pu), operating angle `delta0_deg` (degrees) and nominal frequency `f0` (Hz), build the 2 × 2 linearized
    state matrix for the states $(\Delta\delta, \Delta\omega)$ with $\Delta\omega$ in per unit, and return its
    eigenvalues as a numpy array.

    The check compares your eigenvalues with the reference for $H$ = 3.5 s, $D$ = 1.0 pu, $P_{\max}$ = 1.9 pu,
    $\delta_0$ = 40°, $f_0$ = 60 Hz. It also simulates the **nonlinear** swing equation after a 1° rotor push
    and measures the oscillation frequency from the zero crossings, so you can see the linearization predict
    the behavior of the nonlinear system.
    """)
    return


@app.cell
def _():
    def my_smib_eigenvalues(H: float, D: float, Pmax: float, delta0_deg: float, f0: float) -> np.ndarray | None:
        """Eigenvalues of the linearized classical SMIB model.

        Args:
            H: Inertia constant (s).
            D: Damping (pu power per pu speed).
            Pmax: Peak of the power-angle curve (pu).
            delta0_deg: Operating rotor angle (degrees).
            f0: Nominal frequency (Hz).

        Returns:
            The two eigenvalues, or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: ws = 2 pi f0, Ks = Pmax cos(delta0), A = [[0, ws], [-Ks/(2H), -D/(2H)]].
        return None

    return (my_smib_eigenvalues,)


@app.cell(hide_code=True)
def _(my_smib_eigenvalues, smib_matrix, smib_rhs):
    cp_H, cp_D, cp_Pmax, cp_d0, cp_f0 = 3.5, 1.0, 1.9, 40.0, 60.0
    _ws = 2 * np.pi * cp_f0
    cp_ref = np.sort_complex(np.linalg.eigvals(smib_matrix(cp_H, cp_D, cp_Pmax, np.radians(cp_d0), _ws)))
    # Nonlinear small-disturbance simulation; the period comes from upward zero crossings of delta - delta0.
    _d0 = np.radians(cp_d0)
    _t = np.linspace(0, 10, 20001)
    _sol = solve_ivp(
        smib_rhs, (0, 10), [_d0 + np.radians(1.0), 0.0], t_eval=_t,
        args=(cp_H, cp_D, cp_Pmax, cp_Pmax * np.sin(_d0), _ws), rtol=1e-10, atol=1e-12,
    )
    _e = _sol.y[0] - _d0
    _up = np.where((_e[:-1] < 0) & (_e[1:] >= 0))[0]
    _tc = _t[_up] - _e[_up] * (_t[_up + 1] - _t[_up]) / (_e[_up + 1] - _e[_up])  # linear interpolation
    cp_f_meas = 1 / float(np.mean(np.diff(_tc)))
    _yours = my_smib_eigenvalues(cp_H, cp_D, cp_Pmax, cp_d0, cp_f0)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_smib_eigenvalues` above."), kind="neutral")
    else:
        _yours = np.sort_complex(np.asarray(_yours, dtype=complex))
        _err = float(np.max(np.abs(_yours - cp_ref))) if _yours.shape == cp_ref.shape else float("inf")
        _ok = _err < 1e-6
        _f_yours = float(np.abs(_yours.imag).max()) / (2 * np.pi) if np.isfinite(_err) else float("nan")
        _out = mo.callout(
            mo.md(
                f"**Pass.** Your eigenvalues match the reference (max abs difference {_err:.2e}). They predict a "
                f"{_f_yours:.4f} Hz swing; the nonlinear simulation oscillates at {cp_f_meas:.4f} Hz."
                if _ok
                else f"**Not yet.** Max abs difference from the reference is {_err:.3e}. Check that the speed is in "
                "per unit (so the angle equation has the factor ws) and that delta0 is converted to radians."
            ),
            kind="success" if _ok else "danger",
        )
    mo.vstack(
        [
            _out,
            stat_row(
                [
                    (f"{abs(cp_ref.imag).max() / (2 * np.pi):.4f} Hz", "Reference eigenvalue frequency"),
                    (f"{cp_f_meas:.4f} Hz", "Measured in nonlinear simulation"),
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
    def my_smib_eigenvalues(H, D, Pmax, delta0_deg, f0):
        ws = 2 * np.pi * f0
        Ks = Pmax * np.cos(np.radians(delta0_deg))
        A = np.array([[0.0, ws], [-Ks / (2 * H), -D / (2 * H)]])
        return np.linalg.eigvals(A)
    ```
    Self-check without code: the real part of both eigenvalues is $-D/(4H)$, and their product is
    $\omega_s K_s/(2H)$.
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
    | Schaum's Differential Equations (Bronson & Costa) | Linear differential equations in matrix form (reduction to a first-order system); the matrix exponential $e^{At}$; solutions of linear systems by eigenvalues; Laplace solution of linear systems |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Transient stability: the swing equation and its linearization; multimachine stability; power system controls |
    | Mohan, *Electric Power Systems: A First Course* | Synchronous generators and their dynamic model; transient and small-signal stability introduction |
    | Optional: Schaum's Feedback and Control Systems | State-variable representation; conversion between transfer functions and state equations |
    | Optional: Schaum's Electric Machines and Electromechanics | Synchronous machine power-angle characteristic |

    **Next week:** the full nonlinear swing equation, the equal-area criterion and critical clearing time, then
    frequency control: inertia, governor droop and AGC.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'odes',
                15,
                'Characteristic equation section: 3 solved problems',
                'Eigenvalues',
            ),
            (
                'odes',
                16,
                '4 solved problems computing e^(At)',
                'Matrix exponential',
            ),
            (
                'odes',
                17,
                '3 solved problems reducing higher-order equations to first-order systems',
                'State space form',
            ),
            (
                'odes',
                26,
                '3 solved problems',
                'Solution by eigen-decomposition',
            ),
            (
                'odes',
                37,
                '2 solved problems on the qualitative behavior of solutions',
                '2x2 phase portrait view',
            ),
            (
                'calculus',
                49,
                '3 solved problems on the total differential; each one is a linearization',
                'Linearization and the checkpoint',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
