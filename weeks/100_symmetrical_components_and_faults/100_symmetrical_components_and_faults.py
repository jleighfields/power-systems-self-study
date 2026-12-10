import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 10: Symmetrical components and fault analysis")

with app.setup:
    import marimo as mo
    import numpy as np
    import pandapower as pp
    import pandapower.shortcircuit as pp_sc
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots

    from powersys.cases import branches_pu, five_bus, flat_start, injections_pu
    from powersys.phasor import A_OP, abc_to_012, fmt, fmt_rect, polar, seq_to_abc, sym_matrix
    from powersys.plotting import PALETTE, phasor_diagram
    from powersys.powerflow import build_ybus, newton_raphson
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 10: Symmetrical components and fault analysis

    **Phase 2, Power systems.** Time budget: 5 to 6 hours.

    Every network so far has been balanced, so one phase described all three and the per-phase equivalent
    was enough. Many faults are not balanced: a lightning strike flashes one conductor over to the tower, a
    tree touches two conductors, a broken jumper opens one phase. This week introduces the change of basis
    that turns one coupled, unbalanced three-phase problem into three decoupled balanced ones, and uses it
    to compute fault currents on the course five-bus network.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Why a new basis: the A matrix diagonalizes a transposed line | Reading any unbalanced quantity |
    | B | The $a$ operator; zero, positive and negative sequence sets | Relay settings, unbalance indices |
    | C | Sequence impedances; transformer connections and zero-sequence paths | Grounding design |
    | D | Sequence-network interconnection for each fault type | Fault formulas |
    | E | Sequence Y-bus and Z-bus of the five-bus network | Thevenin impedance at every bus |
    | F | Interactive fault calculator | Breaker duty, protection coordination |
    | G | Verification against pandapower (IEC 60909) | Trusting a library's conventions |
    | H | Sequence quantities as features for fault classification | ECE480A9: unsupervised fault detection |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. Why unbalanced conditions need a new basis

    Take one transposed line section. Each conductor has a self impedance $Z_s$ and a mutual impedance
    $Z_m$ to each of the other two, from shared magnetic flux and the common earth return. Kirchhoff's
    voltage law along the line gives

    $$
    \begin{bmatrix}\Delta V_a\\ \Delta V_b\\ \Delta V_c\end{bmatrix}
    = \underbrace{\begin{bmatrix} Z_s & Z_m & Z_m \\ Z_m & Z_s & Z_m \\ Z_m & Z_m & Z_s\end{bmatrix}}_{\mathbf{Z}_{abc}}
    \begin{bmatrix}I_a\\ I_b\\ I_c\end{bmatrix}.
    $$

    The phases are coupled: current in phase a produces a voltage drop in phase b. In a balanced condition
    the coupling folds into a single per-phase impedance, but an unbalanced current set has no such shortcut.

    $\mathbf{Z}_{abc}$ is **circulant** (each row is the row above shifted by one place), and every circulant
    matrix is diagonalized by the discrete Fourier transform. For three phases that transform is the
    **symmetrical component matrix** $\mathbf{A}$ (section B). Changing basis,

    $$
    \mathbf{Z}_{012} = \mathbf{A}^{-1}\mathbf{Z}_{abc}\mathbf{A}
    = \operatorname{diag}\big(\underbrace{Z_s + 2Z_m}_{Z_0},\ \underbrace{Z_s - Z_m}_{Z_1},\ \underbrace{Z_s - Z_m}_{Z_2}\big).
    $$

    Three uncoupled single-phase circuits replace one coupled three-phase circuit. The idea is the same as
    diagonalizing a covariance matrix with its eigenvectors: the columns of $\mathbf{A}$ are eigenvectors of
    every circulant matrix, whatever the values of $Z_s$ and $Z_m$.

    The cell below checks this numerically for the course line, $z_1 = 0.05 + j0.49\ \Omega$/km, with an
    assumed zero-sequence impedance $z_0 = 3 z_1$ (overhead lines commonly fall between 2 and 4 times $z_1$;
    section C explains why it is larger). Inverting the diagonal relations gives
    $Z_s = (z_0 + 2z_1)/3$ and $Z_m = (z_0 - z_1)/3$.
    """)
    return


@app.cell
def _():
    def matrix_table(M: np.ndarray, labels: list[str], digits: int = 4) -> pl.DataFrame:
        """Format a complex matrix as a polars table of rectangular strings.

        Args:
            M: Square complex matrix.
            labels: Row and column labels.
            digits: Decimal places.

        Returns:
            Table with a label column and one string column per matrix column.
        """
        return pl.DataFrame(
            {"": labels} | {labels[c]: [fmt_rect(M[r, c], digits) for r in range(len(labels))] for c in range(len(labels))}
        )

    return (matrix_table,)


@app.cell
def _(matrix_table):
    # Course line data (ohm/km); z0 = 3 z1 is an assumption for this notebook, not case data.
    z1_line_ohm_km = 0.05 + 0.49j
    z0_line_ohm_km = 3 * z1_line_ohm_km
    zs_line = (z0_line_ohm_km + 2 * z1_line_ohm_km) / 3
    zm_line = (z0_line_ohm_km - z1_line_ohm_km) / 3
    Z_abc_line = np.full((3, 3), zm_line) + np.eye(3) * (zs_line - zm_line)
    A_mat = sym_matrix()
    Z_012_line = np.linalg.inv(A_mat) @ Z_abc_line @ A_mat
    _off = np.max(np.abs(Z_012_line - np.diag(np.diag(Z_012_line))))
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.vstack([mo.md("**$\\mathbf{Z}_{abc}$ (Ω/km)**"), matrix_table(Z_abc_line, ["a", "b", "c"])]),
                    mo.vstack([mo.md("**$\\mathbf{A}^{-1}\\mathbf{Z}_{abc}\\mathbf{A}$ (Ω/km)**"), matrix_table(Z_012_line, ["0", "1", "2"])]),
                ],
                widths="equal",
            ),
            mo.md(
                f"$Z_s$ = {fmt_rect(zs_line, 4)} Ω/km and $Z_m$ = {fmt_rect(zm_line, 4)} Ω/km. "
                f"The largest off-diagonal magnitude after the change of basis is {_off:.1e} Ω/km, which is zero "
                f"to floating-point rounding. The diagonal returns $z_0$ = {fmt_rect(Z_012_line[0, 0], 4)} and "
                f"$z_1 = z_2$ = {fmt_rect(Z_012_line[1, 1], 4)} Ω/km."
            ),
        ]
    )
    return A_mat, z0_line_ohm_km, z1_line_ohm_km, zm_line, zs_line


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **What if the line is not transposed?** On a flat (horizontal) tower the outer conductors a and c sit
    twice as far apart as either is from the middle conductor b, so their mutual reactance is smaller and
    $\mathbf{Z}_{abc}$ stops being circulant. The slider reduces the a-c mutual reactance below the a-b and
    b-c value. Watch the off-diagonal entries of $\mathbf{Z}_{012}$ appear: the sequences are no longer
    independent, and a purely positive-sequence current now produces some negative- and zero-sequence
    voltage. Utilities transpose long lines (rotate the conductor positions at intervals) to keep this
    coupling small, which is what justifies treating the sequences separately.
    """)
    return


@app.cell
def _():
    asym_pct = mo.ui.slider(0, 40, step=2, value=0, label="a-c mutual reactance reduction (% of X_m)", show_value=True)
    return (asym_pct,)


@app.cell(hide_code=True)
def _(A_mat, asym_pct, zm_line, zs_line):
    def basis_view(pct: float) -> mo.Html:
        """Heatmaps of |Z_abc| and |Z_012| for a line with reduced a-c coupling.

        Args:
            pct: Reduction of the a-c mutual reactance, in percent of Im(Z_m).

        Returns:
            The rendered view.
        """
        z_ac = zm_line - 1j * (pct / 100) * zm_line.imag
        Zabc = np.array([[zs_line, zm_line, z_ac], [zm_line, zs_line, zm_line], [z_ac, zm_line, zs_line]])
        Z012 = np.linalg.inv(A_mat) @ Zabc @ A_mat
        off = np.abs(Z012 - np.diag(np.diag(Z012)))
        coupling_pct = 100 * off.max() / abs(Z012[1, 1])
        # Negative-sequence drop over 100 km per 1 kA of balanced positive-sequence current.
        v2_volts = abs(Z012[2, 1]) * 100 * 1000

        fig = make_subplots(1, 2, subplot_titles=("|Z_abc| (Ω/km)", "|A⁻¹ Z_abc A| (Ω/km)"), horizontal_spacing=0.12)
        for col, (M, labels) in enumerate([(Zabc, ["a", "b", "c"]), (Z012, ["0", "1", "2"])], start=1):
            mag = np.abs(M)
            fig.add_trace(
                go.Heatmap(
                    z=mag, x=labels, y=labels, text=[[f"{v:.3f}" for v in row] for row in mag],
                    texttemplate="%{text}", textfont=dict(size=14), colorscale="Blues", showscale=False,
                    zmin=0, zmax=float(np.abs(Z012).max()),
                    hovertemplate="row %{y}, col %{x}: %{text} Ω/km<extra></extra>",
                ),
                row=1, col=col,
            )
            fig.update_yaxes(autorange="reversed", row=1, col=col)
        fig.update_layout(margin=dict(t=50))

        if pct == 0:
            story = (
                "The line is transposed: $\\mathbf{Z}_{abc}$ is circulant and $\\mathbf{Z}_{012}$ is diagonal. "
                "Positive-, negative- and zero-sequence currents each see their own impedance and nothing else."
            )
        else:
            story = (
                f"With the a-c mutual reactance {pct}% below the others, the largest off-diagonal entry of "
                f"$\\mathbf{{Z}}_{{012}}$ is {coupling_pct:.1f}% of $Z_1$. A balanced 1 kA positive-sequence current "
                f"through 100 km of this line now produces a negative-sequence voltage of about {v2_volts:.0f} V. "
                "That is the mechanism by which untransposed lines create voltage unbalance even with balanced loads."
            )
        return mo.vstack(
            [
                asym_pct,
                show_chart(fig, 360),
                stat_row(
                    [
                        (fmt_rect(Z012[0, 0], 3), "Z0 (Ω/km)"),
                        (fmt_rect(Z012[1, 1], 3), "Z1 (Ω/km)"),
                        (f"{coupling_pct:.2f}%", "largest off-diagonal / |Z1|"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**self impedance** $Z_s$: drop in a conductor per ampere in that conductor &ensp;|&ensp; "
                    r"**mutual impedance** $Z_m$: drop per ampere in a neighboring conductor &ensp;|&ensp; "
                    r"**transposition**: rotating conductor positions along the route so each phase "
                    r"occupies each position for a third of the length"
                ),
            ]
        )

    basis_view(asym_pct.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. The $a$ operator and the sequence sets

    The operator $a = 1\angle 120° = e^{j2\pi/3} = -\tfrac12 + j\tfrac{\sqrt3}{2}$ rotates a phasor by
    $120°$. Its properties do most of the algebra in this chapter:

    $$a^2 = 1\angle 240° = 1\angle{-120°}, \qquad a^3 = 1, \qquad 1 + a + a^2 = 0 .$$

    Fortescue's theorem (1918) says any three phasors $V_a, V_b, V_c$ can be written as the sum of three
    balanced sets:

    | Set | Phase a | Phase b | Phase c | Rotation |
    |:---|:---|:---|:---|:---|
    | Zero sequence | $V_0$ | $V_0$ | $V_0$ | all in phase |
    | Positive sequence | $V_1$ | $a^2 V_1$ | $a V_1$ | a, b, c (normal rotation) |
    | Negative sequence | $V_2$ | $a V_2$ | $a^2 V_2$ | a, c, b (reversed) |

    Adding the columns gives $\mathbf{V}_{abc} = \mathbf{A}\,\mathbf{V}_{012}$ with

    $$
    \mathbf{A} = \begin{bmatrix}1&1&1\\1&a^2&a\\1&a&a^2\end{bmatrix},
    \qquad
    \mathbf{A}^{-1} = \frac13\begin{bmatrix}1&1&1\\1&a&a^2\\1&a^2&a\end{bmatrix},
    $$

    so, written out,

    $$V_0 = \tfrac13(V_a + V_b + V_c),\quad V_1 = \tfrac13(V_a + aV_b + a^2V_c),\quad V_2 = \tfrac13(V_a + a^2V_b + aV_c).$$

    $V_0$ is the average of the three phasors. It is nonzero only when they do not sum to zero, which for
    currents requires a return path through the neutral or the ground. The same transform applies to currents.
    `powersys.phasor` provides `A_OP`, `sym_matrix`, `abc_to_012` and `seq_to_abc`.
    """)
    return


@app.cell
def _(A_mat):
    _Ainv = np.linalg.inv(A_mat)
    mo.md(
        f"""
    Numerical checks: $a$ = {fmt_rect(A_OP, 4)}, $1 + a + a^2$ = {fmt_rect(1 + A_OP + A_OP**2, 1)} (to rounding:
    {abs(1 + A_OP + A_OP**2):.1e}), $a^3$ = {fmt_rect(A_OP**3, 4)}. The largest difference between
    $\\mathbf{{A}}^{{-1}}$ and $\\overline{{\\mathbf{{A}}}}/3$ is {np.max(np.abs(_Ainv - np.conj(A_mat) / 3)):.1e}, so
    $\\mathbf{{A}}/\\sqrt3$ is unitary, like a normalized DFT matrix.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Pick a preset or set the three phasors yourself. The top row shows the phase set and how one phase is
    rebuilt by chaining its three sequence components head to tail. The bottom row shows the three balanced
    sets that add up to the phase set.
    """)
    return


@app.cell
def _():
    SEQ_PRESETS = {
        "Balanced (positive sequence)": [(1.0, 0), (1.0, -120), (1.0, 120)],
        "Reversed rotation (negative sequence)": [(1.0, 0), (1.0, 120), (1.0, -120)],
        "Voltage sag on phase a": [(0.5, 0), (1.0, -120), (1.0, 120)],
        "Phase c open": [(1.0, 0), (1.0, -120), (0.0, 120)],
        "All in phase (zero sequence)": [(1.0, 0), (1.0, 0), (1.0, 0)],
        "Current in phase a only": [(1.0, 0), (0.0, -120), (0.0, 120)],
    }
    seq_preset = mo.ui.dropdown(list(SEQ_PRESETS), value="Voltage sag on phase a", label="Preset")
    recon_phase = mo.ui.dropdown(["a", "b", "c"], value="a", label="Phase to rebuild")
    return SEQ_PRESETS, recon_phase, seq_preset


@app.cell
def _(SEQ_PRESETS, seq_preset):
    # Sliders are rebuilt from the preset, so choosing a preset resets them.
    _p = SEQ_PRESETS[seq_preset.value]
    mag_a = mo.ui.slider(0, 1.5, step=0.05, value=_p[0][0], label="|Va|", show_value=True)
    ang_a = mo.ui.slider(-180, 180, step=5, value=_p[0][1], label="∠Va (deg)", show_value=True)
    mag_b = mo.ui.slider(0, 1.5, step=0.05, value=_p[1][0], label="|Vb|", show_value=True)
    ang_b = mo.ui.slider(-180, 180, step=5, value=_p[1][1], label="∠Vb (deg)", show_value=True)
    mag_c = mo.ui.slider(0, 1.5, step=0.05, value=_p[2][0], label="|Vc|", show_value=True)
    ang_c = mo.ui.slider(-180, 180, step=5, value=_p[2][1], label="∠Vc (deg)", show_value=True)
    return ang_a, ang_b, ang_c, mag_a, mag_b, mag_c


@app.cell(hide_code=True)
def _(ang_a, ang_b, ang_c, mag_a, mag_b, mag_c, recon_phase, seq_preset):
    def sequence_view(v_abc: np.ndarray, phase: str) -> mo.Html:
        """Decompose a phasor set and draw it with its three sequence sets.

        Args:
            v_abc: Phase a, b, c phasors.
            phase: Phase whose reconstruction is drawn ('a', 'b' or 'c').

        Returns:
            The rendered view.
        """
        v0, v1, v2 = abc_to_012(v_abc)
        sets = {
            "Zero sequence": [v0, v0, v0],
            "Positive sequence": [v1, A_OP**2 * v1, A_OP * v1],
            "Negative sequence": [v2, A_OP * v2, A_OP**2 * v2],
        }
        lim = max(1.2 * float(np.max(np.abs(v_abc))), 0.3)
        phase_colors = PALETTE[:3]
        small = 250

        abc_fig = phasor_diagram(
            {f"V{p}": v for p, v in zip("abc", v_abc, strict=True)}, colors=phase_colors,
            title="Phase set", limit=lim, size=300,
        )
        k = "abc".index(phase)
        seq_colors = [PALETTE[4], PALETTE[3], PALETTE[5]]
        chain_title = f"V{phase} = V{phase}0 + V{phase}1 + V{phase}2"
        chain_fig = phasor_diagram(
            {f"{phase}0": sets["Zero sequence"][k], f"{phase}1": sets["Positive sequence"][k],
             f"{phase}2": sets["Negative sequence"][k]},
            colors=seq_colors, chain=True, title=chain_title, limit=lim, size=300,
        )
        phasor_diagram({f"V{phase}": v_abc[k]}, colors=[PALETTE[6]], title=chain_title, limit=lim, size=300, fig=chain_fig)
        seq_figs = [
            phasor_diagram(
                {f"{p}{s}": v for p, v in zip("abc", vals, strict=True)}, colors=phase_colors,
                title=name, limit=lim, size=small,
            )
            for s, (name, vals) in enumerate(sets.items())
        ]

        unb2 = 100 * abs(v2) / abs(v1) if abs(v1) > 1e-9 else float("inf")
        unb0 = 100 * abs(v0) / abs(v1) if abs(v1) > 1e-9 else float("inf")
        mags = {"zero": abs(v0), "positive": abs(v1), "negative": abs(v2)}
        dominant = max(mags, key=mags.get)
        parts = [f"The **{dominant}-sequence** component is the largest ({mags[dominant]:.3f})."]
        if abs(v0) < 1e-6 and abs(v2) < 1e-6:
            parts.append("Only the positive sequence is present: this is a balanced set in normal a-b-c rotation.")
        else:
            if abs(v1) > 1e-9:
                parts.append(
                    f"The negative-sequence unbalance $|V_2|/|V_1|$ is {unb2:.1f}% and the zero-sequence ratio "
                    f"$|V_0|/|V_1|$ is {unb0:.1f}%. Supply-quality standards such as EN 50160 limit $|V_2|/|V_1|$ "
                    "to about 2% in normal operation, so values like these point to a fault or an open conductor."
                )
            if abs(v0) > 1e-6:
                parts.append(
                    f"$V_0$ = {fmt(v0, 3)} is one third of $V_a + V_b + V_c$; as a current it could only flow with a "
                    "ground or neutral return."
                )
            else:
                parts.append("The phasors sum to zero, so there is no zero-sequence component.")
        return mo.vstack(
            [
                mo.hstack([seq_preset, recon_phase], justify="start", gap=2),
                mo.hstack([mag_a, ang_a, mag_b, ang_b, mag_c, ang_c], justify="start", wrap=True),
                mo.hstack([show_chart(abc_fig), show_chart(chain_fig)], justify="start"),
                mo.hstack([show_chart(f) for f in seq_figs], justify="start"),
                stat_row(
                    [
                        (fmt(v0, 3), "V0"),
                        (fmt(v1, 3), "V1"),
                        (fmt(v2, 3), "V2"),
                        (f"{unb2:.1f}%" if np.isfinite(unb2) else "n/a", "|V2| / |V1|"),
                    ]
                ),
                mo.md(" ".join(parts)),
                terms(
                    r"**sequence set**: three equal-magnitude phasors with a fixed rotation &ensp;|&ensp; "
                    r"**positive sequence**: a-b-c rotation, what generators produce &ensp;|&ensp; "
                    r"**negative sequence**: a-c-b rotation &ensp;|&ensp; **zero sequence**: three equal phasors"
                ),
            ]
        )

    sequence_view(
        polar([mag_a.value, mag_b.value, mag_c.value], [ang_a.value, ang_b.value, ang_c.value]),
        recon_phase.value,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Sequence impedances of generators, lines and transformers

    Each component has a positive-, negative- and zero-sequence impedance: the impedance it presents to a
    current set of that sequence.

    | Component | $Z_1$ | $Z_2$ | $Z_0$ | Reason |
    |:---|:---|:---|:---|:---|
    | Synchronous generator | $jX''_d$ in the first cycles (subtransient) | $\approx jX''_d$ for round rotors; $\approx j(X''_d + X''_q)/2$ for salient poles | small leakage $jX_{g0}$, plus $3Z_n$ if the neutral is grounded through $Z_n$; open if ungrounded | Negative-sequence currents create a field rotating against the rotor; zero-sequence currents produce almost no air-gap flux |
    | Transmission line | $Z_s - Z_m$ | $= Z_1$ (a static, symmetric device) | $Z_s + 2Z_m$, larger than $Z_1$ | Zero-sequence currents in the three phases are in phase, return through earth and ground wires, and the large loop has more inductance |
    | Transformer | leakage $Z_T$ | $= Z_1$ | $Z_T$ if the winding connections allow zero-sequence current, else open (table below) | A delta traps zero-sequence current; an ungrounded wye blocks it |
    | Source only in positive | $E$ behind $Z_1$ | no source | no source | Generators produce balanced positive-sequence EMFs |

    **Why $3Z_n$.** The neutral impedance carries the sum $I_a + I_b + I_c = 3I_0$, so the zero-sequence drop
    across it, per phase, is $3Z_nI_0$. Positive- and negative-sequence currents sum to zero at the neutral and
    never see $Z_n$. Utilities size $Z_n$ to limit ground-fault current without affecting balanced operation.

    **Phase shift.** A wye-delta transformer shifts positive-sequence voltages and currents by $30°$ in one
    direction and negative-sequence ones by $30°$ in the other (ANSI convention: high-voltage side positive
    sequence leads the low-voltage side by $30°$). Magnitudes at one voltage level are unaffected; phase
    quantities on the far side of the transformer need the shift applied before recombining.

    ### Transformer connections and zero-sequence paths

    | Side P | Side Q | Zero-sequence equivalent |
    |:---|:---|:---|
    | Grounded wye | Grounded wye | Series $Z_T$ (plus $3Z_n$ for each impedance-grounded neutral) between P and Q |
    | Grounded wye | Delta | P connected to the reference through $Z_T$ (plus $3Z_n$); Q isolated |
    | Ungrounded wye | anything | No path from P; current cannot return |
    | Delta | Delta | Both sides isolated |

    The rule: a **grounded wye** lets zero-sequence current into the winding, a **delta** lets it circulate
    inside the winding but not into the lines connected to it, and an **ungrounded wye** stops it.
    The diagram uses the standard two-switch model of the zero-sequence network.
    """)
    return


@app.cell
def _():
    WINDINGS = ["Grounded wye (solid)", "Grounded wye through Zn", "Ungrounded wye", "Delta"]
    winding_p = mo.ui.dropdown(WINDINGS, value="Grounded wye (solid)", label="Side P winding")
    winding_q = mo.ui.dropdown(WINDINGS, value="Delta", label="Side Q winding")
    zn_pu = mo.ui.slider(0.0, 0.5, step=0.02, value=0.1, label="Zn = jXn (pu)", show_value=True)
    return WINDINGS, winding_p, winding_q, zn_pu


@app.cell(hide_code=True)
def _(winding_p, winding_q, zn_pu):
    def zero_seq_view(wp: str, wq: str, xn: float) -> mo.Html:
        """Draw the zero-sequence equivalent of a two-winding transformer.

        Args:
            wp: Winding connection on side P.
            wq: Winding connection on side Q.
            xn: Neutral grounding reactance in per unit, used by 'through Zn' windings.

        Returns:
            The rendered view.
        """
        zt = 0.08j  # leakage impedance, per unit on the transformer rating
        fig = go.Figure()

        def wire(xs: list[float], ys: list[float], dash: str | None = None) -> None:
            """Add a black wire segment.

            Args:
                xs: x coordinates.
                ys: y coordinates.
                dash: Plotly dash style, or None for solid.
            """
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#333333", width=3, dash=dash),
                            hoverinfo="skip", showlegend=False)

        def box(xc: float, yc: float, text: str, w: float = 1.2, h: float = 0.6) -> None:
            """Add an impedance box with a label.

            Args:
                xc: Center x.
                yc: Center y.
                text: Label.
                w: Width.
                h: Height.
            """
            fig.add_shape(type="rect", x0=xc - w / 2, x1=xc + w / 2, y0=yc - h / 2, y1=yc + h / 2,
                          line=dict(color=PALETTE[0], width=2), fillcolor="white")
            fig.add_annotation(x=xc, y=yc, text=text, showarrow=False, font=dict(size=13))

        # Reference (zero-sequence ground) and the two bus bars.
        wire([-0.5, 10.5], [0, 0])
        fig.add_annotation(x=5, y=-0.35, text="zero-sequence reference (ground)", showarrow=False)
        for xb, name in [(0, "Bus P"), (10, "Bus Q")]:
            fig.add_shape(type="line", x0=xb, x1=xb, y0=1.6, y1=2.4, line=dict(color="black", width=6))
            fig.add_annotation(x=xb, y=2.7, text=f"<b>{name}</b>", showarrow=False)
        wire([4, 6], [2, 2])
        box(5, 2, "Z<sub>T</sub>")

        def side(w: str, x_bus: float, x_t: float) -> str:
            """Draw one side's connection and classify it.

            Args:
                w: Winding connection.
                x_bus: x of the bus bar.
                x_t: x of the transformer terminal next to Z_T.

            Returns:
                'series' (bus connected to Z_T), 'shunt' (Z_T end grounded, bus isolated) or 'open'.
            """
            mid = (x_bus + x_t) / 2
            if w.startswith("Grounded"):
                wire([x_bus, x_t], [2, 2])
                if "Zn" in w:
                    box(mid, 2, "3Z<sub>n</sub>")
                return "series"
            if w == "Delta":
                wire([x_bus, x_bus + 0.35 * (x_t - x_bus)], [2, 2])
                wire([x_bus + 0.65 * (x_t - x_bus), x_t], [2, 2])
                wire([x_bus + 0.65 * (x_t - x_bus)] * 2, [2, 0])
                fig.add_annotation(x=mid - 0.2 * (x_t - x_bus), y=2.35, text="open", showarrow=False, font=dict(color=PALETTE[1]))
                return "shunt"
            wire([x_bus, x_bus + 0.35 * (x_t - x_bus)], [2, 2])
            wire([x_bus + 0.65 * (x_t - x_bus), x_t], [2, 2])
            fig.add_annotation(x=mid, y=2.35, text="open", showarrow=False, font=dict(color=PALETTE[1]))
            return "open"

        sp = side(wp, 0, 4)
        sq = side(wq, 10, 6)
        fig.update_xaxes(visible=False, range=[-1, 11])
        fig.update_yaxes(visible=False, range=[-0.8, 3.0])
        fig.update_layout(title="Zero-sequence equivalent circuit", margin=dict(t=50))

        zn_p = 3j * xn if "Zn" in wp else 0j
        zn_q = 3j * xn if "Zn" in wq else 0j
        if sp == "series" and sq == "series":
            z_pq, z_p, z_q = zt + zn_p + zn_q, None, None
            story = (
                f"Both sides are grounded wyes, so zero-sequence current passes straight through: P and Q are joined by "
                f"{fmt_rect(z_pq, 2)} pu. A ground fault on one side draws zero-sequence current from the other side's network."
            )
        elif sp == "series" and sq == "shunt":
            z_pq, z_p, z_q = None, zt + zn_p, None
            story = (
                f"The grounded wye on P and the delta on Q give P a path to ground of {fmt_rect(z_p, 2)} pu, while Q is cut off. "
                "A ground fault on side P is fed zero-sequence current by this transformer even though nothing on side Q "
                "sees it. This is a generator step-up transformer's connection, and section E uses it."
            )
        elif sq == "series" and sp == "shunt":
            z_pq, z_p, z_q = None, None, zt + zn_q
            story = (
                f"Mirror image: Q has a path to ground of {fmt_rect(z_q, 2)} pu and P is isolated. Ground faults on the delta "
                "side see no zero-sequence source here."
            )
        else:
            z_pq, z_p, z_q = None, None, None
            story = (
                "No zero-sequence current can pass from either bus into this transformer. An ungrounded wye has no return "
                "path, and a delta only circulates current inside its own winding."
            )
        if "Zn" in wp or "Zn" in wq:
            story += f" The neutral reactance appears as 3Zn = j{3 * xn:.2f} pu because it carries 3I₀."

        return mo.vstack(
            [
                mo.hstack([winding_p, winding_q, zn_pu], justify="start", wrap=True),
                show_chart(fig, 320),
                stat_row(
                    [
                        (fmt_rect(z_pq, 2) if z_pq is not None else "open", "P to Q (pu)"),
                        (fmt_rect(z_p, 2) if z_p is not None else "none", "P to ground (pu)"),
                        (fmt_rect(z_q, 2) if z_q is not None else "none", "Q to ground (pu)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**grounded wye**: star connection with the neutral tied to earth &ensp;|&ensp; "
                    r"**delta**: windings in a closed triangle, no neutral &ensp;|&ensp; "
                    r"**$Z_n$**: neutral grounding impedance &ensp;|&ensp; **$Z_T$**: leakage impedance"
                ),
            ]
        )

    zero_seq_view(winding_p.value, winding_q.value, zn_pu.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. Sequence networks and how each fault connects them

    Seen from a faulted bus $k$, each sequence network reduces to a Thevenin equivalent: the positive-sequence
    network is the pre-fault voltage $V_f$ behind $Z_1$, and the negative- and zero-sequence networks are
    passive impedances $Z_2$ and $Z_0$ (generators only produce positive-sequence EMF). Each fault type imposes
    conditions on the phase quantities at bus $k$. Transforming them with $\mathbf{A}^{-1}$ tells us how to wire
    the three Thevenin circuits together. Faults are written with phase a as the reference phase, which is why
    the line-to-line and double line-to-ground faults involve phases b and c.

    | Fault | Phase conditions at bus $k$ | Sequence conditions | Connection | Currents |
    |:---|:---|:---|:---|:---|
    | Three-phase (balanced) | $V_a = Z_fI_a$, etc., balanced | $I_0 = I_2 = 0$ | Positive only, shorted through $Z_f$ | $I_1 = \dfrac{V_f}{Z_1 + Z_f}$ |
    | Single line-to-ground (a-g) | $I_b = I_c = 0,\ V_a = Z_fI_a$ | $I_0 = I_1 = I_2$, $V_0 + V_1 + V_2 = 3Z_fI_1$ | All three in **series** with $3Z_f$ | $I_1 = \dfrac{V_f}{Z_1 + Z_2 + Z_0 + 3Z_f}$, $I_a = 3I_1$ |
    | Line-to-line (b-c) | $I_a = 0,\ I_b = -I_c,\ V_b - V_c = Z_fI_b$ | $I_0 = 0,\ I_2 = -I_1$, $V_1 - V_2 = Z_fI_1$ | Positive and negative in **parallel**, $Z_f$ between them | $I_1 = \dfrac{V_f}{Z_1 + Z_2 + Z_f}$, $I_b = -j\sqrt3\,I_1$ |
    | Double line-to-ground (b-c-g) | $I_a = 0,\ V_b = V_c = Z_f(I_b + I_c)$ | $I_0 + I_1 + I_2 = 0$, $V_1 = V_2$, $V_0 - V_1 = 3Z_fI_0$ | All three in **parallel**, $3Z_f$ in the zero branch | $I_1 = \dfrac{V_f}{Z_1 + Z_2\,\|\,(Z_0 + 3Z_f)}$ |

    For the double line-to-ground fault the positive-sequence current divides:
    $I_2 = -I_1\dfrac{Z_0 + 3Z_f}{Z_2 + Z_0 + 3Z_f}$ and $I_0 = -I_1\dfrac{Z_2}{Z_2 + Z_0 + 3Z_f}$.
    Once $I_0, I_1, I_2$ are known, the sequence voltage at every bus $i$ follows from the Z-bus (section E):
    $V_i^{(1)} = V_{f,i} - Z^{(1)}_{ik}I_1$, $V_i^{(2)} = -Z^{(2)}_{ik}I_2$, $V_i^{(0)} = -Z^{(0)}_{ik}I_0$,
    and $\mathbf{A}$ converts them back to phase voltages.

    Derivation sketch for the single line-to-ground fault: $I_b = I_c = 0$ in
    $\mathbf{I}_{012} = \mathbf{A}^{-1}\mathbf{I}_{abc}$ gives $I_0 = I_1 = I_2 = I_a/3$. Then
    $V_a = V_0 + V_1 + V_2 = Z_fI_a = 3Z_fI_1$, which is KVL around a loop containing all three networks and $3Z_f$.
    """)
    return


@app.cell
def _():
    FAULT_KINDS = {
        "Three-phase (abc)": "3ph",
        "Single line-to-ground (a-g)": "slg",
        "Line-to-line (b-c)": "ll",
        "Double line-to-ground (b-c-g)": "dlg",
    }
    schematic_kind = mo.ui.dropdown(list(FAULT_KINDS), value="Single line-to-ground (a-g)", label="Fault type")
    return FAULT_KINDS, schematic_kind


@app.cell(hide_code=True)
def _(FAULT_KINDS, I_BASE_KA, flat_voltage, schematic_kind, solve_fault):
    def connection_figure(kind: str) -> go.Figure:
        """Schematic of the sequence-network interconnection for one fault type.

        Args:
            kind: '3ph', 'slg', 'll' or 'dlg'.

        Returns:
            The figure.
        """
        fig = go.Figure()
        centers = {1: 1.0, 2: 5.0, 0: 9.0}
        names = {1: "Positive<br>V<sub>f</sub> behind Z<sub>1</sub>", 2: "Negative<br>Z<sub>2</sub>", 0: "Zero<br>Z<sub>0</sub>"}
        active = {"3ph": {1}, "slg": {0, 1, 2}, "ll": {1, 2}, "dlg": {0, 1, 2}}[kind]

        def wire(pts: list[tuple[float, float]]) -> None:
            """Add a polyline wire.

            Args:
                pts: (x, y) vertices.
            """
            xs, ys = zip(*pts, strict=True)
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#333333", width=3),
                            hoverinfo="skip", showlegend=False)

        def zbox(xc: float, yc: float, text: str) -> None:
            """Add a fault-impedance box.

            Args:
                xc: Center x.
                yc: Center y.
                text: Label.
            """
            fig.add_shape(type="rect", x0=xc - 0.45, x1=xc + 0.45, y0=yc - 0.25, y1=yc + 0.25,
                          line=dict(color=PALETTE[1], width=2), fillcolor="white")
            fig.add_annotation(x=xc, y=yc, text=text, showarrow=False, font=dict(color=PALETTE[1], size=13))

        if kind == "3ph":
            wire([(1, 2), (1, 3), (-1, 3), (-1, -1), (1, -1), (1, 0)])
            zbox(-1, 1, "Z<sub>f</sub>")
        elif kind == "slg":
            wire([(1, 2), (1, 2.6), (3, 2.6), (3, -0.6), (5, -0.6), (5, 0)])
            wire([(5, 2), (5, 2.6), (7, 2.6), (7, -0.6), (9, -0.6), (9, 0)])
            wire([(9, 2), (9, 3.4), (-1, 3.4), (-1, -1.2), (1, -1.2), (1, 0)])
            zbox(4, 3.4, "3Z<sub>f</sub>")
            fig.add_annotation(x=6.5, y=3.75, text="one loop: I<sub>1</sub> = I<sub>2</sub> = I<sub>0</sub>", showarrow=False)
        elif kind == "ll":
            wire([(1, 2), (1, 3), (5, 3), (5, 2)])
            wire([(1, 0), (1, -1), (5, -1), (5, 0)])
            zbox(3, 3, "Z<sub>f</sub>")
            fig.add_annotation(x=3, y=3.55, text="I<sub>2</sub> = -I<sub>1</sub>, zero network unused", showarrow=False)
        else:
            wire([(1, 2), (1, 3.4), (9, 3.4), (9, 2)])
            wire([(5, 2), (5, 3.4)])
            wire([(1, 0), (1, -1), (9, -1), (9, 0)])
            wire([(5, 0), (5, -1)])
            zbox(9, 2.7, "3Z<sub>f</sub>")
            fig.add_annotation(x=5, y=3.75, text="common voltage V<sub>1</sub> = V<sub>2</sub>; I<sub>0</sub> + I<sub>1</sub> + I<sub>2</sub> = 0", showarrow=False)

        for s, xc in centers.items():
            on = s in active
            fig.add_shape(type="rect", x0=xc - 1, x1=xc + 1, y0=0, y1=2, line=dict(color=PALETTE[0] if on else "#BBBBBB", width=2),
                          fillcolor="#EEF3F8" if on else "#F7F7F7")
            fig.add_annotation(x=xc, y=1, text=names[s], showarrow=False, font=dict(color="#222222" if on else "#AAAAAA"))
            for yy, lab in [(2, f"F{s}"), (0, f"N{s}")]:
                fig.add_scatter(x=[xc], y=[yy], mode="markers", marker=dict(size=9, color="#333333" if on else "#BBBBBB"),
                                hoverinfo="skip", showlegend=False)
                fig.add_annotation(x=xc + 0.35, y=yy + (0.25 if yy else -0.25), text=lab, showarrow=False, font=dict(size=11))
        fig.update_xaxes(visible=False, range=[-2, 11])
        fig.update_yaxes(visible=False, range=[-1.7, 4.1])
        fig.update_layout(title="Sequence-network interconnection (F: faulted-bus terminal, N: reference)", margin=dict(t=50))
        return fig

    def schematic_view(label: str) -> mo.Html:
        """Show the interconnection for one fault type, with numbers for a bolted fault at bus 2.

        Args:
            label: Fault-type label from the dropdown.

        Returns:
            The rendered view.
        """
        kind = FAULT_KINDS[label]
        res = solve_fault(kind, 1, 0j, flat_voltage)
        i_abc_ka = np.abs(res["iabc"]) * I_BASE_KA
        i012 = res["i012"]
        notes = {
            "3ph": "Only the positive network carries current. Every phase carries the same magnitude, so the per-phase "
            "equivalent from earlier weeks is enough for this fault alone.",
            "slg": "The three networks share one loop current, so the fault current is limited by the sum of all three "
            "Thevenin impedances. Phases b and c carry no fault current at the fault point.",
            "ll": "No ground is involved, so the zero network is unused and $I_0 = 0$. Phase a carries nothing; "
            "phases b and c carry equal and opposite currents.",
            "dlg": "The positive-sequence current splits between the negative and zero branches in inverse proportion "
            "to their impedances. The zero branch carries the ground current $3I_0$.",
        }
        return mo.vstack(
            [
                schematic_kind,
                show_chart(connection_figure(kind), 360),
                stat_row(
                    [(f"{abs(i):.3f}", f"|I{s}| (pu)") for s, i in enumerate(i012)]
                    + [(f"{v:.2f}", f"|I{p}| (kA)") for p, v in zip("abc", i_abc_ka, strict=True)]
                ),
                mo.md(
                    notes[kind]
                    + " The tiles show the numbers for a bolted fault ($Z_f = 0$) at bus 2 of the network built in "
                    "section E, with flat 1.0 pu pre-fault voltage."
                ),
                terms(
                    r"**bolted fault**: $Z_f = 0$ &ensp;|&ensp; **$V_f$**: pre-fault voltage at the faulted bus "
                    r"&ensp;|&ensp; **Thevenin impedance** $Z_{kk}$: impedance seen looking into the network at bus $k$"
                ),
            ]
        )

    schematic_view(schematic_kind.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Sequence Y-bus and Z-bus for the five-bus network

    The course five-bus 230 kV network (100 MVA base) has generators at bus 1 (North Hydro) and bus 3 (Valley
    Gas). For fault studies each plant is modeled as a subtransient EMF behind $X''_d$, connected to its bus
    through a step-up transformer (GSU) wound delta on the generator side and grounded wye on the 230 kV side.
    The plant data below are assumptions for this notebook. With them:

    - **Positive sequence:** source behind $X''_d + X_T$ (converted to the 100 MVA base) at buses 1 and 3.
    - **Negative sequence:** $X_2 + X_T$, no source. This notebook takes $X_2 = X''_d$ (round-rotor approximation).
    - **Zero sequence:** the delta isolates the generator, and the grounded-wye HV winding connects the bus to
      the reference through $X_T$ only (the "grounded wye / delta" row of section C).
    - **Lines:** $z_1$ from the case data and the assumed $z_0 = 3z_1$.
    - **Neglected:** line charging and loads. Both are standard short-circuit simplifications and IEC 60909
      makes the same ones; fault currents are dominated by series reactances.

    The **Z-bus** is the inverse of the Y-bus. Its column $k$ is the voltage change at every bus per unit of
    current injected at bus $k$, so its diagonal entry $Z_{kk}$ is the Thevenin impedance at bus $k$. A fault
    draws current $I_f$ out of bus $k$, and superposition gives $\Delta\mathbf V = -\mathbf Z_{:,k} I_f$.
    This is the AC counterpart of the $\mathbf{B}^{-1}$ you already use to build PTDFs: both are sensitivity
    matrices of the network.
    """)
    return


@app.cell
def _():
    course_case = five_bus()
    S_BASE_MVA = course_case.base_mva
    V_BASE_KV = float(course_case.buses["vn_kv"][0])
    Z_BASE_OHM = V_BASE_KV**2 / S_BASE_MVA
    I_BASE_KA = S_BASE_MVA / (np.sqrt(3) * V_BASE_KV)
    gen_data = pl.DataFrame(
        {
            "bus": [1, 3],
            "name": ["North Hydro", "Valley Gas"],
            "s_rated_mva": [450.0, 300.0],
            "xd_subtr_pu": [0.20, 0.15],  # X''d on the machine rating
            "xt_gsu_pu": [0.12, 0.10],  # GSU leakage on its own rating (equal to the machine's)
        }
    ).with_columns(
        (pl.col("xd_subtr_pu") * S_BASE_MVA / pl.col("s_rated_mva")).alias("xd_sys_pu"),
        (pl.col("xt_gsu_pu") * S_BASE_MVA / pl.col("s_rated_mva")).alias("xt_sys_pu"),
    )
    gen_data
    return I_BASE_KA, S_BASE_MVA, V_BASE_KV, Z_BASE_OHM, course_case, gen_data


@app.cell
def _(course_case, gen_data):
    # Sequence branch tables: charging removed; zero sequence uses the assumed z0 = 3 z1.
    seq1_branches = branches_pu(course_case).with_columns(pl.lit(0.0).alias("b"))
    seq0_branches = seq1_branches.with_columns(pl.col("r") * 3, pl.col("x") * 3)
    n_bus = course_case.n_bus
    _gen_idx = (gen_data["bus"] - 1).to_numpy()
    z1_source = 1j * (gen_data["xd_sys_pu"] + gen_data["xt_sys_pu"]).to_numpy()
    z0_source = 1j * gen_data["xt_sys_pu"].to_numpy()
    _sh1 = np.zeros(n_bus, dtype=complex)
    _sh0 = np.zeros(n_bus, dtype=complex)
    _sh1[_gen_idx] = 1 / z1_source
    _sh0[_gen_idx] = 1 / z0_source
    Y1_bus = build_ybus(n_bus, seq1_branches, shunt_y=_sh1)
    Y0_bus = build_ybus(n_bus, seq0_branches, shunt_y=_sh0)
    Z1_bus = np.linalg.inv(Y1_bus)
    Z2_bus = Z1_bus.copy()  # X2 = X''d and lines are symmetric, so the negative network equals the positive one
    Z0_bus = np.linalg.inv(Y0_bus)
    flat_voltage = np.ones(n_bus, dtype=complex)
    return Y0_bus, Y1_bus, Z0_bus, Z1_bus, Z2_bus, flat_voltage, n_bus, seq0_branches, seq1_branches, z0_source, z1_source


@app.cell
def _(Z0_bus, Z1_bus, Z2_bus):
    def solve_fault(kind: str, bus: int, zf: complex, v_pre: np.ndarray) -> dict[str, np.ndarray]:
        """Fault currents and post-fault voltages by the Z-bus method.

        Args:
            kind: '3ph', 'slg' (phase a to ground), 'll' (b to c) or 'dlg' (b and c to ground).
            bus: Faulted bus, 0-based.
            zf: Fault impedance in per unit.
            v_pre: Pre-fault positive-sequence bus voltages in per unit.

        Returns:
            Dict with 'i012' and 'iabc' (fault current out of the bus, sequence and phase), and
            'v012' and 'vabc' (n_bus x 3 post-fault voltages).

        Raises:
            ValueError: For an unknown fault kind.
        """
        z1, z2, z0 = Z1_bus[bus, bus], Z2_bus[bus, bus], Z0_bus[bus, bus]
        vf = v_pre[bus]
        if kind == "3ph":
            i1 = vf / (z1 + zf)
            i2 = i0 = 0j
        elif kind == "slg":
            i1 = vf / (z1 + z2 + z0 + 3 * zf)
            i2 = i0 = i1
        elif kind == "ll":
            i1 = vf / (z1 + z2 + zf)
            i2, i0 = -i1, 0j
        elif kind == "dlg":
            z0f = z0 + 3 * zf
            i1 = vf / (z1 + z2 * z0f / (z2 + z0f))
            i2 = -i1 * z0f / (z2 + z0f)
            i0 = -i1 * z2 / (z2 + z0f)
        else:
            raise ValueError(f"unknown fault kind {kind!r}")
        i012 = np.array([i0, i1, i2])
        v012 = np.column_stack([-Z0_bus[:, bus] * i0, v_pre - Z1_bus[:, bus] * i1, -Z2_bus[:, bus] * i2])
        return {"i012": i012, "iabc": seq_to_abc(i012), "v012": v012, "vabc": v012 @ sym_matrix().T}

    return (solve_fault,)


@app.cell
def _(I_BASE_KA, Y0_bus, Y1_bus, Z0_bus, Z1_bus, course_case, flat_voltage, matrix_table, n_bus, solve_fault):
    _labels = [f"bus {k + 1}" for k in range(n_bus)]
    thevenin_table = pl.DataFrame(
        {
            "bus": course_case.buses["bus"],
            "name": course_case.buses["name"],
            "Z1_kk (pu)": [fmt_rect(Z1_bus[k, k], 4) for k in range(n_bus)],
            "Z0_kk (pu)": [fmt_rect(Z0_bus[k, k], 4) for k in range(n_bus)],
            "I 3ph (kA)": [abs(solve_fault("3ph", k, 0j, flat_voltage)["iabc"][0]) * I_BASE_KA for k in range(n_bus)],
            "I SLG (kA)": [abs(solve_fault("slg", k, 0j, flat_voltage)["iabc"][0]) * I_BASE_KA for k in range(n_bus)],
        }
    ).with_columns((pl.col("I SLG (kA)") / pl.col("I 3ph (kA)")).alias("SLG / 3ph"))
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.vstack([mo.md("**Positive-sequence Y-bus (pu)**"), matrix_table(Y1_bus, _labels, 2)]),
                    mo.vstack([mo.md("**Zero-sequence Y-bus (pu)**"), matrix_table(Y0_bus, _labels, 2)]),
                ],
                widths="equal",
            ),
            mo.md("**Thevenin impedances and bolted fault currents** (flat 1.0 pu pre-fault voltage)"),
            thevenin_table.with_columns(pl.col("I 3ph (kA)", "I SLG (kA)", "SLG / 3ph").round(3)),
        ]
    )
    return (thevenin_table,)


@app.cell(hide_code=True)
def _(thevenin_table):
    _r = thevenin_table["SLG / 3ph"].to_numpy()
    _hi = int(np.argmax(_r))
    _lo = int(np.argmin(_r))
    mo.md(
        f"""
    **Reading the table.** The single line-to-ground current exceeds the three-phase current where
    $Z_0 < Z_1$: at bus {_hi + 1} the ratio is {_r[_hi]:.2f}, because the GSU's grounded wye offers a zero-sequence
    path through $X_T$ alone, bypassing the generator's $X''_d$. Far from the plants the line zero-sequence impedance
    ($3z_1$) dominates and the ratio falls to {_r[_lo]:.2f} at bus {_lo + 1}. With $Z_1 = Z_2$ and $Z_f = 0$,
    $I_\\text{{SLG}}/I_\\text{{3ph}} = 3Z_1/(2Z_1 + Z_0)$, which is above 1 exactly when $Z_0 < Z_1$ (for
    impedances with the same angle). Breakers must interrupt the larger of the two.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. Fault calculator

    Choose a fault type, a faulted bus and a fault impedance. The calculator uses the Z-bus method of
    section E. **Pre-fault voltages:** the switch chooses between a flat profile ($V_f = 1.0$ pu everywhere,
    the usual hand-calculation and IEC 60909 assumption) and the AC power-flow solution of the loaded
    five-bus case (weeks 7 and 8), which is the more faithful pre-fault state. Loads remain out of the Z-bus
    in both cases, so the power-flow option changes $V_f$ only.
    """)
    return


@app.cell
def _(course_case):
    # Pre-fault state: AC power flow of the loaded five-bus case (computed once, not on slider moves).
    _pf_branches = branches_pu(course_case)
    prefault_pf = newton_raphson(
        build_ybus(course_case.n_bus, _pf_branches),
        injections_pu(course_case),
        flat_start(course_case),
        course_case.buses["type"].to_list(),
    )
    return (prefault_pf,)


@app.cell
def _(FAULT_KINDS, course_case):
    calc_kind = mo.ui.dropdown(list(FAULT_KINDS), value="Single line-to-ground (a-g)", label="Fault type")
    calc_bus = mo.ui.dropdown(
        {f"{b} {n}": b - 1 for b, n in course_case.buses.select("bus", "name").iter_rows()},
        value="2 Metro",
        label="Faulted bus",
    )
    calc_zf_ohm = mo.ui.slider(0, 60, step=1, value=0, label="Fault resistance Rf (Ω)", show_value=True)
    calc_use_pf = mo.ui.switch(label="Pre-fault voltages from power flow", value=False)
    return calc_bus, calc_kind, calc_use_pf, calc_zf_ohm


@app.cell(hide_code=True)
def _(
    FAULT_KINDS,
    I_BASE_KA,
    Z0_bus,
    Z1_bus,
    Z_BASE_OHM,
    calc_bus,
    calc_kind,
    calc_use_pf,
    calc_zf_ohm,
    flat_voltage,
    n_bus,
    prefault_pf,
    solve_fault,
):
    def fault_calculator_view(label: str, bus: int, rf_ohm: float, use_pf: bool) -> mo.Html:
        """Fault currents and post-fault voltages for one fault scenario.

        Args:
            label: Fault-type label.
            bus: Faulted bus, 0-based.
            rf_ohm: Fault resistance in ohms.
            use_pf: Use power-flow pre-fault voltages instead of a flat 1.0 pu profile.

        Returns:
            The rendered view.
        """
        kind = FAULT_KINDS[label]
        zf = rf_ohm / Z_BASE_OHM
        v_pre = prefault_pf.V if use_pf else flat_voltage
        res = solve_fault(kind, bus, zf, v_pre)
        ref3 = solve_fault("3ph", bus, zf, v_pre)
        i_abc = res["iabc"]
        i_ka = np.abs(i_abc) * I_BASE_KA
        i3_ka = abs(ref3["iabc"][0]) * I_BASE_KA
        vabc = np.abs(res["vabc"])

        bars = go.Figure(
            go.Bar(x=["Ia", "Ib", "Ic"], y=i_ka, marker_color=PALETTE[:3],
                   text=[f"{v:.2f} kA" for v in i_ka], textposition="outside")
        )
        bars.add_hline(y=i3_ka, line=dict(color="gray", dash="dash"),
                       annotation_text=f"3ph fault, same bus and Rf: {i3_ka:.2f} kA")
        bars.update_yaxes(title="Fault current (kA RMS)", range=[0, 1.25 * max(i_ka.max(), i3_ka)])
        bars.update_layout(title="Phase currents into the fault", margin=dict(t=50))

        scale = max(float(np.abs(i_abc).max()), 1e-9)
        ph = phasor_diagram(
            {f"I{p}": i / scale for p, i in zip("abc", i_abc, strict=True)},
            title="Fault current phasors (scaled to largest)", limit=1.2, size=320,
        )

        vfig = go.Figure()
        buses = [f"bus {k + 1}" for k in range(n_bus)]
        for p in range(3):
            vfig.add_bar(x=buses, y=vabc[:, p], name=f"|V{'abc'[p]}|", marker_color=PALETTE[p])
        vfig.add_hline(y=1.0, line=dict(color="gray", dash="dot"))
        vfig.update_yaxes(title="Post-fault phase voltage (pu)", range=[0, max(1.3, 1.1 * vabc.max())])
        vfig.update_layout(barmode="group", title="Post-fault phase voltage at every bus", margin=dict(t=50))

        healthy = {"3ph": [], "slg": [1, 2], "ll": [0], "dlg": [0]}[kind]
        faulted = [p for p in range(3) if p not in healthy]
        story = [
            f"A {label.lower()} fault at bus {bus + 1} through {rf_ohm:.0f} Ω ({zf:.4f} pu) draws "
            f"{i_ka.max():.2f} kA in the faulted phase(s), {i_ka.max() / i3_ka:.2f} times the three-phase fault current "
            f"at the same bus with the same resistance."
        ]
        if healthy:
            story.append(
                f"The healthy phase(s) {', '.join('abc'[p] for p in healthy)} carry no fault current; at the faulted bus "
                f"their voltages are {', '.join(f'{vabc[bus, p]:.3f}' for p in healthy)} pu."
            )
            if kind in ("slg", "dlg") and max(vabc[bus, p] for p in healthy) > 1.0:
                story.append(
                    "A healthy-phase voltage above 1.0 pu is the temporary overvoltage of a ground fault. Its size "
                    "depends on $Z_0/Z_1$ at the fault, and it is one of the inputs to surge-arrester ratings."
                )
        story.append(
            f"The faulted-phase voltage at bus {bus + 1} falls to {min(vabc[bus, p] for p in faulted):.3f} pu; "
            f"the lowest voltage at any other bus is {np.delete(vabc, bus, axis=0).min():.3f} pu, which is how far the "
            "voltage sag reaches across the network."
        )
        story.append(
            f"Pre-fault voltage at the faulted bus: {fmt(v_pre[bus], 4)} pu "
            + ("from the power flow." if use_pf else "(flat).")
        )
        return mo.vstack(
            [
                mo.hstack([calc_kind, calc_bus, calc_zf_ohm, calc_use_pf], justify="start", wrap=True),
                mo.hstack([show_chart(bars, 340), show_chart(ph)], widths=[0.58, 0.42]),
                stat_row(
                    [(fmt(i, 3), f"I{s} (pu)") for s, i in enumerate(res["i012"])]
                    + [
                        (fmt_rect(Z1_bus[bus, bus], 4), "Z1 at bus (pu)"),
                        (fmt_rect(Z0_bus[bus, bus], 4), "Z0 at bus (pu)"),
                    ]
                ),
                show_chart(vfig, 340),
                mo.md(" ".join(story)),
                terms(
                    r"**$I_0, I_1, I_2$**: sequence components of the current into the fault (phase a reference) "
                    r"&ensp;|&ensp; **$R_f$**: fault resistance (arc and tower footing) &ensp;|&ensp; "
                    r"**voltage sag**: short dip in RMS voltage caused by a remote fault &ensp;|&ensp; "
                    rf"**current base** {I_BASE_KA * 1000:.1f} A at 230 kV, 100 MVA"
                ),
            ]
        )

    fault_calculator_view(calc_kind.value, calc_bus.value, calc_zf_ohm.value, calc_use_pf.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. Verification against pandapower (IEC 60909)

    pandapower's `pandapower.shortcircuit.calc_sc` implements the **equivalent voltage source** method of
    IEC 60909. It is the same Thevenin calculation with three conventions that differ from the textbook:

    1. **Voltage factor $c$.** The pre-fault source is $c\,U_n/\sqrt3$ rather than $1.0$ pu. For maximum
       currents above 1 kV, $c_\text{max} = 1.1$, which covers operating voltages above nominal. For minimum
       currents, $c_\text{min} = 1.0$.
    2. **Impedance corrections.** Generators and power-station units have their impedances multiplied by
       correction factors ($K_G$, $K_S$) that depend on rated voltage and power factor, and the minimum case
       raises line resistance to its end-of-fault temperature.
    3. **External grids** (`ext_grid`) are specified by short-circuit power $S''_k$ and $R/X$, with impedance
       $Z = c\,U_n^2/S''_k$.

    To compare like with like, each plant is entered as an `ext_grid` whose $S''_k$ is chosen so its impedance
    equals the notebook's $X''_d + X_T$ (and whose `x0x` ratio gives $X_T$ in zero sequence). This avoids the
    $K_S$ correction. Line charging is ignored by pandapower's short-circuit model, and the zero-sequence line
    capacitance is set to zero. Two runs follow: the **max** case, which should equal $1.1\times$ the notebook,
    and the **min** case with `endtemp_degree = 20` (no resistance correction), which uses $c = 1.0$ and should
    match the notebook directly.
    """)
    return


@app.cell
def _(I_BASE_KA, S_BASE_MVA, course_case, flat_voltage, gen_data, n_bus, solve_fault, z0_source, z1_source):
    def build_sc_net() -> pp.pandapowerNet:
        """pandapower network equivalent to the notebook's sequence networks.

        Returns:
            Network with lines (z0 = 3 z1, no zero-sequence capacitance) and one ext_grid per plant.
        """
        net = pp.create_empty_network(f_hz=60.0, sn_mva=S_BASE_MVA)
        for row in course_case.buses.iter_rows(named=True):
            pp.create_bus(net, vn_kv=row["vn_kv"], name=row["name"])
        for row in course_case.lines.iter_rows(named=True):
            pp.create_line_from_parameters(
                net, row["from_bus"] - 1, row["to_bus"] - 1, row["length_km"],
                row["r_ohm_per_km"], row["x_ohm_per_km"], row["c_nf_per_km"], row["max_i_ka"],
                r0_ohm_per_km=3 * row["r_ohm_per_km"], x0_ohm_per_km=3 * row["x_ohm_per_km"],
                c0_nf_per_km=0.0, endtemp_degree=20.0, name=row["line"],
            )
        for b, z1, z0 in zip(gen_data["bus"], z1_source, z0_source, strict=True):
            # IEC: |Z| = c * S_base / S''k in per unit, so S''k = c * S_base / |Z| reproduces |Z| for each case.
            pp.create_ext_grid(
                net, b - 1,
                s_sc_max_mva=1.1 * S_BASE_MVA / abs(z1), rx_max=0.0, x0x_max=abs(z0) / abs(z1), r0x0_max=0.0,
                s_sc_min_mva=1.0 * S_BASE_MVA / abs(z1), rx_min=0.0, x0x_min=abs(z0) / abs(z1), r0x0_min=0.0,
            )
        return net

    sc_net = build_sc_net()
    _rows = []
    for _fault, _kind in [("3ph", "3ph"), ("1ph", "slg")]:
        _pp = {}
        for _case in ["max", "min"]:
            pp_sc.calc_sc(sc_net, fault=_fault, case=_case)
            _pp[_case] = sc_net.res_bus_sc["ikss_ka"].to_numpy().copy()
        _hand = np.array([abs(solve_fault(_kind, k, 0j, flat_voltage)["iabc"][0]) * I_BASE_KA for k in range(n_bus)])
        _rows.append(
            pl.DataFrame(
                {
                    "fault": [_fault] * n_bus,
                    "bus": course_case.buses["bus"],
                    "notebook (kA)": _hand,
                    "pandapower max (kA)": _pp["max"],
                    "max / notebook": _pp["max"] / _hand,
                    "pandapower min, c=1.0 (kA)": _pp["min"],
                    "min rel. diff": _pp["min"] / _hand - 1,
                }
            )
        )
    sc_compare = pl.concat(_rows)
    return (sc_compare,)


@app.cell(hide_code=True)
def _(gen_data, sc_compare):
    _c_err = float((sc_compare["max / notebook"] / 1.1 - 1).abs().max())
    _min_err = float(sc_compare["min rel. diff"].abs().max())
    _ok = _c_err < 1e-6 and _min_err < 1e-6
    # IEC 60909 power-station-unit factor K_S = c_max / (1 + |x''d - x_T| sin(phi_rG)), with rated voltages equal
    # to nominal and an assumed rated power factor of 0.85.
    _sin_phi = np.sqrt(1 - 0.85**2)
    _ks = 1.1 / (1 + (gen_data["xd_subtr_pu"] - gen_data["xt_gsu_pu"]).abs().to_numpy() * _sin_phi)
    mo.vstack(
        [
            sc_compare.with_columns(
                pl.col("notebook (kA)", "pandapower max (kA)", "pandapower min, c=1.0 (kA)").round(4),
                pl.col("max / notebook").round(6),
                pl.col("min rel. diff").map_elements(lambda v: f"{v:.1e}", return_dtype=pl.String),
            ),
            mo.callout(
                mo.md(
                    f"**{'Agreement' if _ok else 'Mismatch'}.** For both fault types at all five buses, pandapower's max-case "
                    f"current divided by $c = 1.1$ matches the notebook to a relative difference of {_c_err:.1e}, and the "
                    f"min case ($c = 1.0$, no temperature correction) matches to {_min_err:.1e}. The only difference "
                    "between the two methods on this network is the voltage factor."
                ),
                kind="success" if _ok else "danger",
            ),
            mo.md(
                f"Had the plants been entered as `gen` plus `trafo` elements instead, IEC 60909 would scale each "
                f"power-station unit's impedance by $K_S$. With an assumed rated power factor of 0.85 this gives "
                f"$K_S$ = {_ks[0]:.3f} (North Hydro) and {_ks[1]:.3f} (Valley Gas), so the comparison would also differ "
                "by those factors. Agreement to rounding on the max case therefore requires knowing which conventions "
                "the library applies, which is the general lesson when checking any commercial or open-source tool."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## H. Toward ECE480A9: sequence quantities as features for fault detection

    In ECE480A9, unsupervised learning is paired with fault and anomaly detection. Sequence components are
    natural features because each fault type leaves a distinct signature: a three-phase fault produces only
    positive-sequence current, a line-to-line fault adds an equal negative-sequence current and no zero
    sequence, and ground faults add zero sequence. Here a relay on line L12 at bus 1 records the sequence
    currents for 600 simulated faults (four types, random bus, random fault resistance 0 to 30 Ω). The feature
    plane is $|I_2|/|I_1|$ against $|I_0|/|I_1|$. The slider adds complex Gaussian measurement noise relative
    to $|I_1|$, and a k-means clustering with $k = 4$ (written below in numpy, no labels used) tries to recover
    the fault types. The dropdown applies a square-root transform to both features, which spreads out small
    ratios; compare the purity under each choice.
    """)
    return


@app.cell
def _(Z0_bus, Z_BASE_OHM, flat_voltage, gen_data, n_bus, seq1_branches, solve_fault, z0_source):
    # Simulated relay records, computed once. The relay sits on L12 (bus 1 to bus 2) at the bus 1 end.
    _rng = np.random.default_rng(480)
    _l12 = seq1_branches.filter(pl.col("line") == "L12").row(0, named=True)
    _z_l12 = np.array([3, 1, 1]) * (_l12["r"] + 1j * _l12["x"])  # zero, positive, negative
    _records, _types = [], []
    for _kind in ["3ph", "slg", "ll", "dlg"]:
        for _ in range(150):
            _res = solve_fault(_kind, int(_rng.integers(n_bus)), _rng.uniform(0, 30) / Z_BASE_OHM, flat_voltage)
            _v = _res["v012"]
            _records.append((_v[_l12["from_bus"]] - _v[_l12["to_bus"]]) / _z_l12)
            _types.append(_kind)
    relay_i012 = np.array(_records)
    relay_types = np.array(_types)
    relay_noise = (_rng.standard_normal(relay_i012.shape) + 1j * _rng.standard_normal(relay_i012.shape)) / np.sqrt(2)
    # Noise-free |I0|/|I1| at the relay for a bolted SLG fault at each bus (fault resistance does not change it).
    relay_slg_ratio = np.array(
        [
            abs(_i[0]) / abs(_i[1])
            for _i in (
                (_r["v012"][_l12["from_bus"]] - _r["v012"][_l12["to_bus"]]) / _z_l12
                for _r in (solve_fault("slg", _k, 0j, flat_voltage) for _k in range(n_bus))
            )
        ]
    )
    # Share of a bolted SLG fault's zero-sequence current supplied by the plant's own GSU neutral, for faults at
    # the plant buses: the GSU branch current is V0 / z0_source with V0 = -Z0_kk I0.
    relay_gsu_share = {
        int(b) - 1: float(abs(Z0_bus[b - 1, b - 1] / z)) for b, z in zip(gen_data["bus"], z0_source, strict=True)
    }
    return relay_gsu_share, relay_i012, relay_noise, relay_slg_ratio, relay_types


@app.cell
def _():
    def kmeans(points: np.ndarray, k: int, n_init: int = 10, n_iter: int = 100, seed: int = 0) -> np.ndarray:
        """Lloyd's k-means with k-means++ initialization, keeping the best of several restarts.

        Args:
            points: Array of shape (n, d).
            k: Number of clusters.
            n_init: Number of restarts; the run with the lowest within-cluster sum of squares is kept.
            n_iter: Maximum Lloyd iterations per restart.
            seed: Random seed for the initializations.

        Returns:
            Cluster label for each point.
        """
        rng = np.random.default_rng(seed)
        best_inertia, best_labels = np.inf, np.zeros(len(points), dtype=int)
        for _ in range(n_init):
            centers = [points[rng.integers(len(points))]]
            for _ in range(k - 1):
                d2 = np.min(((points[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
                centers.append(points[rng.choice(len(points), p=d2 / d2.sum())])
            centers = np.array(centers)
            for _ in range(n_iter):
                labels = np.argmin(((points[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
                new = np.array(
                    [points[labels == j].mean(axis=0) if np.any(labels == j) else centers[j] for j in range(k)]
                )
                if np.allclose(new, centers):
                    break
                centers = new
            inertia = float(((points - centers[labels]) ** 2).sum())
            if inertia < best_inertia:
                best_inertia, best_labels = inertia, labels
        return best_labels

    feature_noise = mo.ui.slider(0, 20, step=1, value=2, label="Measurement noise (% of |I1|)", show_value=True)
    feature_scale = mo.ui.dropdown(["linear", "square root"], value="linear", label="Feature scaling")
    return feature_noise, feature_scale, kmeans


@app.cell(hide_code=True)
def _(feature_noise, feature_scale, kmeans, relay_gsu_share, relay_i012, relay_noise, relay_slg_ratio, relay_types):
    def feature_view(noise_pct: float, scale: str) -> mo.Html:
        """Relay sequence-current features colored by true type and by k-means cluster.

        Args:
            noise_pct: Noise standard deviation in percent of |I1|.
            scale: 'linear' or 'square root' transform applied to both features.

        Returns:
            The rendered view.
        """
        i = relay_i012 + (noise_pct / 100) * np.abs(relay_i012[:, [1]]) * relay_noise
        feats = np.column_stack([np.abs(i[:, 2]) / np.abs(i[:, 1]), np.abs(i[:, 0]) / np.abs(i[:, 1])])
        if scale == "square root":
            feats = np.sqrt(feats)
        labels = kmeans(feats, 4)
        clusters = np.unique(labels)
        purity = sum(np.unique(relay_types[labels == j], return_counts=True)[1].max() for j in clusters) / len(labels)

        names = {"3ph": "three-phase", "slg": "single line-to-ground", "ll": "line-to-line", "dlg": "double line-to-ground"}
        fig = make_subplots(1, 2, subplot_titles=("Colored by true fault type", "Colored by k-means cluster (no labels)"),
                            shared_yaxes=True, horizontal_spacing=0.06)
        for c, (kind, name) in enumerate(names.items()):
            m = relay_types == kind
            fig.add_scatter(x=feats[m, 0], y=feats[m, 1], mode="markers", name=name,
                            marker=dict(color=PALETTE[c], size=6, opacity=0.7), row=1, col=1)
        for j in clusters:
            m = labels == j
            fig.add_scatter(x=feats[m, 0], y=feats[m, 1], mode="markers", name=f"cluster {j + 1}", showlegend=False,
                            marker=dict(color=PALETTE[4 + j % 3] if j < 3 else "#888888", size=6, opacity=0.7, symbol="diamond"),
                            row=1, col=2)
        suffix = " (sqrt)" if scale == "square root" else ""
        for col in (1, 2):
            fig.update_xaxes(title=f"|I2| / |I1| at relay{suffix}", row=1, col=col)
        fig.update_yaxes(title=f"|I0| / |I1| at relay{suffix}", row=1, col=1)
        fig.update_layout(margin=dict(t=50))

        composition = pl.DataFrame(
            {
                "cluster": [int(j) + 1 for j in clusters],
                "records": [int(np.sum(labels == j)) for j in clusters],
                "true types in cluster": [
                    ", ".join(f"{names[t]} {n}" for t, n in zip(*np.unique(relay_types[labels == j], return_counts=True), strict=True))
                    for j in clusters
                ],
            }
        )
        mixed = [j for j in clusters if len(np.unique(relay_types[labels == j])) > 1]
        low_slg = [k + 1 for k in np.flatnonzero(relay_slg_ratio < 0.5)]
        if mixed:
            j = max(mixed, key=lambda c: np.sum(labels == c))
            types_j, counts_j = np.unique(relay_types[labels == j], return_counts=True)
            mix_text = (
                f"Cluster {j + 1} mixes {', '.join(f'{n} {names[t]}' for t, n in zip(types_j, counts_j, strict=True))} records. "
            )
            if "slg" in types_j and low_slg:
                shares = [f"{100 * relay_gsu_share[b - 1]:.0f}% at bus {b}" for b in low_slg if b - 1 in relay_gsu_share]
                mix_text += (
                    f"Single line-to-ground faults at bus(es) {', '.join(map(str, low_slg))} give the relay "
                    f"$|I_0|/|I_1|$ of only {', '.join(f'{relay_slg_ratio[b - 1]:.2f}' for b in low_slg)}. "
                    + (
                        f"The plant's own step-up transformer neutral supplies {', '.join(shares)} of the zero-sequence "
                        "fault current, so little of it flows through L12. "
                        if shares
                        else ""
                    )
                )
            if "dlg" in types_j:
                mix_text += "Double line-to-ground faults with large resistance approach a line-to-line fault. "
            mix_text += "k-means assumes compact, round clusters, so it splits elongated clouds and merges nearby ones."
        else:
            mix_text = "Every cluster holds a single fault type."
        return mo.vstack(
            [
                mo.hstack([feature_noise, feature_scale], justify="start", gap=2),
                show_chart(fig, 420),
                stat_row(
                    [
                        (f"{100 * purity:.1f}%", "k-means cluster purity"),
                        (f"{len(mixed)}", "clusters with mixed types"),
                    ]
                ),
                composition,
                mo.md(
                    f"With {noise_pct}% noise and {scale} features, {100 * purity:.1f}% of records share a cluster with "
                    "that cluster's most common fault type. Three-phase faults sit at the origin and line-to-line faults at "
                    "$(1, 0)$, because the positive and negative networks are identical here. Ground faults spread "
                    "vertically: the ratio $|I_0|/|I_1|$ at the relay depends on where the fault is, since zero-sequence "
                    f"current divides through the network differently from positive sequence. {mix_text} Choosing the "
                    "features, their scaling and the clustering method is the modeling work that ECE480A9 addresses."
                ),
                terms(
                    r"**feature**: a number computed from measurements and fed to a learning method &ensp;|&ensp; "
                    r"**cluster purity**: share of points whose cluster's most common true label matches their own "
                    r"&ensp;|&ensp; **relay**: protective device measuring currents and voltages at one line end"
                ),
            ]
        )

    feature_view(feature_noise.value, feature_scale.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** Phase currents are $I_a = 10\angle 0°$ A, $I_b = 10\angle 180°$ A, $I_c = 0$. Find $|I_1|$,
    the magnitude of the positive-sequence current, in amperes.
    """)
    return


@app.cell
def _():
    ex1 = answer_box("|I1| (A)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _i012 = abc_to_012([10.0, polar(10.0, 180), 0.0])
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, abs(_i012[1]), unit="A", hint="I1 = (Ia + a Ib + a² Ic) / 3."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $I_1 = \tfrac13(I_a + aI_b + a^2I_c) = \tfrac{{10}}{{3}}(1 - a)$. Since $|1 - a| = \sqrt3$,
    $|I_1| = 10\sqrt3/3 = {abs(_i012[1]):.3f}$ A. Likewise $I_2 = \tfrac{{10}}{{3}}(1 - a^2)$ has the same magnitude
    and $I_0 = 0$ because the phasors sum to zero. Equal positive and negative sequence with no zero sequence is the
    signature of a line-to-line condition (here between phases a and b).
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
    **Exercise 2.** A transposed line has $Z_s = j0.60\ \Omega$/km and $Z_m = j0.20\ \Omega$/km. What is the ratio
    $|Z_0|/|Z_1|$?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("|Z0| / |Z1|")
    return (ex2,)


@app.cell(hide_code=True)
def _(A_mat, ex2):
    _Z = np.full((3, 3), 0.20j) + np.eye(3) * 0.40j
    _Z012 = np.linalg.inv(A_mat) @ _Z @ A_mat
    _ratio = abs(_Z012[0, 0]) / abs(_Z012[1, 1])
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _ratio, hint="Z0 = Zs + 2Zm, Z1 = Zs - Zm."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $Z_0 = Z_s + 2Z_m = j{_Z012[0, 0].imag:.2f}$ and $Z_1 = Z_s - Z_m = j{_Z012[1, 1].imag:.2f}$ Ω/km, so the ratio is
    {_ratio:.2f}. The code diagonalizes the 3 × 3 matrix with $\mathbf{{A}}$ to confirm.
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
    **Exercise 3.** Using the Thevenin impedances for bus 4 in the section E table, compute the bolted single
    line-to-ground fault current $|I_a|$ at bus 4, in kA. Take $V_f = 1.0$ pu and $Z_2 = Z_1$.
    """)
    return


@app.cell
def _():
    ex3 = answer_box("|Ia| at bus 4 (kA)")
    return (ex3,)


@app.cell(hide_code=True)
def _(I_BASE_KA, Z0_bus, Z1_bus, ex3):
    _z1, _z0 = Z1_bus[3, 3], Z0_bus[3, 3]
    _ia = 3 / abs(2 * _z1 + _z0)
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _ia * I_BASE_KA, unit="kA", hint="Ia = 3 Vf / (Z1 + Z2 + Z0), then multiply by the current base."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $Z_1 = {fmt_rect(_z1, 4)}$ and $Z_0 = {fmt_rect(_z0, 4)}$ pu. Then
    $|I_a| = 3/|2Z_1 + Z_0| = {_ia:.4f}$ pu. The current base is
    $I_b = S_b/(\sqrt3 V_b) = 100/(\sqrt3 \cdot 230) = {I_BASE_KA:.4f}$ kA, so $|I_a| = {_ia * I_BASE_KA:.3f}$ kA.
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
    **Exercise 4.** For a bolted fault at a bus where $Z_1 = Z_2$, what is the ratio of the line-to-line fault
    current magnitude to the three-phase fault current magnitude? Give a decimal.
    """)
    return


@app.cell
def _():
    ex4 = answer_box("|I_LL| / |I_3ph|")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4, flat_voltage, solve_fault):
    _ll = abs(solve_fault("ll", 1, 0j, flat_voltage)["iabc"][1])
    _3ph = abs(solve_fault("3ph", 1, 0j, flat_voltage)["iabc"][0])
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _ll / _3ph, hint="Ib = -j√3 I1 with I1 = Vf / (Z1 + Z2)."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $|I_b| = \sqrt3\,|V_f|/|2Z_1|$ and $|I_\text{{3ph}}| = |V_f|/|Z_1|$, so the ratio is $\sqrt3/2 = {np.sqrt(3) / 2:.4f}$.
    The calculator at bus 2 gives {_ll / _3ph:.4f}. A line-to-line fault is always smaller than a three-phase fault
    at the same bus when $Z_1 = Z_2$, which is why the three-phase and single line-to-ground cases set breaker ratings.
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
    **Exercise 5.** An unloaded generator has $X''_d = X_2 = 0.20$ pu and $X_0 = 0.05$ pu, with its neutral grounded
    through a reactance $X_n = 0.10$ pu. Find the magnitude of the bolted single line-to-ground fault current at its
    terminals, in pu.
    """)
    return


@app.cell
def _():
    ex5 = answer_box("|Ia| (pu)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5):
    _z1, _z2, _z0 = 0.20j, 0.20j, 0.05j + 3 * 0.10j
    _ia = abs(3 / (_z1 + _z2 + _z0))
    _ia_solid = abs(3 / (_z1 + _z2 + 0.05j))
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _ia, unit="pu", hint="The zero-sequence impedance includes 3Xn."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $Z_0 = j(0.05 + 3 \cdot 0.10) = j0.35$ pu, so $|I_a| = 3/(0.20 + 0.20 + 0.35) = {_ia:.3f}$ pu. With a solidly
    grounded neutral it would be $3/0.45 = {_ia_solid:.3f}$ pu, above the three-phase value of
    $1/0.20 = {1 / 0.20:.1f}$ pu. Neutral reactors are used to bring generator ground-fault current down to or below
    the three-phase level.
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
    **Exercise 6 (concept).** In the section E network, a single line-to-ground fault occurs on the 230 kV side of
    the North Hydro step-up transformer (bus 1). Does zero-sequence current flow in the generator's stator windings?
    What would change if the GSU's 230 kV neutral were left ungrounded?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                r"""
    No zero-sequence current reaches the generator. The GSU's delta winding on the generator side lets zero-sequence
    current circulate inside the delta, balancing the ampere-turns of the zero-sequence current in the grounded-wye
    230 kV winding, but none of it leaves the delta into the generator leads. The generator sees only the positive-
    and negative-sequence parts of the fault current.

    With the 230 kV neutral ungrounded, the transformer offers no zero-sequence path at all. The zero-sequence
    shunt at bus 1 in $\mathbf{Y}_0$ disappears, $Z_0$ at nearby buses rises, and the single line-to-ground current
    falls (to zero if no other grounded source existed). Healthy-phase voltages during ground faults rise toward
    $\sqrt3$ pu, which is why transmission systems are effectively grounded.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: single line-to-ground fault current

    Complete `my_slg_fault_current` below. It receives the Thevenin sequence impedances $Z_1, Z_2, Z_0$ at the
    faulted bus (complex, per unit), the fault impedance $Z_f$ (per unit), and the system base (line-to-line
    kV and three-phase MVA). Assume $V_f = 1.0$ pu. Return a tuple `(i_pu, i_amps)`: the magnitude of the
    faulted-phase current $|I_a|$ in per unit and in amperes.

    The check compares your function with the reference on every bus of the section E network, with
    $Z_f = 0$ and with $R_f = 20\ \Omega$, plus one hand-sized case.
    """)
    return


@app.cell
def _():
    def my_slg_fault_current(
        z1: complex, z2: complex, z0: complex, zf: complex, v_base_kv: float, s_base_mva: float
    ) -> tuple[float, float] | None:
        """Single line-to-ground fault current magnitude with Vf = 1.0 pu.

        Args:
            z1: Positive-sequence Thevenin impedance (pu).
            z2: Negative-sequence Thevenin impedance (pu).
            z0: Zero-sequence Thevenin impedance (pu).
            zf: Fault impedance (pu).
            v_base_kv: Line-to-line base voltage (kV).
            s_base_mva: Three-phase base power (MVA).

        Returns:
            (|Ia| in pu, |Ia| in A), or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: I1 = Vf / (Z1 + Z2 + Z0 + 3 Zf) and Ia = 3 I1. The current base is S_base / (sqrt(3) V_base).
        return None

    return (my_slg_fault_current,)


@app.cell(hide_code=True)
def _(S_BASE_MVA, V_BASE_KV, Z0_bus, Z1_bus, Z2_bus, Z_BASE_OHM, my_slg_fault_current, n_bus):
    def slg_reference(z1: complex, z2: complex, z0: complex, zf: complex, v_base_kv: float, s_base_mva: float) -> tuple[float, float]:
        """Reference single line-to-ground fault current magnitude with Vf = 1.0 pu.

        Args:
            z1: Positive-sequence Thevenin impedance (pu).
            z2: Negative-sequence Thevenin impedance (pu).
            z0: Zero-sequence Thevenin impedance (pu).
            zf: Fault impedance (pu).
            v_base_kv: Line-to-line base voltage (kV).
            s_base_mva: Three-phase base power (MVA).

        Returns:
            (|Ia| in pu, |Ia| in A).
        """
        i_pu = abs(3 / (z1 + z2 + z0 + 3 * zf))
        return i_pu, i_pu * s_base_mva * 1e6 / (np.sqrt(3) * v_base_kv * 1e3)

    checkpoint_cases = [
        (Z1_bus[k, k], Z2_bus[k, k], Z0_bus[k, k], zf, V_BASE_KV, S_BASE_MVA)
        for k in range(n_bus)
        for zf in (0j, 20.0 / Z_BASE_OHM)
    ] + [(0.15j, 0.15j, 0.25j, 0j, 138.0, 100.0)]
    _ref = np.array([slg_reference(*c) for c in checkpoint_cases])
    _answers = [my_slg_fault_current(*c) for c in checkpoint_cases]
    if any(a is None for a in _answers):
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_slg_fault_current` above."), kind="neutral")
    else:
        _yours = np.array(_answers, dtype=float)
        _err = float(np.max(np.abs(_yours / _ref - 1)))
        _out = mo.callout(
            mo.md(
                f"**Pass.** All {len(checkpoint_cases)} cases match the reference in pu and amperes (max relative difference {_err:.1e})."
                if _err < 1e-9
                else f"**Not yet.** Max relative difference is {_err:.3e}. Check the factor 3 on $I_1$ and on $Z_f$, and the current base."
            ),
            kind="success" if _err < 1e-9 else "danger",
        )
    _hand = slg_reference(*checkpoint_cases[-1])
    mo.vstack(
        [
            _out,
            mo.md(
                f"For the hand-sized case ($Z_1 = Z_2 = j0.15$, $Z_0 = j0.25$, $Z_f = 0$, 138 kV, 100 MVA) the reference gives "
                f"{_hand[0]:.4f} pu = {_hand[1]:.1f} A."
            ),
        ]
    )
    return (checkpoint_cases,)


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_slg_fault_current(z1, z2, z0, zf, v_base_kv, s_base_mva):
        i1 = 1.0 / (z1 + z2 + z0 + 3 * zf)          # series connection of the three networks
        i_pu = abs(3 * i1)                            # Ia = I0 + I1 + I2 = 3 I1
        i_base_a = s_base_mva * 1e6 / (np.sqrt(3) * v_base_kv * 1e3)
        return i_pu, i_pu * i_base_a
    ```
    Self-check: with $Z_0 = Z_1 = Z_2$ and $Z_f = 0$, the single line-to-ground current equals the three-phase
    current $1/|Z_1|$.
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
    | Schaum's Electric Power Systems (Nasar) | Symmetrical components and sequence networks; unsymmetrical faults (solved problems on SLG, LL, DLG) |
    | Schaum's Electric Circuits (Nahvi & Edminister) | Polyphase circuits: unbalanced loads, neutral current |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Symmetrical faults (Z-bus method); symmetrical components (sequence networks of lines, machines, transformers); unsymmetrical faults |
    | Mohan, *Electric Power Systems: A First Course* | Short-circuits and circuit breakers; symmetrical components |
    | IEC 60909-0 (for reference) | Equivalent voltage source method, voltage factor $c$, correction factors $K_G$, $K_T$, $K_S$ |

    **Next week:** Phase 3 begins with second-order linear ODEs and damping, the mathematics behind the swing
    equation and electromechanical oscillations.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'nasar',
                6,
                'Section 6.2 (symmetrical faults): 3 solved problems',
                'Fault calculator, three-phase faults',
            ),
            (
                'nasar',
                6,
                'Sections 6.3 to 6.5 (unsymmetrical faults, sequence power, sequence networks): 6 solved problems, at least one of each unsymmetrical fault type',
                'Sequence decomposition, fault calculator and checkpoint',
            ),
            (
                'nasar',
                7,
                'Sections 7.4 to 7.6 (bus impedance matrix, elements of Zbus, modifying Zbus): 3 solved problems',
                'Z-bus method',
            ),
            (
                'trig',
                15,
                'Section 15.9 (roots of complex numbers): 2 solved problems; the cube roots of 1 are 1, a and a²',
                'The a operator',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
