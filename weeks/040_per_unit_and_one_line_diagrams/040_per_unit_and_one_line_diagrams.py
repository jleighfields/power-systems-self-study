import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 4: Per-unit system and one-line diagrams")

with app.setup:
    import logging
    from dataclasses import replace

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots

    from powersys.cases import branches_pu, five_bus, to_pypsa
    from powersys.phasor import fmt_rect
    from powersys.plotting import PALETTE, network_diagram
    from powersys.powerflow import dc_power_flow, ptdf_matrix
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms

    logging.getLogger("pypsa").setLevel(logging.WARNING)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 4: Per-unit system and one-line diagrams

    **Phase 2, Power systems.** Time budget: 5 to 6 hours.

    A real network mixes 13.8 kV generator terminals, 230 kV and 500 kV transmission, and 69 kV
    subtransmission, joined by transformers. Solving it in volts, amperes and ohms means carrying every
    transformer ratio through every equation. The **per-unit system** removes that bookkeeping: pick one
    power base for the whole system and one voltage base per voltage zone, divide every quantity by its base,
    and the ideal transformers disappear from the circuit. This is the form in which power-flow, OPF and
    market models (including the B matrix behind shift factors) store the network.

    **How to use this notebook.** Read a section, move the controls until the figure matches your intuition,
    then do the exercises. Each exercise has an answer box that checks your number and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Bases: $S_\text{base}$, $V_\text{base}$, derived $Z_\text{base}$, $I_\text{base}$ | Every network model |
    | B | Changing base; physical answers do not depend on the base | Reading nameplates and data files |
    | C | Voltage zones, transformers in per unit, a radial one-line solved end to end | Transformer models (week 9) |
    | D | The course five-bus case: ohms vs. per unit, DC flows, PTDFs | DC and AC power flow (weeks 7 and 8) |
    | E | PyPSA's unit conventions and its internal 1 MVA base | Reading PyPSA and PyPSA-Eur models |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. Choosing bases

    A per-unit value is a physical value divided by a base value of the same dimension:

    $$x_\text{pu} = \frac{x_\text{physical}}{x_\text{base}} .$$

    Four quantities are involved (power, voltage, current, impedance) linked by two laws ($S = VI^*$ and
    $V = ZI$), so only **two bases can be chosen freely**. The convention in three-phase work is:

    - $S_\text{base}$: a **three-phase** power in MVA, the **same everywhere** in the system. Planning
      cases (PSS/E, PowerWorld, MATPOWER) conventionally use 100 MVA.
    - $V_\text{base}$: a **line-to-line** voltage in kV, chosen **per voltage zone**, normally the nominal
      voltage. Zones are separated by transformers, and the bases on the two sides of a transformer are in
      the ratio of its nominal voltages (section C).

    The other two bases follow:

    $$Z_\text{base} = \frac{V_\text{base}^2}{S_\text{base}} \ [\Omega], \qquad
    I_\text{base} = \frac{S_\text{base}}{\sqrt{3}\, V_\text{base}} \ [\text{kA}], \qquad
    Y_\text{base} = \frac{1}{Z_\text{base}} \ [\text{S}].$$

    With kV and MVA the units work out directly: $\text{kV}^2/\text{MVA} = \Omega$ and
    $\text{MVA}/\text{kV} = \text{kA}$.

    **Why bother.**

    1. **Comparable magnitudes.** Bus voltages sit near 1.0 whether the bus is 13.8 kV or 500 kV, so a value
       of 0.93 is a problem at any voltage level and you can read a solution at a glance.
    2. **Transformers vanish.** With bases linked by the turns ratio, an ideal transformer has a per-unit
       ratio of 1 and drops out; only its leakage impedance remains (section C).
    3. **Typical ranges.** Equipment impedances on their own ratings fall in narrow bands: transformer
       leakage reactance about 0.05 to 0.15 pu, generator subtransient reactance about 0.1 to 0.3 pu.
       A data-entry error by a factor of 100 is obvious.
    4. **No $\sqrt{3}$ bookkeeping.** In per unit the three-phase and per-phase calculations give the same
       numbers, shown next.
    """)
    return


@app.cell
def _():
    def base_quantities(s_base_mva: float, v_base_kv: float) -> dict[str, float]:
        """Derived bases from a three-phase power base and a line-to-line voltage base.

        Args:
            s_base_mva: Three-phase power base in MVA.
            v_base_kv: Line-to-line voltage base in kV.

        Returns:
            Mapping with z_base_ohm, i_base_ka and y_base_s.
        """
        z_base = v_base_kv**2 / s_base_mva
        return {
            "z_base_ohm": z_base,
            "i_base_ka": s_base_mva / (np.sqrt(3) * v_base_kv),
            "y_base_s": 1.0 / z_base,
        }

    return (base_quantities,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Three-phase and per-phase per unit agree

    A balanced load draws 150 MW and 50 Mvar at 225 kV line-to-line. Convert it to per unit twice: once with
    three-phase quantities ($S_{3\phi}$, $V_{LL}$, base 100 MVA and 230 kV), once with per-phase quantities
    ($S_{1\phi} = S_{3\phi}/3$, $V_{LN} = V_{LL}/\sqrt3$, base 100/3 MVA and $230/\sqrt3$ kV).
    """)
    return


@app.cell
def _():
    _s3, _vll = 150 + 50j, 225.0  # MVA, kV line to line
    _sb3, _vb_ll = 100.0, 230.0
    _i_ka = np.conj(_s3 / (np.sqrt(3) * _vll))  # line current, kA, voltage at angle 0
    # Three-phase bases.
    _zb3 = _vb_ll**2 / _sb3
    _ib3 = _sb3 / (np.sqrt(3) * _vb_ll)
    # Per-phase bases: one third of the power, line-to-neutral voltage.
    _sb1, _vb_ln = _sb3 / 3, _vb_ll / np.sqrt(3)
    _zb1 = _vb_ln**2 / _sb1
    _ib1 = _sb1 / _vb_ln
    _z_load = _vll**2 / np.conj(_s3)  # per-phase wye impedance that draws this power, ohm
    pl.DataFrame(
        {
            "quantity": ["Z_base (ohm)", "I_base (kA)", "S (pu)", "|V| (pu)", "|I| (pu)", "Z_load (pu)"],
            "three-phase bases": [
                f"{_zb3:.2f}",
                f"{_ib3:.4f}",
                fmt_rect(_s3 / _sb3, 4),
                f"{_vll / _vb_ll:.4f}",
                f"{abs(_i_ka) / _ib3:.4f}",
                fmt_rect(_z_load / _zb3, 4),
            ],
            "per-phase bases": [
                f"{_zb1:.2f}",
                f"{_ib1:.4f}",
                fmt_rect((_s3 / 3) / _sb1, 4),
                f"{(_vll / np.sqrt(3)) / _vb_ln:.4f}",
                f"{abs(_i_ka) / _ib1:.4f}",
                fmt_rect(_z_load / _zb1, 4),
            ],
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Every row matches. The factor of 3 in power and the $\sqrt3$ in voltage cancel in $Z_\text{base}$
    and $I_\text{base}$, so in per unit you never decide between line-to-line and line-to-neutral: a
    per-unit voltage is the same fraction of either. The only place the distinction comes back is when you convert
    a per-unit current back to amperes, which uses $I_\text{base} = S_\text{base}/(\sqrt3 V_\text{base})$.

    ## B. The base is arbitrary; the answer is not

    Choosing a different base rescales every per-unit number, but the physical results (amperes, MW,
    kV) recovered at the end are unchanged. The circuit below is fixed in physical units: a 235 kV source
    feeds a wye-connected load of $250 + j100\ \Omega$ per phase through a line of $5 + j49\ \Omega$.
    It is solved entirely in per unit on the bases you pick, then converted back. Move the sliders: the
    per-unit curves on the left slide around; the recovered current and power on the right do not move.
    """)
    return


@app.cell
def _():
    s_base_demo = mo.ui.slider(
        steps=[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000],
        value=100,
        label="S_base (MVA)",
        show_value=True,
    )
    v_base_demo = mo.ui.slider(200, 260, step=5, value=230, label="V_base (kV)", show_value=True)
    return s_base_demo, v_base_demo


@app.cell(hide_code=True)
def _(base_quantities, s_base_demo, v_base_demo):
    def solve_demo_in_pu(s_base: float, v_base: float) -> dict[str, float]:
        """Solve the fixed source, line and load circuit in per unit on the given bases.

        Args:
            s_base: Three-phase power base in MVA.
            v_base: Line-to-line voltage base in kV.

        Returns:
            Per-unit values and the physical current (A) and load power (MW) recovered from them.
        """
        bq = base_quantities(s_base, v_base)
        v_src = 235.0 / v_base
        z_line = (5 + 49j) / bq["z_base_ohm"]
        z_load = (250 + 100j) / bq["z_base_ohm"]
        i_pu = v_src / (z_line + z_load)
        p_pu = abs(i_pu) ** 2 * z_load.real
        return {
            "v_src": v_src,
            "z_line": abs(z_line),
            "z_load": abs(z_load),
            "i": abs(i_pu),
            "p": p_pu,
            "i_amp": abs(i_pu) * bq["i_base_ka"] * 1e3,
            "p_mw": p_pu * s_base,
        }

    def base_invariance_view(s_base: float, v_base: float) -> mo.Html:
        """Per-unit values against S_base, beside the physical answers recovered from them.

        Args:
            s_base: Selected power base in MVA.
            v_base: Selected voltage base in kV.

        Returns:
            The view.
        """
        sweep = np.logspace(0, 3, 61)
        rows = [solve_demo_in_pu(s, v_base) for s in sweep]
        now = solve_demo_in_pu(s_base, v_base)
        bq = base_quantities(s_base, v_base)

        fig = make_subplots(
            1, 2, subplot_titles=("Per-unit values (change with the base)", "Physical answer (does not)")
        )
        for key, label, color in [
            ("z_line", "|Z_line| (pu)", PALETTE[0]),
            ("z_load", "|Z_load| (pu)", PALETTE[2]),
            ("i", "|I| (pu)", PALETTE[1]),
            ("p", "P_load (pu)", PALETTE[3]),
        ]:
            fig.add_scatter(
                x=sweep, y=[r[key] for r in rows], name=label, line=dict(color=color, width=2.5),
                row=1, col=1,
            )
            fig.add_scatter(
                x=[s_base], y=[now[key]], mode="markers", marker=dict(color=color, size=11),
                showlegend=False, row=1, col=1,
            )
        fig.add_scatter(
            x=sweep, y=[r["i_amp"] for r in rows], name="|I| (A)", line=dict(color=PALETTE[1], dash="dot"),
            row=1, col=2,
        )
        fig.add_scatter(
            x=sweep, y=[r["p_mw"] for r in rows], name="P_load (MW)", line=dict(color=PALETTE[3], dash="dot"),
            row=1, col=2,
        )
        fig.add_vline(x=s_base, line=dict(color="gray", dash="dash"), row=1, col=2)
        fig.update_xaxes(type="log", title="S_base (MVA)")
        fig.update_yaxes(type="log", title="per unit", row=1, col=1)
        fig.update_yaxes(title="A or MW", rangemode="tozero", row=1, col=2)

        return mo.vstack(
            [
                mo.hstack([s_base_demo, v_base_demo], justify="start", gap=2),
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{bq['z_base_ohm']:.2f} Ω", "Z_base"),
                        (f"{bq['i_base_ka'] * 1e3:.1f} A", "I_base"),
                        (f"{now['z_line']:.4f}", "|Z_line| (pu)"),
                        (f"{now['i_amp']:.1f} A", "Line current"),
                        (f"{now['p_mw']:.1f} MW", "Load power"),
                    ]
                ),
                mo.md(
                    f"On {s_base} MVA and {v_base} kV, $Z_\\text{{base}}$ = {bq['z_base_ohm']:.2f} Ω, so the "
                    f"5 + j49 Ω line is {now['z_line']:.4f} pu in magnitude and the source is "
                    f"{now['v_src']:.4f} pu. The solution is |I| = {now['i']:.4f} pu, which times "
                    f"$I_\\text{{base}}$ = {bq['i_base_ka'] * 1e3:.1f} A gives {now['i_amp']:.1f} A, and "
                    f"P = {now['p']:.4f} pu times {s_base} MVA gives {now['p_mw']:.1f} MW. Doubling "
                    "$S_\\text{base}$ doubles every per-unit impedance and halves every per-unit current and "
                    "power; the products with the bases stay put."
                ),
                terms(
                    r"$S_\text{base}$: three-phase MVA, one value per system &ensp;|&ensp; $V_\text{base}$: "
                    r"line-to-line kV, one value per voltage zone &ensp;|&ensp; "
                    r"$Z_\text{base} = V_\text{base}^2/S_\text{base}$ &ensp;|&ensp; "
                    r"$I_\text{base} = S_\text{base}/(\sqrt3 V_\text{base})$"
                ),
            ]
        )

    base_invariance_view(s_base_demo.value, v_base_demo.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The base-change formula

    Nameplates give impedances in per unit **on the equipment's own rating**: a 50 MVA transformer's
    10% reactance means 0.10 pu on 50 MVA and its rated voltage. To use it in a system model, convert to the
    system base. The ohmic value is the invariant: $Z_\Omega = Z_\text{pu,old}\, V_\text{old}^2/S_\text{old}
    = Z_\text{pu,new}\, V_\text{new}^2/S_\text{new}$, so

    $$Z_\text{pu,new} = Z_\text{pu,old}\left(\frac{V_\text{old}}{V_\text{new}}\right)^2
    \left(\frac{S_\text{new}}{S_\text{old}}\right).$$

    A larger system base makes equipment impedances larger in per unit; a smaller voltage base makes them
    larger too. Both voltages must be measured on the **same side** of any transformer.
    """)
    return


@app.cell
def _():
    def change_base(
        z_pu_old: complex, s_old_mva: float, v_old_kv: float, s_new_mva: float, v_new_kv: float
    ) -> complex:
        """Convert a per-unit impedance from one base to another.

        Args:
            z_pu_old: Impedance in per unit on the old base.
            s_old_mva: Old three-phase power base in MVA.
            v_old_kv: Old line-to-line voltage base in kV.
            s_new_mva: New three-phase power base in MVA.
            v_new_kv: New line-to-line voltage base in kV, on the same side of any transformer.

        Returns:
            The impedance in per unit on the new base.
        """
        return z_pu_old * (v_old_kv / v_new_kv) ** 2 * (s_new_mva / s_old_mva)

    # A 13.2/132 kV, 50 MVA transformer with 10% reactance, moved to a 100 MVA, 138 kV system base.
    _x_new = change_base(0.10j, 50.0, 132.0, 100.0, 138.0)
    mo.md(
        f"Worked example: a 50 MVA, 13.2/132 kV transformer with $x = 0.10$ pu on its rating, placed in a "
        f"zone whose base is 138 kV on a 100 MVA system, has $x = 0.10 \\times (132/138)^2 \\times (100/50) = "
        f"{_x_new.imag:.4f}$ pu on the system base. In ohms on the 132 kV side it is "
        f"{0.10 * 132**2 / 50:.2f} Ω either way you compute it."
    )
    return (change_base,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## C. Voltage zones and a one-line diagram

    A **one-line diagram** draws a balanced three-phase system as a single line per circuit: buses as
    bars, generators as circles, transformers as two linked coils, loads as arrows. Each transformer
    separates two **voltage zones**. Pick $V_\text{base}$ in one zone, then carry it across each
    transformer by the ratio of the transformer's nominal voltages:

    $$V_\text{base,LV} = V_\text{base,HV} \cdot \frac{V_\text{rated,LV}}{V_\text{rated,HV}} .$$

    With bases linked this way, the ideal part of the transformer has a per-unit ratio of 1. Its leakage
    impedance has the same per-unit value seen from either side (the ohms differ by the turns ratio
    squared, but so do the two $Z_\text{base}$ values), so the transformer becomes a single series
    impedance. When a transformer's nameplate ratio does not match the ratio of the zone bases, a per-unit
    ratio different from 1 remains: that is an **off-nominal tap**, the subject of week 9.

    The system below has three zones: a 13.8 kV generator, a 13.8/230 kV step-up transformer, a 100 km
    230 kV line, a 230/69 kV step-down transformer and a load held at 69 kV. Nameplate impedances are on
    each transformer's own rating. Change the load and the system base; the diagram, the voltage profile and
    the table update. Line shunt charging is ignored here (it is small for 100 km at 230 kV; week 6 adds it).
    """)
    return


@app.cell
def _():
    radial_system = {
        "gen_kv": 13.8,
        "t1": {"mva": 150.0, "lv_kv": 13.8, "hv_kv": 230.0, "x_pu": 0.10},
        "line": {"kv": 230.0, "km": 100.0, "r_ohm_per_km": 0.05, "x_ohm_per_km": 0.49},
        "t2": {"mva": 100.0, "hv_kv": 230.0, "lv_kv": 69.0, "x_pu": 0.08},
        "load_kv": 69.0,
    }
    return (radial_system,)


@app.cell
def _():
    radial_load_mw = mo.ui.slider(10, 150, step=5, value=60, label="Load P (MW)", show_value=True)
    radial_pf = mo.ui.slider(0.70, 1.00, step=0.01, value=0.95, label="Load power factor (lagging)", show_value=True)
    radial_sbase = mo.ui.dropdown(["10", "100", "1000"], value="100", label="System S_base (MVA)")
    return radial_load_mw, radial_pf, radial_sbase


@app.cell(hide_code=True)
def _(base_quantities, change_base, radial_load_mw, radial_pf, radial_sbase, radial_system):
    def solve_radial(sys: dict, p_mw: float, pf: float, s_base: float) -> dict:
        """Solve the three-zone radial system in per unit, given the load at its rated voltage.

        Args:
            sys: Radial system data (see the radial_system cell).
            p_mw: Load real power in MW.
            pf: Lagging load power factor.
            s_base: System power base in MVA.

        Returns:
            Zone bases, per-unit impedances on the system base, bus voltages (pu) and currents.
        """
        vb2 = sys["line"]["kv"]
        vb1 = vb2 * sys["t1"]["lv_kv"] / sys["t1"]["hv_kv"]
        vb3 = vb2 * sys["t2"]["lv_kv"] / sys["t2"]["hv_kv"]
        x_t1 = change_base(1j * sys["t1"]["x_pu"], sys["t1"]["mva"], sys["t1"]["hv_kv"], s_base, vb2)
        x_t2 = change_base(1j * sys["t2"]["x_pu"], sys["t2"]["mva"], sys["t2"]["hv_kv"], s_base, vb2)
        z_ohm = sys["line"]["km"] * (sys["line"]["r_ohm_per_km"] + 1j * sys["line"]["x_ohm_per_km"])
        z_line = z_ohm / base_quantities(s_base, vb2)["z_base_ohm"]
        v_load = sys["load_kv"] / vb3 + 0j
        s_load = p_mw * (1 + 1j * np.tan(np.arccos(pf))) / s_base
        i_pu = np.conj(s_load / v_load)
        v_bus3 = v_load + i_pu * x_t2  # 230 kV side of T2
        v_bus2 = v_bus3 + i_pu * z_line  # 230 kV side of T1
        v_gen = v_bus2 + i_pu * x_t1  # generator terminal
        return {
            "vb": (vb1, vb2, vb3),
            "z": (x_t1, z_line, x_t2),
            "v": (v_gen, v_bus2, v_bus3, v_load),
            "i_pu": i_pu,
            "s_load": s_load,
            "i_amp": [abs(i_pu) * base_quantities(s_base, vb)["i_base_ka"] * 1e3 for vb in (vb1, vb2, vb3)],
        }

    def one_line_figure(sys: dict, sol: dict, s_base: float) -> go.Figure:
        """Draw the radial one-line diagram with its voltage zones shaded.

        Args:
            sys: Radial system data.
            sol: Output of solve_radial.
            s_base: System power base in MVA.

        Returns:
            The figure.
        """
        fig = go.Figure()
        zones = [(-0.6, 2.0, "Zone 1: generator", PALETTE[4]), (2.0, 7.0, "Zone 2: transmission", PALETTE[0]),
                 (7.0, 9.8, "Zone 3: load", PALETTE[2])]
        for (x0, x1, name, color), vb in zip(zones, sol["vb"], strict=True):
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=-1.4, y1=1.6, fillcolor=color, opacity=0.10, line_width=0)
            fig.add_annotation(x=(x0 + x1) / 2, y=1.45, text=f"<b>{name}</b><br>V_base = {vb:.1f} kV",
                               showarrow=False, font=dict(size=12))
        # Main conductor path.
        fig.add_scatter(x=[0.35, 1.75], y=[0, 0], mode="lines", line=dict(color="#333", width=3), showlegend=False)
        fig.add_scatter(x=[2.25, 6.75], y=[0, 0], mode="lines", line=dict(color="#333", width=3), showlegend=False)
        fig.add_scatter(x=[7.25, 8.8], y=[0, 0], mode="lines", line=dict(color="#333", width=3), showlegend=False)
        # Generator and transformer coils as circles.
        t = np.linspace(0, 2 * np.pi, 80)
        for cx, rad in [(0.0, 0.35), (1.87, 0.13), (2.13, 0.13), (6.87, 0.13), (7.13, 0.13)]:
            fig.add_scatter(x=cx + rad * np.cos(t), y=rad * np.sin(t), mode="lines",
                            line=dict(color="#333", width=2.5), showlegend=False, hoverinfo="skip")
        fig.add_annotation(x=0, y=0, text="<b>G</b>", showarrow=False, font=dict(size=16))
        # Buses as vertical bars with voltages.
        names = ["Gen terminal", "HV of T1", "HV of T2", "Load bus"]
        for xb, name, v, vb in zip([1.0, 3.0, 6.0, 8.0], names, sol["v"],
                                    [sol["vb"][0], sol["vb"][1], sol["vb"][1], sol["vb"][2]], strict=True):
            fig.add_scatter(x=[xb, xb], y=[-0.45, 0.45], mode="lines", line=dict(color="black", width=7),
                            showlegend=False, hovertemplate=f"{name}<extra></extra>")
            fig.add_annotation(x=xb, y=-0.75, text=f"{name}<br>{abs(v):.4f} pu<br>{abs(v) * vb:.2f} kV",
                               showarrow=False, font=dict(size=11))
        # Load arrow.
        fig.add_annotation(x=9.1, y=-0.5, ax=8.8, ay=0, xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=2, arrowwidth=3, arrowcolor="#333")
        fig.add_annotation(x=9.3, y=-0.75, text=f"{sol['s_load'].real * s_base:.0f} MW<br>"
                           f"{sol['s_load'].imag * s_base:.0f} Mvar", showarrow=False, font=dict(size=11))
        labels = [
            (2.0, f"T1 {sys['t1']['mva']:.0f} MVA<br>{sys['t1']['lv_kv']}/{sys['t1']['hv_kv']:.0f} kV<br>"
                  f"x = {sol['z'][0].imag:.4f} pu"),
            (4.5, f"Line {sys['line']['km']:.0f} km<br>z = {fmt_rect(sol['z'][1], 4)} pu"),
            (7.0, f"T2 {sys['t2']['mva']:.0f} MVA<br>{sys['t2']['hv_kv']:.0f}/{sys['t2']['lv_kv']:.0f} kV<br>"
                  f"x = {sol['z'][2].imag:.4f} pu"),
        ]
        for xl, text in labels:
            fig.add_annotation(x=xl, y=0.62, text=text, showarrow=False, font=dict(size=11),
                               bgcolor="rgba(255,255,255,0.8)")
        fig.update_xaxes(visible=False, range=[-0.7, 9.9])
        fig.update_yaxes(visible=False, range=[-1.45, 1.75])
        return fig

    def radial_view(p_mw: float, pf: float, s_base: float) -> mo.Html:
        """One-line diagram, voltage profile and element table for the radial system.

        Args:
            p_mw: Load real power in MW.
            pf: Lagging load power factor.
            s_base: System power base in MVA.

        Returns:
            The view.
        """
        sys = radial_system
        sol = solve_radial(sys, p_mw, pf, s_base)
        vm = [abs(v) for v in sol["v"]]
        prof = go.Figure(
            go.Bar(x=["Gen terminal", "HV of T1", "HV of T2", "Load bus"], y=vm, marker_color=PALETTE[0],
                   text=[f"{v:.4f}" for v in vm], textposition="outside")
        )
        prof.add_hrect(y0=0.95, y1=1.05, fillcolor=PALETTE[2], opacity=0.08, line_width=0,
                       annotation_text="±5% band", annotation_position="top left")
        prof.update_yaxes(title="|V| (pu)", range=[0.9, max(1.15, max(vm) + 0.03)])
        prof.update_layout(title="Voltage magnitude along the path", margin=dict(t=50))

        table = pl.DataFrame(
            {
                "element": ["T1", "Line", "T2"],
                "nameplate / data": [
                    f"x = {sys['t1']['x_pu']} pu on {sys['t1']['mva']:.0f} MVA",
                    f"{sys['line']['r_ohm_per_km']} + j{sys['line']['x_ohm_per_km']} Ω/km × {sys['line']['km']:.0f} km",
                    f"x = {sys['t2']['x_pu']} pu on {sys['t2']['mva']:.0f} MVA",
                ],
                f"pu on {s_base:.0f} MVA": [fmt_rect(z, 4) for z in sol["z"]],
            }
        )
        v_gen_kv = abs(sol["v"][0]) * sol["vb"][0]
        drop = abs(sol["v"][0]) - abs(sol["v"][3])
        # Split the approximate drop (R P + X Q) / V into its real-power and reactive-power parts.
        z_tot = sum(sol["z"])
        rp = z_tot.real * sol["s_load"].real
        xq = z_tot.imag * sol["s_load"].imag
        limit_note = (
            f" That is above the usual 1.05 pu limit for a generator terminal; in practice a tap changer on T2 "
            f"would boost the load-side voltage, or a capacitor bank at the load bus would supply part of the "
            f"{sol['s_load'].imag * s_base:.0f} Mvar locally."
            if abs(sol["v"][0]) > 1.05
            else ""
        )
        return mo.vstack(
            [
                mo.hstack([radial_load_mw, radial_pf, radial_sbase], justify="start", wrap=True),
                show_chart(one_line_figure(sys, sol, s_base), 360),
                mo.hstack([show_chart(prof, 320), mo.vstack([mo.md("**Impedances on the system base**"), table])],
                          widths=[0.45, 0.55]),
                stat_row(
                    [
                        (f"{abs(sol['i_pu']):.4f}", "|I| (pu, same in all zones)"),
                        (f"{sol['i_amp'][2]:.0f} A", "Load current (69 kV)"),
                        (f"{sol['i_amp'][1]:.0f} A", "Line current (230 kV)"),
                        (f"{sol['i_amp'][0]:.0f} A", "Generator current (13.8 kV)"),
                        (f"{v_gen_kv:.2f} kV", "Generator terminal"),
                    ]
                ),
                mo.md(
                    f"The load draws {abs(sol['i_pu']):.4f} pu of current, and that single per-unit number "
                    f"is the current in every zone. It becomes {sol['i_amp'][2]:.0f} A at 69 kV, "
                    f"{sol['i_amp'][1]:.0f} A on the 230 kV line and {sol['i_amp'][0]:.0f} A at the "
                    f"generator, because $I_\\text{{base}}$ differs by zone. To hold the load at 69 kV the "
                    f"generator must run at {abs(sol['v'][0]):.4f} pu ({v_gen_kv:.2f} kV), a rise of "
                    f"{100 * drop:.1f}% over the path.{limit_note} The approximation "
                    f"$\\Delta V \\approx (RP + XQ)/V$ attributes {100 * xq / (rp + xq):.0f}% of the drop to "
                    "reactive power flowing through the transformer and line reactances; raise the power factor "
                    "toward 1 and watch it shrink. Change $S_\\text{base}$: the per-unit impedances in the table "
                    "change, the amperes and kV do not."
                ),
                terms(
                    r"**one-line diagram**: single-line drawing of a balanced three-phase network &ensp;|&ensp; "
                    r"**voltage zone**: part of the network between transformers, with one $V_\text{base}$ "
                    r"&ensp;|&ensp; **nameplate impedance**: per unit on the equipment's own MVA and kV rating"
                ),
            ]
        )

    radial_view(radial_load_mw.value, radial_pf.value, float(radial_sbase.value))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Why the current is the same per-unit number in every zone.** Across an ideal transformer the
    currents are in the inverse ratio of the voltages: $I_\text{LV}/I_\text{HV} = V_\text{HV}/V_\text{LV}$.
    The current bases $S_\text{base}/(\sqrt3 V_\text{base})$ are in that same inverse ratio, so the
    per-unit current passes through unchanged, exactly like the per-unit voltage. This is what "the
    transformer vanishes" means in practice.

    ## D. The course five-bus case in per unit

    The five-bus 230 kV system from `powersys.cases.five_bus()` is stored in physical units: line lengths,
    $r$ and $x$ in Ω/km, capacitance in nF/km. `branches_pu` converts it to the per-unit branch table
    that the Y-bus and DC power-flow code expect, using $r_\text{pu} = r_\Omega/Z_\text{base}$,
    $x_\text{pu} = x_\Omega/Z_\text{base}$ and $b_\text{pu} = \omega C \ell \cdot Z_\text{base}$ (shunt
    susceptance is an admittance, so it multiplies by $Z_\text{base}$).

    Change the system base. The per-unit table changes; the DC power flow in MW, the bus angles and the
    PTDF matrix do not. Angles are physical (radians are dimensionless), and a PTDF is a ratio of MW to MW.
    """)
    return


@app.cell
def _():
    course_case = five_bus()
    return (course_case,)


@app.cell
def _():
    fb_sbase = mo.ui.dropdown(["1", "10", "100", "1000"], value="100", label="System S_base (MVA)")
    return (fb_sbase,)


@app.cell(hide_code=True)
def _(course_case, fb_sbase):
    def dc_solution(case, s_base: float) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Per-unit branch table, DC angles, DC flows (MW) and PTDFs on a chosen system base.

        Args:
            case: The course case in physical units.
            s_base: System power base in MVA.

        Returns:
            (branch table, bus angles in degrees, branch flows in MW, PTDF matrix).
        """
        case_b = replace(case, base_mva=s_base)
        br = branches_pu(case_b)
        p_inj = (case.buses["pg_mw"] - case.buses["pd_mw"]).to_numpy() / s_base
        theta, flow_pu = dc_power_flow(case.n_bus, br, p_inj, slack=0)
        return br, np.rad2deg(theta), flow_pu * s_base, ptdf_matrix(case.n_bus, br, slack=0)

    def five_bus_pu_view(s_base: float) -> mo.Html:
        """Five-bus line data in ohms and per unit, with base-independent DC results.

        Args:
            s_base: System power base in MVA.

        Returns:
            The view.
        """
        case = course_case
        br, theta_deg, flow_mw, ptdf = dc_solution(case, s_base)
        _, theta_ref, flow_ref, ptdf_ref = dc_solution(case, 100.0)
        z_base = 230.0**2 / s_base
        L = case.lines
        table = pl.DataFrame(
            {
                "line": L["line"],
                "km": L["length_km"],
                "r (Ω)": (L["r_ohm_per_km"] * L["length_km"]).round(2),
                "x (Ω)": (L["x_ohm_per_km"] * L["length_km"]).round(2),
                "b (µS)": (2 * np.pi * 60 * L["c_nf_per_km"] * L["length_km"] * 1e-3).round(1),
                "r (pu)": br["r"],
                "x (pu)": br["x"],
                "b (pu)": br["b"],
                "DC flow (MW)": np.round(flow_mw, 2),
            }
        )
        ratings = np.sqrt(3) * 230.0 * L["max_i_ka"].to_numpy()
        fig = network_diagram(case.buses, L, flows_mw=flow_mw, ratings_mw=ratings, bus_values=theta_deg,
                              bus_value_label="θ = ", title="DC power flow (angles in degrees)", height=420)
        return mo.vstack(
            [
                fb_sbase,
                mo.hstack([show_chart(fig, 420), table], widths=[0.45, 0.55]),
                stat_row(
                    [
                        (f"{z_base:.1f} Ω", "Z_base at 230 kV"),
                        (f"{br['x'][0]:.5f}", "x of L12 (pu)"),
                        (f"{flow_mw[0]:.2f} MW", "DC flow on L12"),
                        (f"{np.max(np.abs(flow_mw - flow_ref)):.1e} MW", "Max flow change vs. 100 MVA"),
                        (f"{np.max(np.abs(ptdf - ptdf_ref)):.1e}", "Max PTDF change vs. 100 MVA"),
                    ]
                ),
                mo.md(
                    f"On {s_base:.0f} MVA, $Z_\\text{{base}}$ = {z_base:.1f} Ω, so L12's "
                    f"{L['x_ohm_per_km'][0] * L['length_km'][0]:.1f} Ω of reactance is {br['x'][0]:.5f} pu and its "
                    f"shunt susceptance is {br['b'][0]:.5f} pu. The injections are divided by the same "
                    f"{s_base:.0f} MVA, so $\\theta = \\mathbf{{B}}^{{-1}}\\mathbf{{P}}$ is unchanged: L12 carries "
                    f"{flow_mw[0]:.2f} MW on any base, and the largest PTDF difference from the 100 MVA result is "
                    f"{np.max(np.abs(ptdf - ptdf_ref)):.1e} (round-off)."
                ),
                terms(
                    r"$b_\text{pu} = b_\text{S}\, Z_\text{base}$: admittances multiply by $Z_\text{base}$, "
                    r"impedances divide &ensp;|&ensp; **DC power flow**: $\mathbf{P} = \mathbf{B}\boldsymbol\theta$ "
                    r"with $B_{km} = -1/x_{km}$ &ensp;|&ensp; **PTDF**: MW change on a line per MW injected at a "
                    r"bus and withdrawn at the slack"
                ),
            ]
        )

    five_bus_pu_view(float(fb_sbase.value))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Market connection: the 100 MVA base and shift factors

    Planning and market network models (PSS/E and PowerWorld cases, MATPOWER files, and the market models
    built from them) conventionally store branch impedances in per unit on a **100 MVA** system base. In a DC OPF the line
    "susceptance" you see in a data file is $1/x_\text{pu}$ on that base, and the flow equation
    $P_{ij} = (\theta_i - \theta_j)/x_{ij}$ gives per-unit flow, multiplied by 100 to get MW. The base
    cancels in a shift factor: a PTDF is the MW change on a line per MW injected, a dimensionless ratio,
    so you can compute PTDFs on any base, or with reactances in ohms on a single-voltage network, and get
    the same matrix. Mixed-voltage networks are different: there the per-unit conversion (or the
    equivalent referral of ohms to one voltage) is what makes a 115 kV line and a 500 kV line comparable,
    and leaving it out is a units error, not a choice of base.

    ## E. PyPSA's unit conventions

    PyPSA stores inputs in the units engineers usually have at hand:

    | Component | `r`, `x` | `g`, `b` | Converted internally to |
    |:---|:---|:---|:---|
    | `Line` | ohms (total for the line) | siemens (total) | $x_\text{pu} = x/v_\text{nom}^2$, $b_\text{pu} = b\,v_\text{nom}^2$ |
    | `Transformer` | per unit on its own `s_nom` | per unit on `s_nom` | $x_\text{pu} = x/s_\text{nom}$, $b_\text{pu} = b\,s_\text{nom}$ |

    The internal formulas are base changes to a **1 MVA** system base: $Z_\text{base} = v_\text{nom}^2/1$
    for lines, and moving a transformer impedance from $s_\text{nom}$ to 1 MVA divides by $s_\text{nom}$.
    PyPSA works in MW, so with a 1 MVA base a per-unit power equals a power in MW. The cell below
    builds the five-bus case in PyPSA, adds a 230/115 kV transformer with $x = 0.12$ pu on 200 MVA, lets
    PyPSA compute its per-unit values (`calculate_dependent_values`), and compares them with the course
    conversion on 100 MVA. It then runs PyPSA's linear power flow (`lpf`) and compares the line flows
    with the DC solution from section D.
    """)
    return


@app.cell
def _(course_case):
    pypsa_net = to_pypsa(course_case)
    pypsa_net.add("Bus", "6", v_nom=115.0)
    pypsa_net.add("Transformer", "T26", bus0="2", bus1="6", r=0.004, x=0.12, s_nom=200.0)
    pypsa_net.calculate_dependent_values()
    pypsa_net.lpf()
    return (pypsa_net,)


@app.cell
def _(course_case, pypsa_net):
    _lines = pl.from_pandas(pypsa_net.lines[["r", "x", "b", "x_pu", "b_pu"]].reset_index())
    _br = branches_pu(course_case)
    _p_inj = (course_case.buses["pg_mw"] - course_case.buses["pd_mw"]).to_numpy() / course_case.base_mva
    _, _flow_pu = dc_power_flow(course_case.n_bus, _br, _p_inj, slack=0)
    _p0 = pypsa_net.lines_t.p0.iloc[0].to_numpy()
    pypsa_line_check = _lines.with_columns(
        (pl.col("x_pu") * course_case.base_mva).alias("x_pu × 100"),
        pl.Series("course x (pu, 100 MVA)", _br["x"].to_numpy()),
        (pl.col("b_pu") / course_case.base_mva).alias("b_pu / 100"),
        pl.Series("course b (pu, 100 MVA)", _br["b"].to_numpy()),
        pl.Series("PyPSA lpf flow (MW)", _p0),
        pl.Series("course DC flow (MW)", _flow_pu * course_case.base_mva),
    )
    _tr = pl.from_pandas(pypsa_net.transformers[["s_nom", "x", "x_pu"]].reset_index()).with_columns(
        (pl.col("x_pu") * course_case.base_mva).alias("x_pu × 100 (pu on 100 MVA)")
    )
    _x_err = float((pypsa_line_check["x_pu × 100"] - pypsa_line_check["course x (pu, 100 MVA)"]).abs().max())
    _f_err = float((pypsa_line_check["PyPSA lpf flow (MW)"] - pypsa_line_check["course DC flow (MW)"]).abs().max())
    mo.vstack(
        [
            mo.md("**Lines**: PyPSA input in ohms and siemens, its 1 MVA per-unit values, and the course values."),
            pypsa_line_check,
            mo.md("**Transformer**: input in per unit on `s_nom`, converted to 1 MVA and to 100 MVA."),
            _tr,
            mo.callout(
                mo.md(
                    f"Largest difference in line $x$ (pu on 100 MVA): {_x_err:.1e}. Largest difference between "
                    f"PyPSA `lpf` and the course DC flows: {_f_err:.1e} MW. The transformer's "
                    f"{_tr['x'][0]} pu on {_tr['s_nom'][0]:.0f} MVA is {_tr['x_pu'][0]:.5f} pu on 1 MVA and "
                    f"{_tr['x_pu × 100 (pu on 100 MVA)'][0]:.3f} pu on 100 MVA."
                ),
                kind="success" if max(_x_err, _f_err) < 1e-6 else "danger",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Two practical consequences for PyPSA users:

    - A transformer's `x` is **not** in ohms. Entering an ohmic value there (or a percent value such as 12
      instead of 0.12) inflates the impedance by orders of magnitude, and the flows reroute around the
      transformer without any error message.
    - A line's per-unit reactance depends on the `v_nom` of its `bus0`. When PyPSA-Eur moves lines to a
      different nominal voltage, the ohmic `x` has to be referred to the new voltage, otherwise the per-unit
      value changes. Week 6 works through that referral and the clustering formulas.

    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** What is $Z_\text{base}$, in ohms, for a 345 kV zone on a 100 MVA system base?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("Z_base (Ω)")
    return (ex1,)


@app.cell(hide_code=True)
def _(base_quantities, ex1):
    _zb = base_quantities(100.0, 345.0)["z_base_ohm"]
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _zb, unit="Ω", hint="Z_base = kV² / MVA."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $Z_\text{{base}} = 345^2/100 = {_zb:.2f}\ \Omega$. A 345 kV line with 0.37 Ω/km of reactance therefore
    has about $0.37/{_zb:.0f} = {0.37 / _zb:.2e}$ pu per km on 100 MVA.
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
    **Exercise 2.** A 69 kV bus on a 100 MVA base carries a current of 0.75 pu. How many amperes is that?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("Current (A)")
    return (ex2,)


@app.cell(hide_code=True)
def _(base_quantities, ex2):
    _ib = base_quantities(100.0, 69.0)["i_base_ka"] * 1e3
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, 0.75 * _ib, unit="A", hint="I_base = MVA / (√3 kV), in kA."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $I_\text{{base}} = 100/(\sqrt3 \cdot 69) = {_ib / 1e3:.4f}$ kA $= {_ib:.1f}$ A, so
    $0.75 \times {_ib:.1f} = {0.75 * _ib:.1f}$ A.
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
    **Exercise 3.** A generator's nameplate gives subtransient reactance $x'' = 0.18$ pu on 25 MVA,
    13.2 kV. The generator sits in a zone whose base is 13.8 kV, on a 100 MVA system. What is $x''$ in
    per unit on the system base?
    """)
    return


@app.cell
def _():
    ex3 = answer_box("x'' (pu, system base)")
    return (ex3,)


@app.cell(hide_code=True)
def _(change_base, ex3):
    _x = change_base(0.18j, 25.0, 13.2, 100.0, 13.8).imag
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _x, unit="pu", hint="Multiply by (V_old/V_new)² and by S_new/S_old."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $x'' = 0.18 \times (13.2/13.8)^2 \times (100/25) = 0.18 \times {(13.2 / 13.8) ** 2:.4f} \times 4 = {_x:.4f}$ pu.
    The larger system base raises the value by 4; the higher voltage base lowers it by
    ${(13.2 / 13.8) ** 2:.4f}$.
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
    **Exercise 4.** A 138/13.8 kV, 50 MVA transformer has $x = 0.10$ pu on its rating. What is its leakage
    reactance in ohms **referred to the 13.8 kV side**? (Then compute it on the 138 kV side and compare the
    ratio with the turns ratio.)
    """)
    return


@app.cell
def _():
    ex4 = answer_box("X on 13.8 kV side (Ω)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4):
    _x_lv = 0.10 * 13.8**2 / 50
    _x_hv = 0.10 * 138**2 / 50
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _x_lv, unit="Ω", hint="X_Ω = x_pu × Z_base, with Z_base on the side you want."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    On the 13.8 kV side, $Z_\text{{base}} = 13.8^2/50 = {13.8**2 / 50:.4f}\ \Omega$, so
    $X = 0.10 \times {13.8**2 / 50:.4f} = {_x_lv:.4f}\ \Omega$. On the 138 kV side,
    $X = 0.10 \times 138^2/50 = {_x_hv:.2f}\ \Omega$. The ratio is {_x_hv / _x_lv:.0f}, the turns ratio
    squared, which is the referral rule for impedances across an ideal transformer. In per unit both are 0.10.
    """
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(course_case):
    _L = course_case.lines
    mo.md(
        f"""
    **Exercise 5.** Line L45 of the five-bus case is {_L["length_km"][6]:.0f} km long with
    {_L["x_ohm_per_km"][6]} Ω/km of reactance at 230 kV. What is its reactance in per unit on a 100 MVA base?
    Check your answer against the section D table.
    """
    )
    return


@app.cell
def _():
    ex5 = answer_box("x (pu)")
    return (ex5,)


@app.cell(hide_code=True)
def _(course_case, ex5):
    _L = course_case.lines
    _x_ohm = _L["x_ohm_per_km"][6] * _L["length_km"][6]
    _x_pu = _x_ohm / (230.0**2 / 100.0)
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _x_pu, unit="pu", hint="Total ohms divided by 230² / 100."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $X = {_L["x_ohm_per_km"][6]} \times {_L["length_km"][6]:.0f} = {_x_ohm:.1f}\ \Omega$ and
    $Z_\text{{base}} = 230^2/100 = {230.0**2 / 100:.0f}\ \Omega$, so $x = {_x_pu:.5f}$ pu. In a DC OPF data
    file this line would appear with susceptance $1/x = {1 / _x_pu:.2f}$ pu.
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
    **Exercise 6 (concept).** In section C the 13.8/230 kV transformer vanished into a single series
    reactance. Suppose instead its nameplate ratio were 13.8/220 kV while the zone bases stayed at 13.8 kV
    and 230 kV. What is left over in the per-unit model, and why would a market model care?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                rf"""
    The zone-base ratio is 230/13.8 but the turns ratio is 220/13.8, so an ideal transformer with per-unit
    ratio $(220/13.8)/(230/13.8) = 220/230 = {220 / 230:.4f}$ remains in series with the leakage reactance.
    That is an **off-nominal tap**. It changes the Y-bus entries of the branch asymmetrically and shifts
    reactive power and voltage, which matters for AC power flow and for voltage-constrained dispatch. In a DC
    model the tap scales the branch susceptance (`dc_matrices` in `powersys.powerflow` uses $1/(x \cdot
    \text{{tap}})$), so it also changes PTDFs slightly. Week 9 builds the tap model into the Y-bus.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: a three-zone per-unit problem

    A 13.8 kV generator feeds a load through two transformers and a 138 kV line:

    - **T1**: 50 MVA, nameplate 13.2/132 kV, $x = 0.10$ pu on its rating.
    - **Line**: 60 km at 138 kV, $0.08 + j0.45\ \Omega$/km (no shunt).
    - **T2**: 40 MVA, nameplate 138/34.5 kV, $x = 0.08$ pu on its rating.
    - **Load**: 25 MW at 0.90 power factor lagging, at a measured 33.5 kV.

    Use $S_\text{base} = 100$ MVA and $V_\text{base} = 138$ kV in the line zone. Complete `my_three_zone`
    so it returns `(load current in A, generator terminal voltage in kV)` for the parameter dictionary it is
    given. Steps: find the zone bases from the transformer ratios; move each transformer reactance to the
    system base (watch the voltage term for T1); convert the line to per unit; compute the load current from
    $S$ and $V$; add the drops back to the generator.
    """)
    return


@app.cell
def _():
    checkpoint_params = {
        "s_base_mva": 100.0,
        "v_base_line_kv": 138.0,
        "t1_mva": 50.0,
        "t1_lv_kv": 13.2,
        "t1_hv_kv": 132.0,
        "t1_x_pu": 0.10,
        "line_km": 60.0,
        "line_r_ohm_per_km": 0.08,
        "line_x_ohm_per_km": 0.45,
        "t2_mva": 40.0,
        "t2_hv_kv": 138.0,
        "t2_lv_kv": 34.5,
        "t2_x_pu": 0.08,
        "load_mw": 25.0,
        "load_pf": 0.90,
        "load_kv": 33.5,
    }
    return (checkpoint_params,)


@app.cell
def _():
    def my_three_zone(p: dict) -> tuple[float, float] | None:
        """Load current (A) and generator terminal voltage (kV) for the three-zone system.

        Args:
            p: Parameter dictionary with the keys shown in checkpoint_params.

        Returns:
            (load current in A, generator terminal voltage in kV), or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: the zone-1 base is v_base_line_kv * t1_lv_kv / t1_hv_kv; refer T1's reactance with
        # (t1_hv_kv / v_base_line_kv)**2 * s_base_mva / t1_mva.
        return None

    return (my_three_zone,)


@app.cell
def _():
    def reference_three_zone(p: dict) -> tuple[float, float]:
        """Reference solution of the three-zone checkpoint.

        Args:
            p: Parameter dictionary with the keys shown in checkpoint_params.

        Returns:
            (load current in A, generator terminal voltage in kV).
        """
        sb, vb2 = p["s_base_mva"], p["v_base_line_kv"]
        vb1 = vb2 * p["t1_lv_kv"] / p["t1_hv_kv"]
        vb3 = vb2 * p["t2_lv_kv"] / p["t2_hv_kv"]
        x_t1 = p["t1_x_pu"] * (p["t1_hv_kv"] / vb2) ** 2 * sb / p["t1_mva"]
        x_t2 = p["t2_x_pu"] * (p["t2_hv_kv"] / vb2) ** 2 * sb / p["t2_mva"]
        z_line = p["line_km"] * (p["line_r_ohm_per_km"] + 1j * p["line_x_ohm_per_km"]) / (vb2**2 / sb)
        v_load = p["load_kv"] / vb3 + 0j
        s_load = p["load_mw"] * (1 + 1j * np.tan(np.arccos(p["load_pf"]))) / sb
        i_pu = np.conj(s_load / v_load)
        v_gen = v_load + i_pu * (1j * x_t1 + z_line + 1j * x_t2)
        i_amp = abs(i_pu) * sb / (np.sqrt(3) * vb3) * 1e3
        return float(i_amp), float(abs(v_gen) * vb1)

    return (reference_three_zone,)


@app.cell(hide_code=True)
def _(checkpoint_params, my_three_zone, reference_three_zone):
    _ref = reference_three_zone(checkpoint_params)
    _yours = my_three_zone(checkpoint_params)
    if _yours is None:
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_three_zone` above."), kind="neutral")
    else:
        _rel = [abs(float(a) - b) / abs(b) for a, b in zip(_yours, _ref, strict=True)]
        _ok = np.max(_rel) < 1e-3  # np.max propagates NaN, so a NaN answer fails
        _out = mo.callout(
            mo.md(
                f"**Pass.** Load current {_yours[0]:.1f} A and generator terminal voltage {_yours[1]:.3f} kV "
                "match the reference within 0.1%."
                if _ok
                else f"**Not yet.** Your answer ({float(_yours[0]):.1f} A, {float(_yours[1]):.3f} kV) is off by "
                f"{100 * _rel[0]:.2f}% and {100 * _rel[1]:.2f}%. Check the zone bases and the T1 voltage term."
            ),
            kind="success" if _ok else "danger",
        )
    _out
    return


@app.cell(hide_code=True)
def _(checkpoint_params, reference_three_zone):
    _i, _v = reference_three_zone(checkpoint_params)
    mo.accordion(
        {
            "Reference solution": mo.md(
                rf"""
    ```python
    def my_three_zone(p):
        sb, vb2 = p["s_base_mva"], p["v_base_line_kv"]
        vb1 = vb2 * p["t1_lv_kv"] / p["t1_hv_kv"]        # 13.8 kV
        vb3 = vb2 * p["t2_lv_kv"] / p["t2_hv_kv"]        # 34.5 kV
        x_t1 = p["t1_x_pu"] * (p["t1_hv_kv"] / vb2) ** 2 * sb / p["t1_mva"]
        x_t2 = p["t2_x_pu"] * (p["t2_hv_kv"] / vb2) ** 2 * sb / p["t2_mva"]
        z_line = p["line_km"] * (p["line_r_ohm_per_km"] + 1j * p["line_x_ohm_per_km"]) / (vb2**2 / sb)
        v_load = p["load_kv"] / vb3
        s_load = p["load_mw"] * (1 + 1j * np.tan(np.arccos(p["load_pf"]))) / sb
        i_pu = np.conj(s_load / v_load)
        v_gen = v_load + i_pu * (1j * x_t1 + z_line + 1j * x_t2)
        return abs(i_pu) * sb / (np.sqrt(3) * vb3) * 1e3, abs(v_gen) * vb1
    ```
    Result: load current {_i:.1f} A and generator terminal voltage {_v:.3f} kV. T1's turns ratio
    132/13.2 equals the zone-base ratio 138/13.8, so no off-nominal tap is left and the zone-1 base is
    13.8 kV. Its rated HV voltage (132 kV) still differs from the 138 kV zone base, so its reactance on the
    system base picks up the factor $(132/138)^2$.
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
    | Schaum's Electric Power Systems (Nasar) | Per-unit representation and one-line diagrams; solved base-change and multi-zone problems |
    | Schaum's Electric Circuits (Nahvi & Edminister) | Three-phase circuits (line and phase quantities); transformers and impedance referral |
    | Mohan, *Electric Power Systems: A First Course* | Fundamental concepts: per-unit quantities; transformers in per unit |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Power transformers: the per-unit system, three-phase transformers in per unit, one-line diagrams |
    | PyPSA documentation | Components: Line and Transformer attribute units; power-flow section on per-unit conversion |

    **Next week:** energy sources and renewables (reading), then transmission line parameters from tower
    geometry: resistance, inductance, capacitance, and why the shunt susceptance $b$ is a separate parameter.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'nasar',
                2,
                'Sections 2.1 to 2.4 (one-line diagrams, impedance diagrams, per-unit representation, change of base): 6 solved problems, at least two with three or more voltage zones',
                'Base sliders, three-zone view and checkpoint',
            ),
            (
                'nasar',
                2,
                'Section 2.5 (three-phase circuit relationships): 2 solved problems',
                'Three-phase vs per-phase per unit',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
