import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 9: Transformer models and off-nominal taps")

with app.setup:
    import logging

    import marimo as mo
    import numpy as np
    import pandapower as pp
    import plotly.graph_objects as go
    import polars as pl
    import pypsa
    from plotly.subplots import make_subplots

    from powersys import cases
    from powersys.phasor import fmt, fmt_rect, polar
    from powersys.plotting import PALETTE, network_diagram, phasor_diagram
    from powersys.powerflow import (
        PowerFlowResult,
        branch_flows,
        build_ybus,
        incidence_matrix,
        newton_raphson,
        ptdf_matrix,
    )
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms

    logging.getLogger("pypsa").setLevel(logging.WARNING)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 9: Transformer models and off-nominal taps

    **Phase 2, Power systems.** Time budget: 5 to 6 hours.

    Weeks 7 and 8 treated every branch as a transmission line: a series impedance with line charging.
    Transformers are the other branch type in every network model, and they add one new ingredient,
    a voltage ratio. When the ratio matches the per-unit bases the ideal transformer vanishes and the
    branch looks like a short line. When it does not (a tap changer, a mismatched nameplate, or a
    phase shifter) the Y-bus picks up asymmetric terms that every power flow program has to carry.

    **How to use this notebook.** Read a section, move the controls until the figure matches your
    intuition, then do the exercises. Each exercise has an answer box and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | A | Real transformer equivalent circuit | Reading nameplates and model parameters |
    | B | Open-circuit and short-circuit tests | pandapower `vk_percent`, `vkr_percent`, `pfe_kw`, `i0_percent` |
    | C | Per unit and the off-nominal tap $\pi$-equivalent | Y-bus with transformers (MATPOWER `tap`) |
    | D | Tap changer on the five-bus case | Voltage control, reactive flows |
    | E | Phase-shifting transformers | Loop-flow control, PST distribution factors |
    | F | Wye-delta 30° phase shift | Sequence networks and faults (week 10) |
    | G | PyPSA and pandapower conventions, verified | Building cases in either tool |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A. The real transformer equivalent circuit

    An **ideal transformer** with turns ratio $N_1 : N_2$ scales voltage by $N_1/N_2$ and current by
    $N_2/N_1$, so complex power passes through unchanged (week 3). A real transformer departs from the
    ideal in four ways, each modeled by one circuit element per phase:

    | Element | Physical cause | Typical size (own base) |
    |:---|:---|:---|
    | Winding resistance $R_1$, $R_2$ | Copper (or aluminum) $I^2R$ loss | $R_\text{eq}$ well under 1% |
    | Leakage reactance $X_{\ell 1}$, $X_{\ell 2}$ | Flux that links one winding but not the other | $X_\text{eq}$ around 5% to 15% |
    | Core-loss resistance $R_c$ | Hysteresis and eddy currents in the steel | Core loss a fraction of 1% |
    | Magnetizing reactance $X_m$ | Current needed to set up the core flux | Magnetizing current under 1% |

    The secondary elements are **referred** to the primary by the square of the turns ratio,
    $Z_2' = (N_1/N_2)^2 Z_2$, which removes the ideal transformer from the picture. Because the
    magnetizing current is so small, the shunt branch is usually moved to the terminal (the "approximate"
    or cantilever circuit), and the two series halves are lumped:

    $$Z_\text{eq} = R_\text{eq} + jX_\text{eq} = (R_1 + R_2') + j(X_{\ell 1} + X_{\ell 2}'),
    \qquad Y_m = G_c - jB_m = \frac{1}{R_c} + \frac{1}{jX_m}.$$

    Power flow models usually go one step further and drop $Y_m$ entirely, leaving a single series
    impedance: exactly the line model without charging. Since $X_\text{eq} \gg R_\text{eq}$, a transformer
    branch fits the DC power flow assumptions from week 7 even better than a line does.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## B. Getting the parameters: open-circuit and short-circuit tests

    The equivalent circuit is measured with two factory tests, each of which isolates one branch.

    - **Open-circuit (OC) test.** Rated voltage on one winding (usually the LV side), the other open.
      Almost no current flows through $Z_\text{eq}$, so the meter sees only the magnetizing branch:
      $G_c = P_\text{oc}/V^2$, $|Y_m| = I_\text{oc}/V$, $B_m = \sqrt{|Y_m|^2 - G_c^2}$ (per phase).
    - **Short-circuit (SC) test.** One winding shorted, the other driven at a reduced voltage that pushes
      rated current. The voltage is a few percent of rated, so the core flux and core loss are negligible
      and the meter sees only $Z_\text{eq}$: $|Z_\text{eq}| = V_\text{sc}/I_\text{sc}$,
      $R_\text{eq} = P_\text{sc}/I_\text{sc}^2$, $X_\text{eq} = \sqrt{|Z_\text{eq}|^2 - R_\text{eq}^2}$.

    In per unit on the transformer's own rating the results read directly off the test sheet, and they are
    exactly the four numbers pandapower asks for:

    | Per-unit result | pandapower parameter |
    |:---|:---|
    | $\lvert z_\text{eq}\rvert = V_\text{sc}/V_\text{rated}$ at rated current | `vk_percent` $= 100\,\lvert z_\text{eq}\rvert$ |
    | $r_\text{eq} = P_\text{sc}/S_\text{rated}$ | `vkr_percent` $= 100\, r_\text{eq}$ |
    | $g_c = P_\text{oc}/S_\text{rated}$ | `pfe_kw` $= P_\text{oc}$ in kW |
    | $\lvert y_m\rvert = I_\text{oc}/I_\text{rated}$ | `i0_percent` $= 100\,\lvert y_m\rvert$ |

    The worked example below is a three-phase 150 MVA, 230/115 kV unit. This same transformer is
    added to the five-bus case in section D. Three-phase test readings are line-to-line voltage, line current,
    and total three-phase power, so the per-phase formulas use $V_\text{LL}/\sqrt3$ and $P/3$.
    """)
    return


@app.cell
def _():
    xf_rating = {"sn_mva": 150.0, "vn_hv_kv": 230.0, "vn_lv_kv": 115.0}
    # Rated line currents, used to define the test points.
    _i_hv = xf_rating["sn_mva"] * 1e6 / (np.sqrt(3) * xf_rating["vn_hv_kv"] * 1e3)
    _i_lv = xf_rating["sn_mva"] * 1e6 / (np.sqrt(3) * xf_rating["vn_lv_kv"] * 1e3)
    # Test-sheet readings: OC on the LV winding at rated voltage, SC on the HV winding at rated current.
    oc_test = {"v_kv": 115.0, "i_a": 1.51, "p_kw": 90.0}
    sc_test = {"v_kv": 23.0, "i_a": _i_hv, "p_kw": 450.0}

    def transformer_from_tests(rating: dict, oc: dict, sc: dict) -> dict:
        """Equivalent-circuit parameters from open-circuit and short-circuit test readings.

        Args:
            rating: sn_mva, vn_hv_kv, vn_lv_kv of the three-phase transformer.
            oc: Open-circuit test on the LV side: line-to-line v_kv, line current i_a, total p_kw.
            sc: Short-circuit test on the HV side: line-to-line v_kv, line current i_a, total p_kw.

        Returns:
            Per-phase ohmic values (R_eq and X_eq referred to HV, G_c and B_m referred to LV), the
            same quantities in per unit on the transformer rating, and the pandapower parameters.
        """
        # Short-circuit test: series branch only, per phase on the HV side.
        v_ph = sc["v_kv"] * 1e3 / np.sqrt(3)
        z_ohm = v_ph / sc["i_a"]
        r_ohm = sc["p_kw"] * 1e3 / (3 * sc["i_a"] ** 2)
        x_ohm = np.sqrt(z_ohm**2 - r_ohm**2)
        # Open-circuit test: shunt branch only, per phase on the LV side.
        v_oc = oc["v_kv"] * 1e3 / np.sqrt(3)
        y_s = oc["i_a"] / v_oc
        g_s = oc["p_kw"] * 1e3 / (3 * v_oc**2)
        b_s = np.sqrt(y_s**2 - g_s**2)
        z_base_hv = rating["vn_hv_kv"] ** 2 / rating["sn_mva"]
        z_base_lv = rating["vn_lv_kv"] ** 2 / rating["sn_mva"]
        return {
            "r_ohm_hv": r_ohm,
            "x_ohm_hv": x_ohm,
            "g_s_lv": g_s,
            "b_s_lv": b_s,
            "r_pu": r_ohm / z_base_hv,
            "x_pu": x_ohm / z_base_hv,
            "g_pu": g_s * z_base_lv,
            "b_pu": b_s * z_base_lv,
            "vk_percent": 100 * z_ohm / z_base_hv,
            "vkr_percent": 100 * r_ohm / z_base_hv,
            "pfe_kw": oc["p_kw"],
            "i0_percent": 100 * y_s * z_base_lv,
        }

    xf_params = transformer_from_tests(xf_rating, oc_test, sc_test)
    pl.DataFrame(
        {
            "quantity": ["R_eq (HV side)", "X_eq (HV side)", "G_c (LV side)", "B_m (LV side)"],
            "ohmic value": [
                f"{xf_params['r_ohm_hv']:.3f} Ω",
                f"{xf_params['x_ohm_hv']:.3f} Ω",
                f"{xf_params['g_s_lv'] * 1e6:.3f} µS",
                f"{xf_params['b_s_lv'] * 1e6:.3f} µS",
            ],
            "per unit (150 MVA base)": [
                xf_params["r_pu"],
                xf_params["x_pu"],
                xf_params["g_pu"],
                xf_params["b_pu"],
            ],
        }
    )
    return oc_test, sc_test, transformer_from_tests, xf_params, xf_rating


@app.cell(hide_code=True)
def _(oc_test, sc_test, xf_params, xf_rating):
    mo.md(rf"""
    The SC test drove rated HV current of {sc_test["i_a"]:.1f} A with {sc_test["v_kv"]:.1f} kV applied, so
    `vk_percent` $= {xf_params["vk_percent"]:.2f}$ and `vkr_percent` $= {xf_params["vkr_percent"]:.3f}$. The OC
    test drew {oc_test["i_a"]:.2f} A and {oc_test["p_kw"]:.0f} kW at rated {oc_test["v_kv"]:.0f} kV, so
    `i0_percent` $= {xf_params["i0_percent"]:.4f}$ and `pfe_kw` $= {xf_params["pfe_kw"]:.0f}$.
    $X/R = {xf_params["x_pu"] / xf_params["r_pu"]:.1f}$, and the magnetizing branch draws about
    {xf_params["i0_percent"] / 100 * xf_rating["sn_mva"]:.2f} Mvar at rated voltage, against a rating of
    {xf_rating["sn_mva"]:.0f} MVA. That ratio is why power flow models usually drop it.

    The controls below load this transformer at a chosen fraction of its rating and power factor, with the LV
    voltage held at 1 pu, using the approximate circuit (magnetizing branch at the HV terminal).
    """)
    return


@app.cell
def _():
    load_frac = mo.ui.slider(0.05, 1.5, step=0.05, value=0.8, label="Load (fraction of rating)", show_value=True)
    pf_value = mo.ui.slider(0.5, 1.0, step=0.01, value=0.85, label="Load power factor", show_value=True)
    pf_leading = mo.ui.switch(label="Leading (capacitive) load", value=False)
    return load_frac, pf_leading, pf_value


@app.cell(hide_code=True)
def _(load_frac, pf_leading, pf_value, xf_params):
    def transformer_operating_point(k: np.ndarray, pf: float, leading: bool, p: dict) -> dict:
        """Efficiency and voltage regulation of the approximate equivalent circuit.

        Args:
            k: Load current as a fraction of rated current (scalar or array), with |V_LV| = 1 pu.
            pf: Load power factor.
            leading: True for a capacitive (leading) load.
            p: Per-unit parameters r_pu, x_pu, g_pu on the transformer rating.

        Returns:
            Arrays for HV voltage magnitude, copper loss, core loss, efficiency (%) and regulation (%).
        """
        k = np.asarray(k, dtype=float)
        angle = np.arccos(pf) * (1.0 if leading else -1.0)
        i_load = k * np.exp(1j * angle)
        v_hv = 1.0 + i_load * (p["r_pu"] + 1j * p["x_pu"])
        p_out = k * pf
        p_cu = k**2 * p["r_pu"]
        p_core = p["g_pu"] * np.abs(v_hv) ** 2
        return {
            "v_hv": np.abs(v_hv),
            "p_cu": p_cu,
            "p_core": p_core,
            "eff": 100 * p_out / (p_out + p_cu + p_core),
            "reg": 100 * (np.abs(v_hv) - 1.0),
        }

    def transformer_performance_view(k: float, pf: float, leading: bool) -> mo.Html:
        """Efficiency and regulation curves with the selected operating point.

        Args:
            k: Load as a fraction of rating.
            pf: Load power factor.
            leading: True for a leading load.

        Returns:
            The rendered view.
        """
        sn = 150.0
        ks = np.linspace(0.02, 1.5, 150)
        now = transformer_operating_point(k, pf, leading, xf_params)
        curve = transformer_operating_point(ks, pf, leading, xf_params)
        unity = transformer_operating_point(ks, 1.0, False, xf_params)
        other = transformer_operating_point(ks, pf, not leading, xf_params)
        k_best = np.sqrt(xf_params["g_pu"] / xf_params["r_pu"])
        side = "leading" if leading else "lagging"

        fig = make_subplots(1, 2, subplot_titles=("Efficiency (%)", "Voltage regulation (%)"))
        fig.add_scatter(x=ks, y=curve["eff"], name=f"pf {pf:.2f} {side}", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=ks, y=unity["eff"], name="unity pf", line=dict(color="gray", dash="dash"), row=1, col=1)
        fig.add_vline(x=k_best, line=dict(color=PALETTE[2], dash="dot"), row=1, col=1)
        fig.add_scatter(x=ks, y=curve["reg"], showlegend=False, line=dict(color=PALETTE[0], width=2.5), row=1, col=2)
        fig.add_scatter(
            x=ks, y=other["reg"], name=f"pf {pf:.2f} {'lagging' if leading else 'leading'}",
            line=dict(color=PALETTE[1], dash="dash"), row=1, col=2,
        )
        for _col, _y in [(1, now["eff"]), (2, now["reg"])]:
            fig.add_scatter(
                x=[k], y=[float(_y)], mode="markers", marker=dict(size=12, color="black"),
                showlegend=False, row=1, col=_col,
            )
        fig.update_xaxes(title="Load (fraction of rating)")
        fig.update_yaxes(range=[97, 100], row=1, col=1)

        story = (
            f"At {k:.2f} of rating and pf {pf:.2f} {side}, copper loss is {now['p_cu'] * sn:.3f} MW and core loss "
            f"{now['p_core'] * sn * 1e3:.0f} kW, for an efficiency of {float(now['eff']):.3f}%. Efficiency peaks where the "
            f"two losses are equal, at {k_best:.2f} of rating (dotted line): copper loss grows with $k^2$ while core loss "
            f"depends only on the HV voltage. "
        )
        in_phase_drop = float(np.real(k * np.exp(1j * np.arccos(pf) * (1.0 if leading else -1.0)) * (xf_params["r_pu"] + 1j * xf_params["x_pu"])))
        story += (
            f"Regulation is {float(now['reg']):+.2f}%. The part of the series drop $I z_\\text{{eq}}$ that lines up with "
            f"the LV voltage is {in_phase_drop:+.4f} pu: for a lagging load the $jX_\\text{{eq}}$ drop adds to the voltage, "
            "and for a leading load with enough reactive current it subtracts, so the HV voltage needed can fall below "
            "the LV voltage. That is why the lagging regulation curve is the steeper one, and why on-load tap changers "
            "(section D) exist."
        )
        return mo.vstack(
            [
                mo.hstack([load_frac, pf_value, pf_leading], justify="start", wrap=True),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{float(now['eff']):.3f}%", "Efficiency"),
                        (f"{float(now['reg']):+.2f}%", "Regulation"),
                        (f"{now['p_cu'] * sn:.3f} MW", "Copper loss"),
                        (f"{now['p_core'] * sn * 1e3:.0f} kW", "Core loss"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**regulation**: $(|V_\text{no load}| - |V_\text{full load}|)/|V_\text{full load}|$ &ensp;|&ensp; "
                    r"**copper loss**: $I^2 R_\text{eq}$ &ensp;|&ensp; **core loss**: $G_c V^2$, set by voltage not load "
                    r"&ensp;|&ensp; **own base**: per unit on the transformer's MVA rating"
                ),
            ]
        )

    transformer_performance_view(load_frac.value, pf_value.value, pf_leading.value)
    return (transformer_operating_point,)


@app.cell(hide_code=True)
def _(xf_params, xf_rating):
    _zb_hv = xf_rating["vn_hv_kv"] ** 2 / xf_rating["sn_mva"]
    _zb_lv = xf_rating["vn_lv_kv"] ** 2 / xf_rating["sn_mva"]
    _x_lv = xf_params["x_ohm_hv"] * (xf_rating["vn_lv_kv"] / xf_rating["vn_hv_kv"]) ** 2
    _a_mismatch = (220.0 / 230.0) / (115.0 / 115.0)
    mo.md(rf"""
    ## C. Per unit makes the ideal transformer disappear, until the tap moves

    Choose voltage bases on the two sides in the ratio of the rated voltages: here 230 kV and 115 kV. The
    leakage reactance is {xf_params["x_ohm_hv"]:.3f} Ω referred to the HV side, or
    $(115/230)^2 \times {xf_params["x_ohm_hv"]:.3f} = {_x_lv:.3f}$ Ω referred to the LV side. In per unit:

    $$\frac{{{xf_params["x_ohm_hv"]:.3f}}}{{Z_{{\text{{base,HV}}}} = {_zb_hv:.2f}}} = {xf_params["x_ohm_hv"] / _zb_hv:.5f}
    \qquad
    \frac{{{_x_lv:.3f}}}{{Z_{{\text{{base,LV}}}} = {_zb_lv:.3f}}} = {_x_lv / _zb_lv:.5f}$$

    The same number on both sides, so in per unit the ideal transformer is a 1 : 1 ratio and can be deleted.
    This is the reason for choosing bases this way (week 4): a network of transformers becomes a network of
    impedances.

    The trick fails whenever the actual ratio differs from the base ratio. Two common causes:

    1. **Tap changers.** The HV winding has taps in steps of about 0.625% to 1.25%. At tap position $n$ the
       ratio is $(1 + n\,\Delta)\cdot 230 : 115$, so in per unit an ideal transformer $a : 1$ with
       $a = 1 + n\,\Delta$ remains.
    2. **Nameplate mismatch.** A 220/115 kV transformer on a 230/115 kV base has
       $a = (220/230)/(115/115) = {_a_mismatch:.4f}$ even at its neutral tap.

    ### The off-nominal tap $\pi$-equivalent

    Put the ideal $a:1$ transformer at bus $i$ (the **tap side**) and the series admittance $y = 1/z$ between
    the internal node $i'$ and bus $j$. The ideal transformer gives $V_{{i'}} = V_i/a$ and, since it is lossless,
    $I_i = I_{{i'}}/a$. With $I_{{i'}} = y(V_{{i'}} - V_j)$:

    $$I_i = \frac{{y}}{{a^2}}V_i - \frac{{y}}{{a}}V_j, \qquad I_j = -\frac{{y}}{{a}}V_i + y\,V_j
    \quad\Longrightarrow\quad
    \mathbf{{Y}}_\text{{branch}} = \begin{{bmatrix}} y/a^2 & -y/a \\ -y/a & y \end{{bmatrix}}.$$

    The matrix is still symmetric, so it can be drawn as a $\pi$-circuit: a series element equal to minus the
    off-diagonal, and shunts equal to each row sum:

    | Element | Admittance |
    |:---|:---|
    | Series, $i$ to $j$ | $y/a$ |
    | Shunt at tap side $i$ | $y/a^2 - y/a = y\,(1-a)/a^2$ |
    | Shunt at side $j$ | $y - y/a = y\,(a-1)/a$ |

    For $a = 1$ both shunts vanish and the branch is a plain series impedance. The shunts are not physical
    devices: they are what a linear two-port needs so that the voltage at an open-circuited bus $j$ comes out
    as $V_i/a$.

    **Convention warning.** Textbooks differ in which side carries the tap and whether the ratio is written
    $a:1$ or $1:t$. This notebook follows MATPOWER, pandapower's internal model and `powersys.build_ybus`:
    the tap sits at the **from** bus and multiplies the from-side voltage. If you build a Y-bus from a textbook
    example, check which diagonal gets the $1/a^2$.
    """)
    return


@app.cell
def _(xf_params, xf_rating):
    # Series impedance of the section B transformer on the 100 MVA system base: z_sys = z_own * S_sys / S_rated.
    SYSTEM_BASE_MVA = 100.0
    xf_r_sys = xf_params["r_pu"] * SYSTEM_BASE_MVA / xf_rating["sn_mva"]
    xf_x_sys = xf_params["x_pu"] * SYSTEM_BASE_MVA / xf_rating["sn_mva"]

    def tap_branch_ybus(y_series: complex, a: float) -> np.ndarray:
        """Two-port admittance matrix of a series branch with an off-nominal tap at the from side.

        Args:
            y_series: Series admittance 1/z in per unit.
            a: Real off-nominal turns ratio at the from (tap) side.

        Returns:
            The 2 x 2 complex matrix [[y/a^2, -y/a], [-y/a, y]].
        """
        return np.array([[y_series / a**2, -y_series / a], [-y_series / a, y_series]])

    def tap_pi_elements(y_series: complex, a: float) -> tuple[complex, complex, complex]:
        """Pi-equivalent elements of an off-nominal tap branch.

        Args:
            y_series: Series admittance 1/z in per unit.
            a: Real off-nominal turns ratio at the from (tap) side.

        Returns:
            (series admittance, shunt at the tap side, shunt at the other side).
        """
        return y_series / a, y_series * (1 - a) / a**2, y_series * (a - 1) / a

    # Check against the reference Y-bus builder with a tap column, for several ratios.
    _y = 1 / (xf_r_sys + 1j * xf_x_sys)
    _rows = []
    for _a in [0.9, 0.95, 1.0, 1.0375, 1.1]:
        _ref = build_ybus(
            2, pl.DataFrame({"from_bus": [0], "to_bus": [1], "r": [xf_r_sys], "x": [xf_x_sys], "b": [0.0], "tap": [_a]})
        )
        _ser, _sh_i, _sh_j = tap_pi_elements(_y, _a)
        _from_pi = np.array([[_ser + _sh_i, -_ser], [-_ser, _ser + _sh_j]])
        _rows.append(
            {
                "a": _a,
                "max |hand - build_ybus|": float(np.max(np.abs(tap_branch_ybus(_y, _a) - _ref))),
                "max |pi - build_ybus|": float(np.max(np.abs(_from_pi - _ref))),
            }
        )
    pl.DataFrame(_rows)
    return SYSTEM_BASE_MVA, tap_branch_ybus, tap_pi_elements, xf_r_sys, xf_x_sys


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Both the hand-derived matrix and the $\pi$-circuit reproduce `build_ybus` with a `tap` column to machine
    precision. The control below moves $a$ for the section B transformer (on the 100 MVA system base) and shows
    the three $\pi$ elements as susceptances.
    """)
    return


@app.cell
def _():
    tap_ratio_a = mo.ui.slider(0.90, 1.10, step=0.005, value=1.05, label="Off-nominal ratio a (tap side)", show_value=True)
    return (tap_ratio_a,)


@app.cell(hide_code=True)
def _(tap_branch_ybus, tap_pi_elements, tap_ratio_a, xf_r_sys, xf_x_sys):
    def pi_model_view(a: float) -> mo.Html:
        """Pi-equivalent susceptances of the tap branch at ratio a.

        Args:
            a: Off-nominal ratio at the tap side.

        Returns:
            The rendered view.
        """
        y = 1 / (xf_r_sys + 1j * xf_x_sys)
        ser, sh_i, sh_j = tap_pi_elements(y, a)
        a_grid = np.linspace(0.9, 1.1, 81)
        elems = np.array([tap_pi_elements(y, _a) for _a in a_grid])
        names = ["series y/a", "shunt at tap side", "shunt at other side"]

        fig = make_subplots(
            1, 2, column_widths=[0.4, 0.6],
            subplot_titles=(f"π elements at a = {a:.3f} (susceptance, pu)", "Shunt susceptances vs. a"),
        )
        fig.add_bar(
            x=names, y=[ser.imag, sh_i.imag, sh_j.imag], marker_color=[PALETTE[0], PALETTE[1], PALETTE[2]],
            text=[f"{v:+.3f}" for v in (ser.imag, sh_i.imag, sh_j.imag)], textposition="outside",
            showlegend=False, row=1, col=1,
        )
        fig.add_scatter(x=a_grid, y=elems[:, 1].imag, name="tap-side shunt", line=dict(color=PALETTE[1], width=2.5), row=1, col=2)
        fig.add_scatter(x=a_grid, y=elems[:, 2].imag, name="other-side shunt", line=dict(color=PALETTE[2], width=2.5), row=1, col=2)
        fig.add_scatter(
            x=[a, a], y=[sh_i.imag, sh_j.imag], mode="markers", marker=dict(size=11, color="black"),
            showlegend=False, row=1, col=2,
        )
        fig.add_hline(y=0, line=dict(color="gray", width=1), row=1, col=2)
        fig.update_xaxes(title="a", row=1, col=2)
        fig.update_yaxes(title="B (pu, positive = capacitive)", row=1, col=2)

        Yb = tap_branch_ybus(y, a)
        v_open = 1.0 / a  # bus j open-circuited, V_i = 1
        if a > 1:
            story = (
                f"With a = {a:.3f}, above 1, the tap-side shunt is **capacitive** ({sh_i.imag:+.3f} pu) and the far-side shunt "
                f"**inductive** ({sh_j.imag:+.3f} pu). Together they make an open-circuited bus j sit at "
                f"1/a = {v_open:.4f} pu when bus i is at 1 pu: raising the HV-side ratio lowers the LV voltage."
            )
        elif a < 1:
            story = (
                f"With a = {a:.3f}, below 1, the signs flip: the tap-side shunt is inductive ({sh_i.imag:+.3f} pu) and the "
                f"far side capacitive ({sh_j.imag:+.3f} pu), so an open bus j rises to 1/a = {v_open:.4f} pu."
            )
        else:
            story = "At a = 1 both shunts vanish and the transformer is a plain series reactance, like a short line."
        return mo.vstack(
            [
                tap_ratio_a,
                show_chart(fig, 360),
                stat_row(
                    [
                        (fmt_rect(Yb[0, 0], 3), "Y_ii = y/a²"),
                        (fmt_rect(Yb[0, 1], 3), "Y_ij = Y_ji = −y/a"),
                        (fmt_rect(Yb[1, 1], 3), "Y_jj = y"),
                        (f"{v_open:.4f} pu", "Open-circuit V_j"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**tap side**: the winding with the ideal $a:1$ transformer (MATPOWER from bus) &ensp;|&ensp; "
                    r"**off-nominal**: ratio differs from the ratio of the base voltages &ensp;|&ensp; "
                    r"**susceptance** $B$: imaginary part of an admittance; positive means capacitive"
                ),
            ]
        )

    pi_model_view(tap_ratio_a.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## D. A tap changer on the five-bus case

    The course five-bus system gets a new 115 kV bus. Bus 6, **Riverside**, carries an 80 MW, 30 Mvar load
    and is fed from bus 5 (Suburb) through the 150 MVA transformer from section B, modeled as its series
    impedance only (`pfe_kw = 0`, `i0_percent = 0`). The on-load tap changer (OLTC) is on the **HV side** with
    17 positions from $-8$ to $+8$ in steps of 1.25%, so

    $$a = 1 + 0.0125\,n, \qquad n \in \{-8, \dots, 8\}.$$

    A 30 Mvar (at 1 pu) capacitor bank at Riverside can be switched in. Each slider move runs the hand-coded
    Newton-Raphson from week 8 (`powersys.newton_raphson`) on the six-bus Y-bus, which takes milliseconds.
    The curves on the right were swept once over every tap position when the notebook started.
    """)
    return


@app.cell
def _(SYSTEM_BASE_MVA, xf_r_sys, xf_x_sys):
    five = cases.five_bus()
    TAP_STEP_PERCENT = 1.25
    CAP_MVAR = 30.0
    RIVERSIDE_LOAD_MVA = 80.0 + 30.0j
    LINE_RATING_MVA = float(np.sqrt(3) * 230.0 * five.lines["max_i_ka"][0])

    six_bus_buses = pl.concat(
        [
            five.buses.select("bus", "name", "type", "x", "y"),
            pl.DataFrame({"bus": [6], "name": ["Riverside"], "type": ["pq"], "x": [1.0], "y": [-1.2]}),
        ]
    )
    six_bus_lines = pl.concat(
        [five.lines.select("line", "from_bus", "to_bus"), pl.DataFrame({"line": ["T56"], "from_bus": [5], "to_bus": [6]})]
    )
    six_bus_ratings = np.append(np.full(five.lines.height, LINE_RATING_MVA), 150.0)

    def solve_six_bus(
        tap: float, cap_mvar: float, z_scale: float = 1.0, shift_deg: float = 0.0, seed_shift: bool = True
    ) -> tuple[PowerFlowResult, pl.DataFrame]:
        """AC power flow of the five-bus case plus the 115 kV Riverside bus and its transformer.

        Args:
            tap: MATPOWER off-nominal ratio at the HV (from) side of transformer T56.
            cap_mvar: Capacitor bank rating at Riverside, Mvar at 1 pu voltage.
            z_scale: Multiplier on the transformer series impedance (used to mirror pandapower's
                LV-side tap convention).
            shift_deg: Phase shift of T56 in degrees (positive retards the LV side).
            seed_shift: Start the Riverside angle at -shift_deg instead of zero.

        Returns:
            The Newton-Raphson result and the branch flow table in MW and Mvar.
        """
        branches = pl.concat(
            [
                cases.branches_pu(five).with_columns(pl.lit(1.0).alias("tap"), pl.lit(0.0).alias("shift_deg")),
                pl.DataFrame(
                    {
                        "line": ["T56"], "from_bus": [4], "to_bus": [5],
                        "r": [xf_r_sys * z_scale], "x": [xf_x_sys * z_scale], "b": [0.0],
                        "tap": [float(tap)], "shift_deg": [float(shift_deg)],
                    }
                ),
            ]
        )
        shunt = np.zeros(6, dtype=complex)
        shunt[5] = 1j * cap_mvar / SYSTEM_BASE_MVA
        Y = build_ybus(6, branches, shunt_y=shunt)
        S = np.append(cases.injections_pu(five), -RIVERSIDE_LOAD_MVA / SYSTEM_BASE_MVA)
        # Start the LV bus at the known transformer shift: a flat start 30 degrees away from the answer can
        # send Newton-Raphson to a wrong solution.
        V0 = np.append(cases.flat_start(five), np.exp(-1j * np.deg2rad(shift_deg if seed_shift else 0.0)))
        result = newton_raphson(Y, S, V0, five.buses["type"].to_list() + ["pq"])
        return result, branch_flows(branches, result.V, SYSTEM_BASE_MVA)

    _rows = []
    for _cap in [0.0, CAP_MVAR]:
        for _n in range(-8, 9):
            _res, _fl = solve_six_bus(1 + TAP_STEP_PERCENT / 100 * _n, _cap)
            _rows.append(
                {
                    "cap_mvar": _cap, "tap_pos": _n, "v5": _res.vm[4], "v6": _res.vm[5],
                    "q_hv_mvar": _fl["q_from"][-1], "iterations": _res.iterations, "converged": _res.converged,
                }
            )
    tap_sweep = pl.DataFrame(_rows)
    return (
        CAP_MVAR,
        LINE_RATING_MVA,
        RIVERSIDE_LOAD_MVA,
        TAP_STEP_PERCENT,
        five,
        six_bus_buses,
        six_bus_lines,
        six_bus_ratings,
        solve_six_bus,
        tap_sweep,
    )


@app.cell
def _():
    tap_pos = mo.ui.slider(-8, 8, step=1, value=0, label="Tap position n (HV side)", show_value=True)
    cap_on = mo.ui.switch(label="30 Mvar capacitor at Riverside", value=False)
    return cap_on, tap_pos


@app.cell(hide_code=True)
def _(
    CAP_MVAR,
    RIVERSIDE_LOAD_MVA,
    TAP_STEP_PERCENT,
    cap_on,
    six_bus_buses,
    six_bus_lines,
    six_bus_ratings,
    solve_six_bus,
    tap_pos,
    tap_sweep,
):
    def tap_changer_view(n: int, with_cap: bool) -> mo.Html:
        """One-line diagram and tap sweeps for the Riverside transformer.

        Args:
            n: Tap position on the HV side.
            with_cap: Whether the capacitor bank is in service.

        Returns:
            The rendered view.
        """
        cap = CAP_MVAR if with_cap else 0.0
        a = 1 + TAP_STEP_PERCENT / 100 * n
        res, fl = solve_six_bus(a, cap)
        q_hv = fl["q_from"][-1]
        q_cap = cap * res.vm[5] ** 2
        q_loss_t = fl["q_from"][-1] + fl["q_to"][-1]

        diagram = network_diagram(
            six_bus_buses, six_bus_lines, flows_mw=fl["p_from"].to_numpy(), ratings_mw=six_bus_ratings,
            bus_values=res.vm, bus_value_label="|V| = ", title=f"Tap n = {n:+d}, a = {a:.4f}", height=470,
        )
        fig = make_subplots(2, 1, shared_xaxes=True, subplot_titles=("Bus voltage (pu)", "Q into T56 at HV side (Mvar)"))
        for _c, _name, _color in [(0.0, "no capacitor", "gray"), (CAP_MVAR, "with capacitor", PALETTE[0])]:
            _s = tap_sweep.filter(pl.col("cap_mvar") == _c)
            _dash = "solid" if _c == cap else "dot"
            fig.add_scatter(x=_s["tap_pos"], y=_s["v6"], name=f"|V6|, {_name}", line=dict(color=_color, dash=_dash, width=2.5), row=1, col=1)
            fig.add_scatter(x=_s["tap_pos"], y=_s["q_hv_mvar"], name=f"Q, {_name}", showlegend=False, line=dict(color=_color, dash=_dash, width=2.5), row=2, col=1)
        _s = tap_sweep.filter(pl.col("cap_mvar") == cap)
        fig.add_scatter(x=_s["tap_pos"], y=_s["v5"], name="|V5| (HV side)", line=dict(color=PALETTE[2], dash="dash"), row=1, col=1)
        fig.add_hrect(y0=0.95, y1=1.05, fillcolor=PALETTE[2], opacity=0.08, line_width=0, row=1, col=1)
        fig.add_scatter(x=[n], y=[res.vm[5]], mode="markers", marker=dict(size=12, color="black"), showlegend=False, row=1, col=1)
        fig.add_scatter(x=[n], y=[q_hv], mode="markers", marker=dict(size=12, color="black"), showlegend=False, row=2, col=1)
        fig.update_xaxes(title="Tap position n", dtick=2, row=2, col=1)
        fig.update_layout(legend=dict(orientation="h", y=-0.25))

        slope = float(np.mean(np.diff(_s["v6"].to_numpy())))
        band = "inside" if 0.95 <= res.vm[5] <= 1.05 else ("below" if res.vm[5] < 0.95 else "above")
        in_band = _s.filter((pl.col("v6") >= 0.95) & (pl.col("v6") <= 1.05))["tap_pos"]
        story = (
            f"At n = {n:+d} the HV winding ratio is a = {a:.4f}, and Riverside sits at {res.vm[5]:.4f} pu, {band} the "
            f"0.95 to 1.05 band. Each step moves |V6| by about {slope * 100:+.2f}% (one step is {TAP_STEP_PERCENT}%), while "
            f"|V5| on the 230 kV side changes by only {abs(_s['v5'][-1] - _s['v5'][0]) * 100:.2f}% across the full range: the "
            f"tap changer moves voltage *across* the transformer, it does not create reactive power. "
            f"With this {'capacitor in service' if with_cap else 'capacitor out of service'}, positions "
            f"{in_band.min()} to {in_band.max()} keep Riverside in band. "
        )
        if with_cap:
            story += (
                f"The capacitor supplies $Q = B|V|^2 = {q_cap:.2f}$ Mvar at this voltage, so lowering n (raising |V6|) "
                f"raises its output and cuts the reactive power drawn from the 230 kV system, now {q_hv:.2f} Mvar."
            )
        else:
            story += (
                f"The constant-power load takes {RIVERSIDE_LOAD_MVA.imag:.0f} Mvar regardless of voltage, so Q at the HV terminal, {q_hv:.2f} Mvar, "
                f"is that load plus the transformer's own $I^2X$ of {q_loss_t:.2f} Mvar. Across the full tap range it varies by "
                f"only {_s['q_hv_mvar'].max() - _s['q_hv_mvar'].min():.2f} Mvar. "
                "Switch on the capacitor to see a voltage-dependent device respond."
            )
        return mo.vstack(
            [
                mo.hstack([tap_pos, cap_on], justify="start", gap=2),
                mo.hstack([show_chart(diagram), show_chart(fig, 470)], widths=[0.55, 0.45]),
                stat_row(
                    [
                        (f"{a:.4f}", "Tap ratio a"),
                        (f"{res.vm[5]:.4f} pu", "|V6| Riverside"),
                        (f"{res.vm[4]:.4f} pu", "|V5| Suburb"),
                        (f"{q_hv:.2f} Mvar", "Q into T56 (HV)"),
                        (f"{q_cap:.2f} Mvar", "Capacitor output"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**OLTC**: on-load tap changer, moves taps while energized &ensp;|&ensp; **tap position** $n$: "
                    r"steps from neutral &ensp;|&ensp; **regulated bus**: the bus whose voltage the tap controller holds "
                    r"inside a deadband"
                ),
            ]
        )

    tap_changer_view(tap_pos.value, cap_on.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **How a real tap controller uses this.** The controller compares the regulated voltage (here Riverside)
    with a set point and a deadband of about one tap step, waits a time delay of tens of seconds so it does
    not chase transients, then moves one step. In a power flow program the same behavior is either a fixed
    tap (what this notebook does) or an outer loop that re-solves Newton-Raphson after adjusting $a$; pandapower
    exposes the outer loop as a controller object, and PyPSA keeps `tap_ratio` fixed.

    **Market connection.** Taps never appear in a DC OPF except through the branch susceptance
    $1/(x\,a)$ that `powersys.dc_matrices` uses. A tap move changes voltages and reactive flows, which LMPs
    built on the DC approximation do not price. That is why voltage support is procured through separate
    reactive and voltage-control services rather than the energy market.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## E. Phase-shifting transformers

    A **phase-shifting transformer** (PST, also called a phase angle regulator, PAR) adds a controllable angle
    instead of, or as well as, a magnitude change. Its winding arrangement injects a quadrature voltage, so
    the ratio becomes complex: $t = a\,e^{j\varphi}$. Repeating the section C derivation with $V_{i'} = V_i/t$ and
    lossless power transfer $V_i I_i^* = V_{i'} I_{i'}^*$, which gives $I_i = I_{i'}/t^*$:

    $$\mathbf{Y}_\text{branch} = \begin{bmatrix} \dfrac{y}{|t|^2} & -\dfrac{y}{t^*} \\[2mm] -\dfrac{y}{t} & y \end{bmatrix}.$$

    For $\varphi \neq 0$, $Y_{ij} \neq Y_{ji}$: the **Y-bus is no longer symmetric**, and there is no
    $\pi$-equivalent made of passive elements. MATPOWER and `powersys.build_ybus` store exactly this matrix,
    adding line charging as $y \to y + jb/2$ on both diagonals with the from-side diagonal divided by $|t|^2$.

    **DC model.** With $|V| = 1$ and $R \ll X$ the PST branch flow becomes
    $P_k = (\theta_f - \theta_t - \varphi)/x_k$: a positive $\varphi$ retards the from-side angle and pushes power
    *off* the PST path. Moving the $\varphi$ term to the injection side of $\mathbf{B}\boldsymbol\theta = \mathbf{P}$
    gives $\mathbf{B}\boldsymbol\theta = \mathbf{P} + \mathbf{c}_k\varphi/x_k$, where $\mathbf{c}_k$ is the
    incidence row of branch $k$ (+1 at its from bus, $-1$ at its to bus). With the PTDF matrix $\mathbf{H}$:

    $$\mathbf{f} = \mathbf{H}\mathbf{P} + \underbrace{\frac{1}{x_k}\left(\mathbf{H}\mathbf{c}_k - \mathbf{e}_k\right)}_{\text{PSDF}}\,\varphi .$$

    The **phase shifter distribution factor** (PSDF) column is the change in every branch flow per radian of
    shift. The PST does not change $\mathbf{H}$ (its reactance is part of the fixed topology); it acts like an
    extra, controllable transfer between its own terminals.

    The case below inserts a PST with $x = 0.02$ pu at the bus 1 end of line L15 (bus 6 is the internal node
    between the PST and the line), so the slack's output can be steered between the L12 and L15 paths.
    """)
    return


@app.cell
def _(LINE_RATING_MVA, SYSTEM_BASE_MVA, five):
    PST_X_PU = 0.02
    PST_RATING_MVA = 300.0
    _base = cases.branches_pu(five).with_columns(pl.lit(1.0).alias("tap"), pl.lit(0.0).alias("shift_deg"))
    # Line L15 now starts at the PST's internal node (index 5) instead of bus 1.
    _base = _base.with_columns(
        pl.when(pl.col("line") == "L15").then(pl.lit(5)).otherwise(pl.col("from_bus")).alias("from_bus")
    )

    def pst_branches(shift_deg: float) -> pl.DataFrame:
        """Branch table of the five-bus case with a PST between bus 1 and line L15.

        Args:
            shift_deg: PST angle in degrees (MATPOWER sign: positive retards the to side).

        Returns:
            Branch table with tap and shift_deg columns; the PST is the last row.
        """
        pst = pl.DataFrame(
            {
                "line": ["PST"], "from_bus": [0], "to_bus": [5], "r": [0.0], "x": [PST_X_PU], "b": [0.0],
                "tap": [1.0], "shift_deg": [float(shift_deg)],
            }
        )
        return pl.concat([_base, pst])

    def solve_pst(shift_deg: float) -> tuple[PowerFlowResult, pl.DataFrame]:
        """AC power flow of the PST case.

        Args:
            shift_deg: PST angle in degrees.

        Returns:
            The Newton-Raphson result and branch flows in MW and Mvar.
        """
        branches = pst_branches(shift_deg)
        Y = build_ybus(6, branches)
        S = np.append(cases.injections_pu(five), 0.0)
        V0 = np.append(cases.flat_start(five), np.exp(-1j * np.deg2rad(shift_deg)))
        result = newton_raphson(Y, S, V0, five.buses["type"].to_list() + ["pq"])
        return result, branch_flows(branches, result.V, SYSTEM_BASE_MVA)

    pst_buses = pl.concat(
        [
            five.buses.select("bus", "name", "type", "x", "y"),
            pl.DataFrame({"bus": [6], "name": ["PST node"], "type": ["pq"], "x": [0.4], "y": [1.2]}),
        ]
    )
    pst_lines = pl.DataFrame(
        {
            "line": five.lines["line"].to_list() + ["PST"],
            "from_bus": [1, 6, 2, 2, 2, 3, 4, 1],
            "to_bus": [2, 5, 3, 4, 5, 4, 5, 6],
        }
    )
    pst_ratings = np.append(np.full(five.lines.height, LINE_RATING_MVA), PST_RATING_MVA)

    # DC phase shifter distribution factors, MW per degree, from the PTDF matrix.
    _br0 = pst_branches(0.0)
    _H = ptdf_matrix(6, _br0)
    _C = incidence_matrix(6, _br0)
    _k = _br0.height - 1
    pst_psdf_mw_per_deg = (_H @ _C[_k] - np.eye(_br0.height)[_k]) / PST_X_PU * SYSTEM_BASE_MVA * np.pi / 180
    # Net flow change out of every bus per degree of shift; zero if the PST adds no net injection.
    pst_psdf_bus_balance = float(np.max(np.abs(_C.T @ pst_psdf_mw_per_deg)))

    _rows = []
    for _phi in range(-30, 31):
        _res, _fl = solve_pst(_phi)
        _rows.append({"shift_deg": _phi, "converged": _res.converged, **{f"p_{_n}": _p for _n, _p in zip(pst_lines["line"], _fl["p_from"], strict=True)}})
    pst_sweep = pl.DataFrame(_rows)
    return (
        PST_X_PU,
        pst_branches,
        pst_buses,
        pst_lines,
        pst_psdf_bus_balance,
        pst_psdf_mw_per_deg,
        pst_ratings,
        pst_sweep,
        solve_pst,
    )


@app.cell
def _(pst_branches):
    _Y = build_ybus(6, pst_branches(10.0))
    _Y0 = build_ybus(6, pst_branches(0.0))
    pl.DataFrame(
        {
            "entry": ["Y[1,6]", "Y[6,1]", "max |Y - Yᵀ|"],
            "shift 0°": [fmt_rect(_Y0[0, 5], 3), fmt_rect(_Y0[5, 0], 3), f"{np.max(np.abs(_Y0 - _Y0.T)):.2e}"],
            "shift 10°": [fmt_rect(_Y[0, 5], 3), fmt_rect(_Y[5, 0], 3), f"{np.max(np.abs(_Y - _Y.T)):.3f}"],
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The table confirms the asymmetry: at 10° the two off-diagonal entries between bus 1 and the PST node have
    the same magnitude but angles rotated in opposite directions. Any solver that assumes a symmetric Y-bus
    (for example, one that stores only the upper triangle) breaks on a PST.
    """)
    return


@app.cell
def _():
    pst_shift = mo.ui.slider(-30, 30, step=1, value=0, label="PST angle φ (degrees)", show_value=True)
    return (pst_shift,)


@app.cell(hide_code=True)
def _(pst_buses, pst_lines, pst_psdf_mw_per_deg, pst_ratings, pst_shift, pst_sweep, solve_pst):
    def pst_view(phi: int) -> mo.Html:
        """Flows on the two paths out of the slack as the PST angle moves.

        Args:
            phi: PST angle in degrees.

        Returns:
            The rendered view.
        """
        res, fl = solve_pst(phi)
        flows = fl["p_from"].to_numpy()
        base = pst_sweep.filter(pl.col("shift_deg") == 0)
        k_pst = len(flows) - 1
        diagram = network_diagram(
            pst_buses, pst_lines, flows_mw=flows, ratings_mw=pst_ratings,
            bus_values=res.va_deg, bus_value_label="θ = ", title=f"PST at φ = {phi:+d}° (bus angles in degrees)",
            height=460,
        )
        fig = go.Figure()
        phis = pst_sweep["shift_deg"].to_numpy()
        for _name, _col, _color in [("PST path (L15)", "p_PST", PALETTE[1]), ("L12", "p_L12", PALETTE[0]), ("L25", "p_L25", PALETTE[2])]:
            _k = pst_lines["line"].to_list().index(_col[2:])
            fig.add_scatter(x=phis, y=pst_sweep[_col], name=f"{_name}, AC", line=dict(color=_color, width=2.5))
            fig.add_scatter(
                x=phis, y=base[_col][0] + pst_psdf_mw_per_deg[_k] * phis, name=f"{_name}, DC PSDF",
                line=dict(color=_color, dash="dash"),
            )
            fig.add_scatter(x=[phi], y=[flows[_k]], mode="markers", marker=dict(size=11, color="black"), showlegend=False)
        fig.add_hline(y=pst_ratings[k_pst], line=dict(color="gray", dash="dot"), annotation_text="PST rating")
        fig.update_xaxes(title="PST angle φ (degrees)")
        fig.update_yaxes(title="P at from end (MW)")
        fig.update_layout(title="Flow vs. PST angle: AC solves and DC prediction", legend=dict(orientation="h", y=-0.25))

        dc_pred = base["p_PST"][0] + pst_psdf_mw_per_deg[k_pst] * phi
        k12 = pst_lines["line"].to_list().index("L12")
        slack_now = flows[k12] + flows[k_pst]
        slack_zero = base["p_L12"][0] + base["p_PST"][0]
        if phi == 0:
            story = (
                f"At φ = 0 the PST is a plain 0.02 pu reactance: the PST path carries {flows[k_pst]:.1f} MW and L12 "
                f"{flows[k12]:.1f} MW. The DC PSDF on the PST's own branch is {pst_psdf_mw_per_deg[k_pst]:+.3f} MW per "
                "degree. Move the slider to steer power between the two paths."
            )
        else:
            story = (
                f"At φ = {phi:+d}° the PST path carries {flows[k_pst]:.1f} MW and L12 carries {flows[k12]:.1f} MW "
                f"(at φ = 0: {base['p_PST'][0]:.1f} and {base['p_L12'][0]:.1f} MW). The DC PSDF on the PST's own branch is "
                f"{pst_psdf_mw_per_deg[k_pst]:+.3f} MW per degree, which predicts {dc_pred:.1f} MW; AC gives "
                f"{flows[k_pst]:.1f} MW, a difference of {flows[k_pst] - dc_pred:+.1f} MW from losses, voltage magnitudes "
                f"and $\\sin\\varphi \\neq \\varphi$. Bus 1 supplies {slack_now:.1f} MW against {slack_zero:.1f} MW at "
                "φ = 0: the PST changes *which path* the power takes, and the total only through losses. "
                + (
                    "Positive φ retards the PST node, so power moves off L15 and onto L12."
                    if phi > 0
                    else "Negative φ advances the PST node, so power moves onto L15 and off L12."
                )
            )
        return mo.vstack(
            [
                pst_shift,
                mo.hstack([show_chart(diagram), show_chart(fig, 460)], widths=[0.55, 0.45]),
                stat_row(
                    [
                        (f"{flows[k_pst]:.1f} MW", "PST path flow"),
                        (f"{flows[k12]:.1f} MW", "L12 flow"),
                        (f"{pst_psdf_mw_per_deg[k_pst]:+.3f}", "PSDF on PST (MW/°)"),
                        (f"{pst_psdf_mw_per_deg[k12]:+.3f}", "PSDF on L12 (MW/°)"),
                    ]
                ),
                mo.md(story),
                terms(
                    r"**PST / PAR**: phase-shifting transformer / phase angle regulator &ensp;|&ensp; **PSDF**: phase "
                    r"shifter distribution factor, $\partial f / \partial\varphi$ &ensp;|&ensp; **loop flow**: power that "
                    r"follows impedance through a neighbor's network rather than the contract path"
                ),
            ]
        )

    pst_view(pst_shift.value)
    return


@app.cell(hide_code=True)
def _(pst_lines, pst_psdf_bus_balance, pst_psdf_mw_per_deg):
    _psdf = dict(zip(pst_lines["line"], pst_psdf_mw_per_deg, strict=True))
    mo.md(rf"""
    **Market connection: loop flow and PARs.** Power follows impedance, not contract paths, so a transfer
    scheduled between two areas loads every parallel path in proportion to its PTDF. PSTs are the main device
    a grid operator has to steer those flows: phase angle regulators on the Michigan-Ontario interface and
    between New York and PJM, for example, are operated to limit loop flow around Lake Erie and across the
    seam. In market software a PST appears in one of two ways:

    - **Fixed schedule.** The PST angle is an input, and its effect is the constant term
      $\text{{PSDF}}\cdot\varphi$ added to each monitored flow. PTDFs for all other injections are unchanged.
    - **Optimized control.** $\varphi$ becomes a bounded decision variable in the DC OPF, with the PSDF column as
      its coefficient in every flow constraint. Its shadow price says how much congestion cost one degree of
      shift would relieve.

    In this case the largest factors are on the PST branch and L15 in series with it
    ({_psdf["PST"]:+.3f} MW/° each) and on L12, the parallel path out of bus 1 ({_psdf["L12"]:+.3f} MW/°); L25 follows
    at {_psdf["L25"]:+.3f} MW/°. The net change of flow out of every bus, $\mathbf{{C}}^\top \text{{PSDF}}$, is at most
    {pst_psdf_bus_balance:.1e} MW/°: the PST adds no net injection anywhere, it only redistributes flow.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## F. The wye-delta 30° phase shift

    Every three-phase transformer with one winding in wye and the other in delta is a phase shifter with a
    fixed angle. A delta winding sees line-to-line voltages, and $V_{ab} = \sqrt3\,V_a\,e^{j30°}$ for a balanced
    positive-sequence set, so the voltages on the two sides differ by 30°. IEC names the connection with a clock
    number $h$: the LV phase-a voltage lags the HV phase-a voltage by $30°\times h$ (Yd1 lags 30°, Dyn11 leads
    30°, Dyn5 lags 150°). The ANSI/IEEE C57.12 convention for wye-delta and delta-wye units is that the HV side
    leads the LV side by 30°, which is clock number 1.

    In per unit the positive-sequence model is the section E PST with $\varphi = 30h$ degrees and $a = 1$. Two
    consequences:

    1. In a **radial** feed the shift rotates every downstream angle by the same amount and changes no flows,
       which is why balanced power flow studies often ignore it.
    2. **Negative-sequence** quantities shift by the *opposite* angle. This matters for unbalanced faults
       (week 10), where the negative-sequence network is solved separately and transformed back.
    """)
    return


@app.cell
def _():
    vector_group = mo.ui.dropdown(
        {"Yy0 (no shift)": 0, "Yd1 / Dy1 (LV lags 30°)": 1, "Yd11 / Dyn11 (LV leads 30°)": 11, "Dyn5 (LV lags 150°)": 5},
        value="Yd1 / Dy1 (LV lags 30°)",
        label="Vector group",
    )
    neg_seq = mo.ui.switch(label="Negative sequence (phase order a-c-b)", value=False)
    return neg_seq, vector_group


@app.cell(hide_code=True)
def _(neg_seq, vector_group):
    def vector_group_view(clock: int, negative: bool) -> mo.Html:
        """HV and LV phase voltages for a transformer vector group.

        Args:
            clock: IEC clock number; LV positive sequence lags HV by 30 * clock degrees.
            negative: Show a negative-sequence set instead of positive sequence.

        Returns:
            The rendered view.
        """
        seq = -1 if negative else 1
        shift = -30 * clock * seq  # LV angle relative to HV, degrees
        hv_angles = {"a": 0.0, "b": -120.0 * seq, "c": 120.0 * seq}
        phasors = {f"HV {_p}": polar(1.0, _ang) for _p, _ang in hv_angles.items()}
        phasors |= {f"LV {_p}": polar(0.65, _ang + shift) for _p, _ang in hv_angles.items()}
        fig = phasor_diagram(
            phasors,
            colors=[PALETTE[0], PALETTE[2], PALETTE[1], PALETTE[5], "#7FD1AE", "#F2A97F"],
            title=f"{'Negative' if negative else 'Positive'} sequence, LV drawn at 0.65 pu for clarity",
            limit=1.15, size=400,
        )
        wrapped = (shift + 180) % 360 - 180
        rel = "lags" if wrapped < 0 else ("leads" if wrapped > 0 else "is in phase with")
        pos_shift = (-30 * clock + 180) % 360 - 180
        story = (
            f"LV phase a {rel} HV phase a"
            + (f" by {abs(wrapped):.0f}°." if wrapped else ".")
            + (
                f" The same winding shifts positive sequence by {pos_shift:+.0f}° and negative sequence by "
                f"{-pos_shift:+.0f}°. Fault studies multiply positive-sequence quantities by $e^{{-j30h°}}$ and "
                "negative-sequence quantities by $e^{+j30h°}$ when crossing the transformer."
                if negative and clock
                else ""
            )
        )
        return mo.vstack(
            [
                mo.hstack([vector_group, neg_seq], justify="start", gap=2),
                show_chart(fig),
                stat_row([(f"{wrapped:+.0f}°", "LV a angle minus HV a angle"), (f"{clock}", "Clock number h")]),
                mo.md(story),
                terms(
                    r"**vector group**: winding connections plus clock number, for example Dyn11 &ensp;|&ensp; "
                    r"**clock number** $h$: LV lags HV by $30h$ degrees (positive sequence) &ensp;|&ensp; "
                    r"**negative sequence**: balanced set with phase order a-c-b"
                ),
            ]
        )

    vector_group_view(vector_group.value, neg_seq.value)
    return


@app.cell
def _(CAP_MVAR, solve_six_bus):
    # Positive-sequence Yd1 transformer feeding Riverside: model it as a 30 degree shift and compare.
    _r0, _f0 = solve_six_bus(1.0, CAP_MVAR)
    _r30, _f30 = solve_six_bus(1.0, CAP_MVAR, shift_deg=30.0)
    _rflat, _ = solve_six_bus(1.0, CAP_MVAR, shift_deg=30.0, seed_shift=False)
    yd_shift_demo = {
        "converged": _r0.converged and _r30.converged,
        "flat_converged": _rflat.converged,
        "flat_mismatch": _rflat.mismatch_history,
        "angle_change_bus6": _r30.va_deg[5] - _r0.va_deg[5],
        "max_angle_change_others": float(np.max(np.abs(_r30.va_deg[:5] - _r0.va_deg[:5]))),
        "max_vm_change": float(np.max(np.abs(_r30.vm - _r0.vm))),
        "max_flow_change_mw": float(np.max(np.abs(_f30["p_from"].to_numpy() - _f0["p_from"].to_numpy()))),
    }
    mo.md(
        f"Riverside fed through a Yd1 unit (shift 30°, capacitor in service): bus 6's angle changes by "
        f"{yd_shift_demo['angle_change_bus6']:+.6f}°, the other buses' angles by at most "
        f"{yd_shift_demo['max_angle_change_others']:.1e}°, voltage magnitudes by at most "
        f"{yd_shift_demo['max_vm_change']:.1e} pu, and branch flows by at most "
        f"{yd_shift_demo['max_flow_change_mw']:.1e} MW (both solves converged: {yd_shift_demo['converged']}). In a "
        "radial feed the shift is pure bookkeeping.\n\n"
        "One practical detail: the Newton-Raphson start for bus 6 above is rotated by the 30° shift. From a plain "
        f"flat start (all angles zero) the same solver reports converged = {yd_shift_demo['flat_converged']}, with the "
        f"largest mismatch going from {yd_shift_demo['flat_mismatch'][0]:.2f} pu to {yd_shift_demo['flat_mismatch'][-1]:.1e} pu "
        f"after {len(yd_shift_demo['flat_mismatch']) - 1} iterations. pandapower behaves the same way with `init='flat'`; "
        "its default `init='auto'` runs a DC power flow first, which already contains the shift, and converges."
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## G. Transformer parameters in PyPSA and pandapower

    Both tools build the same MATPOWER-style branch internally, but they ask for the inputs differently.

    | Concept | Model in this notebook | PyPSA `Transformer` | pandapower `trafo` |
    |:---|:---|:---|:---|
    | Series resistance | $r$ (pu, system base) | `r`, pu on `s_nom` | `vkr_percent` on `sn_mva` |
    | Series impedance magnitude | $\lvert z\rvert$ | $\sqrt{r^2 + x^2}$ from `r`, `x` on `s_nom` | `vk_percent` on `sn_mva` |
    | Magnetizing branch | dropped | `g`, `b` (pu on `s_nom`) | `pfe_kw`, `i0_percent` |
    | Off-nominal ratio | `tap` at from bus | `tap_ratio` at `tap_side` (0 = `bus0`) | `tap_pos`, `tap_neutral`, `tap_step_percent`, `tap_side` |
    | Phase shift | `shift_deg` | `phase_shift` (degrees) | `shift_degree` (fixed), or `tap_step_degree` with `tap_changer_type` |
    | Rated voltages | via the per-unit base | bus `v_nom` only | `vn_hv_kv`, `vn_lv_kv` (may differ from bus `vn_kv`) |

    Conventions that are easy to get wrong, each verified numerically in the next cell:

    - **Base conversion.** Both tools take impedance on the transformer's own MVA rating. On the 100 MVA
      system base, $z_\text{sys} = z_\text{own}\cdot 100/S_\text{rated}$. Line impedances in PyPSA are in ohms
      (week 4), but transformer impedances are per unit on `s_nom`.
    - **pandapower tap on the HV side.** The tap ratio is $n = 1 + (\texttt{tap\_pos} - \texttt{tap\_neutral})
      \cdot \texttt{tap\_step\_percent}/100$, and the MATPOWER `tap` at the HV bus is $a = n$ with the series
      impedance unchanged.
    - **pandapower tap on the LV side.** The LV winding is stretched by $n$, so the HV-side ratio is $a = 1/n$,
      and pandapower refers the percent impedance to the tapped LV voltage, which scales the per-unit series
      impedance by $n^2$.
    - **`tap_changer_type`.** In pandapower 3 a ratio tap needs `tap_changer_type="Ratio"`; without it the tap
      position is ignored.
    - **Phase shift sign.** pandapower `shift_degree`, PyPSA `phase_shift` and MATPOWER `shift_deg` all mean the
      LV (to) side lags the HV (from) side by that angle. pandapower's standard Dyn5 type, for example, carries
      `shift_degree = 150`.
    - **Pure series model.** Set `pfe_kw = 0` and `i0_percent = 0` in pandapower (or `g = b = 0` in PyPSA) to
      match a Y-bus that has no magnetizing branch.
    """)
    return


@app.cell
def _(
    CAP_MVAR,
    LINE_RATING_MVA,
    PST_X_PU,
    RIVERSIDE_LOAD_MVA,
    SYSTEM_BASE_MVA,
    TAP_STEP_PERCENT,
    five,
    solve_pst,
    solve_six_bus,
    xf_params,
    xf_rating,
):
    def pandapower_tap_model(tap_pos: int, tap_neutral: int, step_percent: float, side: str) -> tuple[float, float]:
        """Translate pandapower tap settings into the MATPOWER branch model with the tap at the HV bus.

        Args:
            tap_pos: pandapower tap_pos.
            tap_neutral: pandapower tap_neutral.
            step_percent: pandapower tap_step_percent.
            side: pandapower tap_side, 'hv' or 'lv'.

        Returns:
            (MATPOWER tap ratio at the HV bus, multiplier on the per-unit series impedance).
        """
        n = 1 + (tap_pos - tap_neutral) * step_percent / 100
        return (n, 1.0) if side == "hv" else (1 / n, n**2)

    def riverside_pandapower(tap_pos: int, side: str, cap_mvar: float) -> pp.pandapowerNet:
        """The six-bus tap case in pandapower, solved.

        Args:
            tap_pos: Tap position.
            side: 'hv' or 'lv' tap side.
            cap_mvar: Capacitor bank at Riverside, Mvar at 1 pu.

        Returns:
            The solved pandapower network.
        """
        net = cases.to_pandapower(five)
        b6 = pp.create_bus(net, vn_kv=xf_rating["vn_lv_kv"], name="Riverside")
        pp.create_load(net, b6, p_mw=RIVERSIDE_LOAD_MVA.real, q_mvar=RIVERSIDE_LOAD_MVA.imag)
        pp.create_shunt(net, b6, q_mvar=-cap_mvar, p_mw=0.0)  # pandapower: negative q_mvar is capacitive
        pp.create_transformer_from_parameters(
            net, hv_bus=4, lv_bus=b6, sn_mva=xf_rating["sn_mva"], vn_hv_kv=xf_rating["vn_hv_kv"],
            vn_lv_kv=xf_rating["vn_lv_kv"], vk_percent=xf_params["vk_percent"], vkr_percent=xf_params["vkr_percent"],
            pfe_kw=0.0, i0_percent=0.0, tap_side=side, tap_neutral=0, tap_min=-8, tap_max=8,
            tap_step_percent=TAP_STEP_PERCENT, tap_pos=tap_pos, tap_changer_type="Ratio",
        )
        pp.runpp(net, algorithm="nr", init="flat", tolerance_mva=1e-9, calculate_voltage_angles=True, numba=False)
        return net

    _rows = []
    for _side in ["hv", "lv"]:
        for _pos in [-6, 0, 3, 8]:
            _net = riverside_pandapower(_pos, _side, CAP_MVAR)
            _a, _zs = pandapower_tap_model(_pos, 0, TAP_STEP_PERCENT, _side)
            _res, _ = solve_six_bus(_a, CAP_MVAR, z_scale=_zs)
            _rows.append(
                {
                    "tool": "pandapower", "setting": f"tap_side={_side}, tap_pos={_pos:+d}", "MATPOWER tap": _a,
                    "max |ΔV| (pu)": float(np.max(np.abs(_net.res_bus.vm_pu.to_numpy() - _res.vm))),
                    "max |Δθ| (deg)": float(np.max(np.abs(_net.res_bus.va_degree.to_numpy() - _res.va_deg))),
                }
            )

    # PST case in pandapower: a 230/230 kV transformer with shift_degree, sized so x = PST_X_PU on 100 MVA.
    _pst_sn = 300.0
    _net = cases.to_pandapower(five)
    _b6 = pp.create_bus(_net, vn_kv=230.0, name="PST node")
    _net.line.loc[_net.line.name == "L15", "from_bus"] = _b6
    pp.create_transformer_from_parameters(
        _net, hv_bus=0, lv_bus=_b6, sn_mva=_pst_sn, vn_hv_kv=230.0, vn_lv_kv=230.0,
        vk_percent=100 * PST_X_PU * _pst_sn / SYSTEM_BASE_MVA, vkr_percent=0.0, pfe_kw=0.0, i0_percent=0.0,
        shift_degree=12.0,
    )
    pp.runpp(_net, algorithm="nr", init="flat", tolerance_mva=1e-9, calculate_voltage_angles=True, numba=False)
    _res, _ = solve_pst(12.0)
    _rows.append(
        {
            "tool": "pandapower", "setting": "PST, shift_degree=+12", "MATPOWER tap": 1.0,
            "max |ΔV| (pu)": float(np.max(np.abs(_net.res_bus.vm_pu.to_numpy() - _res.vm))),
            "max |Δθ| (deg)": float(np.max(np.abs(_net.res_bus.va_degree.to_numpy() - _res.va_deg))),
        }
    )

    # PyPSA: transformer r, x in per unit on s_nom; capacitor as a ShuntImpedance with b in siemens.
    for _tap, _shift in [(0.925, 0.0), (1.0375, 0.0), (1.0, 12.0)]:
        _n = cases.to_pypsa(five)
        _n.add("Bus", "6", v_nom=xf_rating["vn_lv_kv"])
        _n.add("Load", "D6", bus="6", p_set=RIVERSIDE_LOAD_MVA.real, q_set=RIVERSIDE_LOAD_MVA.imag)
        _n.add("ShuntImpedance", "C6", bus="6", b=CAP_MVAR / xf_rating["vn_lv_kv"] ** 2)  # Q = b V^2, positive b is capacitive
        _n.add(
            "Transformer", "T56", bus0="5", bus1="6", s_nom=xf_rating["sn_mva"], r=xf_params["r_pu"],
            x=xf_params["x_pu"], tap_ratio=_tap, phase_shift=_shift,
        )
        _n.pf()
        _res, _ = solve_six_bus(_tap, CAP_MVAR, shift_deg=_shift)
        _rows.append(
            {
                "tool": "PyPSA", "setting": f"tap_ratio={_tap}, phase_shift={_shift:+.0f}", "MATPOWER tap": _tap,
                "max |ΔV| (pu)": float(np.max(np.abs(_n.buses_t.v_mag_pu.iloc[0].to_numpy() - _res.vm))),
                "max |Δθ| (deg)": float(np.max(np.abs(np.degrees(_n.buses_t.v_ang.iloc[0].to_numpy()) - _res.va_deg))),
            }
        )
    verification_table = pl.DataFrame(_rows)
    _worst_v = verification_table["max |ΔV| (pu)"].max()
    _worst_a = verification_table["max |Δθ| (deg)"].max()
    _ok = _worst_v < 5e-5 and _worst_a < 5e-5
    mo.vstack(
        [
            verification_table,
            mo.callout(
                mo.md(
                    f"**{'Agreement' if _ok else 'Mismatch'}.** Across {verification_table.height} cases the largest voltage "
                    f"difference is {_worst_v:.1e} pu and the largest angle difference {_worst_a:.1e}°, "
                    f"{'well inside' if _ok else 'outside'} four-decimal agreement."
                ),
                kind="success" if _ok else "danger",
            ),
        ]
    )
    return (pandapower_tap_model,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** A 50 MVA, 138/13.8 kV three-phase transformer is short-circuit tested from the HV side at
    rated current. The readings are 11.04 kV (line to line) and 300 kW (three-phase). What is $x_\text{eq}$ in per
    unit on the transformer's own rating?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("x_eq (pu, own base)")
    return (ex1,)


@app.cell(hide_code=True)
def _(ex1):
    _z = 11.04 / 138.0
    _r = 0.300 / 50.0
    _x = np.sqrt(_z**2 - _r**2)
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _x, hint="|z| = V_sc / V_rated at rated current; r = P_sc / S_rated."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    At rated current, $|z_\text{{eq}}| = V_\text{{sc}}/V_\text{{rated}} = 11.04/138 = {_z:.4f}$ pu (so `vk_percent` is
    {100 * _z:.2f}), and $r_\text{{eq}} = P_\text{{sc}}/S_\text{{rated}} = 0.3/50 = {_r:.4f}$ pu (`vkr_percent` {100 * _r:.2f}).
    Then $x_\text{{eq}} = \sqrt{{{_z:.4f}^2 - {_r:.4f}^2}} = {_x:.5f}$ pu. With $X/R = {_x / _r:.1f}$, the resistance
    changes $|z|$ by only {100 * (_z - _x) / _z:.2f}%.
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
    **Exercise 2.** Convert the Exercise 1 reactance to the 100 MVA system base used in power flow
    (the voltage bases equal the rated voltages).
    """)
    return


@app.cell
def _():
    ex2 = answer_box("x_eq (pu, 100 MVA base)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _x_own = np.sqrt((11.04 / 138.0) ** 2 - (0.300 / 50.0) ** 2)
    _x_sys = _x_own * 100.0 / 50.0
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _x_sys, hint="z_new = z_old × (S_base,new / S_base,old) when voltage bases match."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $x_\text{{sys}} = x_\text{{own}} \cdot S_\text{{sys}}/S_\text{{rated}} = {_x_own:.5f} \times 100/50 = {_x_sys:.5f}$ pu.
    A smaller transformer has a *larger* per-unit impedance on the common base: the same percent impedance
    corresponds to more ohms. This is the value that goes in the `x` column of a MATPOWER-style branch table, and
    PyPSA would instead take `x` $= {_x_own:.5f}$ with `s_nom = 50`.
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
    **Exercise 3.** A transformer branch has $z = j0.1$ pu and an off-nominal ratio $a = 1.05$ at bus $i$. What is
    the susceptance $B$ (pu) of the $\pi$-equivalent shunt element at bus $i$? Watch the sign.
    """)
    return


@app.cell
def _():
    ex3 = answer_box("B of tap-side shunt (pu)")
    return (ex3,)


@app.cell(hide_code=True)
def _(ex3, tap_pi_elements):
    _ser, _sh_i, _sh_j = tap_pi_elements(1 / 0.1j, 1.05)
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _sh_i.imag, hint="Shunt at the tap side is y(1 − a)/a²; y = 1/(j0.1) = −j10."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $y = 1/(j0.1) = -j10$. The tap-side shunt is $y(1-a)/a^2 = -j10 \times (-0.05)/1.1025$, a susceptance of
    $B = {_sh_i.imag:+.4f}$ pu (capacitive). The other shunt $y(a-1)/a$ has $B = {_sh_j.imag:+.4f}$ pu (inductive), and the
    series element $y/a$ has $B = {_ser.imag:+.4f}$ pu. Adding the series element and each end's shunt reproduces
    $\operatorname{{Im}} Y_{{ii}} = \operatorname{{Im}}(y/a^2) = {(1 / 0.1j / 1.05**2).imag:+.4f}$ and $Y_{{jj}} = y = -j10$.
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
    **Exercise 4.** A pandapower transformer has `tap_side="lv"`, `tap_neutral=0`, `tap_step_percent=1.25` and
    `tap_pos=2`. What MATPOWER `tap` ratio, placed at the HV bus, reproduces it?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("MATPOWER tap at HV bus")
    return (ex4,)


@app.cell(hide_code=True)
def _(CAP_MVAR, ex4, pandapower_tap_model, solve_six_bus):
    _a, _zs = pandapower_tap_model(2, 0, 1.25, "lv")
    _with, _ = solve_six_bus(_a, CAP_MVAR, z_scale=_zs)
    _without, _ = solve_six_bus(_a, CAP_MVAR)
    _dv = float(np.max(np.abs(_with.vm - _without.vm)))
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _a, hint="Stretching the LV winding by n lowers the HV:LV ratio."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    The LV winding is stretched to $n = 1 + 2 \times 0.0125 = 1.025$ times its rating, so the HV:LV ratio in per unit
    is $a = 1/n = {_a:.5f}$. Section G also showed the second half of the translation: pandapower refers the
    percent impedance to the tapped LV voltage, so the per-unit series impedance must be multiplied by
    $n^2 = {_zs:.6f}$ to match to machine precision. Skip that factor and the six-bus voltages (capacitor in service)
    move by up to {_dv:.4f} pu, which fails a four-decimal comparison.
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
    **Exercise 5.** In the section E case, the operator wants to cut the flow through the PST path by 50 MW from its
    $\varphi = 0$ value. Using the DC PSDF, what PST angle (degrees) is needed? Then check it on the slider.
    """)
    return


@app.cell
def _():
    ex5 = answer_box("PST angle (degrees)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5, pst_psdf_mw_per_deg, pst_sweep):
    _phi = -50.0 / pst_psdf_mw_per_deg[-1]
    _ac = pst_sweep.filter(pl.col("shift_deg") == round(_phi))["p_PST"][0]
    _p0 = pst_sweep.filter(pl.col("shift_deg") == 0)["p_PST"][0]
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _phi, hint="Δf = PSDF × φ; the PSDF on the PST's own branch is negative."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    The PSDF on the PST branch is {pst_psdf_mw_per_deg[-1]:+.4f} MW/°, so $\varphi = -50/({pst_psdf_mw_per_deg[-1]:.4f})
    = {_phi:+.2f}°$. At the nearest whole degree, {round(_phi)}°, the AC solution moves the PST path from {_p0:.1f} MW to
    {_ac:.1f} MW, a change of {_ac - _p0:+.1f} MW. The DC factor is a good first guess; an operator would then
    trim the angle using the measured flow.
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
    **Exercise 6 (concept).** Two 150 MVA, 230/115 kV transformers with equal impedance are paralleled between the
    same pair of buses. One is Yy0 and the other Yd1. What happens when both are energized with no load?
    Estimate the current in per unit of rating.
    """)
    return


@app.cell(hide_code=True)
def _(xf_params):
    _z = xf_params["r_pu"] + 1j * xf_params["x_pu"]
    _drive = abs(1 - np.exp(-1j * np.deg2rad(30)))
    _i_circ = _drive / abs(2 * _z)
    mo.accordion(
        {
            "Solution": mo.md(
                rf"""
    The two units try to impose LV voltages 30° apart on the same bus. Around the loop formed by the two
    transformers the net driving voltage is $|1 - e^{{-j30°}}| = {_drive:.4f}$ pu, and the only thing limiting the
    current is the two series impedances, $2|z| = {2 * abs(_z):.3f}$ pu on the 150 MVA base. The circulating current
    is about ${_i_circ:.2f}$ pu, {_i_circ:.1f} times rated current with no load connected, so protection trips
    immediately. Paralleled transformers must have the same clock number (and matching ratios and taps, or a
    smaller circulating current flows for the same reason). In the Y-bus this shows up as two branches with
    different `shift_deg` between the same buses.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: the two-port of a tap-changing phase shifter

    Complete `my_branch_ybus` below. It receives the series resistance `r` and reactance `x` (pu), the **total**
    line charging `b` (pu), the off-nominal ratio `a` and the phase shift `phi_deg` (degrees). Return the
    $2\times 2$ complex matrix $\begin{bmatrix} Y_{ff} & Y_{ft} \\ Y_{tf} & Y_{tt}\end{bmatrix}$ using the MATPOWER
    convention: the ideal transformer $t = a\,e^{j\varphi}$ sits at the from bus, and the charging $b/2$ sits at both
    ends of the series impedance on the non-tap side of the ideal transformer.

    The check compares your matrix with `powersys.build_ybus` on five branches, including a pure tap, a pure phase
    shift, and one with both plus charging.
    """)
    return


@app.cell
def _():
    def my_branch_ybus(r: float, x: float, b: float, a: float, phi_deg: float) -> np.ndarray | None:
        """Two-port admittance matrix of a branch with off-nominal tap and phase shift.

        Args:
            r: Series resistance, pu.
            x: Series reactance, pu.
            b: Total line charging susceptance, pu.
            a: Off-nominal tap ratio at the from bus.
            phi_deg: Phase shift in degrees.

        Returns:
            The 2 x 2 complex matrix, or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: t = a * exp(j phi); y = 1/(r + jx); Ytt = y + jb/2; Yff = Ytt / |t|^2;
        # Yft = -y / conj(t); Ytf = -y / t.
        return None

    return (my_branch_ybus,)


@app.cell(hide_code=True)
def _(my_branch_ybus):
    checkpoint_branches = pl.DataFrame(
        {
            "r": [0.01, 0.002, 0.005, 0.0, 0.01],
            "x": [0.10, 0.0667, 0.05, 0.02, 0.08],
            "b": [0.0, 0.0, 0.10, 0.0, 0.05],
            "a": [1.0, 1.05, 0.975, 1.0, 1.03],
            "phi_deg": [0.0, 0.0, 0.0, 10.0, -15.0],
        }
    )
    _results = []
    for _row in checkpoint_branches.iter_rows(named=True):
        _ref = build_ybus(
            2,
            pl.DataFrame(
                {
                    "from_bus": [0], "to_bus": [1], "r": [_row["r"]], "x": [_row["x"]], "b": [_row["b"]],
                    "tap": [_row["a"]], "shift_deg": [_row["phi_deg"]],
                }
            ),
        )
        _yours = my_branch_ybus(_row["r"], _row["x"], _row["b"], _row["a"], _row["phi_deg"])
        _results.append(None if _yours is None else float(np.max(np.abs(np.asarray(_yours) - _ref))))
    if any(_e is None for _e in _results):
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_branch_ybus` above."), kind="neutral")
        _table = checkpoint_branches
    else:
        _table = checkpoint_branches.with_columns(pl.Series("max abs error", _results))
        _err = np.max(_results)  # np.max propagates NaN, so a NaN answer fails
        _out = mo.callout(
            mo.md(
                f"**Pass.** All five branches match the reference (max abs difference {_err:.2e})."
                if _err < 1e-10
                else f"**Not yet.** Max abs difference is {_err:.3e}. Check which diagonal gets $1/|t|^2$ and "
                "which off-diagonal gets the conjugate."
            ),
            kind="success" if _err < 1e-10 else "danger",
        )
    mo.vstack([_table, _out])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Reference solution": mo.md(
                r"""
    ```python
    def my_branch_ybus(r, x, b, a, phi_deg):
        t = a * np.exp(1j * np.deg2rad(phi_deg))
        y = 1 / (r + 1j * x)
        ytt = y + 0.5j * b
        return np.array([
            [ytt / (t * np.conj(t)), -y / np.conj(t)],
            [-y / t,                 ytt],
        ])
    ```
    Self-checks: with `phi_deg = 0` the matrix is symmetric; with `a = 1, phi_deg = 0` it is the line model
    from week 7; and with `b = 0` the row sums are the $\pi$ shunts $y(1-a)/a^2$ and $y(a-1)/a$ from section C.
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
    | Schaum's Electric Circuits (Nahvi & Edminister) | Mutual inductance and transformers: ideal transformer, referred impedance |
    | Schaum's Electric Power Systems (Nasar) | Transformers (equivalent circuit, tests, per unit); regulating transformers in load flow |
    | Mohan, *Electric Power Systems: A First Course* | Transformers in power systems: equivalent circuit, per-unit model, tap-changing and phase-shifting transformers |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Power transformers: equivalent circuits, per unit, three-phase connections and phase shift, regulating transformers; power flow chapter on control of power flow with tap-changing and phase-shifting transformers (PowerWorld examples) |
    | Optional: Schaum's Electric Machines and Electromechanics | Transformers: open-circuit and short-circuit tests, efficiency, regulation |

    **Next week:** symmetrical components and fault analysis. The wye-delta shift from section F reappears
    there, applied with opposite signs to the positive- and negative-sequence networks.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'circuits',
                14,
                'Sections 14.7 to 14.10 (linear transformer, ideal transformer, autotransformer, reflected impedance): 4 solved problems',
                'Equivalent circuit and per-unit model',
            ),
            (
                'basic_circuits',
                16,
                'Air-core transformer and autotransformer sections: 3 problems',
                'Equivalent circuit',
            ),
            (
                'nasar',
                8,
                'Section 8.6 (bus voltage specification and regulation): 2 solved problems; Nasar has no transformer section, so these practise the regulation target that the tap controls',
                'Tap slider view and checkpoint',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
