import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Week 5: Energy sources and transmission line parameters")

with app.setup:
    import marimo as mo
    import numpy as np
    import pandapower as pp
    import plotly.graph_objects as go
    import polars as pl
    from plotly.subplots import make_subplots
    from scipy.special import gamma as gamma_fn

    from powersys.plotting import PALETTE
    from powersys.ui import answer_box, check_answer, problem_set, show_chart, stat_row, terms


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Week 5: Energy sources and transmission line parameters

    **Phase 2, Power systems.** Time budget: 5 to 6 hours (about 1.5 hours on part 1, the rest on part 2).

    Part 1 is a short reading guide to generation technologies, with two small models that connect weather to
    megawatts: a wind turbine power curve with a Weibull wind-speed distribution, and a PV output model
    with irradiance and temperature. Part 2 derives the four per-length parameters of an overhead line from
    the tower geometry: resistance $r$, inductance $L$ (giving the series reactance $x = \omega L$),
    capacitance $C$ (giving the shunt susceptance $b = \omega C$), and the conductance $g$, which is
    usually neglected. These are the numbers in every line record you have seen in PyPSA or Plexos.

    **How to use this notebook.** Read a section, move the controls until the figure matches your intuition,
    then do the exercises. Each exercise has an answer box that checks your number and a collapsed solution.

    | Section | Idea | Payoff later |
    |:---|:---|:---|
    | 1A | Generation technologies: what to read and why it matters to the grid | Forecasting (ECE480A9) |
    | 1B | Wind power curve, cube law, capacity factor from a Weibull distribution | Renewable forecasting |
    | 1C | PV output vs. irradiance and cell temperature | Renewable forecasting |
    | 1D | Inverter-based resources have no inherent inertia | Frequency dynamics (week 14) |
    | 2A | Series resistance, temperature, skin effect | Losses, line ratings |
    | 2B | Inductance from geometry: GMR, transposition, $D_\text{eq}$, bundling | $x$ in every network model; PTDFs |
    | 2C | Capacitance and shunt susceptance $b$ | Charging, Ferranti effect (week 6) |
    | 2D | Tower geometry explorer: $x$, $b$, $Z_c$, SIL | Line models (week 6) |
    | 2E | Why $b$ is an independent parameter; check against pandapower's line library | Reading network data |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Part 1. Energy sources and renewables

    ## 1A. Reading guide

    Read the energy-sources chapter in Mohan (or the corresponding Glover sections) with one question in
    mind for each technology: **how does it connect to the grid, and what does that imply for control?**

    | Technology | Energy conversion | Grid interface | What to note |
    |:---|:---|:---|:---|
    | Hydro | Water head to turbine to synchronous generator | Synchronous machine | Fast ramping, large inertia, energy-limited by reservoir |
    | Coal and gas steam | Combustion to steam turbine | Synchronous machine | Slow ramping, minimum-load limits |
    | Gas combustion turbine, combined cycle | Brayton cycle (plus steam bottoming cycle) | Synchronous machine | Heat rate vs. load; start-up times |
    | Nuclear | Fission heat to steam turbine | Synchronous machine | Runs at constant output |
    | Wind | Kinetic energy of air to rotor | Mostly power-electronic converter | Cube law; variability; curtailment |
    | Solar PV | Photons to DC in semiconductor | Inverter | Irradiance and temperature; no rotating mass |
    | Battery storage | Electrochemical | Inverter | Four-quadrant control; state of charge |

    The market behavior you know (heat rates, ramp limits, minimum run times, curtailment) is the economic
    shadow of these physical facts. The grid-facing distinction that matters most for the rest of this
    course is the **grid interface** column: synchronous machines versus inverters (section 1D).

    ## 1B. Wind turbine power curve

    The power in wind crossing a rotor of swept area $A$ is $\tfrac12 \rho A v^3$. A turbine extracts a
    fraction $C_p$ of it, bounded above by the Betz limit $16/27$:

    $$P(v) = \tfrac12 \rho A C_p v^3 .$$

    A real turbine follows this **cube law** between the **cut-in** speed (too little power to overcome
    losses) and the **rated** speed, where the generator and converter reach their rating and the blades
    pitch to hold output flat. Above the **cut-out** speed the turbine shuts down to protect itself. The
    model below uses a 120 m rotor, $C_p = 0.45$ held constant, a 3.6 MW rating, cut-in at 3 m/s and
    cut-out at 25 m/s; the rated speed follows from where the cube-law curve meets the rating.

    Wind speed at a site is commonly modeled with a **Weibull** distribution with shape $k$ (about 2 for
    many sites) and scale $c$, related to the mean by $\bar v = c\,\Gamma(1 + 1/k)$. The **capacity
    factor** is expected output over rated output, $\text{CF} = \int P(v) f(v)\,dv / P_\text{rated}$.
    The model ignores wake, electrical and availability losses, so it overstates real capacity factors.
    """)
    return


@app.cell
def _():
    AIR_DENSITY = 1.225  # kg/m^3, sea level at 15 C
    TURBINE = {"rotor_m": 120.0, "cp": 0.45, "rated_mw": 3.6, "cut_in": 3.0, "cut_out": 25.0}

    def turbine_power_mw(v: np.ndarray | float, turbine: dict = TURBINE) -> np.ndarray:
        """Power curve of the model turbine: cube law, capped at rating, zero outside cut-in to cut-out.

        Args:
            v: Hub-height wind speed(s) in m/s.
            turbine: Rotor diameter, power coefficient, rating and cut-in/cut-out speeds.

        Returns:
            Electrical output in MW.
        """
        v = np.asarray(v, dtype=float)
        area = np.pi * turbine["rotor_m"] ** 2 / 4
        cube = 0.5 * AIR_DENSITY * area * turbine["cp"] * v**3 / 1e6
        running = (v >= turbine["cut_in"]) & (v < turbine["cut_out"])
        return np.where(running, np.minimum(cube, turbine["rated_mw"]), 0.0)

    def weibull_pdf(v: np.ndarray, mean: float, k: float) -> np.ndarray:
        """Weibull probability density with a given mean and shape.

        Args:
            v: Wind speeds in m/s.
            mean: Mean wind speed in m/s.
            k: Shape parameter.

        Returns:
            Density in 1/(m/s).
        """
        c = mean / gamma_fn(1 + 1 / k)
        return k / c * (v / c) ** (k - 1) * np.exp(-((v / c) ** k))

    rated_speed = (
        TURBINE["rated_mw"] * 1e6 / (0.5 * AIR_DENSITY * np.pi * TURBINE["rotor_m"] ** 2 / 4 * TURBINE["cp"])
    ) ** (1 / 3)
    return AIR_DENSITY, TURBINE, rated_speed, turbine_power_mw, weibull_pdf


@app.cell
def _():
    wind_speed = mo.ui.slider(0, 30, step=0.5, value=8, label="Wind speed (m/s)", show_value=True)
    wind_mean = mo.ui.slider(4, 11, step=0.25, value=7.0, label="Weibull mean speed (m/s)", show_value=True)
    wind_k = mo.ui.slider(1.4, 3.0, step=0.1, value=2.0, label="Weibull shape k", show_value=True)
    return wind_k, wind_mean, wind_speed


@app.cell(hide_code=True)
def _(TURBINE, rated_speed, turbine_power_mw, weibull_pdf, wind_k, wind_mean, wind_speed):
    def wind_view(v_now: float, mean: float, k: float) -> mo.Html:
        """Power curve with the current operating point, and the Weibull-weighted capacity factor.

        Args:
            v_now: Current wind speed in m/s.
            mean: Weibull mean speed in m/s.
            k: Weibull shape.

        Returns:
            The view.
        """
        v = np.linspace(0, 30, 1201)
        p = turbine_power_mw(v)
        f = weibull_pdf(np.maximum(v, 1e-9), mean, k)
        cf = float(np.trapezoid(p * f, v) / TURBINE["rated_mw"])
        p_now = float(turbine_power_mw(v_now))
        frac_above_cutout = float(np.trapezoid(f[v >= TURBINE["cut_out"]], v[v >= TURBINE["cut_out"]]))

        fig = make_subplots(1, 2, subplot_titles=("Power curve", "Wind distribution and expected output"),
                            specs=[[{}, {"secondary_y": True}]])
        fig.add_scatter(x=v, y=p, name="P(v) (MW)", line=dict(color=PALETTE[0], width=2.5), row=1, col=1)
        fig.add_scatter(x=[v_now], y=[p_now], mode="markers", marker=dict(size=13, color=PALETTE[1]),
                        name="now", row=1, col=1)
        for xv, label in [(TURBINE["cut_in"], "cut-in"), (rated_speed, "rated"), (TURBINE["cut_out"], "cut-out")]:
            fig.add_vline(x=xv, line=dict(color="gray", dash="dot"), annotation_text=label,
                          annotation_position="top", row=1, col=1)
        fig.add_scatter(x=v, y=f, name="Weibull f(v)", line=dict(color=PALETTE[2], width=2.5), row=1, col=2)
        fig.add_scatter(x=v, y=p * f, name="P(v) f(v) (MW per m/s)", fill="tozeroy",
                        line=dict(color=PALETTE[4], width=1.5), row=1, col=2, secondary_y=True)
        fig.update_xaxes(title="Wind speed (m/s)")
        fig.update_yaxes(title="MW", range=[0, 4], row=1, col=1)
        fig.update_yaxes(title="density", row=1, col=2)
        fig.update_yaxes(title="MW per m/s", row=1, col=2, secondary_y=True)

        if p_now == 0 and v_now < TURBINE["cut_in"]:
            regime = "below cut-in, so the turbine is idle"
        elif p_now == 0:
            regime = "above cut-out, so the turbine has shut down"
        elif p_now < TURBINE["rated_mw"]:
            regime = (
                f"in the cube-law region: a 10% higher wind speed would give "
                f"{100 * (1.1**3 - 1):.0f}% more power"
            )
        else:
            regime = "in the rated region: the blades pitch to hold output at the rating"
        return mo.vstack(
            [
                mo.hstack([wind_speed, wind_mean, wind_k], justify="start", wrap=True),
                show_chart(fig, 400),
                stat_row(
                    [
                        (f"{p_now:.2f} MW", f"Output at {v_now} m/s"),
                        (f"{rated_speed:.1f} m/s", "Rated speed (from the cube law)"),
                        (f"{100 * cf:.1f}%", "Capacity factor"),
                        (f"{cf * TURBINE['rated_mw'] * 8.76:.1f} GWh", "Annual energy"),
                    ]
                ),
                mo.md(
                    f"At {v_now} m/s the turbine is {regime}. With a Weibull mean of {mean} m/s and "
                    f"$k$ = {k}, the expected output is {cf * TURBINE['rated_mw']:.2f} MW, a capacity factor of "
                    f"{100 * cf:.1f}%. The orange area on the right is where the energy comes from: the mode of "
                    "the wind distribution sits below rated speed, but the cube law weights the higher speeds. "
                    f"The probability of exceeding cut-out is {100 * frac_above_cutout:.2f}%. Raise $k$ to narrow "
                    "the distribution at the same mean and watch the capacity factor change."
                ),
                terms(
                    r"**cut-in / rated / cut-out**: speeds where output starts, reaches the rating, and stops "
                    r"&ensp;|&ensp; $C_p$: power coefficient, at most $16/27$ (Betz) &ensp;|&ensp; "
                    r"**capacity factor**: average output over rated output"
                ),
            ]
        )

    wind_view(wind_speed.value, wind_mean.value, wind_k.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1C. Solar PV output

    A simple PV plant model scales nameplate output (rated at standard test conditions, STC: 1000 W/m²
    and 25 °C cell temperature) by irradiance $G$ and corrects for cell temperature:

    $$P = P_\text{STC}\,\frac{G}{1000}\,\big[1 + \gamma\,(T_\text{cell} - 25)\big], \qquad
    T_\text{cell} = T_\text{amb} + \frac{\text{NOCT} - 20}{800}\,G ,$$

    with temperature coefficient $\gamma \approx -0.35\%$/°C for crystalline silicon and nominal operating
    cell temperature NOCT $\approx 45$ °C. Output is close to linear in irradiance, and hot cells lose
    output: a sunny summer afternoon produces less than the same irradiance on a cold spring day. The plant
    below is 100 MW (DC) and ignores inverter clipping and soiling.
    """)
    return


@app.cell
def _():
    PV = {"p_stc_mw": 100.0, "gamma_per_c": -0.0035, "noct_c": 45.0}

    def pv_power_mw(g_w_m2: np.ndarray | float, t_amb_c: float, pv: dict = PV) -> tuple[np.ndarray, np.ndarray]:
        """PV plant output from irradiance and ambient temperature.

        Args:
            g_w_m2: Plane-of-array irradiance in W/m^2.
            t_amb_c: Ambient temperature in degrees C.
            pv: Nameplate, temperature coefficient and NOCT.

        Returns:
            (output in MW, cell temperature in degrees C).
        """
        g = np.asarray(g_w_m2, dtype=float)
        t_cell = t_amb_c + (pv["noct_c"] - 20.0) / 800.0 * g
        p = pv["p_stc_mw"] * g / 1000.0 * (1 + pv["gamma_per_c"] * (t_cell - 25.0))
        return np.maximum(p, 0.0), t_cell

    return PV, pv_power_mw


@app.cell
def _():
    pv_irr = mo.ui.slider(0, 1200, step=25, value=850, label="Irradiance G (W/m²)", show_value=True)
    pv_temp = mo.ui.slider(-10, 45, step=1, value=30, label="Ambient temperature (°C)", show_value=True)
    return pv_irr, pv_temp


@app.cell(hide_code=True)
def _(PV, pv_irr, pv_power_mw, pv_temp):
    def pv_view(g_now: float, t_amb: float) -> mo.Html:
        """PV output against irradiance at several ambient temperatures, with the current point.

        Args:
            g_now: Current irradiance in W/m^2.
            t_amb: Current ambient temperature in degrees C.

        Returns:
            The view.
        """
        g = np.linspace(0, 1200, 241)
        fig = go.Figure()
        for t, color, dash in [(0.0, PALETTE[5], "dot"), (25.0, "gray", "dash"), (40.0, PALETTE[1], "dot")]:
            fig.add_scatter(x=g, y=pv_power_mw(g, t)[0], name=f"T_amb = {t:.0f} °C",
                            line=dict(color=color, dash=dash, width=1.5))
        fig.add_scatter(x=g, y=pv_power_mw(g, t_amb)[0], name=f"T_amb = {t_amb} °C (now)",
                        line=dict(color=PALETTE[0], width=3))
        p_now, t_cell = pv_power_mw(g_now, t_amb)
        p_now, t_cell = float(p_now), float(t_cell)
        p_25 = PV["p_stc_mw"] * g_now / 1000.0
        fig.add_scatter(x=[g_now], y=[p_now], mode="markers", marker=dict(size=13, color=PALETTE[1]), name="now")
        fig.update_xaxes(title="Irradiance (W/m²)")
        fig.update_yaxes(title="Output (MW)")
        derate = 100 * (p_now / p_25 - 1) if p_25 > 0 else 0.0
        span = [100 * (float(pv_power_mw(1000.0, t)[0]) / PV["p_stc_mw"] - 1) for t in (-10.0, 45.0)]
        return mo.vstack(
            [
                mo.hstack([pv_irr, pv_temp], justify="start", gap=2),
                show_chart(fig, 380),
                stat_row(
                    [
                        (f"{p_now:.1f} MW", "Output"),
                        (f"{t_cell:.1f} °C", "Cell temperature"),
                        (f"{derate:+.1f}%", "Temperature effect vs. 25 °C cell"),
                    ]
                ),
                mo.md(
                    f"At {g_now} W/m² and {t_amb} °C ambient the cells run at {t_cell:.1f} °C, "
                    f"{t_cell - 25:+.1f} °C from the STC reference, which changes output by {derate:+.1f}% "
                    f"relative to a 25 °C cell, for {p_now:.1f} MW. At 1000 W/m² the temperature effect runs "
                    f"from {span[0]:+.1f}% at -10 °C ambient to {span[1]:+.1f}% at 45 °C, while irradiance "
                    "moves output from zero to full scale. For forecasting this means irradiance error "
                    "dominates, and temperature is a second-order input."
                ),
                terms(
                    r"**STC**: 1000 W/m², 25 °C cell &ensp;|&ensp; **NOCT**: cell temperature at 800 W/m², 20 °C "
                    r"ambient &ensp;|&ensp; $\gamma$: fractional power change per °C of cell temperature"
                ),
            ]
        )

    pv_view(pv_irr.value, pv_temp.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1D. Inverter-based resources and inertia

    A synchronous generator's rotor turns in lockstep with grid frequency and stores kinetic energy
    $\tfrac12 J\omega^2$. When a large unit trips, every other synchronous rotor slows slightly and
    releases some of that energy **automatically**, through physics rather than control. That slows the
    initial rate of change of frequency and buys time for governors to respond.

    Wind (with a full converter), solar PV and batteries connect through **inverters**: power-electronic
    switches that synthesize a current waveform under software control. The DC side is decoupled from grid
    frequency, so an inverter-based resource contributes **no inherent inertia**. It can be programmed to
    respond to frequency (fast frequency response, "synthetic inertia", grid-forming control), but that
    response is a control design choice with measurement and actuation delays. Grids with a high share of
    inverter-based resources therefore see faster frequency excursions after a contingency, which is one
    driver of the frequency-response products in ancillary service markets.

    Week 14 makes this quantitative with the swing equation $\tfrac{2H}{\omega_s}\,\ddot\delta = P_m - P_e$,
    where $H$ is the inertia constant. Reinforcement learning for frequency control (ECE480A9) starts there.

    # Part 2. Transmission line parameters from geometry

    A three-phase overhead line is described, per phase and per unit length, by four parameters:

    | Parameter | Physics | Network-model quantity |
    |:---|:---|:---|
    | $r$ (Ω/km) | Conductor resistivity, cross-section, temperature | Series resistance, losses |
    | $L$ (H/km) | Magnetic flux linking the conductors | Series reactance $x = \omega L$ |
    | $C$ (F/km) | Electric field between conductors and to ground | Shunt susceptance $b = \omega C$ |
    | $g$ (S/km) | Leakage across insulators, corona | Usually set to 0 |

    ## 2A. Resistance

    DC resistance is $R = \rho \ell / A$. Three corrections take it to the AC value used in a model:

    - **Temperature.** Resistance rises roughly linearly: $R_2 = R_1 (T + t_2)/(T + t_1)$ with
      $T = 228.1$ °C for aluminum (234.5 °C for annealed copper). Conductors are rated at 50 to 75 °C, not 20 °C.
    - **Stranding.** Helical strands are longer than the conductor, adding 1 to 2%.
    - **Skin effect.** AC current crowds toward the outer surface, reducing the effective area. The
      characteristic depth is $\delta = \sqrt{2\rho/(\omega\mu_0)}$. In ACSR (aluminum conductor, steel
      reinforced) most current is carried by the outer aluminum layers anyway, and at 60 Hz the increase is a
      few percent. Conductor tables list AC resistance at a stated temperature, which already includes it.
    """)
    return


@app.cell
def _():
    MU0 = 4e-7 * np.pi  # H/m, permeability of free space
    EPS0 = 8.8541878128e-12  # F/m, permittivity of free space
    C_LIGHT = 1 / np.sqrt(MU0 * EPS0)  # m/s
    F_HZ = 60.0  # North American system frequency
    return C_LIGHT, EPS0, F_HZ, MU0


@app.cell
def _(F_HZ, MU0):
    # A 795 kcmil all-aluminum cross-section (the aluminum area of ACSR "Drake").
    _rho_al_20 = 2.83e-8  # ohm m, hard-drawn aluminum at 20 C
    _area_m2 = 795 * 0.5067e-6  # 1 kcmil = 0.5067 mm^2
    _stranding = 1.02  # strands spiral, so they are about 2% longer than the conductor
    _r20 = _rho_al_20 / _area_m2 * 1e3 * _stranding  # ohm/km
    _r75 = _r20 * (228.1 + 75) / (228.1 + 20)
    _skin_depth_mm = np.sqrt(2 * _rho_al_20 / (2 * np.pi * F_HZ * MU0)) * 1e3
    _radius_mm = 28.14 / 2  # Drake outside diameter 28.14 mm
    # Reactance of the same conductor (tabulated GMR 11.37 mm) on a flat 230 kV tower with 7 m spacing.
    _x_per_km = 2 * np.pi * F_HZ * 2e-7 * np.log(7 * 2 ** (1 / 3) / 0.01137) * 1e3
    mo.md(
        f"""
    **Worked example.** A 795 kcmil aluminum cross-section has area {_area_m2 * 1e6:.1f} mm². With
    $\\rho = 2.83\\times10^{{-8}}\\ \\Omega$·m and 2% stranding, its DC resistance at 20 °C is
    {_r20:.4f} Ω/km. At a 75 °C operating temperature it rises by a factor {(228.1 + 75) / (228.1 + 20):.3f}
    to {_r75:.4f} Ω/km. The 60 Hz skin depth in aluminum is {_skin_depth_mm:.1f} mm, comparable to the
    conductor's {_radius_mm:.2f} mm radius, so the current distribution is somewhat nonuniform and the AC
    resistance is a few percent above the DC value. A 100 km line of this conductor has about
    {_r75 * 100:.1f} Ω per phase. On a flat 230 kV tower with 7 m phase spacing its reactance is
    {_x_per_km:.3f} Ω/km (section 2B), an $X/R$ ratio of {_x_per_km / _r75:.1f} even at 75 °C. Bundled EHV
    lines sit higher, because resistance per phase falls with the number of subconductors faster than
    reactance does, which is the range in which
    DC power flow's neglect of $R$ works.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2B. Inductance from geometry

    **One conductor.** A long straight conductor of radius $r$ carrying current $I$ has flux linkage from
    the field inside it ($\mu_0 I/8\pi$ per meter, for uniform current density) and from the field outside
    it out to a distance $D$ ($\tfrac{\mu_0 I}{2\pi}\ln(D/r)$). Adding the two and using
    $\tfrac14 = -\ln e^{-1/4}$:

    $$\lambda = \frac{\mu_0 I}{2\pi}\ln\frac{D}{r e^{-1/4}} = 2\times10^{-7}\, I \ln\frac{D}{\text{GMR}} .$$

    The **geometric mean radius** $\text{GMR} = r e^{-1/4} \approx 0.7788\,r$ for a solid round conductor
    folds the internal flux into an equivalent thin tube. For stranded conductors the manufacturer
    tabulates GMR directly.

    **Three phases, transposed.** For a balanced three-phase line, the inductance per phase is

    $$L = 2\times10^{-7}\ln\frac{D_\text{eq}}{\text{GMR}}\ \text{H/m}, \qquad
    D_\text{eq} = \sqrt[3]{D_{ab}D_{bc}D_{ca}} .$$

    The formula is exact for an equilateral triangle. For other layouts (a flat horizontal tower, for example)
    the outer phases see different mutual flux than the middle one, so the line is **transposed**: each
    phase takes each position for a third of the length, and $D_\text{eq}$ is the geometric mean of the
    three spacings. For a flat layout with adjacent spacing $D$, $D_\text{eq} = D\sqrt[3]{2} \approx 1.26 D$.

    **Bundling.** EHV lines use 2, 3 or 4 subconductors per phase, spaced tens of centimeters apart. A bundle
    of $n$ subconductors on a circle of radius $A$ behaves like one conductor with

    $$\text{GMR}_b = \sqrt[n]{n\,\text{GMR}\,A^{n-1}}, \qquad A = \frac{d}{2\sin(\pi/n)},$$

    where $d$ is the spacing between adjacent subconductors. For $n = 2$ this is $\sqrt{\text{GMR}\,d}$.
    A larger effective radius lowers $L$ (and raises $C$), which lowers the surge impedance and raises the
    power the line can carry. Bundling also lowers the surface electric field, which limits corona loss and
    audible noise; that is the original reason for it at 345 kV and above.

    ## 2C. Capacitance and shunt susceptance

    The electric field gives the same logarithm, but the charge sits on the conductor surface, so there is no
    internal term and the **outer radius** replaces GMR:

    $$C = \frac{2\pi\varepsilon_0}{\ln(D_\text{eq}/r_\text{eq})}\ \text{F/m (line to neutral)}, \qquad
    b = \omega C ,$$

    with $r_\text{eq} = \sqrt[n]{n\,r\,A^{n-1}}$ for a bundle. The earth's presence raises $C$ slightly; that
    correction (the method of images) is in Glover and is left out here.

    The explorer below computes everything from the geometry you set: $x = \omega L$, $b = \omega C$, the
    lossless **characteristic impedance** $Z_c = \sqrt{L/C}$, and the **surge impedance loading**
    $\text{SIL} = V_{LL}^2/Z_c$, the load at which the line's reactive generation and absorption balance
    (week 6). Solid round conductors are assumed, so $\text{GMR} = r e^{-1/4}$.
    """)
    return


@app.cell
def _(EPS0):
    def bundle_radius(radius_m: float, n_sub: int, spacing_m: float) -> float:
        """Equivalent radius of a symmetric bundle, (n * radius * A^(n-1))^(1/n).

        Pass the subconductor GMR to get the bundle GMR (for inductance), or the outer radius to get the
        equivalent radius (for capacitance).

        Args:
            radius_m: Subconductor GMR or outer radius in meters.
            n_sub: Number of subconductors per phase (1 means no bundle).
            spacing_m: Distance between adjacent subconductors in meters.

        Returns:
            Equivalent radius in meters.
        """
        if n_sub == 1:
            return radius_m
        a = spacing_m / (2 * np.sin(np.pi / n_sub))
        return (n_sub * radius_m * a ** (n_sub - 1)) ** (1 / n_sub)

    def line_constants(
        d_eq_m: float, gmr_m: float, radius_m: float, n_sub: int, spacing_m: float, f_hz: float
    ) -> dict[str, float]:
        """Per-phase series inductance and shunt capacitance of a transposed three-phase line.

        Args:
            d_eq_m: Geometric mean phase spacing in meters.
            gmr_m: Subconductor geometric mean radius in meters.
            radius_m: Subconductor outer radius in meters.
            n_sub: Number of subconductors per phase.
            spacing_m: Subconductor spacing in meters.
            f_hz: System frequency in Hz.

        Returns:
            Mapping with l_h_per_m, c_f_per_m, x_ohm_per_km, b_us_per_km, zc_ohm, gmr_b_m and r_eq_m.
        """
        gmr_b = bundle_radius(gmr_m, n_sub, spacing_m)
        r_eq = bundle_radius(radius_m, n_sub, spacing_m)
        l_h = 2e-7 * np.log(d_eq_m / gmr_b)
        c_f = 2 * np.pi * EPS0 / np.log(d_eq_m / r_eq)
        w = 2 * np.pi * f_hz
        return {
            "l_h_per_m": l_h,
            "c_f_per_m": c_f,
            "x_ohm_per_km": w * l_h * 1e3,
            "b_us_per_km": w * c_f * 1e3 * 1e6,
            "zc_ohm": np.sqrt(l_h / c_f),
            "gmr_b_m": gmr_b,
            "r_eq_m": r_eq,
        }

    def phase_positions(layout: str, d_m: float, height_m: float = 20.0) -> np.ndarray:
        """Phase-center coordinates for a flat or equilateral-triangle tower layout.

        Args:
            layout: "Flat (horizontal)" or "Equilateral triangle".
            d_m: Adjacent phase spacing in meters.
            height_m: Height of the lowest phase, for drawing only.

        Returns:
            Array of shape (3, 2) with x, y in meters for phases a, b, c.
        """
        if layout == "Flat (horizontal)":
            return np.array([[-d_m, height_m], [0.0, height_m], [d_m, height_m]])
        return np.array([[-d_m / 2, height_m], [0.0, height_m + d_m * np.sqrt(3) / 2], [d_m / 2, height_m]])

    return bundle_radius, line_constants, phase_positions


@app.cell
def _():
    tower_layout = mo.ui.dropdown(["Flat (horizontal)", "Equilateral triangle"], value="Flat (horizontal)",
                                  label="Layout")
    tower_d = mo.ui.slider(3.0, 15.0, step=0.5, value=7.0, label="Adjacent phase spacing D (m)", show_value=True)
    tower_r = mo.ui.slider(5.0, 25.0, step=0.5, value=14.0, label="Conductor radius (mm)", show_value=True)
    tower_n = mo.ui.dropdown(["1", "2", "3", "4"], value="1", label="Subconductors per phase")
    tower_s = mo.ui.slider(20, 60, step=1, value=45, label="Bundle spacing (cm)", show_value=True)
    tower_kv = mo.ui.dropdown(["115", "138", "230", "345", "500", "765"], value="230", label="Voltage (kV, L-L)")
    return tower_d, tower_kv, tower_layout, tower_n, tower_r, tower_s


@app.cell(hide_code=True)
def _(
    C_LIGHT,
    F_HZ,
    line_constants,
    phase_positions,
    tower_d,
    tower_kv,
    tower_layout,
    tower_n,
    tower_r,
    tower_s,
):
    def tower_view(layout: str, d_m: float, r_mm: float, n_sub: int, s_cm: float, kv: float) -> mo.Html:
        """Tower cross-section, bundle close-up, and the resulting line constants.

        Args:
            layout: Tower layout name.
            d_m: Adjacent phase spacing in meters.
            r_mm: Subconductor radius in millimeters.
            n_sub: Subconductors per phase.
            s_cm: Subconductor spacing in centimeters.
            kv: Line-to-line voltage in kV.

        Returns:
            The view.
        """
        r = r_mm / 1e3
        s = s_cm / 1e2
        pos = phase_positions(layout, d_m)
        dists = [np.linalg.norm(pos[i] - pos[j]) for i, j in [(0, 1), (1, 2), (2, 0)]]
        d_eq = float(np.prod(dists) ** (1 / 3))
        lc = line_constants(d_eq, r * np.exp(-0.25), r, n_sub, s, F_HZ)
        sil = kv**2 / lc["zc_ohm"]
        v_ratio = 1 / np.sqrt(lc["l_h_per_m"] * lc["c_f_per_m"]) / C_LIGHT

        fig = make_subplots(
            1, 3, column_widths=[0.4, 0.25, 0.35],
            subplot_titles=("Tower cross-section (m)", "One phase bundle (cm)", "x and b vs. spacing"),
            specs=[[{}, {}, {"secondary_y": True}]],
        )
        offsets = {1: 0.0, 2: 0.0, 3: np.pi / 2, 4: np.pi / 4}
        a_rad = s / (2 * np.sin(np.pi / n_sub)) if n_sub > 1 else 0.0
        ang = offsets[n_sub] + 2 * np.pi * np.arange(n_sub) / n_sub
        sub = np.c_[a_rad * np.cos(ang), a_rad * np.sin(ang)]
        for k, (name, color) in enumerate(zip("abc", PALETTE[:3], strict=True)):
            fig.add_scatter(x=pos[k, 0] + sub[:, 0], y=pos[k, 1] + sub[:, 1], mode="markers",
                            marker=dict(size=9, color=color), name=f"phase {name}", row=1, col=1)
        tri = np.vstack([pos, pos[:1]])
        fig.add_scatter(x=tri[:, 0], y=tri[:, 1], mode="lines", line=dict(color="lightgray", dash="dot"),
                        showlegend=False, hoverinfo="skip", row=1, col=1)
        fig.update_xaxes(range=[-1.4 * max(d_m, 5), 1.4 * max(d_m, 5)], row=1, col=1)
        fig.update_yaxes(range=[15, 22 + 1.2 * d_m], row=1, col=1)

        t = np.linspace(0, 2 * np.pi, 120)
        for x0, y0 in sub * 100:
            fig.add_scatter(x=x0 + r_mm / 10 * np.cos(t), y=y0 + r_mm / 10 * np.sin(t), mode="lines",
                            fill="toself", line=dict(color=PALETTE[0]), showlegend=False, hoverinfo="skip",
                            row=1, col=2)
        for rad, label, color in [(lc["gmr_b_m"], "GMR_b (inductance)", PALETTE[1]),
                                  (lc["r_eq_m"], "r_eq (capacitance)", PALETTE[2])]:
            fig.add_scatter(x=rad * 100 * np.cos(t), y=rad * 100 * np.sin(t), mode="lines",
                            line=dict(color=color, dash="dash"), name=label, row=1, col=2)
        lim = max(40.0, 1.3 * (a_rad * 100 + r_mm / 10))
        fig.update_xaxes(range=[-lim, lim], row=1, col=2)
        fig.update_yaxes(range=[-lim, lim], scaleanchor="x2", scaleratio=1, row=1, col=2)

        d_sweep = np.linspace(3, 15, 61)
        deq_factor = d_eq / d_m
        sweep = [line_constants(deq_factor * dd, r * np.exp(-0.25), r, n_sub, s, F_HZ) for dd in d_sweep]
        fig.add_scatter(x=d_sweep, y=[q["x_ohm_per_km"] for q in sweep], name="x (Ω/km)",
                        line=dict(color=PALETTE[3], width=2.5), row=1, col=3)
        fig.add_scatter(x=d_sweep, y=[q["b_us_per_km"] for q in sweep], name="b (µS/km)",
                        line=dict(color=PALETTE[4], width=2.5), row=1, col=3, secondary_y=True)
        fig.add_vline(x=d_m, line=dict(color="gray", dash="dash"), row=1, col=3)
        fig.update_xaxes(title="D (m)", row=1, col=3)
        fig.update_yaxes(title="x (Ω/km)", row=1, col=3)
        fig.update_yaxes(title="b (µS/km)", row=1, col=3, secondary_y=True)

        bundle_note = (
            f"The {n_sub}-conductor bundle acts like one conductor with GMR {100 * lc['gmr_b_m']:.1f} cm "
            f"(versus {r_mm * np.exp(-0.25) / 10:.2f} cm for a single subconductor), which is why bundled "
            "EHV lines have lower reactance per km than single-conductor HV lines."
            if n_sub > 1
            else "Add subconductors to see the effective radius grow and $x$ fall."
        )
        return mo.vstack(
            [
                mo.hstack([tower_layout, tower_kv, tower_n], justify="start", gap=2),
                mo.hstack([tower_d, tower_r, tower_s], justify="start", wrap=True),
                show_chart(fig, 420),
                stat_row(
                    [
                        (f"{d_eq:.2f} m", "D_eq"),
                        (f"{lc['x_ohm_per_km']:.4f}", "x (Ω/km)"),
                        (f"{lc['b_us_per_km']:.3f}", "b (µS/km)"),
                        (f"{lc['zc_ohm']:.0f} Ω", "Z_c (lossless)"),
                        (f"{sil:.0f} MW", f"SIL at {kv:.0f} kV"),
                        (f"{v_ratio:.3f}", "1/√(LC) as a fraction of c"),
                    ]
                ),
                mo.md(
                    f"With D_eq = {d_eq:.2f} m the line has $x$ = {lc['x_ohm_per_km']:.4f} Ω/km and "
                    f"$b$ = {lc['b_us_per_km']:.3f} µS/km at {F_HZ:.0f} Hz. Both depend on the logarithm of "
                    "spacing over radius, so doubling the spacing changes them by only a modest fraction: "
                    f"the sweep on the right spans {sweep[0]['x_ohm_per_km']:.3f} to "
                    f"{sweep[-1]['x_ohm_per_km']:.3f} Ω/km over a fivefold range of $D$. {bundle_note} "
                    f"The surge impedance is {lc['zc_ohm']:.0f} Ω, so at {kv:.0f} kV the SIL is {sil:.0f} MW. "
                    "Voltage enters the SIL only through $V^2$, which is why each step up in voltage class "
                    "raises the natural loading by much more than the voltage ratio."
                ),
                terms(
                    r"**GMR**: geometric mean radius, $re^{-1/4}$ for a solid conductor &ensp;|&ensp; "
                    r"$D_\text{eq}$: geometric mean of the three phase spacings &ensp;|&ensp; "
                    r"**bundle**: several subconductors per phase &ensp;|&ensp; $Z_c = \sqrt{L/C}$ &ensp;|&ensp; "
                    r"**SIL** $= V_{LL}^2/Z_c$"
                ),
            ]
        )

    tower_view(tower_layout.value, tower_d.value, tower_r.value, int(tower_n.value), tower_s.value,
               float(tower_kv.value))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2E. Why $b$ is an independent parameter

    Multiply the two formulas:

    $$L\,C = 2\times10^{-7}\ln\frac{D_\text{eq}}{\text{GMR}_b}\cdot\frac{2\pi\varepsilon_0}{\ln(D_\text{eq}/r_\text{eq})}
    = \mu_0\varepsilon_0\,\frac{\ln(D_\text{eq}/\text{GMR}_b)}{\ln(D_\text{eq}/r_\text{eq})} .$$

    Since $\mu_0\varepsilon_0 = 1/c^2$ and the ratio of logarithms is only slightly above 1 (GMR is a bit
    smaller than $r$), the waves on an overhead line travel at very nearly the speed of light, which is what
    the last tile in the explorer shows. For overhead lines, then, $x$ and $b$ are tied together: knowing one
    gives a good estimate of the other.

    That tie is a property of **overhead lines in air**, not of the network model. In a cable the dielectric
    has relative permittivity $\varepsilon_r$ of roughly 2.3 to 3.5 and the conductors are millimeters apart,
    so $C$ is tens of times larger and waves travel at a fraction of $c$. Shunt compensation, earth effects and
    data simplifications break the tie further. So in a network model (PyPSA's `Line.b`, MATPOWER's branch
    $b$, pandapower's `c_nf_per_km`) the shunt susceptance is stored as its **own parameter**. It cannot be
    derived from $x$, and it does not enter the DC power flow at all: PTDFs depend only on $x$. It matters for
    voltage and reactive power, which is where week 6 picks it up.

    The cell below loads pandapower's built-in line library, converts reactance to inductance, and plots $L$
    against $C$ for overhead lines and cables, with the curve $LC = \mu_0\varepsilon_0$ (propagation at
    $c$). pandapower's library comes from European catalog data and lists reactance at **50 Hz**, so the
    conversion uses $\omega = 2\pi\cdot 50$.
    """)
    return


@app.cell
def _(C_LIGHT):
    _types = pl.from_pandas(pp.available_std_types(pp.create_empty_network(), "line").reset_index())
    std_line_types = (
        _types.rename({"index": "name"})
        .with_columns((pl.col("x_ohm_per_km") / (2 * np.pi * 50.0) * 1e3).alias("l_mh_per_km"))
        .with_columns(
            (1 / (pl.col("l_mh_per_km") * 1e-6 * pl.col("c_nf_per_km") * 1e-12).sqrt() / C_LIGHT).alias("v_over_c")
        )
        .select("name", "type", "voltage_rating", "r_ohm_per_km", "x_ohm_per_km", "c_nf_per_km",
                "l_mh_per_km", "v_over_c")
        .sort("type", "v_over_c")
    )
    return (std_line_types,)


@app.cell(hide_code=True)
def _(EPS0, F_HZ, MU0, line_constants, std_line_types):
    _fig = go.Figure()
    for _kind, _label, _color in [("ol", "overhead (ol)", PALETTE[0]), ("cs", "cable (cs)", PALETTE[1])]:
        _d = std_line_types.filter(pl.col("type") == _kind)
        _fig.add_scatter(x=_d["c_nf_per_km"], y=_d["l_mh_per_km"], mode="markers", name=_label,
                         marker=dict(color=_color, size=9), text=_d["name"],
                         hovertemplate="%{text}<br>C = %{x} nF/km<br>L = %{y:.3f} mH/km<extra></extra>")
    _c = np.logspace(np.log10(5), np.log10(600), 200)
    _fig.add_scatter(x=_c, y=MU0 * EPS0 / (_c * 1e-12) * 1e6, mode="lines", name="LC = μ0ε0 (speed c)",
                     line=dict(color="gray", dash="dash"))
    # Two geometries from the explorer, computed from first principles for comparison.
    _ref_pts = {
        "230 kV, single conductor": line_constants(7 * 2 ** (1 / 3), 0.014 * np.exp(-0.25), 0.014, 1, 0.0, F_HZ),
        "500 kV, 3-bundle": line_constants(11 * 2 ** (1 / 3), 0.015 * np.exp(-0.25), 0.015, 3, 0.45, F_HZ),
    }
    for _name, _lc in _ref_pts.items():
        _fig.add_scatter(x=[_lc["c_f_per_m"] * 1e12], y=[_lc["l_h_per_m"] * 1e6], mode="markers+text",
                         marker=dict(symbol="star", size=15, color=PALETTE[2]), text=[_name],
                         textposition="top right", name=_name, showlegend=False)
    _fig.update_xaxes(type="log", title="C (nF/km)")
    _fig.update_yaxes(type="log", title="L (mH/km)")
    _ol = std_line_types.filter(pl.col("type") == "ol")["v_over_c"]
    _cs = std_line_types.filter(pl.col("type") == "cs")["v_over_c"]
    mo.vstack(
        [
            show_chart(_fig, 420),
            mo.md(
                f"pandapower lists {len(_ol)} overhead types and {len(_cs)} cable types. The overhead types have "
                f"$1/\\sqrt{{LC}}$ between {_ol.min():.2f} and {_ol.max():.2f} times $c$ (median "
                f"{_ol.median():.3f}), on top of the dashed line with the two geometric lines from the explorer "
                f"(green stars). The cables sit between {_cs.min():.2f} and {_cs.max():.2f} times $c$, with "
                "capacitance an order of magnitude or more above any overhead line of similar inductance. The "
                "simple formula cannot give a speed above $c$; catalog values that do are typical figures for "
                "an assumed tower rather than calculations from one geometry, so use them as a range check. "
                "Two branches with the same $x$ can have very different $b$, which is why the network model "
                "carries both."
            ),
            std_line_types,
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Market connection

    Only $x$ enters the DC OPF and the PTDF matrix. Bundling and a larger voltage class lower $x$ per km
    (compare the two stars above), and comparing parallel paths at different voltages requires referring
    their ohms to a common voltage (or converting to per unit), which multiplies the 230 kV line's ohms by
    $(500/230)^2$ relative to the 500 kV line's. A 500 kV path therefore takes most of the flow when it
    parallels a 230 kV path of similar length. The shunt $b$, ignored
    by DC models, shows up in AC studies as line charging: hundreds of Mvar on long EHV lines at light load,
    which is the reason for shunt reactors and one source of the voltage constraints that AC-feasibility
    checks add to market solutions.

    ## Exercises

    Work each one on paper first, then type your number in the box. The check accepts answers within 1%.
    Solutions are collapsed under each exercise.

    **Exercise 1.** For the model turbine of section 1B (120 m rotor, $C_p = 0.45$, $\rho = 1.225$
    kg/m³), what is the output in MW at 8 m/s? How much more is it at 9 m/s?
    """)
    return


@app.cell
def _():
    ex1 = answer_box("Output at 8 m/s (MW)")
    return (ex1,)


@app.cell(hide_code=True)
def _(AIR_DENSITY, TURBINE, ex1, turbine_power_mw):
    _p8 = float(turbine_power_mw(8.0))
    _p9 = float(turbine_power_mw(9.0))
    _area = np.pi * TURBINE["rotor_m"] ** 2 / 4
    mo.vstack(
        [
            ex1,
            check_answer(ex1.value, _p8, unit="MW", hint="P = ½ ρ A Cp v³ with A = π D² / 4, then divide by 10⁶."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $A = \pi (120)^2/4 = {_area:.0f}$ m². $P = 0.5 \times {AIR_DENSITY} \times {_area:.0f} \times 0.45
    \times 8^3 = {_p8 * 1e6:.3e}$ W $= {_p8:.3f}$ MW. At 9 m/s it is {_p9:.3f} MW, a factor
    $(9/8)^3 = {(9 / 8) ** 3:.3f}$ higher. A 12.5% rise in wind speed gives {100 * ((9 / 8) ** 3 - 1):.0f}% more
    power, which is why wind forecast errors are amplified in the power forecast below rated speed.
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
    **Exercise 2.** A flat (horizontal) transposed line has 8 m between adjacent phases. What is
    $D_\text{eq}$ in meters?
    """)
    return


@app.cell
def _():
    ex2 = answer_box("D_eq (m)")
    return (ex2,)


@app.cell(hide_code=True)
def _(ex2):
    _deq = (8 * 8 * 16) ** (1 / 3)
    mo.vstack(
        [
            ex2,
            check_answer(ex2.value, _deq, unit="m", hint="The outer phases are 2D apart."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $D_{{ab}} = D_{{bc}} = 8$ m and $D_{{ca}} = 16$ m, so $D_\text{{eq}} = \sqrt[3]{{8 \cdot 8 \cdot 16}}
    = 8\sqrt[3]{{2}} = {_deq:.3f}$ m.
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
    **Exercise 3.** A two-conductor bundle uses subconductors with tabulated GMR 11.4 mm, spaced 45.7 cm
    apart. What is the bundle GMR in centimeters?
    """)
    return


@app.cell
def _():
    ex3 = answer_box("GMR_b (cm)")
    return (ex3,)


@app.cell(hide_code=True)
def _(bundle_radius, ex3):
    _g = bundle_radius(0.0114, 2, 0.457) * 100
    mo.vstack(
        [
            ex3,
            check_answer(ex3.value, _g, unit="cm", hint="For two subconductors, GMR_b = √(GMR · d)."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\text{{GMR}}_b = \sqrt{{0.0114 \times 0.457}} = {_g / 100:.4f}$ m $= {_g:.2f}$ cm, about
    {_g / 1.14:.0f} times the single-conductor GMR. The general formula with $n = 2$ gives the same: $A = d/2$
    and $\sqrt{{2 \cdot \text{{GMR}} \cdot d/2}}$.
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
    **Exercise 4.** A transposed single-conductor line has $D_\text{eq} = 9$ m and conductor GMR 12 mm.
    What is its series reactance at 60 Hz in Ω/km?
    """)
    return


@app.cell
def _():
    ex4 = answer_box("x (Ω/km)")
    return (ex4,)


@app.cell(hide_code=True)
def _(ex4):
    _l = 2e-7 * np.log(9 / 0.012)
    _x = 2 * np.pi * 60 * _l * 1e3
    mo.vstack(
        [
            ex4,
            check_answer(ex4.value, _x, unit="Ω/km", hint="L = 2e-7 ln(D_eq/GMR) H/m; x = ωL; multiply by 1000 for per km."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $\ln(9/0.012) = {np.log(9 / 0.012):.4f}$, so $L = {_l:.4e}$ H/m. Then
    $x = 2\pi(60)(L)(1000) = {_x:.4f}$ Ω/km, inside the usual 0.3 to 0.5 Ω/km range for overhead lines.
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
    **Exercise 5.** A 500 kV line has $x = 0.33$ Ω/km and $b = 5.0$ µS/km. Ignoring resistance, what is its
    surge impedance loading in MW?
    """)
    return


@app.cell
def _():
    ex5 = answer_box("SIL (MW)")
    return (ex5,)


@app.cell(hide_code=True)
def _(ex5):
    _zc = np.sqrt(0.33 / 5.0e-6)
    _sil = 500**2 / _zc
    mo.vstack(
        [
            ex5,
            check_answer(ex5.value, _sil, unit="MW", hint="Z_c = √(x/b) because ω cancels; SIL = kV² / Z_c."),
            mo.accordion(
                {
                    "Solution": mo.md(
                        rf"""
    $Z_c = \sqrt{{L/C}} = \sqrt{{x/b}} = \sqrt{{0.33 / 5.0\times10^{{-6}}}} = {_zc:.1f}\ \Omega$ (the
    per-km and the $\omega$ factors cancel). $\text{{SIL}} = 500^2/{_zc:.1f} = {_sil:.0f}$ MW.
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
    **Exercise 6 (concept).** A colleague proposes filling in missing `b` values in a PyPSA network by
    computing them from each line's `x`, assuming overhead-line physics. When would that work, when would it
    fail, and which results would be affected?
    """)
    return


@app.cell(hide_code=True)
def _(std_line_types):
    # Estimate / catalog = (mu0 eps0 / L) / C = mu0 eps0 / (L C) = (v/c)^2.
    _ol = std_line_types.filter(pl.col("type") == "ol")["v_over_c"] ** 2
    _cs = std_line_types.filter(pl.col("type") == "cs")["v_over_c"] ** 2
    mo.accordion(
        {
            "Solution": mo.md(
                rf"""
    For bare overhead lines in air it works reasonably well: $LC \approx \mu_0\varepsilon_0$, so
    $b \approx \omega^2 \mu_0\varepsilon_0 / x$ per km. Applied to pandapower's overhead types, that
    estimate lands between {_ol.min():.2f} and {_ol.max():.2f} times the catalog $b$. Applied to its cables
    it gives only {_cs.min():.2f} to {_cs.max():.2f} times the catalog $b$: it fails badly for
    underground and submarine cables, whose capacitance per km is an order of magnitude or more higher, and for
    any branch that is not a plain line (series-compensated lines, equivalents from network reduction). The
    error does not affect DC power flow, DC OPF or PTDFs, which use only $x$. It does affect AC power flow:
    line charging, voltage profiles at light load, reactive power requirements, and AC losses. For
    cable-heavy networks (urban grids, offshore wind connections) the voltage results could be wrong by a wide
    margin.
    """
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Checkpoint: line constants of a 345 kV bundled line

    A 345 kV line has a flat (horizontal) layout with **7.5 m** between adjacent phases and is fully
    transposed. Each phase is a **two-conductor bundle** with **45.7 cm** subconductor spacing. Each
    subconductor is a stranded ACSR conductor with **28.14 mm outside diameter** and tabulated
    **GMR 11.37 mm** (use the tabulated GMR, not $re^{-1/4}$). Frequency is 60 Hz.

    Complete `my_line_parameters` so it returns `(x in Ω/km, b in µS/km)` for the geometry dictionary it
    is given. The check compares your function with the reference on this geometry and on a second,
    three-conductor geometry, within 0.5%.
    """)
    return


@app.cell
def _():
    checkpoint_geometry = {
        "phase_spacing_m": 7.5,
        "outside_diameter_mm": 28.14,
        "gmr_mm": 11.37,
        "n_sub": 2,
        "bundle_spacing_m": 0.457,
        "f_hz": 60.0,
    }
    return (checkpoint_geometry,)


@app.cell
def _():
    def my_line_parameters(geom: dict) -> tuple[float, float] | None:
        """Series reactance and shunt susceptance of a flat, transposed, bundled line.

        Args:
            geom: Geometry dictionary with the keys shown in checkpoint_geometry.

        Returns:
            (x in ohm/km, b in microsiemens/km), or None until implemented.
        """
        # Replace this with your implementation.
        # Hint: D_eq = spacing * 2**(1/3); bundle GMR uses the tabulated GMR; r_eq uses the outer radius;
        # L = 2e-7 ln(D_eq / GMR_b); C = 2 pi eps0 / ln(D_eq / r_eq); x = wL, b = wC, then per km.
        return None

    return (my_line_parameters,)


@app.cell
def _(line_constants):
    def reference_line_parameters(geom: dict) -> tuple[float, float]:
        """Reference solution of the line-constants checkpoint.

        Args:
            geom: Geometry dictionary with the keys shown in checkpoint_geometry.

        Returns:
            (x in ohm/km, b in microsiemens/km).
        """
        d_eq = geom["phase_spacing_m"] * 2 ** (1 / 3)
        lc = line_constants(
            d_eq,
            geom["gmr_mm"] / 1e3,
            geom["outside_diameter_mm"] / 2e3,
            geom["n_sub"],
            geom["bundle_spacing_m"],
            geom["f_hz"],
        )
        return lc["x_ohm_per_km"], lc["b_us_per_km"]

    return (reference_line_parameters,)


@app.cell(hide_code=True)
def _(checkpoint_geometry, my_line_parameters, reference_line_parameters):
    _second = checkpoint_geometry | {"phase_spacing_m": 11.0, "n_sub": 3, "bundle_spacing_m": 0.45}
    _cases = [checkpoint_geometry, _second]
    _ref = [reference_line_parameters(g) for g in _cases]
    _yours = [my_line_parameters(g) for g in _cases]
    if any(y is None for y in _yours):
        _out = mo.callout(mo.md("Not attempted yet. Fill in `my_line_parameters` above."), kind="neutral")
    else:
        # np.max propagates NaN, so a NaN answer fails.
        _rel = np.max([abs(float(a) - b) / b for y, r in zip(_yours, _ref, strict=True) for a, b in zip(y, r, strict=True)])
        _ok = _rel < 5e-3
        _out = mo.callout(
            mo.md(
                f"**Pass.** For the 345 kV geometry you get x = {_yours[0][0]:.4f} Ω/km and "
                f"b = {_yours[0][1]:.3f} µS/km; both geometries match the reference within 0.5%."
                if _ok
                else f"**Not yet.** Your largest relative error is {100 * _rel:.2f}%. For the 345 kV geometry you "
                f"returned x = {float(_yours[0][0]):.4f} Ω/km and b = {float(_yours[0][1]):.3f} µS/km. Check "
                "D_eq, which radius goes with which formula, and the per-km and micro conversions."
            ),
            kind="success" if _ok else "danger",
        )
    _out
    return


@app.cell(hide_code=True)
def _(checkpoint_geometry, reference_line_parameters):
    _x, _b = reference_line_parameters(checkpoint_geometry)
    _zc = np.sqrt(_x / (_b * 1e-6))
    mo.accordion(
        {
            "Reference solution": mo.md(
                rf"""
    ```python
    def my_line_parameters(geom):
        eps0 = 8.8541878128e-12
        w = 2 * np.pi * geom["f_hz"]
        d_eq = geom["phase_spacing_m"] * 2 ** (1 / 3)
        n, d = geom["n_sub"], geom["bundle_spacing_m"]
        a = d / (2 * np.sin(np.pi / n))                  # bundle circle radius
        gmr_b = (n * geom["gmr_mm"] / 1e3 * a ** (n - 1)) ** (1 / n)
        r_eq = (n * geom["outside_diameter_mm"] / 2e3 * a ** (n - 1)) ** (1 / n)
        L = 2e-7 * np.log(d_eq / gmr_b)                  # H/m
        C = 2 * np.pi * eps0 / np.log(d_eq / r_eq)       # F/m
        return w * L * 1e3, w * C * 1e3 * 1e6           # ohm/km, uS/km
    ```
    Result for the 345 kV line: $x$ = {_x:.4f} Ω/km and $b$ = {_b:.3f} µS/km, so $Z_c \approx$ {_zc:.0f} Ω and
    SIL $\approx$ {345**2 / _zc:.0f} MW. Week 6 uses parameters close to these for its long-line examples.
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
    | Mohan, *Electric Power Systems: A First Course* | Electric energy and the environment (generation sources); transmission line parameters |
    | Glover, Overbye, Sarma & Birchfield, 7th ed. | Transmission line parameters: resistance, conductance, inductance (solid conductor, composite conductors, GMR, GMD, transposition, bundling), capacitance and the effect of earth; appendix conductor tables |
    | Schaum's Electric Power Systems (Nasar) | Transmission line parameters: solved inductance and capacitance problems, bundled conductors |
    | Schaum's Electric Circuits (Nahvi & Edminister) | Mutual inductance (background for flux linkage between phases) |
    | Glover, 7th ed. | Renewable energy and power electronics overview; power system controls (inertia and frequency response, for later) |

    **Next week:** line models. How long a line can be before a lumped model breaks down: short, medium
    (nominal pi) and long lines, ABCD parameters, the Ferranti effect, surge impedance loading, and how
    PyPSA combines and rescales lines when it clusters a network.
    """)
    return


@app.cell(hide_code=True)
def _():
    problem_set(
        [
            (
                'nasar',
                1,
                'Section 1.3 (major energy sources): read, then 2 solved problems',
                'Part 1, energy sources',
            ),
            (
                'nasar',
                3,
                'Section 3.1 (resistance): 2 solved problems',
                'Series resistance',
            ),
            (
                'nasar',
                3,
                'Section 3.2 (inductance): 4 solved problems, including GMR, GMD of a transposed line and a bundled conductor',
                'Tower geometry view and checkpoint',
            ),
            (
                'nasar',
                3,
                'Section 3.3 (capacitance): 4 solved problems; for each, compute 1/√(LC) and compare with the speed of light',
                'Tower geometry view and checkpoint',
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
