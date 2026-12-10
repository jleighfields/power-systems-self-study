# Power Systems Self-Study Course: Project Brief

This repository holds a set of marimo notebooks for a self-paced course in power systems fundamentals. This file carries the context from the planning conversation so the notebooks can be built without re-deriving it.

## Learner

- Justin Fields, Data Scientist (wholesale electricity markets, portfolio optimization, stochastic optimization for hedging).
- Part-time Systems Engineering PhD student at Colorado State University; working electricy market price forecasting and optimization.
- Strong background in mathematics, statistics, computer science, economics, ML (CNN-LSTM, ARIMA), and LP/MIP optimization.
- Uses PyPSA daily. Knows DC OPF, LMPs, and shift factors from market work but needs formall training.
- Gap: undergraduate EE power systems (ECE461 level). Circuits, ODEs, and trigonometry are rusty.

## Goal

Cover the content of CSU ECE461 Modern Power Systems through self-study so he can take ECE461's dependent course, ECE480A9 Applied AI for Power and Energy Systems, without the formal prerequisite.

## Source materials

Notebooks cite Schaum's chapters by number through `powersys.books`, and the two textbooks by chapter topic. The learner owns the Schaum's
outlines in print, in the editions below; `src/powersys/books.py` holds these citations so every notebook
cites the same edition.

| Book | Edition owned | Role |
| --- | --- | --- |
| Schaum's Electric Circuits (Nahvi & Edminister) | 7th | Phasors, AC power, three-phase, transformers |
| Schaum's Electric Power Systems (Nasar) | single edition | Per-unit, lines, power flow, faults, stability (185 worked problems) |
| Schaum's Differential Equations (Bronson & Costa) | 5th | Second-order ODEs, Laplace, linear systems |
| Schaum's Basic Circuit Analysis (O'Malley) | 2nd | Extra drill on DC and AC circuit analysis, nodal analysis, three-phase, transformers |
| Schaum's Trigonometry (Moyer & Ayres) | 6th | Radians, identities, complex numbers in polar form (week 0) |
| Schaum's Calculus (Mendelson) | 7th | Derivatives and Taylor series for the small-angle approximation and linearization |
| Glover, Overbye, Sarma & Birchfield, Power System Analysis and Design | 7th | ECE461 alternative text; PowerWorld examples; stability and controls chapters |
| Mohan, Electric Power Systems: A First Course | 2012 | ECE461 primary text |

Optional, not owned: Schaum's Feedback and Control Systems, Schaum's Electric Machines and Electromechanics,
Schaum's Laplace Transforms.

Each notebook ends with a problem set from the Schaum's outlines: book, chapter (number, title and first page,
from `powersys.books.CHAPTERS`, transcribed from photos of each book's table of contents), the sections to
work, how many solved problems and of what kind, and which notebook section it reinforces. Individual problem
numbers are not assigned, because the problem pages themselves have not been seen.

## ECE461 Fall 2026 topic order (Prof. Zongjie Wang)

1. Fundamentals: phasors, real and reactive power, power factor and correction, three-phase, per-unit (Mohan Ch. 2)
2. Energy sources and renewables (Ch. 3)
3. Transmission lines: configuration, parameters, distributed-parameter models (Ch. 4)
4. Power flow: admittance matrix, Newton-Raphson (Ch. 5); PowerWorld hands-on
5. Transformers: structure and modeling (Ch. 6)
6. Fault analysis (Ch. 13)

ECE461 this term does not reach stability or dynamics, which ECE480A9 needs.

## ECE480A9 pairings (where each notebook ultimately leads)

| AI/ML topic | Power application |
| --- | --- |
| Unsupervised learning | Fault and anomaly detection |
| Time-series ML | Load and renewable forecasting |
| CNNs | Contingency and security assessment |
| Graph neural networks | State estimation |
| Reinforcement learning | Frequency response and grid control |
| Multi-agent RL | DER coordination |
| Physics-informed NNs | Optimal power flow |
| Neural ODEs | Power system dynamics |
| Bayesian ML | Risk-aware operations |

## 14-week plan (5 to 6 hours per week)

### Phase 1: Circuits (weeks 1 to 3)
- Week 1: nodal analysis in matrix form (precursor to Y-bus); sinusoidal steady state, phasors, impedance, admittance
- Week 2: complex power S = VI*, power triangle, power factor and correction
- Week 3: balanced three-phase, wye/delta, per-phase equivalent; mutual inductance and ideal transformers
- Checkpoint: delta-to-wye per-phase conversion; size a capacitor bank to raise PF from 0.8 to 0.95

### Phase 2: Power systems (weeks 4 to 10)
- Week 4: per-unit system, base changes, one-line diagrams
- Week 5: energy sources and renewables (reading only)
- Weeks 5 to 6: line parameters (series R, X from inductance; shunt B from capacitance), pi model, ABCD parameters
- Weeks 7 to 8: Y-bus construction, AC power flow equations, Newton-Raphson; compare to PyPSA and pandapower; PowerWorld example cases
- Week 9: transformer models including off-nominal taps in Y-bus
- Week 10: symmetrical components and faults (single line-to-ground)
- Checkpoint: hand-written Newton-Raphson matches pandapower bus voltages to four decimal places

### Phase 3: ODEs and dynamics (weeks 11 to 14)
- Week 11: second-order linear ODEs, characteristic roots, damping
- Week 12: Laplace transforms, partial fractions, transfer functions
- Week 13: systems of linear ODEs, state space, eigenvalue stability
- Week 14: swing equation, equal-area criterion, governor response, AGC (Glover stability and controls chapters)
- Checkpoint: single-machine infinite-bus simulation with scipy solve_ivp; critical clearing time vs. equal-area result

## Concepts already discussed that notebooks should cover

- Phase angle: phasor angle vs. reference; bus voltage angle vs. power factor angle
- Leading vs. lagging power factor; sign of Q; "ELI the ICE man"
- Trig needed: radians, unit circle, power triangle, atan2, rectangular/polar complex numbers, Euler's formula, small-angle approximation
- DC power flow derivation: R << X, |V| = 1 pu, sin(dtheta) ~ dtheta, giving P_ij = (theta_i - theta_j)/x_ij and P = B theta
- B matrix construction; theta as bus angles with slack fixed at 0
- PyPSA linear OPF formulations: angles, PTDF (dense), cycle-based Kirchhoff (PyPSA default; Hörsch, Ronellenfitsch, Witthaut & Brown 2018, "Linear optimal power flow using cycle flows")
- PTDFs (shift factors): constant under DC for fixed topology; change with outages (LODFs), reactance changes, reference choice
- Slack/reference bus effect on LMP decomposition (energy, congestion, loss components)
- Impedance Z = R + jX, admittance Y = G + jB; G = R/(R^2+X^2), B = -X/(R^2+X^2)
- Line shunt b is an independent parameter (capacitance), not derived from x
- Susceptance interpretation; shunt Q = B V^2; capacitor bank output drops with V^2
- PyPSA units: Line r, x in ohms, b, g in siemens; Transformer r, x in per-unit on s_nom
- PyPSA clustering: line length rescaling (line_length_factor), voltage referral by (V_cluster/V_line)^2, parallel combination of x and r, summed b, g, s_nom; why PyPSA-Eur maps to 380 kV first

## Notebook conventions

- One folder per week under `weeks/`, numbered sparsely with three digits so a week can be inserted between two others: `weeks/000_math_refresher/000_math_refresher.py`, `weeks/010_nodal_analysis_and_phasors/...`, ..., `weeks/140_...`. Each folder holds the notebook, a README that points rather than restates, and a `notes/` folder for handwritten notes whose contents git ignores.
- Each notebook: short theory recap, worked examples in code, exercises with solutions hidden in collapsible sections, a checkpoint problem, a "Schaum's and textbook references" cell listing chapter topics, and a Schaum's problem set rendered with `powersys.ui.problem_set`.
- Write solvers from scratch first (numpy), then verify against PyPSA or pandapower.
- Tie examples to market concepts where natural (DC OPF, shift factors, LMPs).
- Python stack: marimo, numpy, scipy, polars, plotly, pypsa, pandapower. Use polars for tables; pandas only at the pandapower and PyPSA boundary (convert results with `pl.from_pandas`).
- Writing style: professional, factual, plain prose, no em-dashes.

## marimo conventions

- Notebooks are plain `.py` files (marimo format), not `.ipynb`. Edit with `uv run marimo edit weeks/<week>/<file>.py`, view as an app with `uv run marimo run weeks/<week>/<file>.py`, or execute top to bottom with `uv run python weeks/<week>/<file>.py`.
- Manage dependencies with uv in a project-level `pyproject.toml` so all notebooks share one environment.
- Reactivity rules: each global name is defined in exactly one cell; do not mutate an object in a cell other than the one that defines it; prefix scratch variables with `_` to keep them cell-local. Cell order on the page is free, since execution follows the dependency graph.
- Prose goes in `mo.md(r"""...""")` cells; use raw strings so LaTeX (`$...$`, `$$...$$`) renders without escaping backslashes.
- Hide exercise solutions with `mo.accordion({"Solution": ...})` placed directly below each exercise.
- Use `mo.ui` widgets where a parameter sweep builds intuition: for example, a slider for target power factor in capacitor sizing, line length in the pi-model, or fault clearing time in the swing-equation simulation.
- Use plotly for figures (not matplotlib); display by returning the `go.Figure` as the last expression of a cell; use `mo.hstack` and `mo.vstack` for side-by-side comparisons such as hand solver vs. pandapower.
- Keep expensive work (pandapower or PyPSA solves, `solve_ivp` sweeps) out of cells that depend on UI widgets, or gate it behind `mo.ui.run_button()` with `mo.stop`, so moving a slider does not rerun heavy computation.
- Use `mo.callout` to flag checkpoint results (for example, a pass/fail on four-decimal agreement with pandapower).
- Run `uv run marimo check weeks/<week>/<file>.py` before considering a notebook done.

## Related artifact

The written study plan: https://claude.ai/artifact/5NUWo64aWHmDDVuLHQpGGN
