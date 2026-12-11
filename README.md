# Power systems self-study

Interactive [marimo](https://marimo.io) notebooks covering undergraduate power systems analysis at the level of
CSU ECE461 (Modern Power Systems), from phasors through power flow and faults to the swing equation and
frequency control. The sequence is 14 weekly notebooks at 5 to 6 hours each, plus an optional math refresher.

Each notebook has:

- a short theory recap, with LaTeX derivations
- interactive views: sliders, switches and dropdowns drive plotly figures, headline numbers and an
  explanation that updates with the current state
- worked examples written from scratch in numpy, then checked against pandapower or PyPSA
- exercises with answer boxes that check your number, and worked solutions in collapsed sections
- a checkpoint problem: you fill in a function and a callout reports pass or fail against a reference
- a reference table pointing to chapter topics in the Schaum's outlines and the course textbooks
- a problem set from the Schaum's outlines: which chapter and sections, how many problems and of what kind, and
  which notebook section it reinforces

## Getting started

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. From the repository root:

```bash
uv sync                                                    # create .venv from uv.lock
uv run marimo edit weeks/010_nodal_analysis_and_phasors/010_nodal_analysis_and_phasors.py   # work through a notebook
uv run marimo run weeks/010_nodal_analysis_and_phasors/010_nodal_analysis_and_phasors.py    # app view, code hidden
```

`uv run marimo edit weeks/` opens a file browser over all notebooks.

## Schedule

| Week | Notebook | Topics | Checkpoint |
|:---|:---|:---|:---|
| 0 (optional) | `000_math_refresher.py` | Radians, unit circle, complex numbers, atan2, Euler's formula, small-angle approximation, Newton's method | Phasor (KCL) sum from polar data |
| **Phase 1: Circuits** | | | |
| 1 | `010_nodal_analysis_and_phasors.py` | Nodal analysis in matrix form, phasors, impedance, admittance | Build a Y-bus by stamping |
| 2 | `020_complex_power_and_pf_correction.py` | Complex power, power triangle, power factor correction | Capacitor bank sizing, PF 0.8 to 0.95 |
| 3 | `030_three_phase_and_transformers.py` | Balanced three-phase, wye and delta, per-phase equivalent, ideal transformers | Delta load: line current and total complex power |
| **Phase 2: Power systems** | | | |
| 4 | `040_per_unit_and_one_line_diagrams.py` | Per-unit system, base changes, one-line diagrams, PyPSA units | Three-zone per-unit problem: load current and generator terminal voltage |
| 5 | `050_energy_sources_and_line_parameters.py` | Energy sources and renewables (reading), line inductance and capacitance from geometry | Line x and b from tower geometry |
| 6 | `060_line_models_pi_and_abcd.py` | Short, medium and long line models, ABCD parameters, SIL, PyPSA clustering | Exact long-line ABCD matrix |
| 7 | `070_ybus_and_dc_power_flow.py` | Y-bus, AC power flow equations, DC power flow, PTDF, LODF, LMP decomposition | PTDF matrix from B matrices |
| 8 | `080_newton_raphson_power_flow.py` | Newton-Raphson power flow, Jacobian, convergence, voltage collapse | NR matches pandapower to 4 decimals |
| 9 | `090_transformer_models_and_taps.py` | Transformer equivalent circuit, off-nominal taps, phase shifters in the Y-bus | Two-port Y of a tapped branch |
| 10 | `100_symmetrical_components_and_faults.py` | Symmetrical components, sequence networks, fault analysis | Single line-to-ground fault current |
| **Phase 3: ODEs and dynamics** | | | |
| 11 | `110_second_order_odes.py` | Second-order linear ODEs, characteristic roots, damping | Natural frequency, damping ratio, overshoot |
| 12 | `120_laplace_and_transfer_functions.py` | Laplace transforms, partial fractions, transfer functions, feedback | Inverse Laplace transform by partial fractions |
| 13 | `130_state_space_and_eigenvalues.py` | State space, matrix exponential, eigenvalue stability, linearization | Small-signal eigenvalues of a machine on an infinite bus |
| 14 | `140_swing_equation_and_frequency_control.py` | Swing equation, equal-area criterion, governor droop, AGC | Critical clearing time by simulation vs. the equal-area result |

Weeks 4 and 7 to 10 share one network, the 230 kV five-bus case in `powersys.cases.five_bus()`, so per unit,
DC power flow, AC power flow, transformer taps and faults are all worked on the same system. Weeks 5 and 6
work on single lines.

## How to work through a week

1. Read the theory cells and move every control until the figure matches what you expected. When it does not,
   the narrative under the figure explains the current state.
2. Do the exercises on paper, then type your number into the answer box. Open the solution only after checking.
3. Complete the checkpoint function. The callout turns green when it agrees with the reference.
4. Work the problem set at the end of the notebook from the Schaum's outlines. Keep handwritten notes and
   worked problems in the week's `notes/` folder; git ignores its contents, so scans stay on your machine.

## Repository layout

| Path | Contents |
|:---|:---|
| `weeks/` | One folder per week, numbered `000` to `140`: the week's marimo notebook, a short README, and a `notes/` folder for handwritten notes, whose contents git ignores |
| `src/powersys/` | Helpers the notebooks share: phasor formatting, plotly figures, marimo widgets, the course test network, and reference power-flow routines |
| `tests/` | Tests for `powersys`, including agreement of its Newton-Raphson solver with pandapower and PyPSA |
| `CLAUDE.md`, `CLAUDE.course.md` | Conventions for contributors (Claude Code included) and the course brief |
| `.claude/` | Review and audit agents and skills used by Claude Code |

Notebooks derive each method from scratch. Once a method is derived (Y-bus, Newton-Raphson, PTDF), later
notebooks import the reference version from `powersys` instead of repeating it.

## Checks

```bash
uv run pytest                                   # powersys tests and checkpoint verdict tests
uv run pytest -m notebooks                      # execute every notebook top to bottom (slow)
uv run marimo check weeks/*/*.py                # marimo lint
uv run ruff check src tests weeks               # style and lint
```

## Static HTML

To read a notebook without Python, export it:

```bash
uv run marimo export html weeks/080_newton_raphson_power_flow/080_newton_raphson_power_flow.py -o newton_raphson.html
```

The export keeps plotly zoom and hover, but the controls are frozen at their default values because there is no
Python kernel behind the page. HTML exports are git-ignored.

## Source materials

| Book | Edition | Used for |
|:---|:---|:---|
| Schaum's Outline of Electric Circuits (Nahvi and Edminister) | 7th | Phasors, AC power, three-phase, transformers |
| Schaum's Outline of Basic Circuit Analysis (O'Malley) | 2nd | Extra circuit-analysis drill |
| Schaum's Outline of Electric Power Systems (Nasar) | single edition | Per unit, lines, power flow, faults, stability |
| Schaum's Outline of Differential Equations (Bronson and Costa) | 5th | Second-order ODEs, Laplace, linear systems |
| Schaum's Outline of Trigonometry (Moyer and Ayres) | 6th | Week 0 refresher |
| Schaum's Outline of Calculus (Mendelson) | 7th | Taylor series and linearization refresher |
| Glover, Overbye, Sarma and Birchfield, *Power System Analysis and Design* | 7th | Alternative text, PowerWorld cases, stability and control |
| Mohan, *Electric Power Systems: A First Course* | 2012 | Primary text for ECE461 |

Notebook problem sets take their Schaum's citations, including chapter numbers and first pages for the editions above, from `src/powersys/books.py`. A different edition needs its chapter numbers updated there.

## License

MIT. See [LICENSE](LICENSE).
