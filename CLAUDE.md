# Project instructions

Power systems self-study course: marimo notebooks covering CSU ECE461 (Modern
Power Systems) content, from phasors to the swing equation, plus `powersys`, a
small helper package the notebooks share. Solo repo, no CI, no published
package, no release process, so nothing here talks about versions, wheels, or
branch protection.

The course brief (learner, goal, source books, 14-week plan, topics to cover,
notebook and marimo conventions) is in `CLAUDE.course.md`. Read it before
writing or changing a notebook:

@CLAUDE.course.md

## Core principles

- **Simplicity first.** Make every change as simple as possible, and touch
  only what the task requires — no features, abstractions, or error handling
  beyond it.
- **Root causes, not workarounds.** If a change only stops the symptom, ask
  "knowing everything I know now, what removes the cause?" before shipping.
  A fix that leaves the cause in place has to be made again.
- **Ask, don't assume.** When requirements are ambiguous or several
  approaches exist, ask. Don't guess at intent or decide design alone.
- **Verify by running, not by reading.** Any claim you can run is unverified
  until you have run it — yours and everyone else's. Never mark work complete
  without running the code, executing the notebook, checking the output.
  When a comment, docstring or README asserts a behavior, run it before
  believing it: prose goes stale silently and a stale claim reads exactly like
  a true one.
- **A check you have not watched fail is not known to work.** Break what it
  guards and confirm it reports. Many operations fail by doing nothing at
  all — a find-and-replace that matched nothing, a loop over an empty list —
  and each reports success, leaving every later step to pass for the wrong
  reason.
- **Plan non-trivial work.** Plan mode for anything spanning 3+ steps or an
  architectural decision. If work goes sideways, stop and re-plan.
- **Use subagents to keep the main context clean.** Offload research,
  exploration, and heavy read-only passes.
- **Review before committing** with the `code-reviewer` agent, given the
  argument `commit`, over exactly what is being committed.

## Code style

- Prioritize simplicity and readability.
- **Docstrings**: Google style — summary line, then `Args`, `Returns`,
  `Yields`, `Raises` as appropriate. Every public function and class.
- **Type hints on every signature.** Use `X | None`, not `Optional[X]`.
- Import modules directly for type hints; no quoted forward references.
- **No `from __future__ import annotations` or `TYPE_CHECKING` guards** as
  circular-import workarounds. Fix the cycle structurally — move one side's
  import into the function that uses it.
- **No `_` prefix on function names.** Internal helpers get real names. In
  marimo notebooks use local functions where names would otherwise collide.
- Preserve inline comments when refactoring or extracting helpers.
- Avoid duplication. Two near-identical blocks is a smell; three is a refactor.
- Prefer `if/elif/else` over `continue` — it makes the structure explicit.
- Comments explain *why*, not *what*. Magic numbers need a justification.
- **Never silently skip a missing file or directory.** Raise or warn, so the
  problem surfaces at its source rather than three steps downstream.
- **Prefer polars over pandas.** Add pandas only when a dependency forces it:
  pandapower and PyPSA store their networks and results in pandas, so both are
  installed. Convert their results with `pl.from_pandas` at that boundary.
- **Plotly for every figure**, not matplotlib. In notebooks, display through
  `powersys.ui.show_chart`, which applies the course template.

## Configuration and parameters

Once a piece of work grows past one notebook, its run knobs go in one place
rather than being re-typed at each call site.

- **One config object is the single source of truth for run knobs** — the
  values a run legitimately varies (paths, epochs, learning rate, seed).
  Construct it at the entry point and pass the instance down; never read
  module-level globals for values that belong on it.
- **Fixed constants sit apart from it.** The test: a value belongs with the
  constants if a caller overriding it would be a *bug*, and on the config if a
  caller legitimately overrides it for one run.
- **Never write a value in two places.** A constant that also appears as a
  literal elsewhere is a defect; the copies will drift.
- **Record the config with the run.** Anything writing artifacts — trained
  weights, metrics, figures — writes the settings that produced them
  alongside. Reconstructing them from memory is guesswork once the defaults
  have moved.

## Logging, paths, and secrets

- **Module-scoped logger, never `basicConfig`.** `log =
  logging.getLogger(__name__)` at module scope; a library calling
  `basicConfig()` silently reconfigures its host application. Configure
  handlers only in an entry point.
- **Anchor paths to `__file__`, never the working directory**, so a notebook
  run from its week folder and a script run from the repo root resolve the same
  file.
- **Secrets live in `.env` only; everything else lives in code.** Load it with
  `load_dotenv()`, which does *not* override variables already set. Keep
  `.env.example` in sync and placeholder-only; a real value there is a leak.

## Tests

`uv run pytest` runs `tests/`, which covers the `powersys` package, including
agreement of its power-flow solver with pandapower and PyPSA on the shared
five-bus case. When code grows past a notebook cell into a module something
else imports, it gets tests.

- **Run the tests whenever code changes** once they exist, and add tests when
  behavior changes.
- **`tests/` mirrors the package.** Every test directory needs an
  `__init__.py`, subdirectories included, and helpers import as
  `from tests.helpers import ...` — under pytest's `prepend` import mode the
  two styles are mutually exclusive, and duplicate basenames across
  subdirectories collide outright.
- **Pytest machinery in `conftest.py`, plain functions in `helpers.py`** — a
  helper should be readable without knowing pytest.
- **Generate fixtures in code** where the format allows, rather than
  committing opaque blobs; they then double as the contract the readers must
  satisfy.

## Notebooks

- **marimo for every notebook.** marimo notebooks are plain `.py` files that
  diff and review like code. Each lives in its week folder,
  `weeks/NNN_topic/NNN_topic.py`, beside a short README and a `notes/` folder for the
  learner's handwritten notes, whose contents git ignores.
- Run them through uv: `uv run marimo edit weeks/<week>/<file>.py`.
- **Number sparsely with three digits** (`000`, `010`, ..., `140`, one per
  week) so a notebook can be inserted without renaming everything downstream
  and `100` still sorts after `090`.
- **Imports go in the `with app.setup:` block** at the top of each notebook,
  so cells use `mo`, `np`, `pl`, `go` and the `powersys` helpers without
  passing them around.
- **Interactive views follow one pattern**: widgets are defined in one cell and
  rendered beside the chart they drive inside a named view function
  (`impedance_view(r.value, ...)`); headline numbers go in
  `powersys.ui.stat_row` tiles; the prose under a chart is an f-string that
  explains the current state; each view ends with a `powersys.ui.terms(...)`
  line that defines its jargon. Expensive solves sit behind
  `mo.ui.run_button` or a `.form(...)` submit button so sliders stay fast.
- **Exercises** pair `powersys.ui.answer_box` with `powersys.ui.check_answer`
  for immediate feedback, and keep the worked solution in an `mo.accordion`.
  Checkpoints give the learner a function stub to fill in and a callout that
  compares it with the reference implementation.
- **Derive in the notebook, reuse from `powersys`.** A notebook builds its
  method from scratch with numpy first. Once a method is derived (Y-bus,
  Newton-Raphson, PTDF), later notebooks import the reference version from
  `powersys` instead of copying it.
- **Before a notebook is done**: `uv run marimo check weeks/<week>/<file>.py`,
  `uv run python weeks/<week>/<file>.py` (runs every cell; must print no
  traceback), and `uv run marimo export html weeks/<week>/<file>.py -o <tmp>.html`
  (must report no failed cells). Then open it and move the controls.
- Notebooks are entry points, so they may configure logging and construct the
  config. Library modules may not.
- Keep heavy artifacts out of git — data files and model checkpoints are
  ignored (see `.gitignore`); regenerate them from the notebook instead.

## Git and tooling

- **Use `uv`, not `pip`.** `uv add <pkg>` for new deps, never `uv pip install`.
  Commit the resulting `uv.lock`.
- **Never reference Claude, Anthropic, or AI in commit messages.** No
  `Co-Authored-By`, no "generated by", no attribution of any kind.
- **Work lands on `main`.** No release branch, no version bumps, no pull
  requests. Cut a branch only when an experiment is large enough that you want
  to abandon it cleanly.
- Review commits for quality and style before pushing.
- **Check for README updates** after changes affecting usage or layout.
- **Don't assume.** Verify against the codebase and ask rather than guessing.

Tooling configuration is not restated here — it lives in the file that
configures it, and duplicating it in prose guarantees the two disagree:
**`pyproject.toml`** (dependencies, and any ruff or pytest settings) and
**`.gitignore`**.

## Minimalism (write less)

Run this *before* writing code; stop at the first step that solves the problem.

1. **Does this need to exist?** Prefer not writing it; prefer deleting code
   over refactoring it, and refactoring over adding.
2. **Use the standard library** before hand-rolling.
3. **Use a library already imported here**: reach for its built-in first.
   Check numpy, scipy, pandapower and PyPSA before writing a utility by hand.
   The exception is a method the course is teaching: notebooks derive the
   Y-bus, Newton-Raphson or a fault calculation from scratch on purpose, then
   verify against the library.
4. **Use an installed dependency** before adding a new one.
5. **Prefer the smallest correct form.** No helper, class, config knob, or
   generalization until there are 2–3 real call sites.
6. **Only then** write minimal custom code.

`/simplify-audit` finds existing bloat (report-only delete-list).

## Prose is professional and factual

**Everything written here — comments, docstrings, READMEs, commit messages,
skills, agents and plans — states what is true and how the reader can check
it.** A sentence that rates something without evidence records how the author
felt, not what the code does. Nothing flags it when the code changes and the
rating stops being true.

The recurring offenders: rankings and superlatives nobody counted, a program
described as wanting or deciding something where naming the mechanism would
do, cost and effort claims nobody measured, verdicts like "elegant" or
"hacky", aphorisms that sound like insight but say nothing about this code,
and filler run-ups. `comment-docstring`'s checklist gives each one a rewrite
that swaps the rating for the mechanism, greps for the ones with a
recognizable shape, and a list of the ones no grep can catch.

**Argument is not editorializing.** Make the claim, then give its reason — in
the same sentence or the next one: "Keep the seed on the config, not in both
notebooks: two copies drift and neither run reproduces." Ask whether the
sentence gives the reader something to check, not whether it sounds
opinionated. Keep the reasoning; drop the rating.

Judge the sentence, not the word. Some words that look like offenders are
ordinary in context, and the checklist says which and why.

## Comments & docstrings are self-contained

**Every comment, docstring, marimo cell, and doc must stand on its own for a
reader who has the repo and nothing else**, and must describe the code as it
is now. A comment that only makes sense if you were in the room, or if you go
read something outside the repo, is unreadable to the next person.

What breaks this rule is whatever felt obvious at the time — after a lecture,
a conversation, or an afternoon inside the code. Watch for references to plans
and their steps, to commits, to "as discussed", to how the code used to work,
to a bare date, and for domain terms shortened until only an ordinary word is
left ("the graph", "the model"). `comment-docstring`'s checklist gives each
one an example, a replacement, and where possible a grep that finds it. Read
it there rather than keeping a second copy here.

Describe the thing directly instead — what it does, what the constraint is,
why this way and not the obvious alternative. The test: **delete every plan
and commit message, hand the repo to someone new — does this sentence still
teach them anything?**

Point at *durable* things freely: a README section, another module, a paper,
an external spec. Ask whether the thing you point at will still exist a year
from now.

- **Directory READMEs point, never restate.** Each says what belongs in its
  directory and links to whatever owns the detail. Nothing checks a README
  against the code: the code moves, the README still describes the old shape,
  and the next reader believes it.

## Skills and agents

Slash commands live in `.claude/skills/`, subagents in `.claude/agents/`. All
are committed, and their names and descriptions are injected at session start,
so none is listed here, and a new agent needs a session restart to be seen.

**Agents read their skill's `SKILL.md` at runtime** rather than copying the
checklist, so it stays in step as skills evolve. Given no path,
`code-reviewer commit` defaults to the changed files (`git diff --name-only
HEAD` plus untracked); `simplify-auditor` defaults to the whole repo.

These definitions came from another project. Edit them here when one does not
fit this repo — nothing syncs them, so this copy is the only one.
