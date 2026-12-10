"""marimo display helpers shared by the notebooks.

The interaction pattern used throughout the course:

* Widgets are created in one cell and rendered next to the chart they drive,
  inside a named view function, for example ``rotating_phasor_view(t.value)``.
* Key numbers are shown as ``stat_row`` tiles, and the prose under a chart is
  an f-string that explains the current state.
* Each view ends with a ``terms(...)`` line that defines its jargon.
* Exercises can carry a ``check_answer`` callout so feedback is immediate.
"""


import math

import marimo as mo
import plotly.graph_objects as go

from powersys.books import BOOKS, chapter_label
from powersys.plotting import TEMPLATE

PLOTLY_CONFIG = {"displaylogo": False}


def show_chart(fig: go.Figure, height: int | None = None, **layout) -> mo.ui.plotly:
    """Wrap a plotly figure for display with the course template.

    Args:
        fig: Figure to show.
        height: Fixed height in pixels; the figure's own height when omitted.
        **layout: Extra keyword arguments for ``fig.update_layout``.

    Returns:
        A marimo plotly element.
    """
    fig.update_layout(template=TEMPLATE, **layout)
    if height is not None:
        fig.update_layout(height=height)
    return mo.ui.plotly(fig, config=PLOTLY_CONFIG)


def terms(text: str) -> mo.Html:
    """A small line that defines the jargon and symbols used in a view.

    Args:
        text: Markdown definitions, separated by ``&ensp;|&ensp;``.

    Returns:
        The rendered line.
    """
    return mo.md(f"<small>**Terms**: {text}</small>")


def stat_row(items: list[tuple], justify: str = "space-around") -> mo.Html:
    """Show a row of headline numbers.

    Args:
        items: Tuples ``(value, label)`` or ``(value, label, caption)``. Values may
            be preformatted strings or numbers.
        justify: Horizontal spacing passed to ``mo.hstack``.

    Returns:
        A row of stat tiles.
    """
    tiles = []
    for item in items:
        value, label, *rest = item
        caption = rest[0] if rest else None
        tiles.append(mo.stat(value, label=label, caption=caption, bordered=True))
    return mo.hstack(tiles, justify=justify, wrap=True)


def check_answer(
    given: float | None,
    expected: float,
    rel_tol: float = 0.01,
    abs_tol: float = 0.0,
    unit: str = "",
    hint: str | None = None,
) -> mo.Html:
    """Feedback for a numeric exercise answer, without revealing the expected value.

    Args:
        given: Value of an ``mo.ui.number``; None until the learner types something.
        expected: Correct answer.
        rel_tol: Relative tolerance.
        abs_tol: Absolute tolerance, for answers near zero.
        unit: Unit shown after the learner's number.
        hint: Shown when the answer is outside the tolerance.

    Returns:
        A neutral, success or warning callout.
    """
    if given is None:
        return mo.callout(mo.md("Enter your answer above to check it."), kind="neutral")
    ok = math.isclose(float(given), float(expected), rel_tol=rel_tol, abs_tol=abs_tol)
    suffix = f" {unit}" if unit else ""
    if ok:
        msg = f"**Correct.** {given:g}{suffix} is within tolerance."
        return mo.callout(mo.md(msg), kind="success")
    msg = f"**Not quite.** {given:g}{suffix} is outside the tolerance."
    if hint:
        msg += f" Hint: {hint}"
    return mo.callout(mo.md(msg), kind="warn")


def answer_box(label: str = "Your answer") -> mo.ui.number:
    """An empty numeric input for an exercise answer.

    Args:
        label: Text shown next to the box.

    Returns:
        The input element.
    """
    return mo.ui.number(label=label, step=1e-6)


def problem_set(items: list[tuple[str, int | str, str, str]]) -> mo.Html:
    """Render a week's Schaum's problem set as a table.

    Args:
        items: Tuples ``(book, chapter, assignment, reinforces)``. ``book`` is a key of
            ``powersys.books.BOOKS``; ``chapter`` is a chapter number recorded in
            ``powersys.books.CHAPTERS`` or, for a book without one, a topic description;
            ``assignment`` says how many problems to work and of what kind;
            ``reinforces`` names the notebook section or exercise the problems support.

    Returns:
        A heading, the table, and a note on how to work the problems.

    Raises:
        KeyError: If a book key or chapter number is not recorded in ``powersys.books``.
    """
    rows = "\n".join(
        f"| {BOOKS[book]} | {chapter_label(book, chapter)} | {assignment} | {reinforces} |"
        for book, chapter, assignment, reinforces in items
    )
    return mo.md(
        "## Problem set\n\n"
        "Work these on paper after the notebook exercises. Cover the printed solution, "
        "solve, then compare; where the book's method differs from the notebook's, write "
        "one line on why both work. Redo any problem you missed a week later.\n\n"
        "| Book | Chapter | Work | Reinforces |\n"
        "|:---|:---|:---|:---|\n"
        f"{rows}"
    )
