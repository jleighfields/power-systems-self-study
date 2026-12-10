"""Tests for powersys.ui."""

import pytest

from powersys.ui import problem_set


def test_problem_set_lists_every_row() -> None:
    html = problem_set(
        [
            ("circuits", "AC power", "4 solved problems", "Section B"),
            ("nasar", "Power flow", "2 solved problems", "Checkpoint"),
        ]
    ).text
    assert "Nahvi and Edminister" in html
    assert "Nasar" in html
    assert "4 solved problems" in html


def test_problem_set_rejects_unknown_book() -> None:
    with pytest.raises(KeyError):
        problem_set([("glover", "Faults", "3 problems", "Section C")])


def test_problem_set_renders_numbered_chapter() -> None:
    html = problem_set([("calculus", 21, "3 solved problems", "Newton's method")]).text
    assert "Ch. 21" in html
    assert "p. 185" in html
