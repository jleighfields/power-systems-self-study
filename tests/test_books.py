"""Tests for powersys.books."""

import pytest

from powersys.books import CHAPTERS, chapter_label


def test_numbered_chapter_includes_title_and_page() -> None:
    assert chapter_label("calculus", 47) == (
        "Ch. 47 Taylor and Maclaurin Series. Taylor's Formula with Remainder (p. 423)"
    )


def test_topic_passes_through() -> None:
    assert chapter_label("nasar", "Power flow") == "Power flow"


def test_unrecorded_chapter_number_raises() -> None:
    with pytest.raises(KeyError):
        chapter_label("calculus", 3)


def test_chapter_pages_increase_with_chapter_number() -> None:
    """Catches transcription slips: a later chapter cannot start on an earlier page."""
    for chapters in CHAPTERS.values():
        pages = [page for _, (_, page) in sorted(chapters.items())]
        assert pages == sorted(pages)

