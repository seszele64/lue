"""Tests for the word-highlight unit iterator in ui.py.

``reader.ui_word_idx`` indexes ``reader.current_sentence_words`` (one entry per
token ``content_parser.sentence_words`` accepts as speakable). The renderer
must walk the same index space, or the highlight lands on the wrong token. An
earlier implementation split tokens on hyphens/em dashes, which made the
counter run wider than ``ui_word_idx`` on 20.4% of sentences.
"""

from __future__ import annotations

import asyncio
import re

import pytest
from rich.console import Console
from rich.text import Text

from lue import config, content_parser, ui
from lue.ui import (
    effective_word_highlight_mode,
    get_visible_content,
    iter_highlight_units,
)


def reader_words(text: str) -> list[str]:
    """Tokens the reader highlights, from the production helper."""
    return content_parser.sentence_words(text)


def old_ui_count(text: str) -> int:
    """The previous, buggy sub-part counter -- kept to document the delta."""
    n = 0
    for token in text.lstrip().split():
        for part in re.split(r"([—-])", token):
            if part in ["—", "-"] or not re.search(r"[a-zA-Z0-9]", part):
                continue
            n += 1
    return n


HYPHENATED = [
    "By payment of the required fees, you have been granted the "
    "non-exclusive, non-transferable right to access and read this e-book "
    "on-screen.",
    "All rights reserved under International and Pan-American Copyright Conventions.",
    "Adobe Acrobat E-Book Reader edition v 1.",
    "A so-called long-term, high-tech get-rich-quick opportunity.",
    "Use the em—dash sparingly in well—written prose.",
]


class TestUnitCount:
    @pytest.mark.parametrize("text", HYPHENATED)
    @pytest.mark.parametrize("text2", ["a ” b", "list • item", "ends.” Then next"])
    def test_every_index_selects_the_readers_token(self, text, text2):
        """The real contract: ui_word_idx -> same token the reader addresses."""
        for sentence in (text, text2):
            words = reader_words(sentence)
            for target in range(len(words)):
                selected = [tok for tok, cur in
                            iter_highlight_units(sentence, target) if cur]
                assert selected == [words[target]], (
                    f"index {target} selected {selected}, reader has {words[target]}"
                )

    @pytest.mark.parametrize("text", HYPHENATED)
    def test_index_space_is_not_inflated_by_hyphens(self, text):
        """An out-of-range index must select nothing (no wraparound)."""
        words = reader_words(text)
        assert not any(cur for _t, cur in iter_highlight_units(text, len(words)))
        assert not any(cur for _t, cur in iter_highlight_units(text, 10_000))

    @pytest.mark.parametrize("text", HYPHENATED)
    def test_differs_from_buggy_sub_part_counter(self, text):
        """Guard: if this stops holding, the regression has returned."""
        assert old_ui_count(text) > len(reader_words(text))

    @pytest.mark.parametrize("text", HYPHENATED)
    def test_every_index_reachable_exactly_once(self, text):
        for target in range(len(reader_words(text))):
            units = list(iter_highlight_units(text, target))
            assert sum(1 for _tok, cur in units if cur) == 1


class TestTokenHandling:
    def test_hyphenated_token_is_one_unit(self):
        units = list(iter_highlight_units("a long-term b", 1))
        assert [t for t, _ in units] == ["a", "long-term", "b"]
        assert [t for t, cur in units if cur] == ["long-term"]

    def test_em_dash_token_is_one_unit(self):
        units = list(iter_highlight_units("before—what happened", 0))
        assert [t for t, _ in units] == ["before—what", "happened"]

    def test_punctuation_only_tokens_never_consume_an_index(self):
        units = list(iter_highlight_units("a ” b", 1))
        assert [t for t, _ in units] == ["a", "”", "b"]
        # The closing quote is not a word, so index 1 is 'b', not '”'.
        assert [t for t, cur in units if cur] == ["b"]

    def test_leading_whitespace_is_stripped_like_before(self):
        units = list(iter_highlight_units("   indented words here", 0))
        assert [t for t, _ in units] == ["indented", "words", "here"]

    @pytest.mark.parametrize("text,expected", [
        ("", []),
        # Still yielded so it renders, but is_current stays False (see below).
        ("...", ["..."]),
        ("one", ["one"]),
        ("$5 for 3 apples, about 7 PM!", ["$5", "for", "3", "apples,", "about", "7", "PM!"]),
    ])
    def test_basic_tokenisation(self, text, expected):
        assert [t for t, _ in iter_highlight_units(text, 0)] == expected

    @pytest.mark.parametrize("text", ["...", "”", "— • …"])
    def test_punctuation_tokens_never_highlight(self, text):
        units = list(iter_highlight_units(text, 0))
        assert all(not cur for _t, cur in units)


# A small corpus of the shapes that broke the highlight before: joined tokens
# the engine splits, tokens the engine rewrites, punctuation that is visible
# but not a word, and scripts without ASCII letters.
CORPUS = [
    "A $5-million contract was signed.",
    "It cost $2 in total.",
    "Their one-size-fits-all answer failed.",
    "See pages 10–20 for details.",
    "The state-of-the-art mill cost $2 billion.",
    "We met—it was sunny.",
    "Use the em—dash sparingly in well—written prose.",
    "These are the “stuff ” out of which this book has come.",
    "Here are some of them: • First problem: the company has no expertise.",
    "PerfectBound ™ and the PerfectBound™ logo are trademarks.",
    "Oh lost — come back again to the wind-grieved ghosts, my friends…",
    "“state-of-the-art” when the pragmatist wants “industry standard.”",
    "Don't use a one-size-fits-all strategy—use a pay-as-you-go budget.",
    "shalom שלום world",
    "Привет мир 123",
]


class TestCorpusInvariant:
    """C2: for every sentence, every index selects exactly one token."""

    @pytest.mark.parametrize("sentence", CORPUS)
    def test_every_index_selects_exactly_one_token(self, sentence):
        words = reader_words(sentence)
        assert words, f"corpus sentence produced no words: {sentence!r}"

        for target in range(len(words)):
            selected = [
                tok for tok, cur in iter_highlight_units(sentence, target) if cur
            ]
            assert selected == [words[target]], (
                f"index {target} selected {selected}, expected {words[target]!r}"
            )

        # One past the end (and far past it) must select nothing.
        for target in (len(words), len(words) + 1, 10_000):
            selected = [
                tok for tok, cur in iter_highlight_units(sentence, target) if cur
            ]
            assert selected == []

    @pytest.mark.parametrize("sentence", CORPUS)
    def test_every_token_is_rendered_and_counted_once(self, sentence):
        units = list(iter_highlight_units(sentence, 0))
        # Rendering keeps every token, punctuation included.
        assert [tok for tok, _cur in units] == sentence.lstrip().split()
        # Highlighting counts exactly the speakable ones.
        assert sum(1 for _tok, cur in units if cur) == 1


# ── the reader-owned highlight policy reaches the renderer ─────────────────


class _RenderReader:
    """Only the state ``get_visible_content``/``display_ui`` touch."""

    def __init__(self, mode: int = 0):
        self.mode = mode
        self.ui_chapter_idx = 0
        self.ui_paragraph_idx = 0
        self.ui_sentence_idx = 0
        self.ui_word_idx = 1  # "beta"
        self.scroll_offset = 0
        self.document_lines = [Text("Alpha beta gamma.")]
        self.paragraph_line_ranges = {(0, 0): (0, 1)}
        self.line_to_position = {0: (0, 0, 0)}
        self.chapters = [["Alpha beta gamma."]]
        self.console = Console(width=80, force_terminal=False)
        self.selection_active = False
        self.selection_start = None
        self.selection_end = None

    def effective_word_highlight_mode(self) -> int:
        return self.mode


class _StandInReader:
    """A pre-hook stand-in: no ``effective_word_highlight_mode`` method."""

    def __init__(self):
        self.ui_chapter_idx = 0
        self.ui_paragraph_idx = 0
        self.ui_sentence_idx = 0
        self.ui_word_idx = 1
        self.scroll_offset = 0
        self.document_lines = [Text("Alpha beta gamma.")]
        self.paragraph_line_ranges = {(0, 0): (0, 1)}
        self.line_to_position = {0: (0, 0, 0)}
        self.chapters = [["Alpha beta gamma."]]
        self.console = Console(width=80, force_terminal=False)
        self.selection_active = False
        self.selection_start = None
        self.selection_end = None


def _painted_line(reader):
    ui_mode = config.UI_MODE
    config.UI_MODE = 0
    try:
        lines = get_visible_content(reader)
    finally:
        config.UI_MODE = ui_mode
    return lines[0]


def _span_style(line, token):
    for span in line.spans:
        if line.plain[span.start:span.end] == token:
            return span.style
    return None


class TestEffectiveModeInRenderer:
    def test_reader_mode_wins_over_the_config(self, monkeypatch):
        monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)

        style = _span_style(_painted_line(_RenderReader(mode=0)), "beta")

        # Mode 0 from the reader must suppress the config's standout style.
        assert "bright_yellow" not in str(style)

    def test_stand_in_reader_falls_back_to_the_config(self, monkeypatch):
        monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)

        style = _span_style(_painted_line(_StandInReader()), "beta")

        assert "bright_yellow" in str(style)

    def test_helper_delegates_and_falls_back(self, monkeypatch):
        monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
        assert effective_word_highlight_mode(_RenderReader(mode=0)) == 0
        assert effective_word_highlight_mode(_StandInReader()) == 2

    @pytest.mark.asyncio
    async def test_display_ui_repaints_when_the_effective_mode_changes(
        self, monkeypatch
    ):
        """A gate flip must invalidate the frame, not only a config toggle."""
        reader = _RenderReader(mode=0)
        reader.render_lock = asyncio.Lock()
        reader.last_rendered_state = None
        reader.last_terminal_size = None
        reader._calculate_ui_progress_percentage = lambda: 0.0
        reader.is_paused = True
        reader.auto_scroll_enabled = True
        reader.playback_speed = 1.0
        reader.speed_reading_enabled = False
        reader.show_recent_menu = False
        reader.recent_menu_selection_idx = 0
        reader.show_chapter_index = False
        reader.chapter_index_selection_idx = 0

        renders = []
        monkeypatch.setattr(
            ui, "get_visible_content", lambda r: renders.append(r.mode) or []
        )
        monkeypatch.setattr(ui, "get_terminal_size", lambda: (80, 24))
        monkeypatch.setattr(config, "UI_MODE", 0)

        await ui.display_ui(reader)
        await ui.display_ui(reader)
        assert renders == [0]  # unchanged frame is skipped

        reader.mode = 2  # the live segment switched back to native timings
        await ui.display_ui(reader)
        assert renders == [0, 2]
