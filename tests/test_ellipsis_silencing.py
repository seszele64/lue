"""Ellipses must be *silent*: a pause, never speech.

Chirp3-HD and the other cloud engines read a literal ``...`` as "dot dot dot",
and the sanitizer's allowlist used to delete ``…`` outright — which also glued
the neighbouring words together (``and…then`` -> ``andthen``).  Every ellipsis
shape is now rewritten in :func:`content_parser.sanitize_text_for_tts`, the one
choke point every TTS call site goes through, to punctuation the engine only
pauses on:

* mid-utterance -> ``", "``,
* at the end of the utterance -> ``"."``,
* opening the utterance -> dropped (no leading comma),
* an ellipsis-only segment -> ``","`` (non-empty, and rejected by the guard).

The timing estimator still reads the *original* token and allots 0.40 s for an
ellipsis (``timing_calculator._ELLIPSIS_PAUSE_S``); see the note in
``_replace_ellipsis_with_pause`` for why that slight mismatch is accepted.
"""

import re

import pytest

from lue.content_parser import is_speakable_for_tts, sanitize_text_for_tts


# ── Frozen pre-change implementation, for the regression guarantee ─────────
#
# Verbatim body of sanitize_text_for_tts before the ellipsis rewrite.  It is
# kept here so "text without an ellipsis sanitizes exactly as before" is
# checked against the code that actually shipped, not against a paraphrase.

def _legacy_sanitize(text):
    if not text or not isinstance(text, str):
        return ""
    text = re.sub(r'(?:^|\s)[.!?]+(?=\s|$)', ' ', text)
    text = re.sub(r'[—–]', ', ', text)
    text = re.sub(r'(?<=\w)-(?=\w)', ' ', text)
    sanitized = re.sub(
        r"[^\w\s.,:'();?!。，！？；：、।॥-]", '', text, flags=re.UNICODE
    )
    sanitized = re.sub(r'\s+', ' ', sanitized)
    return sanitized.strip()


# ── Every ellipsis shape that must end up silent ──────────────────────────

ELLIPSIS_VARIANTS = [
    # ASCII dot runs
    "..",
    "...",
    "....",
    "........",
    "Wait.. what",
    "Wait... what",
    "Wait.... what",
    "Wait...what",
    # spaced dots
    ". . .",
    ". .",
    "Wait . . . what",
    "Wait . . what",
    "Wait. . . what",
    # dedicated Unicode ellipsis characters
    "…",
    "……",
    "Wait… what",
    "Wait…what",
    "Wait‥ what",
    "Wait⋯ what",
    # mixed ASCII / Unicode
    "…. what",
    ".… what",
    "Wait.… what",
    "Wait…. what",
    # fullwidth and small full stops (CJK dot runs)
    "．．．",
    "﹒﹒﹒",
    "Wait．．．what",
    "等待……然后",
    # ellipsis at the end of the utterance
    "Ale...",
    "Ale…",
    "Wait......",
    'He said…"',
    # glued between words: the fusion regression
    "and…then",
    "Alice and…then Bob.",
    "words...words",
    # punctuation already around the ellipsis
    "Well,...",
    "Wait..., what",
    "Wait...;",
    "me — ... it",
    "me…it",
    # already-closed sentence before the ellipsis
    "Yes!...",
    "No?...",
    "Wait. ...",
    "Yes!... then go",
    "No?...then yes",
    # opening the utterance
    "…Wait",
    "...Wait",
    "… Wait",
    # nothing but an ellipsis
    '...',
    "…",
    ". . .",
    "……",
    '..."',
]


@pytest.mark.parametrize("raw", ELLIPSIS_VARIANTS)
def test_no_ellipsis_punctuation_survives(raw):
    """No dot run and no Unicode ellipsis character may reach the engine."""
    out = sanitize_text_for_tts(raw)
    assert ".." not in out, f"{raw!r} -> {out!r}"
    assert not any(ch in out for ch in "…‥⋯．﹒"), f"{raw!r} -> {out!r}"


@pytest.mark.parametrize("raw", ELLIPSIS_VARIANTS)
def test_output_is_idempotent(raw):
    once = sanitize_text_for_tts(raw)
    assert sanitize_text_for_tts(once) == once, f"{raw!r} -> {once!r}"


@pytest.mark.parametrize("raw", ELLIPSIS_VARIANTS)
def test_no_empty_payload_is_ever_produced(raw):
    """An ellipsis-only segment must stay non-empty.

    Providers would be handed an empty request otherwise; every call site
    checks ``is_speakable_for_tts`` *after* sanitizing, so a non-empty but
    unspeakable string is skipped cleanly.
    """
    assert sanitize_text_for_tts(raw) != ""
    assert sanitize_text_for_tts(raw).strip() != ""


def test_mid_sentence_ellipsis_becomes_a_comma():
    assert sanitize_text_for_tts("Wait... what?") == "Wait, what?"
    assert sanitize_text_for_tts("Wait… what?") == "Wait, what?"
    assert sanitize_text_for_tts("Wait.... what?") == "Wait, what?"
    assert sanitize_text_for_tts("Wait . . . what?") == "Wait, what?"


def test_trailing_ellipsis_becomes_a_full_stop():
    assert sanitize_text_for_tts("Ale...") == "Ale."
    assert sanitize_text_for_tts("Ale…") == "Ale."
    assert sanitize_text_for_tts('He said…"') == "He said."


def test_opening_ellipsis_leaves_no_leading_comma():
    assert sanitize_text_for_tts("…Wait") == "Wait"
    assert sanitize_text_for_tts("...Wait") == "Wait"
    assert sanitize_text_for_tts("… Wait") == "Wait"


def test_already_closed_sentence_does_not_get_a_second_stop():
    assert sanitize_text_for_tts("Yes!...") == "Yes!"
    assert sanitize_text_for_tts("No?...") == "No?"
    assert sanitize_text_for_tts("Wait. ...") == "Wait."


def test_ellipsis_only_segment_is_unspeakable_but_not_empty():
    for raw in ("...", "…", ". . .", "……", '..."'):
        out = sanitize_text_for_tts(raw)
        assert out == ",", f"{raw!r} -> {out!r}"
        assert is_speakable_for_tts(out) is False


@pytest.mark.parametrize("raw,expected", [
    ("and…then", "and, then"),
    ("Alice and…then Bob.", "Alice and, then Bob."),
    ("words...words", "words, words"),
    ("words．．．words", "words, words"),
    ("words﹒﹒﹒words", "words, words"),
])
def test_no_word_fusion(raw, expected):
    """The words on either side must never be welded together.

    Deleting ``…`` without leaving a separator produced ``andthen``; a comma
    keeps both the word boundary and the pause.
    """
    out = sanitize_text_for_tts(raw)
    assert out == expected
    assert "andthen" not in out.lower()
    assert "wordswords" not in out.lower()


@pytest.mark.parametrize("raw", [
    "Well,...",
    "Wait..., what",
    "Wait...;",
    "me — ... it",
    "Wait,... what",
    "Wait... , what",
])
def test_no_doubled_or_leading_separators(raw):
    out = sanitize_text_for_tts(raw)
    assert ",," not in out
    assert ", ," not in out
    assert " ," not in out
    assert not out.startswith(","), out


def test_real_sentence_with_ellipsis_stays_speakable():
    out = sanitize_text_for_tts("Wait... what? he asked.")
    assert out == "Wait, what? he asked."
    assert is_speakable_for_tts(out) is True


# ── Regression: ellipsis-free text is byte-identical to the old output ────

NO_ELLIPSIS_CORPUS = [
    "",
    "   \r\n\t ",
    "Hello, world.",
    "Crossing the Chasm was written in 1990 and published in 1991.",
    '"Oh lost and by the wind-grieved ghosts, come back again!"',
    "We met—it was sunny.",
    "See pages 10–20 for details.",
    "get-rich-quick and one-size-fits-all",
    "3.5 and 1,000.50% 2+2=4",
    "a , , b",
    ", hello",
    "'tis the season",
    "Chapter one — it begins.",
    "  leading and trailing  ",
    "Mr. Smith went to Washington.",
    "e.g. this, i.e. that.",
    "«Привет» — мир",
    "日本語の文章です。",
]


@pytest.mark.parametrize("text", NO_ELLIPSIS_CORPUS)
def test_ellipsis_free_text_is_unchanged(text):
    assert sanitize_text_for_tts(text) == _legacy_sanitize(text)


@pytest.mark.parametrize("text", NO_ELLIPSIS_CORPUS)
def test_ellipsis_free_text_is_idempotent(text):
    once = sanitize_text_for_tts(text)
    assert sanitize_text_for_tts(once) == once


def test_leading_comma_in_plain_text_is_not_stripped():
    """The comma tidy-up runs only when an ellipsis was rewritten."""
    assert sanitize_text_for_tts(", hello") == ", hello"
    assert sanitize_text_for_tts("a , , b") == "a , , b"


# ── Chunking and timing interaction ───────────────────────────────────────

def test_trailing_ellipsis_keeps_a_sentence_cut_point():
    """``_chunk_text`` prefers ``[.!?]\\s`` cuts; the trailing ellipsis must
    still offer one, which is why it maps to ``"."`` and not a bare comma."""
    from lue.tts.google_cloud_tts import GoogleCloudTTS

    sanitized = sanitize_text_for_tts("Ale...") + " and then some more text"
    assert sanitized.startswith("Ale. ")
    chunks = GoogleCloudTTS._chunk_text(sanitized, max_bytes=10)
    assert chunks[0] == "Ale. ", chunks


def test_timing_still_uses_the_original_ellipsis():
    """The 0.40 s ellipsis pause is measured on the original text."""
    from lue.timing_calculator import _ELLIPSIS_PAUSE_S, _trailing_pause

    assert _trailing_pause("Ale...") == _ELLIPSIS_PAUSE_S
    assert _trailing_pause("Ale…") == _ELLIPSIS_PAUSE_S
    # ... while the engine is handed a comma, which is a shorter pause.
    assert sanitize_text_for_tts("Ale…") == "Ale."
