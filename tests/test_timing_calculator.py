"""Tests for timing_calculator word selection and mapping.

The reader builds ``current_sentence_words`` with
``content_parser.sentence_words`` (one entry per token TTS can speak), and
timing math builds ``original_words`` with ``_get_highlightable_words``.
Those two must agree **position by position**, because ``word_mapping``
produces indices into the latter and the reader subscripts the former with
them. If the counts diverge, every word after the divergent token resolves to
an index one too high and the highlight lands on the wrong word for the rest
of the sentence.
"""

from __future__ import annotations

import math
import re
import string

import pytest

from lue import content_parser, timing_calculator
from lue.timing_calculator import (
    DURATION_SOURCE_ESTIMATED,
    DURATION_SOURCE_PROVIDED,
    DURATION_SOURCE_TIMINGS,
    DURATION_SOURCE_UNKNOWN,
    _align_sanitized,
    _get_highlightable_words,
    _MAX_NUMBER_WEIGHT,
    _number_syllables,
    _sanitize_word,
    _strip_word_edges,
    create_word_mapping,
    estimate_word_timings_from_duration,
    mapping_for_displayed_words,
    owner_word_index,
    process_tts_timing_data,
    select_highlight_word,
    spoken_word_at,
    timing_native_word_timings,
    timing_schedule_end,
    timing_total_duration,
)


def reader_words(text: str) -> list[str]:
    """The reader's displayed tokens, from the production helper."""
    return content_parser.sentence_words(text)


def old_ascii_reader_words(text: str) -> list[str]:
    """The pre-Fix-4 expression, kept to prove ASCII behaviour is unchanged."""
    return [token for token in text.split() if re.search(r"[a-zA-Z0-9]", token)]


def old_ascii_highlightable_words(text: str) -> list[str]:
    """The pre-Unicode timing filter, frozen to prove ASCII output is identical.

    This is ``_get_highlightable_words`` exactly as it was before the filter
    became Unicode-aware: ASCII-only keep predicate, ASCII-only edge strip.
    """
    words: list[str] = []
    for token in text.split():
        if not re.search(r"[a-zA-Z0-9]", token):
            continue
        cleaned = token.strip(string.punctuation)
        if cleaned:
            words.append(cleaned)
    return words


def old_ascii_sanitize(word: str) -> str:
    """The pre-Unicode ``_sanitize_word`` body, frozen for ASCII regression."""
    return re.sub(r"[^a-zA-Z0-9]", "", word).lower()


def spoken_words(sentence: str) -> list[str]:
    """The words the TTS engine is handed for this sentence."""
    return _get_highlightable_words(content_parser.sanitize_text_for_tts(sentence))


def timing_info_for(sentence: str) -> dict:
    """timing_info exactly as a provider builds it: from the *spoken* text."""
    raw = [(w, i * 0.25, i * 0.25 + 0.25) for i, w in enumerate(spoken_words(sentence))]
    return process_tts_timing_data(
        content_parser.sanitize_text_for_tts(sentence),
        raw,
        total_duration=len(raw) * 0.25,
    )


def timings_for(spoken: str) -> list[tuple[str, float, float]]:
    """Provider timings for text the engine actually said.

    Needed where the engine rewrites the sentence (``$2`` -> ``two dollars``);
    ``timing_info_for`` always derives the spoken text from the sentence.
    """
    return [(w, i * 0.25, i * 0.25 + 0.25) for i, w in enumerate(spoken.split())]


def highlight_with_spoken(sentence: str, spoken: str) -> tuple[list[int], list[int]]:
    """Return ``(displayed -> spoken mapping, highlighted token per spoken word)``."""
    timings = timings_for(spoken)
    displayed = reader_words(sentence)
    mapping = mapping_for_displayed_words(displayed, {"word_timings": timings})
    assert mapping is not None
    assert len(mapping) == len(displayed)
    sequence = [
        select_highlight_word(timings, mapping, i * 0.25 + 0.125, len(displayed))
        for i in range(len(timings))
    ]
    return mapping, sequence


def highlight_sequence(sentence: str) -> list[int]:
    """Token index the reader highlights at the middle of every spoken word."""
    info = timing_info_for(sentence)
    displayed = reader_words(sentence)
    mapping = mapping_for_displayed_words(displayed, info)
    assert mapping is not None
    return [
        select_highlight_word(info["word_timings"], mapping, i * 0.25 + 0.125, len(displayed))
        for i in range(len(info["word_timings"]))
    ]


def expected_owner(sentence: str) -> list[int]:
    """Independent ground truth: which displayed token each spoken word is.

    A displayed token is exactly the concatenation of the spoken words it was
    split into, so walk both lists accumulating until they spell the token.
    """
    displayed, spoken = reader_words(sentence), spoken_words(sentence)
    owner: list[int] = []
    i = 0
    for k, token in enumerate(displayed):
        want = _sanitize_word(token)
        acc, start = "", i
        while i < len(spoken) and len(acc) < len(want):
            acc += _sanitize_word(spoken[i])
            i += 1
            if acc == want:
                break
        assert acc == want, f"{token!r}: {acc!r} != {want!r}"
        owner.extend([k] * (i - start))
    assert i == len(spoken), f"{len(spoken) - i} spoken words unclaimed"
    return owner


# Standalone non-ASCII punctuation: counted by the old filter, ignored by the
# reader and never emitted as a word by TTS engines.
DIVERGENT = [
    "PerfectBound ™ and the PerfectBound™ logo are trademarks.",
    "These are the “stuff ” out of which this book has come.",
    "Then it became popularized as “what if ” analysis",
    "Here are some of them: • First problem: the company has no expertise.",
    "Oh lost — come back again to the wind-grieved ghosts, my friends…",
]

# Pure-ASCII texts whose filtered output must not change at all now that the
# filter is Unicode-aware. ``test_ascii_output_is_byte_identical`` asserts
# ``text.isascii()`` so a non-ASCII character can never sneak in here and
# weaken the guarantee.
ASCII_FILTER_CORPUS = [
    "",
    "   \r\n\t ",
    "Hello, world.",
    "Crossing the Chasm was written in 1990 and published in 1991.",
    '"Oh lost and by the wind-grieved ghosts, come back again!"',
    "$5 for 3 apples, about 7 PM!",
    "don't stop -believing- now",
    "AT&T bought it.",
    "a , b",
    "PerfectBound TM and the PerfectBoundTM logo are trademarks.",
    "list * item",
    'a " b',
    "[bracketed] (parens) {braces} <angle> \"quoted\" 'single'",
    "~tilde~ ^caret^ |pipe| =eq= +plus+ #hash @at %pct &amp *star* _under_ \\back\\",
    "... ,, ;; :: !! ?? -- .. .",
    "1,000.50% 2+2=4 3/4 50:50 1-2-3",
    "'tis the season",
    "  leading and trailing  ",
]

# (text, expected words) for Unicode punctuation at token edges.
UNICODE_STRIPPING = [
    ("Wait…", ["Wait"]),                 # U+2026 horizontal ellipsis
    ("—wait—", ["wait"]),                # U+2014 em dash (Pd)
    ("«hello»", ["hello"]),              # U+00AB / U+00BB (Pi/Pf)
    ("“quoted”", ["quoted"]),            # U+201C / U+201D
    ("‘single’", ["single"]),            # U+2018 / U+2019
    ("¿Qué?", ["Qué"]),                  # U+00BF inverted question mark
    ("¡Hola!", ["Hola"]),                # U+00A1 inverted exclamation mark
    ("Wait‥", ["Wait"]),                 # U+2025 two dot leader
    ("日本語。", ["日本語"]),              # U+3002 ideographic full stop
    ("hello， world", ["hello", "world"]),  # U+FF0C fullwidth comma
]


class TestFilterAgreement:
    @pytest.mark.parametrize("text", DIVERGENT)
    def test_counts_match_reader(self, text):
        assert len(_get_highlightable_words(text)) == len(reader_words(text))

    def test_standalone_trademark_excluded(self):
        assert "™" not in _get_highlightable_words("PerfectBound ™ logo")

    def test_standalone_quotes_and_bullets_excluded(self):
        assert _get_highlightable_words("a ” b") == ["a", "b"]
        assert _get_highlightable_words("list • item") == ["list", "item"]

    def test_non_ascii_letters_are_kept_like_reader(self):
        # Both sides now use the reader's predicate. Before the Unicode fix
        # the timing filter dropped the CJK token (no ASCII alphanumeric),
        # one entry short of the reader and one slot off for "hello世界" and
        # "café" after it.
        text = "日本語 hello世界 café"
        assert reader_words(text) == ["日本語", "hello世界", "café"]
        assert _get_highlightable_words(text) == ["日本語", "hello世界", "café"]
        assert old_ascii_highlightable_words(text) == ["hello世界", "café"]

    @pytest.mark.parametrize("text", ASCII_FILTER_CORPUS)
    def test_ascii_output_is_byte_identical(self, text):
        """The Unicode rewrite must not move a single ASCII character.

        The frozen reference is the exact pre-change body: ASCII-only
        ``re.search`` predicate plus ``str.strip(string.punctuation)``.
        """
        assert text.isascii(), "ASCII corpus must stay ASCII"
        assert _get_highlightable_words(text) == old_ascii_highlightable_words(text)

    @pytest.mark.parametrize("ch", list(string.punctuation))
    def test_every_ascii_punctuation_char_strips_as_before(self, ch):
        text = f"{ch}word{ch} {ch}"
        assert text.isascii()
        assert _get_highlightable_words(text) == old_ascii_highlightable_words(text)

    @pytest.mark.parametrize("text,expected", UNICODE_STRIPPING)
    def test_unicode_punctuation_is_stripped(self, text, expected):
        assert _get_highlightable_words(text) == expected

    @pytest.mark.parametrize("text", ["…", "——", "«»", "“”", "‘’", "¡¿", "。，", "‥"])
    def test_pure_unicode_punctuation_tokens_are_dropped(self, text):
        assert _get_highlightable_words(text) == []
        assert reader_words(text) == []

    @pytest.mark.parametrize("text", [
        "日本語 hello世界 café",
        "«Привет» — мир…",
        "¿Qué? ¡Sí! — claro…",
        "שלום world …",
    ])
    def test_selection_matches_the_reader(self, text):
        """Same tokens as the reader, in the same order, once cleaned."""
        assert _get_highlightable_words(text) == [
            _strip_word_edges(token) for token in reader_words(text)
        ]
        assert len(_get_highlightable_words(text)) == len(reader_words(text))

    @pytest.mark.parametrize("text", [
        "Crossing the Chasm was written in 1990 and published in 1991.",
        "“Oh lost and by the wind-grieved ghosts, come back again!”",
        "Before—what later became known as “what if” analysis",
        "$5 for 3 apples, about 7 PM!",
        "don't stop —believing— now",
    ])
    def test_plain_sentences_unchanged(self, text):
        """Ordinary prose must still produce one entry per word."""
        assert len(_get_highlightable_words(text)) == len(reader_words(text))


class TestCreateWordMapping:
    def test_perfect_match_returns_identity(self):
        words = ["the", "quick", "brown", "fox"]
        timings = [(w, i * 0.5, i * 0.5 + 0.5) for i, w in enumerate(words)]
        assert create_word_mapping(words, timings) == [0, 1, 2, 3]

    def test_non_ascii_words_keep_an_identity_mapping(self):
        """Sanitizing must not collapse CJK/accented words to the same ""."""
        words = ["日本語", "café", "です"]
        timings = [(w, i * 0.5, i * 0.5 + 0.5) for i, w in enumerate(words)]
        assert create_word_mapping(words, timings) == [0, 1, 2]

    def test_empty_inputs_return_none(self):
        assert create_word_mapping([], []) is None
        assert create_word_mapping(["a"], []) is None

    def test_merged_words_map_to_shared_timing(self):
        """Multiple source words sharing one TTS chunk all point at it."""
        words = ["October", "2001"]
        timings = [("October 2001", 0.0, 1.5)]
        assert create_word_mapping(words, timings) == [0, 0]

    def test_no_cascade_after_merge(self):
        words = ["October", "2001", "was", "published", "in", "1991"]
        timings = [
            ("October 2001", 0.0, 1.5),
            ("was", 1.5, 1.8),
            ("published", 1.8, 2.5),
            ("in", 2.5, 2.7),
            ("1991", 2.7, 3.3),
        ]
        assert create_word_mapping(words, timings) == [0, 0, 1, 2, 3, 4]

    def test_mapping_indices_stay_within_timings_range(self):
        words = ["a", "b", "c", "d"]
        timings = [("a", 0, 1), ("b", 1, 2)]
        mapping = create_word_mapping(words, timings)
        assert mapping is not None
        assert all(0 <= i < len(timings) for i in mapping)


class TestSanitizeWord:
    """``_sanitize_word`` is the alignment key: ASCII unchanged, Unicode kept."""

    @pytest.mark.parametrize("word,expected", [
        ("Hello!", "hello"),
        ("don't", "dont"),
        ("foo_bar", "foobar"),
        ("$5", "5"),
        ("AT&T", "att"),
        ("10-20", "1020"),
        ("MixedCase123", "mixedcase123"),
        ("", ""),
        ("...", ""),
    ])
    def test_ascii_output_is_unchanged(self, word, expected):
        assert _sanitize_word(word) == expected
        assert _sanitize_word(word) == old_ascii_sanitize(word)

    @pytest.mark.parametrize("word,expected", [
        ("café", "café"),
        ("CAFÉ", "café"),
        ("日本語", "日本語"),
        ("hello世界", "hello世界"),
        ("«Привет»", "привет"),
    ])
    def test_non_ascii_letters_survive(self, word, expected):
        # The old ASCII-only body returned "caf" for "café" and "" for CJK,
        # which collapsed every CJK token onto the same alignment key.
        assert _sanitize_word(word) == expected

    def test_pure_unicode_punctuation_sanitizes_to_empty(self):
        assert _sanitize_word("…") == ""
        assert _sanitize_word("——") == ""
        assert _sanitize_word("«»") == ""


class TestSpokenVsDisplayedTokens:
    """``sanitize_text_for_tts`` rewrites text before speaking it.

    Every provider builds ``timing_info`` from that rewrite, so its
    ``word_mapping`` indexes the *spoken* tokens while the reader highlights
    the *displayed* ones. Rebuilding the mapping against the displayed tokens
    is what keeps the two in step.
    """

    # (sentence, expected mapping, expected highlight per spoken word)
    CASES = [
        (
            "I only read get-rich-quick schemes.",
            [0, 1, 2, 3, 6],
            [0, 1, 2, 3, 3, 3, 4],
        ),
        (
            "We met in the past—it was sunny.",
            [0, 1, 2, 3, 4, 6, 7],
            [0, 1, 2, 3, 4, 4, 5, 6],
        ),
        (
            "See pages 10–20 for details.",
            [0, 1, 2, 4, 5],
            [0, 1, 2, 2, 3, 4],
        ),
        (
            "All rights reserved under International and Pan-American Copyright Conventions.",
            [0, 1, 2, 3, 4, 5, 6, 8, 9],
            [0, 1, 2, 3, 4, 5, 6, 6, 7, 8],
        ),
    ]

    @pytest.mark.parametrize("sentence,mapping_expected,sequence", CASES)
    def test_mapping_is_built_in_displayed_token_space(self, sentence, mapping_expected, sequence):
        displayed = reader_words(sentence)
        info = timing_info_for(sentence)
        mapping = mapping_for_displayed_words(displayed, info)
        assert mapping == mapping_expected
        # one entry per displayed token, each addressing a spoken word
        assert len(mapping) == len(displayed)
        assert max(mapping) < len(info["word_timings"])
        # ... and the selection is always a usable displayed index
        assert highlight_sequence(sentence) == sequence
        assert set(sequence) <= set(range(len(displayed)))

    @pytest.mark.parametrize("sentence", [
        "I only read get-rich-quick schemes.",
        "We met in the past—it was sunny.",
        "See pages 10–20 for details.",
        "The state-of-the-art mill cost $2 billion.",
        "All rights reserved under International and Pan-American Copyright Conventions.",
        "“state-of-the-art” when the pragmatist wants “industry standard.”",
        "Don't use a one-size-fits-all strategy—use a pay-as-you-go budget.",
        "Crossing the Chasm was written in 1990 and published in 1991.",
        "PerfectBound ™ and the PerfectBound™ logo are trademarks.",
        "Oh lost — come back again to the wind-grieved ghosts, my friends…",
    ])
    def test_highlight_tracks_the_spoken_word(self, sentence):
        """The reader must land on the token that contains the spoken word."""
        assert highlight_sequence(sentence) == expected_owner(sentence)

    def test_timing_info_mapping_indexes_the_spoken_tokens(self):
        """Regression guard: timing_info's own mapping cannot be used directly.

        It counts the words the engine spoke, and the engine was handed the
        sanitized text, where ``get-rich-quick`` is three words. The reader
        indexes displayed tokens with it, so its trailing entries address
        tokens that do not exist and the words before them land ahead of the
        one being spoken.
        """
        sentence = "I only read get-rich-quick schemes."
        info = timing_info_for(sentence)
        spoken, displayed = spoken_words(sentence), reader_words(sentence)
        assert len(spoken) == 7
        assert len(displayed) == 5
        assert info["word_mapping"] == list(range(7))
        assert max(info["word_mapping"]) >= len(displayed)

        # Taken at face value it highlights "schemes." while "get" is spoken
        # and runs off the end of the sentence afterwards.
        direct = [
            select_highlight_word(info["word_timings"], info["word_mapping"], i * 0.25 + 0.125, 5)
            for i in range(7)
        ]
        assert direct == [0, 1, 2, 3, 4, 4, 4]
        assert highlight_sequence(sentence) == [0, 1, 2, 3, 3, 3, 4]

    def test_untouched_sentences_keep_an_identity_mapping(self):
        sentence = "Crossing the Chasm was written in 1990 and published in 1991."
        assert content_parser.sanitize_text_for_tts(sentence) == sentence
        displayed = reader_words(sentence)
        assert mapping_for_displayed_words(displayed, timing_info_for(sentence)) == list(
            range(len(displayed))
        )

    def test_no_timings_yields_no_mapping(self):
        assert mapping_for_displayed_words(["a", "b"], {"word_timings": []}) is None
        assert mapping_for_displayed_words(["a", "b"], {}) is None


class TestTotalAlignment:
    """``_align_sanitized`` must always yield a usable, monotone mapping.

    It used to be all-or-nothing: any sentence whose spoken token list did not
    line up by pure concatenation fell through to a word-by-word fuzzy guess,
    which drifts. These cases each used to bail out and are now covered by the
    missing-boundary / resync / substitution / tail-fill branches.
    """

    def test_currency_hyphen_split_maps_both_halves_to_the_token(self):
        sentence = "A $5-million contract was signed."
        assert reader_words(sentence) == [
            "A", "$5-million", "contract", "was", "signed.",
        ]
        mapping, sequence = highlight_with_spoken(
            sentence, content_parser.sanitize_text_for_tts(sentence)
        )
        assert mapping == [0, 1, 3, 4, 5]
        # "5" and "million" are one visible token; both highlight it.
        assert sequence == [0, 1, 1, 2, 3, 4]

    def test_em_dash_comma_artifact_stays_inside_the_token(self):
        sentence = "We met—it was sunny."
        sanitized = content_parser.sanitize_text_for_tts(sentence)
        # The sanitizer turns the dash into ", ", which glues onto "met".
        assert sanitized.split() == ["We", "met,", "it", "was", "sunny."]
        assert reader_words(sentence) == ["We", "met—it", "was", "sunny."]

        mapping, sequence = highlight_with_spoken(sentence, sanitized)
        # "met" + "it" spell the single displayed token "met—it".
        assert mapping == [0, 1, 3, 4]
        assert sequence == [0, 1, 1, 2, 3]

    def test_punctuation_only_timing_entry_is_skipped(self):
        """A provider that reports the comma as its own word does not shift."""
        sentence = "We met—it was sunny."
        displayed = reader_words(sentence)
        timings = timings_for("We met , it was sunny.")
        mapping = mapping_for_displayed_words(displayed, {"word_timings": timings})
        assert mapping == [0, 1, 4, 5]
        sequence = [
            select_highlight_word(timings, mapping, i * 0.25 + 0.125, len(displayed))
            for i in range(len(timings))
        ]
        assert sequence == [0, 1, 1, 1, 2, 3]

    def test_multi_split_token_holds_the_highlight(self):
        sentence = "Their one-size-fits-all answer failed."
        assert reader_words(sentence) == [
            "Their", "one-size-fits-all", "answer", "failed.",
        ]
        mapping, sequence = highlight_with_spoken(
            sentence, content_parser.sanitize_text_for_tts(sentence)
        )
        assert mapping == [0, 1, 5, 6]
        assert sequence == [0, 1, 1, 1, 1, 2, 3]

    def test_engine_expanded_number_keeps_the_token_highlighted(self):
        """``$2`` spoken as ``two dollars`` must not drift onto "in"."""
        sentence = "It cost $2 in total."
        assert reader_words(sentence) == ["It", "cost", "$2", "in", "total."]
        mapping, sequence = highlight_with_spoken(
            sentence, "It cost two dollars in total."
        )
        assert mapping == [0, 1, 2, 4, 5]
        assert sequence == [0, 1, 2, 2, 3, 4]
        assert sequence[2] == sequence[3] == 2

    def test_spoken_side_running_out_tail_fills(self):
        displayed = ["one", "two", "three", "four"]
        timings = timings_for("one two")
        mapping = create_word_mapping(displayed, timings)
        assert mapping == [0, 1, 1, 1]
        assert max(mapping) == len(timings) - 1
        for elapsed in (0.0, 0.5, 1.5):
            assert 0 <= select_highlight_word(
                timings, mapping, elapsed, len(displayed)
            ) < len(displayed)

    def test_displayed_side_running_out_stays_clamped(self):
        displayed = ["one", "two"]
        timings = timings_for("one two three four")
        mapping = create_word_mapping(displayed, timings)
        assert mapping == [0, 1]
        assert select_highlight_word(timings, mapping, 3.5, len(displayed)) == 1

    @pytest.mark.parametrize("displayed,spoken", [
        # the old fuzzy matcher stepped backwards here (4 then 1)
        (["a", "a", "b"], "a b x y a"),
        (["$2", "million", "was", "spent."], "two dollars million was spent"),
        (["1990", "was", "a", "year."], "nineteen ninety was a year"),
        (["the", "well-known", "fact"], "the well known fact"),
        (["one-size-fits-all"], "one size fits all"),
        (["AT&T", "bought", "it."], "AT and T bought it"),
    ])
    def test_mapping_never_steps_backwards(self, displayed, spoken):
        timings = timings_for(spoken)
        mapping = create_word_mapping(displayed, timings)
        assert mapping is not None
        assert len(mapping) == len(displayed)
        assert all(0 <= idx < len(timings) for idx in mapping)
        assert all(a <= b for a, b in zip(mapping, mapping[1:]))

    def test_fuzzy_fallback_is_monotone(self, monkeypatch):
        """The word-by-word matcher itself must not step back (Fix 1).

        Alignment is total now, so the fuzzy path is unreachable through real
        input; force it to keep the guard honest.
        """
        monkeypatch.setattr(timing_calculator, "_align_sanitized", lambda o, t: None)
        displayed = ["a", "a", "b"]
        timings = timings_for("a b x y a")

        mapping = create_word_mapping(displayed, timings)

        assert mapping is not None
        assert all(0 <= idx < len(timings) for idx in mapping)
        assert all(a <= b for a, b in zip(mapping, mapping[1:]))

    @pytest.mark.parametrize("displayed,spoken,expected", [
        # (d) Bounded resync: the token that *matches* the current spoken
        # word belongs to that word too. It used to be advanced past while
        # ``j`` also advanced, so it aligned with the following spoken word
        # and every later token shifted by one.
        (["two", "dollars", "in"], "dollars in", [0, 0, 1]),
        (["a", "b", "c"], "b c", [0, 0, 1]),
        (["one", "two", "three", "four"], "two three four", [0, 0, 1, 2]),
        # (c2) A spoken word that is a strict prefix of a token is fully
        # consumed by that token. It used to leave ``j`` in place, so the
        # next token matched the already-spoken word and stalled.
        (["street", "street"], "st other", [0, 1]),
    ])
    def test_resync_and_prefix_branches_map_exactly(self, displayed, spoken, expected):
        """Exact mapping for the merged_to and spoken-prefix branches."""
        timings = timings_for(spoken)
        assert create_word_mapping(displayed, timings) == expected
        assert _align_sanitized(
            [_sanitize_word(w) for w in displayed],
            [_sanitize_word(w) for w, _s, _e in timings],
        ) == expected

    def test_exact_alignment_is_unchanged(self):
        """Old successes keep their exact mapping, branch for branch."""
        for sentence, expected, _sequence in TestSpokenVsDisplayedTokens.CASES:
            displayed = reader_words(sentence)
            info = timing_info_for(sentence)
            assert _align_sanitized(
                [_sanitize_word(w) for w in displayed],
                [_sanitize_word(w) for w, _s, _e in info["word_timings"]],
            ) == expected


class TestSentenceWords:
    """``content_parser.sentence_words`` is the single source of index space."""

    def test_ascii_behaviour_matches_the_old_filter(self):
        for text in [
            "Crossing the Chasm was written in 1990 and published in 1991.",
            "“Oh lost and by the wind-grieved ghosts, come back again!”",
            "$5 for 3 apples, about 7 PM!",
            "PerfectBound ™ and the PerfectBound™ logo are trademarks.",
            "a ” b",
            "list • item",
        ]:
            assert content_parser.sentence_words(text) == old_ascii_reader_words(text)

    def test_punctuation_only_tokens_are_visible_but_not_words(self):
        text = "a ” b — • c"
        assert content_parser.sentence_words(text) == ["a", "b", "c"]

    def test_non_ascii_letters_are_words(self):
        assert content_parser.sentence_words("café שלום 123") == ["café", "שלום", "123"]

    @pytest.mark.parametrize("value", [None, "", "   ", 0, [], {}])
    def test_non_string_and_empty_inputs(self, value):
        assert content_parser.sentence_words(value) == []


class TestSentenceSplitAbbreviations:
    """``split_into_sentences`` never yields a bare abbreviation fragment.

    The producers merge such a fragment into the next sentence, but after the
    splitter protects abbreviation periods the fragment cannot occur -- which
    is why the reader's copy of the merge was dead code.
    """

    @pytest.mark.parametrize("paragraph", [
        "Dr. Smith went home. He left early.",
        "Mr. and Mrs. Jones arrived. They were late.",
        "Acme Inc. was founded in 1990. It grew.",
        "J. R. R. Tolkien wrote it. Fans read it.",
        "See J. Smith vs. K. Jones in St. Louis.",
        "Prof. Plum, Col. Mustard and Ms. Scarlet met.",
        "It cost 10 dollars, etc. Then it stopped.",
    ])
    def test_no_fragment_matches_the_producer_pattern(self, paragraph):
        from lue.audio import ABBREVIATION_PATTERN

        for sentence in content_parser.split_into_sentences(paragraph):
            assert not re.fullmatch(ABBREVIATION_PATTERN, sentence.strip()), (
                f"split produced abbreviation fragment {sentence!r}"
            )


class TestOwnerWordIndex:
    def test_returns_the_token_containing_the_spoken_word(self):
        # token 3 spans spoken words 3, 4 and 5
        mapping = [0, 1, 2, 5]
        assert [owner_word_index(mapping, t) for t in range(6)] == [0, 1, 2, 2, 2, 3]

    def test_before_the_first_mapped_word(self):
        assert owner_word_index([2, 3], 0) == 0
        assert owner_word_index([2, 3], 1) == 0
        assert owner_word_index([2, 3], 2) == 0
        assert owner_word_index([2, 3], 3) == 1


class TestSelectHighlightWord:
    """The reader's ``_word_update_loop`` selection, extracted for testing."""

    def test_no_timings_estimates_evenly(self):
        assert select_highlight_word(None, None, 0.5, 4, sentence_duration=2.0) == 1
        assert select_highlight_word([], [], 99.0, 4, sentence_duration=2.0) == 3
        assert select_highlight_word(None, None, 0.5, 4, sentence_duration=0.0) == 0
        assert select_highlight_word(None, None, 0.5, 0, sentence_duration=2.0) == 0

    def test_without_mapping_uses_the_spoken_index(self):
        timings = [("a", 0.0, 1.0), ("b", 1.0, 2.0)]
        assert select_highlight_word(timings, None, 0.5, 2) == 0
        assert select_highlight_word(timings, None, 1.5, 2) == 1
        # past the end: stay on the last token
        assert select_highlight_word(timings, None, 9.0, 2) == 1
        # clamped when the timings outnumber the displayed tokens
        assert select_highlight_word(timings, None, 1.5, 1) == 0

    def test_sub_word_split_of_a_shared_timing(self):
        timings = [("October 2001", 0.0, 1.0)]
        assert select_highlight_word(timings, [0, 0], 0.2, 2) == 0
        assert select_highlight_word(timings, [0, 0], 0.8, 2) == 1
        # degenerate timing must not divide by zero
        assert select_highlight_word([("a b", 1.0, 1.0)], [0, 0], 1.0, 2) == 0

    def test_gap_in_the_mapping_stays_on_its_token(self):
        # token 3 starts at spoken word 5; spoken words 3 and 4 have no entry
        # of their own and belong to token 2
        timings = [(f"w{i}", float(i), float(i + 1)) for i in range(6)]
        mapping = [0, 1, 2, 5]
        assert select_highlight_word(timings, mapping, 2.5, 4) == 2
        assert select_highlight_word(timings, mapping, 3.5, 4) == 2
        assert select_highlight_word(timings, mapping, 4.5, 4) == 2
        assert select_highlight_word(timings, mapping, 5.5, 4) == 3

    def test_indices_are_clamped_to_the_displayed_sentence(self):
        # a mapping longer than the displayed sentence (stale/foreign data)
        timings = [("a", 0.0, 1.0), ("b", 1.0, 2.0), ("c", 2.0, 3.0)]
        assert select_highlight_word(timings, [0, 1, 2], 0.5, 2) == 0
        assert select_highlight_word(timings, [0, 1, 2], 2.5, 2) == 1


class TestProcessTimingData:

    def test_anchored_output_maps_1_to_1(self):
        text = "October 2001 ISBN 0-06-018987-8 was published in 1991."
        words = _get_highlightable_words(text)
        timings = [(w, i * 0.4, i * 0.4 + 0.4) for i, w in enumerate(words)]

        info = process_tts_timing_data(text, timings, total_duration=3.0)

        assert info["word_mapping"] == list(range(len(words)))
        assert info["word_mapping"] == list(range(len(reader_words(text))))

    def test_length_agrees_with_reader_for_divergent_text(self):
        for text in DIVERGENT:
            info = process_tts_timing_data(text, [], total_duration=2.0)
            # Fallback estimation must cover exactly the reader's words.
            assert len(info["word_timings"]) == len(reader_words(text))


class TestProcessTimingDataDurationProvenance:
    """``total_duration`` must never be a guess labelled as a measurement."""

    @pytest.mark.parametrize(
        "duration",
        [None, 0, 0.0, -1.5, math.nan, math.inf, -math.inf, "not-a-number"],
    )
    def test_unknown_duration_is_estimated_and_labelled(self, duration):
        text = "Hello, world."
        info = process_tts_timing_data(text, [], duration)

        words = _get_highlightable_words(text)
        assert info["duration_source"] == DURATION_SOURCE_ESTIMATED
        assert info["total_duration"] == pytest.approx(0.3 * len(words))
        assert info["speech_duration"] == pytest.approx(info["total_duration"])
        assert info["word_timings"][-1][2] == pytest.approx(info["total_duration"])
        assert info["word_mapping"] == list(range(len(words)))

    def test_measured_duration_is_provided_and_closes_the_schedule(self):
        duration = 2.5
        info = process_tts_timing_data("Hello, world.", [], duration)

        assert info["duration_source"] == DURATION_SOURCE_PROVIDED
        assert info["total_duration"] == pytest.approx(duration)
        assert info["speech_duration"] == pytest.approx(duration)
        assert info["word_timings"][-1][2] == pytest.approx(duration)

    def test_engine_timings_without_a_measurement_report_the_last_end(self):
        timings = [("Hello", 0.0, 0.4), ("world", 0.5, 1.0)]
        info = process_tts_timing_data("Hello, world.", timings)

        assert info["duration_source"] == DURATION_SOURCE_TIMINGS
        assert info["speech_duration"] == pytest.approx(1.0)
        assert info["total_duration"] == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "bad",
        [
            ("Hello", None, 1.0),
            ("Hello", 0.0, None),
            ("Hello", math.nan, 1.0),
            ("Hello", 0.0, math.inf),
            ("Hello", "soon", 1.0),
        ],
    )
    def test_unusable_engine_timings_fall_back_to_the_estimator(self, bad):
        text = "Hello, world."
        info = process_tts_timing_data(text, [bad])

        assert info["duration_source"] == DURATION_SOURCE_ESTIMATED
        assert [word for word, _s, _e in info["word_timings"]] == (
            _get_highlightable_words(text)
        )

    def test_punctuation_only_tokens_do_not_become_words_or_pauses(self):
        info = process_tts_timing_data("a , b", [], 2.0)

        assert [word for word, _s, _e in info["word_timings"]] == ["a", "b"]
        assert info["word_timings"][1][1] == info["word_timings"][0][2]
        assert info["word_mapping"] == [0, 1]

    def test_sanitized_ellipsis_uses_the_pause_the_engine_hears(self):
        """Producers estimate from sanitized text, where ``…`` is a comma.

        The estimator no longer sees the original ``…`` at a producer call
        site, so it must not schedule the 0.40 s ellipsis pause for audio the
        engine renders with a comma's shorter pause.
        """
        original = "Wait… then go."
        spoken = content_parser.sanitize_text_for_tts(original)
        assert spoken == "Wait, then go."

        info = process_tts_timing_data(spoken, [], 2.0)

        assert [word for word, _s, _e in info["word_timings"]] == [
            "Wait", "then", "go",
        ]
        gap = info["word_timings"][1][1] - info["word_timings"][0][2]
        assert gap == pytest.approx(COMMA_PAUSE)

    @pytest.mark.parametrize("text", ["", "   ", "— …", None, 123])
    def test_text_without_words_and_no_duration_is_unknown(self, text):
        info = process_tts_timing_data(text, [], None)

        assert info["duration_source"] == DURATION_SOURCE_UNKNOWN
        assert info["total_duration"] == 0.0
        assert info["speech_duration"] == 0.0
        assert info["word_timings"] == []
        assert info["word_mapping"] is None


class TestNativeWordTimingsForProbe:
    """Which boundaries survive a duration probe (``timing_native_word_timings``).

    A probe supplies the missing *length*.  Provider boundaries must survive
    it; a schedule the estimator synthesised must not, because its ends were
    derived from the 0.3 s/word guess the measurement replaces.
    """

    NATIVE = [("Hello", 0.0, 0.4), ("world", 0.4, 0.9)]

    def _payload(self, source=DURATION_SOURCE_TIMINGS, total=None):
        info = {
            "word_timings": list(self.NATIVE),
            "speech_duration": 0.9,
            "total_duration": total,
            "word_mapping": [0, 1],
        }
        if source is not None:
            info["duration_source"] = source
        return info

    @pytest.mark.parametrize(
        "source", [DURATION_SOURCE_PROVIDED, DURATION_SOURCE_TIMINGS]
    )
    def test_native_boundaries_are_returned(self, source):
        assert timing_native_word_timings(self._payload(source)) == self.NATIVE

    def test_legacy_payload_without_provenance_is_preserved(self):
        # Ambiguous, so the conservative choice: keep what is there.
        assert timing_native_word_timings(self._payload(None)) == self.NATIVE

    @pytest.mark.parametrize(
        "source", [DURATION_SOURCE_ESTIMATED, DURATION_SOURCE_UNKNOWN]
    )
    def test_synthetic_boundaries_are_discarded(self, source):
        assert timing_native_word_timings(self._payload(source)) == []

    def test_unusable_entries_are_dropped(self):
        info = {
            "word_timings": [
                ("ok", 0.0, 0.5),
                ("bad", None, 0.9),
                ("nan", 0.9, math.nan),
                ("tail", 1.0, 1.4),
            ],
            "duration_source": DURATION_SOURCE_TIMINGS,
        }
        assert timing_native_word_timings(info) == [
            ("ok", 0.0, 0.5),
            ("tail", 1.0, 1.4),
        ]

    @pytest.mark.parametrize("info", [{}, None, "nope", {"word_timings": []}])
    def test_payloads_without_usable_timings(self, info):
        assert timing_native_word_timings(info) == []

    def test_probe_measurement_keeps_boundaries_and_sets_the_length(self):
        info = self._payload(DURATION_SOURCE_TIMINGS)
        native = timing_native_word_timings(info)

        rebuilt = process_tts_timing_data("Hello, world.", native, 2.5)

        assert rebuilt["duration_source"] == DURATION_SOURCE_PROVIDED
        assert rebuilt["total_duration"] == pytest.approx(2.5)
        assert rebuilt["word_timings"] == self.NATIVE


class TestTimingsSourceProvenance:
    """``word_timings`` provenance is independent of ``duration_source``.

    Trailing-silence trimming may only rescale a schedule the estimator
    synthesised; a provider's boundaries are real onsets.  Where the *length*
    came from cannot answer that question, so the payload records a second,
    independent provenance and legacy payloads stay conservative.
    """

    NATIVE = [("Hello", 0.0, 0.4), ("world", 0.4, 0.9)]

    def test_estimated_payload_is_labelled_even_with_a_measured_duration(self):
        info = process_tts_timing_data("Hello, world.", [], 2.5)

        assert info["duration_source"] == DURATION_SOURCE_PROVIDED
        assert info["timings_source"] == timing_calculator.TIMINGS_SOURCE_ESTIMATED
        assert info["timings_source"] == "estimated"

    def test_estimated_payload_is_labelled_without_a_duration(self):
        info = process_tts_timing_data("Hello, world.", [], None)

        assert info["duration_source"] == DURATION_SOURCE_ESTIMATED
        assert info["timings_source"] == "estimated"

    def test_engine_payload_is_labelled_native(self):
        info = process_tts_timing_data(
            "Hello, world.", list(self.NATIVE), 2.5
        )

        assert info["duration_source"] == DURATION_SOURCE_PROVIDED
        assert info["timings_source"] == "engine"

    @pytest.mark.parametrize(
        "payload,expected",
        [
            ({"timings_source": "engine"}, "engine"),
            ({"timings_source": "estimated"}, "estimated"),
            # Legacy sidecars: only an estimator-produced duration proves the
            # word list was synthetic; anything else is unknown, not guessed.
            ({"duration_source": "estimated"}, "estimated"),
            ({"duration_source": "unknown"}, "estimated"),
            ({"duration_source": "provided"}, None),
            ({"duration_source": "timings"}, None),
            ({}, None),
            ({"timings_source": "bogus", "duration_source": "provided"}, None),
            # An explicit word-level label wins over the duration heuristic.
            ({"timings_source": "engine", "duration_source": "estimated"}, "engine"),
            (None, None),
            ("nope", None),
        ],
    )
    def test_source_lookup_is_conservative(self, payload, expected):
        assert timing_calculator.timing_word_timings_source(payload) == expected

    def test_source_lookup_never_mutates_the_payload(self):
        payload = {"word_timings": list(self.NATIVE), "duration_source": "estimated"}

        assert timing_calculator.timing_word_timings_source(payload) == "estimated"
        assert payload == {
            "word_timings": list(self.NATIVE),
            "duration_source": "estimated",
        }

    def test_synthetic_boundaries_are_discarded_for_a_measured_payload(self):
        # Provenance is independent: a payload may carry a measured length and
        # still have a synthetic schedule (the estimator's normal output after
        # a producer probe).  A re-derivation must rebuild, not keep it.
        info = {
            "word_timings": list(self.NATIVE),
            "total_duration": 2.5,
            "duration_source": DURATION_SOURCE_PROVIDED,
            "timings_source": "estimated",
        }
        assert timing_native_word_timings(info) == []

    def test_validate_accepts_the_values_the_pipeline_emits(self):
        for source in ("engine", "estimated"):
            info = process_tts_timing_data("Hello, world.", [], 2.0)
            info["timings_source"] = source
            assert timing_calculator.validate_timing_data(info)

        # Additive: payloads written before the field existed stay valid.
        legacy = process_tts_timing_data("Hello, world.", [], 2.0)
        legacy.pop("timings_source")
        assert timing_calculator.validate_timing_data(legacy)

        bad = process_tts_timing_data("Hello, world.", [], 2.0)
        bad["timings_source"] = "guess"
        assert not timing_calculator.validate_timing_data(bad)


class TestEstimatedScheduleScale:
    """The trim correction is narrow: estimated + trimmed + closed + shorter.

    ``scale`` multiplies played source time to query the estimator's schedule,
    which was spread over the untrimmed file.  Native and unknown provenance,
    an open segment and an untrimmed clip all stay at exactly 1.0.
    """

    def _scale(self, source="estimated", **overrides):
        kwargs = dict(
            src_duration=4.0,
            src_offset=0.0,
            out_duration=2.4,
            speed=1.0,
            trim_enabled=True,
            is_open=False,
        )
        kwargs.update(overrides)
        return timing_calculator.estimated_schedule_scale(source, **kwargs)

    def test_estimated_trimmed_closed_schedule_is_compressed(self):
        assert self._scale() == pytest.approx(4.0 / 2.4)

    def test_resume_offset_is_part_of_the_played_span(self):
        # A resume at 1.5 s that plays 1.5 s reaches source second 3.0, so the
        # schedule has to close on 3.0 rather than 1.5.
        assert self._scale(src_offset=1.5, out_duration=1.5) == pytest.approx(
            4.0 / 3.0
        )

    @pytest.mark.parametrize("source", ["engine", None, "unknown", "guess"])
    def test_only_estimated_provenance_is_rescaled(self, source):
        assert self._scale(source) == 1.0

    @pytest.mark.parametrize(
        "overrides",
        [
            {"trim_enabled": False},
            {"is_open": True},
            {"out_duration": 4.0},        # nothing was removed
            {"out_duration": 4.5},        # longer than the source: leave alone
            {"out_duration": 0.0},
            {"out_duration": None},
            {"src_duration": None},
            {"src_duration": 0.0},
            {"speed": 0.0},
            {"speed": None},
            {"src_offset": -1.0, "out_duration": 4.0},
        ],
    )
    def test_no_correction_cases_stay_identity(self, overrides):
        assert self._scale(**overrides) == 1.0

    def test_speed_scales_the_produced_span_back_into_source_seconds(self):
        # 1.2 output seconds at 2x cover 2.4 source seconds.
        assert self._scale(speed=2.0, out_duration=1.2) == pytest.approx(
            4.0 / 2.4
        )

    def test_scale_reaches_the_schedule_end_at_the_produced_end(self):
        scale = self._scale()
        schedule_end = 2.4 * scale
        assert schedule_end == pytest.approx(4.0)

    # ── The anchor is the schedule's end, not the measured file length ─────

    def test_stale_cached_schedule_claims_more_audio_than_the_file(self):
        # 2.4 produced seconds must cover the schedule's full 10 s, otherwise
        # its last words sit past the produced end and are unreachable.
        assert self._scale(schedule_duration=10.0) == pytest.approx(10.0 / 2.4)

    def test_schedule_end_still_honours_the_resume_offset(self):
        # Source 1.5 + 1.5 produced = source 3.0, stretched onto a 5 s schedule.
        assert self._scale(
            schedule_duration=5.0, src_offset=1.5, out_duration=1.5
        ) == pytest.approx(5.0 / 3.0)

    def test_schedule_shorter_than_the_clip_keeps_identity(self):
        # The schedule already finished inside the produced clip: stretching
        # it further would push every word late, so leave it alone.
        assert self._scale(schedule_duration=2.0) == 1.0

    @pytest.mark.parametrize(
        "schedule_duration", [None, 0.0, -1.0, math.nan, math.inf, "n/a"]
    )
    def test_unusable_schedule_end_falls_back_to_the_source_length(
        self, schedule_duration
    ):
        assert self._scale(schedule_duration=schedule_duration) == pytest.approx(
            4.0 / 2.4
        )

    def test_a_schedule_end_longer_than_the_source_is_still_provenance_gated(self):
        # A stale sidecar is only rescaled when we know the estimator wrote it.
        assert self._scale("engine", schedule_duration=10.0) == 1.0
        assert self._scale(None, schedule_duration=10.0) == 1.0


class TestTimingScheduleEnd:
    """The anchor read from a schedule must tolerate cached/partial lists."""

    def test_returns_the_last_end_of_an_estimator_schedule(self):
        info = process_tts_timing_data("Alpha beta gamma.", [], 4.0)
        assert timing_schedule_end(info["word_timings"]) == pytest.approx(4.0)

    def test_uses_the_latest_boundary_of_a_non_monotonic_list(self):
        timings = [("a", 0.0, 3.0), ("b", 1.0, 2.0), ("c", 2.0, 2.5)]
        assert timing_schedule_end(timings) == pytest.approx(3.0)

    @pytest.mark.parametrize(
        "timings",
        [
            None,
            [],
            "junk",
            [("bad", 0.0, None), "junk", ("nan", float("nan"), 1.0)],
            [("negative", 0.0, -2.0)],
            [("zero", 0.0, 0.0)],
        ],
    )
    def test_unusable_lists_and_entries_return_none(self, timings):
        assert timing_schedule_end(timings) is None

    def test_malformed_entries_do_not_hide_the_usable_ones(self):
        timings = [
            ("ok", 0.0, 1.5),
            ("bad", 1.5, None),
            ("ok2", 1.5, 2.5),
            ("stringy", "1.5", "3.0"),  # JSON-string boundaries are unusable
        ]
        assert timing_schedule_end(timings) == pytest.approx(2.5)

    def test_accepts_a_timing_payloads_outer_entry_list(self):
        # ``word_timings`` entries are tuples/lists; only the arity matters.
        assert timing_schedule_end([["word", 0, 1]]) == pytest.approx(1.0)



class TestFallbackMappingForDisplayedTokens:
    """A fallback schedule is built from spoken text; mapping bridges back."""

    def test_hyphen_and_ellipsis_sentence_maps_to_displayed_tokens(self):
        sentence = "The state-of-the-art model waited… then it left."
        spoken = content_parser.sanitize_text_for_tts(sentence)
        displayed = reader_words(sentence)
        info = process_tts_timing_data(spoken, [], 2.0)

        mapping = mapping_for_displayed_words(displayed, info)

        assert mapping == [0, 1, 5, 6, 7, 8, 9]
        # Every spoken part of "state-of-the-art" keeps the highlight on it.
        for idx in range(1, 5):
            word, start, end = info["word_timings"][idx]
            selected = select_highlight_word(
                info["word_timings"], mapping, (start + end) / 2,
                len(displayed), info["total_duration"],
            )
            assert displayed[selected] == "state-of-the-art", (word, selected)


class TestTimingTotalDuration:
    @pytest.mark.parametrize(
        "info, expected",
        [
            ({"total_duration": 1.5}, 1.5),
            ({"total_duration": "1.5"}, 1.5),
            ({"total_duration": 0}, None),
            ({"total_duration": -1.0}, None),
            ({"total_duration": math.nan}, None),
            ({"total_duration": math.inf}, None),
            ({"total_duration": None}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_returns_only_finite_positive_lengths(self, info, expected):
        assert timing_total_duration(info) == expected


# ── Fallback estimation when the provider reports no word timings ─────────
#
# ``estimate_word_timings_from_duration`` is what highlighting falls back to
# for providers (Google Cloud TTS, gTTS, ...) that return no word timings.
# The duration it receives is exact -- ffprobe agrees with the decoded PCM to
# 0.00 ms -- so only the distribution was ever wrong: the old ``D / N`` split
# put word starts ~240 ms (mean) / ~455 ms (p90) off on 12-word sentences.
# These tests pin the replacement: vowel-group weights (numeric tokens counted
# by their spoken form's syllables) plus clause pauses.

COMMA_PAUSE = 0.12
PERIOD_PAUSE = 0.25
ELLIPSIS_PAUSE = 0.40


def fallback_slots(timings):
    """Articulation time allocated to each word."""
    return [end - start for _word, start, end in timings]


def fallback_gaps(timings):
    """Silence inserted between consecutive words."""
    return [timings[i + 1][1] - timings[i][2] for i in range(len(timings) - 1)]


def old_vowel_group_weight(word):
    """The pre-numeric articulation weight, frozen to prove it is unchanged.

    This is ``_word_weight`` as it stood before numeric tokens were counted by
    their spoken form: ASCII vowel groups, else a length guess.
    """
    groups = len(re.findall(r"[aeiouyAEIOUY]+", word))
    return groups if groups else max(1, len(word) // 3)


class TestEstimateWordTimingsFallback:

    # ── weighting ────────────────────────────────────────────────────────

    def test_long_words_get_strictly_larger_slots(self):
        # weights: "a" -> 1 vowel group, "extraordinary" -> 5 ("e", "ao",
        # "i", "a", "y"), "b" -> 1 via the length fallback; total 7.
        timings = estimate_word_timings_from_duration("a extraordinary b", 3.0)
        short, long_word, other_short = fallback_slots(timings)

        assert long_word > short
        assert long_word == pytest.approx(3.0 * 5 / 7)
        assert short == pytest.approx(3.0 * 1 / 7)
        # a vowel-bearing and a vowel-less one-letter word agree on weight 1
        assert other_short == pytest.approx(short)
        assert sum(fallback_slots(timings)) == pytest.approx(3.0)

    def test_starts_differ_from_the_old_uniform_split(self):
        """Regression: this is the behaviour the weighting replaces."""
        text = "I am extraordinarily grateful, honestly."
        duration = 3.0
        timings = estimate_word_timings_from_duration(text, duration)

        uniform = duration / len(timings)
        uniform_starts = [i * uniform for i in range(len(timings))]
        starts = [start for _word, start, _end in timings]

        assert any(
            abs(start - old) > 0.05
            for start, old in zip(starts, uniform_starts)
        ), f"prescribed and uniform starts are indistinguishable: {starts}"

    def test_no_word_is_allocated_an_empty_slot(self):
        timings = estimate_word_timings_from_duration(
            "a bb ccc 3 42 1000000 extraordinary", 4.0
        )
        assert all(slot > 0.0 for slot in fallback_slots(timings))

    # ── punctuation pauses ───────────────────────────────────────────────

    def test_comma_pause_and_final_period_absorbed(self):
        timings = estimate_word_timings_from_duration("Hello, world.", 2.0)

        assert [word for word, _s, _e in timings] == ["Hello", "world"]
        # the trailing "." has nowhere to go: the last end is the audio end
        assert timings[-1][2] == 2.0
        assert fallback_gaps(timings) == [pytest.approx(COMMA_PAUSE)]

    def test_period_pauses_longer_than_comma(self):
        comma = fallback_gaps(
            estimate_word_timings_from_duration("Wait, then go", 2.0)
        )[0]
        period = fallback_gaps(
            estimate_word_timings_from_duration("Wait. Then go", 2.0)
        )[0]

        assert comma == pytest.approx(COMMA_PAUSE)
        assert period == pytest.approx(PERIOD_PAUSE)
        assert period > comma

    def test_colon_and_semicolon_follow_their_classes(self):
        colon = fallback_gaps(
            estimate_word_timings_from_duration("Wait: then go", 2.0)
        )[0]
        semicolon = fallback_gaps(
            estimate_word_timings_from_duration("Wait; then go", 2.0)
        )[0]

        assert colon == pytest.approx(PERIOD_PAUSE)
        assert semicolon == pytest.approx(COMMA_PAUSE)

    def test_ellipsis_counts_once(self):
        gap = fallback_gaps(
            estimate_word_timings_from_duration("Wait... then go", 2.0)
        )[0]

        assert gap == pytest.approx(ELLIPSIS_PAUSE)  # not 3 x 0.25

    def test_ellipsis_word_is_emitted_clean_but_keeps_its_pause(self):
        """The raw token still carries ``…`` (the pause is measured on it),
        while the emitted word text must no longer be ``"Wait…"``."""
        timings = estimate_word_timings_from_duration("Wait… what.", 2.0)

        assert [word for word, _s, _e in timings] == ["Wait", "what"]
        assert timings[1][1] - timings[0][2] == pytest.approx(ELLIPSIS_PAUSE)

    @pytest.mark.parametrize(
        "text",
        [
            "Wait... what.",    # ASCII run of periods
            "Wait… what.",      # the single U+2026 character
            "Wait.... what.",   # sloppy four-dot run
            "Wait.. what.",     # a lone ".." still reads as an ellipsis
            "Wait.… what.",     # mixed: period then U+2026
            "Wait…. what.",     # mixed: U+2026 then period
        ],
    )
    def test_ellipsis_forms_share_one_longer_pause(self, text):
        timings = estimate_word_timings_from_duration(text, 2.0)

        assert len(timings) == 2
        # The silence between "Wait…" and "what" is the ellipsis pause.
        assert timings[1][1] - timings[0][2] == pytest.approx(ELLIPSIS_PAUSE)

    def test_ellipsis_pauses_longer_than_a_period(self):
        period = fallback_gaps(
            estimate_word_timings_from_duration("Wait. then go", 2.0)
        )[0]
        ellipsis = fallback_gaps(
            estimate_word_timings_from_duration("Wait... then go", 2.0)
        )[0]

        assert period == pytest.approx(PERIOD_PAUSE)
        assert ellipsis > period

    @pytest.mark.parametrize("text", ['"He said..." then left', '"He said…" then left'])
    def test_ellipsis_is_detected_through_a_closing_quote(self, text):
        # The token is `said..."` / `said…"`: closers are stripped first.
        timings = estimate_word_timings_from_duration(text, 2.5)

        assert len(timings) == 4
        assert fallback_gaps(timings)[1] == pytest.approx(ELLIPSIS_PAUSE)

    def test_ellipsis_does_not_capture_single_marks(self):
        # Regression: the ellipsis branch must not swallow "." or ",".
        comma = fallback_gaps(
            estimate_word_timings_from_duration("Wait, then go", 2.0)
        )[0]
        period = fallback_gaps(
            estimate_word_timings_from_duration("Wait. Then go", 2.0)
        )[0]

        assert comma == pytest.approx(COMMA_PAUSE)
        assert period == pytest.approx(PERIOD_PAUSE)

    @pytest.mark.parametrize("text", ["Wait...", "Wait…", 'He said..."'])
    def test_trailing_ellipsis_on_the_last_word_is_dropped(self, text):
        duration = 1.5
        timings = estimate_word_timings_from_duration(text, duration)

        # Like every other final pause, it has nowhere to go.
        assert timings[-1][2] == duration
        assert sum(fallback_slots(timings)) == pytest.approx(duration)

    def test_closing_quote_after_period_is_still_detected(self):
        gap = fallback_gaps(
            estimate_word_timings_from_duration('She said "go." then left', 2.0)
        )[2]

        assert gap == pytest.approx(PERIOD_PAUSE)

    def test_pure_punctuation_token_adds_no_pause(self):
        # "," is a token but not a word, so it contributes no silence
        timings = estimate_word_timings_from_duration("a , b", 2.0)

        assert [word for word, _s, _e in timings] == ["a", "b"]
        assert fallback_gaps(timings) == [0.0]

    def test_pauses_are_capped_at_half_a_short_duration(self):
        # two commas want 0.24 s of a 0.2 s clip; scale down to 0.1 s total
        duration = 0.2
        timings = estimate_word_timings_from_duration("a, b, c", duration)

        assert timings[-1][2] == duration
        assert sum(fallback_gaps(timings)) == pytest.approx(0.5 * duration)
        assert fallback_gaps(timings) == [
            pytest.approx(0.05),
            pytest.approx(0.05),
        ]
        assert sum(fallback_slots(timings)) == pytest.approx(0.5 * duration)

    # ── degenerate inputs ────────────────────────────────────────────────

    @pytest.mark.parametrize("text", ["", "   ", "\n\t  \r\n"])
    def test_text_without_words_has_no_timings(self, text):
        assert estimate_word_timings_from_duration(text, 2.0) == []

    @pytest.mark.parametrize(
        "duration",
        [None, 0, 0.0, -1.5, math.nan, math.inf, -math.inf, "not-a-number"],
    )
    def test_missing_or_nonpositive_duration_is_300ms_per_word(self, duration):
        timings = estimate_word_timings_from_duration("extraordinary a b", duration)

        assert fallback_slots(timings) == [
            pytest.approx(0.3),
            pytest.approx(0.3),
            pytest.approx(0.3),
        ]
        assert timings[0][1] == 0.0
        assert timings[-1][2] == pytest.approx(0.9)

    def test_single_word_spans_the_whole_duration(self):
        assert estimate_word_timings_from_duration("Hello", 2.0) == [
            ("Hello", 0.0, 2.0)
        ]

    def test_words_without_ascii_vowels_fall_back_to_length(self):
        # No ASCII vowel and not a number: "日本語" (3 chars) -> 3 // 3 = 1,
        # "です" (2) -> 1, "שלוםשלום" (8) -> 8 // 3 = 2. Numeric tokens used to
        # be pinned here too; they now take the numeric path instead (see
        # TestNumberAwareFallbackWeights).
        timings = estimate_word_timings_from_duration("日本語 です שלוםשלום", 3.0)
        cjk, kana, hebrew = fallback_slots(timings)

        assert [word for word, _s, _e in timings] == ["日本語", "です", "שלוםשלום"]
        assert cjk == pytest.approx(0.75)
        assert kana == pytest.approx(0.75)
        assert hebrew == pytest.approx(1.5)
        assert timings[-1][2] == 3.0

    def test_pure_cjk_words_flow_through_the_fallback(self):
        """No ASCII vowel is needed: the length fallback still gives a slot."""
        timings = estimate_word_timings_from_duration("日本語 です", 2.0)

        assert [word for word, _s, _e in timings] == ["日本語", "です"]
        assert fallback_slots(timings) == [
            pytest.approx(1.0),
            pytest.approx(1.0),
        ]
        assert timings[-1][2] == 2.0

    def test_word_list_matches_the_shared_filter(self):
        """Only timings change; the word sequence (and so mapping) must not."""
        for text, duration in [
            ("Crossing the Chasm, by Geoffrey Moore.", 3.0),
            ("$5 for 3 apples, about 7 PM!", 2.0),
            ("日本語。 hello… «world»", 2.0),
            *[(text, 2.0) for text in DIVERGENT],
        ]:
            words = [word for word, _s, _e in
                     estimate_word_timings_from_duration(text, duration)]
            assert words == _get_highlightable_words(text)

    # ── schedule invariants ──────────────────────────────────────────────

    @pytest.mark.parametrize(
        "text,duration",
        [
            ("Hello, world.", 2.0),
            ("The quick brown fox jumps over the lazy dog.", 4.0),
            ("Wait: is it done? Yes, nearly.", 3.5),
            ("I, the extraordinary one, read a book.", 5.0),
            ("3 42 7", 1.0),
            ("Nothing but one long unhurried sentence at the very end", 6.0),
        ],
    )
    def test_schedule_is_contiguous_and_closes_on_the_audio(self, text, duration):
        timings = estimate_word_timings_from_duration(text, duration)

        # starts at zero, ends exactly on the clip
        assert timings[0][1] == 0.0
        assert timings[-1][2] == duration

        for _word, start, end in timings:
            assert end >= start

        starts = [start for _word, start, _end in timings]
        assert starts == sorted(starts)  # monotonically non-decreasing

        # contiguous except for the explicit pauses: no invented gaps
        for gap in fallback_gaps(timings):
            assert gap >= 0.0
            assert (
                gap < 1e-9
                or gap == pytest.approx(COMMA_PAUSE)
                or gap == pytest.approx(PERIOD_PAUSE)
            )

        assert sum(fallback_slots(timings)) + sum(fallback_gaps(timings)) == (
            pytest.approx(duration)
        )


class TestNumberAwareFallbackWeights:
    """Numeric tokens are weighted by their English spoken form.

    A digit string contains no vowel letter, so every number used to fall
    through to the length guess and weigh 1 while the engine spends two to
    nine syllables on it. These tests pin the replacement weights, the
    unchanged non-numeric path, and the guards on pathological input.
    """

    #: One-syllable fillers put a token's weight in its slot share:
    #: ``slot = duration * w / (filler_words + w)``.
    FILLER_WORDS = 20
    WEIGHT_DURATION = 3.0

    def estimated_weight(self, token: str, scheduled: str | None = None) -> int:
        """Weight of *token*, recovered from its slot in a public schedule.

        *scheduled* is the word the estimator actually emits when edge
        punctuation is stripped (``"60%"`` schedules as ``"60"``).
        """
        text = " ".join(["a"] * self.FILLER_WORDS + [token])
        timings = estimate_word_timings_from_duration(text, self.WEIGHT_DURATION)
        assert timings[-1][0] == (scheduled or token)  # reached the estimator whole
        slot = timings[-1][2] - timings[-1][1]
        # No clause punctuation on the token, so no pause is involved.
        return round(slot * self.FILLER_WORDS / (self.WEIGHT_DURATION - slot))

    @pytest.mark.parametrize(
        "token,expected",
        [
            ("0", 2),        # zero
            ("7", 2),        # seven
            ("42", 3),       # forty two
            ("101", 4),      # one hundred one
            ("1000", 3),     # one thousand
            ("1900", 4),     # nineteen hundred (the year reading)
            ("1990", 6),     # nineteen hundred ninety
            ("2007", 5),     # two thousand seven
            ("2024", 6),     # two thousand twenty four
            ("1990s", 7),    # nineteen hundred nineties
            ("1980s", 7),    # nineteen hundred eighties
            ("2000s", 4),    # two thousand z
            ("2.5", 3),      # two point five
            ("0.5", 4),      # zero point five
            ("44.1", 5),     # forty four point one
            ("21st", 3),     # twenty first
            ("3rd", 1),      # third
            ("100th", 4),    # one hundredth
            ("6:30", 3),     # six thirty
            ("1,234", 9),    # one thousand two hundred thirty four
            ("3D", 2),       # three dee
            ("24px", 5),     # twenty four p x
            ("1.2.3", 1),    # unparseable -> the old vowel/length path
            ("MP3", 1),      # acronym: deliberately out of scope, unchanged
        ],
    )
    def test_weight_matches_the_spoken_form(self, token, expected):
        assert self.estimated_weight(token) == expected

    def test_single_digits_stay_inert_except_zero_and_seven(self):
        # 1-6 and 8-9 are one syllable either way, so a sentence whose only
        # number is "5" keeps exactly its old schedule.
        for digit in "12345689":
            assert self.estimated_weight(digit) == 1
            assert self.estimated_weight(digit) == old_vowel_group_weight(digit)
        assert self.estimated_weight("0") == 2  # "zero"
        assert self.estimated_weight("7") == 2  # "seven"

    @pytest.mark.parametrize(
        "token",
        [
            "a", "b", "extraordinary", "About", "Every", "Use", "API",
            "NASA", "HD", "TTS", "café", "日本語", "שלום", "don't",
            # ASCII-only by design: digits of other scripts keep the path
            # they have always taken, because reading them with English
            # number names would impose a language this module cannot know.
            "٣", "１２３", "９９",
        ],
    )
    def test_non_numeric_weights_are_unchanged(self, token):
        assert self.estimated_weight(token) == old_vowel_group_weight(token)

    def test_percent_branch_is_exercised_directly(self):
        # Direct call: the sign is present, so it is counted.
        assert _number_syllables("60%") == 4  # sixty percent

    def test_unsanitised_percent_token_keeps_its_spoken_weight(self):
        # ``_strip_word_edges`` removes "%" from the word the estimator
        # schedules, which used to drop the two syllables of "percent" for a
        # caller that handed over unsanitised text. The raw token is tried
        # first, so the public estimator counts it.
        assert self.estimated_weight("60%", scheduled="60") == 4

    @pytest.mark.parametrize(
        "token",
        ["0", "7", "42", "1990s", "0.5", "1,234", "3D", "100th", "6:00"],
    )
    def test_weights_are_positive_ints(self, token):
        weight = _number_syllables(token)
        assert isinstance(weight, int)
        assert weight >= 1

    @pytest.mark.parametrize("token", ["1" * 40, "0." + "7" * 40, "1,234,567"])
    def test_cap_bounds_any_numeric_weight(self, token):
        weight = _number_syllables(token)
        assert 1 <= weight <= min(3 * len(token), _MAX_NUMBER_WEIGHT)

    def test_cap_does_not_fire_on_a_long_real_number(self):
        # "one hundred twenty three billion ..." = 26, below both bounds, so
        # the cap cannot distort a number a reader reads.
        assert _number_syllables("123456789012") == 26
        assert _number_syllables("123456789012") < _MAX_NUMBER_WEIGHT

    def test_absurd_digit_run_saturates_at_the_absolute_cap(self):
        # int() refuses decimal strings beyond a few thousand digits (Python
        # 3.11+). More importantly, a per-character cap grows with the blob,
        # so the absolute ceiling must not: these two lengths give one value.
        short_blob = "1" * 5000
        long_blob = "1" * 10000
        assert _number_syllables(short_blob) == _MAX_NUMBER_WEIGHT
        assert _number_syllables(long_blob) == _MAX_NUMBER_WEIGHT
        assert _number_syllables(short_blob) == _number_syllables(long_blob)

    def test_long_parsable_number_is_capped_too(self):
        # 40 digits is still below _MAX_NUMBER_CHARS, so the integer branch
        # runs; its cardinal reading is far above the absolute ceiling.
        assert _number_syllables("1" * 40) == _MAX_NUMBER_WEIGHT

    def test_absolute_cap_keeps_a_five_thousand_digit_token_value_bounded(self):
        # The schedule conserves total duration. Without an absolute cap this
        # token would claim 15 000 syllables and squeeze every real word.
        blob = "1" * 5000
        text = " ".join(["a"] * 20 + [blob, "today"])
        duration = 3.0
        timings = estimate_word_timings_from_duration(text, duration)
        slot = next(end - start for word, start, end in timings if word == blob)
        assert slot < 0.75 * duration

    @pytest.mark.parametrize(
        "text", ["", " ", "…", "0", "1e9", "1,2,3", "-5", "٣", "007", "0th"]
    )
    def test_odd_numeric_tokens_never_raise(self, text):
        timings = estimate_word_timings_from_duration(text, 2.0)

        assert [word for word, _s, _e in timings] == _get_highlightable_words(text)
        assert all(end > start for _word, start, end in timings)

    def test_schedule_with_numbers_stays_contiguous_and_closes(self):
        text = "In 1990, the 2024 report cost 1,234 dollars."
        duration = 4.0
        timings = estimate_word_timings_from_duration(text, duration)

        assert [word for word, _s, _e in timings] == [
            "In", "1990", "the", "2024", "report", "cost", "1,234", "dollars",
        ]
        assert timings[0][1] == 0.0
        assert timings[-1][2] == duration
        starts = [start for _word, start, _end in timings]
        assert starts == sorted(starts)
        # The comma after "1990" still produces the ordinary clause pause.
        assert fallback_gaps(timings)[1] == pytest.approx(COMMA_PAUSE)
        for gap in fallback_gaps(timings):
            assert gap >= 0.0
            assert (
                gap < 1e-9
                or gap == pytest.approx(COMMA_PAUSE)
                or gap == pytest.approx(PERIOD_PAUSE)
            )
        assert sum(fallback_slots(timings)) + sum(fallback_gaps(timings)) == (
            pytest.approx(duration)
        )


class TestPauseGapHolding:
    """A pause in the fallback schedule must not move the highlight.

    Estimated timings now leave real silences after clause punctuation, so the
    playback clock spends time between two words. The lookup has to hold the
    word that just finished; the old "which interval contains ``elapsed``, else
    0" rule snapped the highlight back to the first word of the sentence for
    120-250 ms at every comma.
    """

    TEXT = "Alpha Beta, Gamma Delta"
    DURATION = 2.0

    def timings(self):
        return estimate_word_timings_from_duration(self.TEXT, self.DURATION)

    def test_landing_in_a_pause_holds_the_previous_word(self):
        timings = self.timings()
        gap_start = timings[1][2]
        gap_end = timings[2][1]
        assert gap_end > gap_start  # a real pause, before "Gamma"
        midpoint = (gap_start + gap_end) / 2

        assert spoken_word_at(timings, midpoint) == 1
        assert select_highlight_word(timings, None, midpoint, 4) == 1
        assert select_highlight_word(timings, [0, 1, 2, 3], midpoint, 4) == 1

    def test_containing_interval_wins_over_holding(self):
        timings = self.timings()
        for i, (_word, start, end) in enumerate(timings):
            assert spoken_word_at(timings, start) == i
            assert spoken_word_at(timings, (start + end) / 2) == i

    def test_before_the_first_word_and_after_the_last(self):
        timings = [(f"w{i}", float(i) + 0.5, float(i) + 1.0) for i in range(3)]

        assert spoken_word_at(timings, 0.0) is None
        assert spoken_word_at(timings, 0.5) == 0
        assert spoken_word_at(timings, 9.0) == 2

    def test_zero_length_interval_does_not_swallow_the_next_word(self):
        timings = [("a", 0.0, 0.0), ("b", 0.0, 1.0)]

        assert spoken_word_at(timings, 0.0) == 1
        assert spoken_word_at(timings, 0.5) == 1
