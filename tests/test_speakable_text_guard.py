"""Tests for the "speakable text" guard against empty/punctuation-only TTS input.

The guard replaces an enumeration of known-bad strings with a single
Unicode alphanumeric predicate (:func:`lue.content_parser.is_speakable_for_tts`)
and is applied at every point where sanitized text would otherwise reach a
TTS engine:

* :class:`lue.tts_parallel.ParallelTTSGen` -- both the parallel worker and
  the sequential fallback return ``_GenerationResult(skipped=True)``.
* :class:`lue.lookahead_buffer.LookaheadBuffer` -- both the single-sentence
  path and the batched parallel drain skip without counting an error.
* :func:`lue.audio._producer_loop_sink` -- the persistent-sink producer
  advances past the sentence without touching the engine.
"""

from __future__ import annotations

import asyncio
import os
from unittest.mock import MagicMock

import pytest

from lue import audio, content_parser
from lue.content_parser import is_speakable_for_tts
from lue.lookahead_buffer import LookaheadBuffer
from lue.tts_parallel import _GenerationResult, ParallelTTSGen


# ============================================================================
# Test 1: predicate matrix
# ============================================================================

UNSPEAKABLE = [
    "",
    "   ",
    "...",
    "…",
    ". . .",
    "!",
    ",",
    "-",
    "—",
    "()",
    "_",
    "___",
    "🙂",
    "***",
]

SPEAKABLE = [
    "Hello",
    "Hello...",
    "123",
    "你好",
    "café",
    "Привет",
]

# Unicode general categories rejected by the predicate.  ``Lm`` (modifier
# letters: prolonged sound marks, tatweel, iteration mark) and ``No`` (other
# numbers: fractions, superscripts, circled digits) survive sanitization but
# have nothing a TTS engine can voice.
LM_NO_UNSPEAKABLE = [
    "ーーー",   # U+30FC x3, Lm (katakana prolonged sound mark)
    "ｰｰｰ",   # U+FF70 x3, Lm (halfwidth prolonged sound mark)
    "ــ",      # U+0640 x2, Lm (Arabic tatweel)
    "々",      # U+3005, Lm (ideographic iteration mark)
    "½",       # No (vulgar fraction)
    "²",       # No (superscript two)
    "①",       # No (circled digit one)
    "①①",
    "½⅓",
    "ー",
]

# Punctuation, symbols, marks, separators, controls and emoji in scripts and
# ranges that the sanitizer (partly) keeps: none of them is speakable.
UNSPEAKABLE_UNICODE = [
    # CJK punctuation
    "。", "、", "，", "！", "？", "。。。、，！？",
    # Arabic punctuation
    "،", "؟", "،؟",
    # Devanagari dandas
    "।", "॥", "।॥",
    # Quotes and brackets
    "\u201c\u201d", "\u2018\u2019", "«»", "「」", "『』",
    # Invisibles: zero-width space / joiner, BOM, NBSP, ideographic space
    "\u200b", "\u200d", "\ufeff", "\xa0", "\u3000", "\u200b\u200d\ufeff",
    # Combining marks on their own
    "\u0301", "\u0301\u0308", "\u20dd",
    # Symbols, dingbats, braille
    "★", "✈", "✦", "⠁⠃", "☀", "©", "™", "∑", "∞", "→",
    # Emoji, including ZWJ sequences, skin-tone modifiers and flags
    "👨\u200d👩\u200d👧\u200d👦", "👍🏽", "🇺🇸",
    # Controls
    "\x00", "\x07\x08", "\x1f",
]

# Leading/trailing/inner decoration around real words stays speakable.
SPEAKABLE_MIXED = [
    "— Hello",
    "Hello —",
    ", Hello",
    "你好 Hello",
    "_Hello_",
    "Привет café 123",
    "Hello, 世界！",
    "———Hello———",
    "【】Hello",
    "«Hello»",
    "\u200bHello",
    "\xa0Hello",
]


@pytest.mark.parametrize("text", UNSPEAKABLE)
def test_unspeakable_texts_are_rejected(text):
    assert is_speakable_for_tts(text) is False


@pytest.mark.parametrize("text", SPEAKABLE)
def test_speakable_texts_are_accepted(text):
    assert is_speakable_for_tts(text) is True


@pytest.mark.parametrize("text", LM_NO_UNSPEAKABLE)
def test_modifier_letters_and_other_numbers_are_rejected(text):
    """``Lm``/``No`` are glyph decorations and symbols, not words."""
    assert is_speakable_for_tts(text) is False


@pytest.mark.parametrize("text", UNSPEAKABLE_UNICODE)
def test_unicode_punctuation_and_symbols_are_rejected(text):
    assert is_speakable_for_tts(text) is False


@pytest.mark.parametrize("text", SPEAKABLE_MIXED)
def test_unicode_mixed_text_is_accepted(text):
    assert is_speakable_for_tts(text) is True


@pytest.mark.parametrize(
    "text",
    UNSPEAKABLE + SPEAKABLE + LM_NO_UNSPEAKABLE + UNSPEAKABLE_UNICODE + SPEAKABLE_MIXED,
)
def test_guard_is_invariant_under_sanitization(text):
    """Sanitizing must never flip the verdict.

    The guard runs on sanitized text everywhere, so a mismatch between the
    raw and sanitized verdict would mean a sentence can be judged speakable
    pre-sanitization and then silently skipped (or vice versa).
    """
    assert is_speakable_for_tts(text) is is_speakable_for_tts(
        content_parser.sanitize_text_for_tts(text)
    )


@pytest.mark.parametrize("value", [None, 0, 0.0, b"abc", [], {}])
def test_non_string_values_are_unspeakable(value):
    assert is_speakable_for_tts(value) is False


def test_guard_survives_sanitization_of_punctuation_only_sentence():
    """Sanitized garbage stays garbage and is rejected."""
    for raw in ("***", "~~~", "…", "@#$%^&*"):
        assert is_speakable_for_tts(
            content_parser.sanitize_text_for_tts(raw)
        ) is False


def test_guard_accepts_sanitized_real_sentence():
    sanitized = content_parser.sanitize_text_for_tts("Chapter one — it begins.")
    assert is_speakable_for_tts(sanitized) is True


# ============================================================================
# Test 2: ParallelTTSGen skips unspeakable text
# ============================================================================


@pytest.mark.asyncio
async def test_parallel_generate_one_skips_without_engine_or_cache():
    tts_model = MagicMock()
    tts_model.name = "mock"
    tts_model.output_format = "mp3"
    tts_model.initialized = True

    cache = MagicMock()

    gen = ParallelTTSGen(reader=MagicMock(), tts_model=tts_model, max_concurrent=2, cache=cache)
    gen.submit((0, 0, 0), "...")
    await gen.dispatch()
    result = await gen.drain_next()

    assert isinstance(result, _GenerationResult)
    assert result.skipped is True
    assert result.success is False
    assert result.audio_path == ""
    assert result.duration == 0.0
    assert result.timing_info == {}
    # Engine and cache were never touched.
    tts_model.generate_audio.assert_not_called()
    tts_model.generate_audio_with_timing.assert_not_called()
    cache.lookup.assert_not_called()
    await gen.shutdown()


@pytest.mark.asyncio
async def test_parallel_generate_one_sequential_skips():
    tts_model = MagicMock()
    tts_model.name = "mock"
    tts_model.output_format = "mp3"
    tts_model.initialized = True

    gen = ParallelTTSGen(reader=MagicMock(), tts_model=tts_model, max_concurrent=1)

    result = await gen._generate_one_sequential((0, 0, 1), "🙂")

    assert result.skipped is True
    assert result.success is False
    assert result.sentence_idx == (0, 0, 1)
    tts_model.generate_audio.assert_not_called()
    # No sequence number was consumed (no temp file was reserved).
    assert gen._seq_counter == 0
    await gen.shutdown()


@pytest.mark.asyncio
async def test_parallel_generate_one_still_generates_speakable_text():
    """Guard is not a blanket skip: real text still reaches the engine."""

    class FakeTTS:
        name = "mock"
        output_format = "mp3"
        initialized = True

        def __init__(self):
            self.spoken: list[str] = []

        async def generate_audio(self, text, path):
            self.spoken.append(text)
            with open(path, "wb") as fh:
                fh.write(b"\0" * 16)

    tts_model = FakeTTS()
    gen = ParallelTTSGen(reader=MagicMock(), tts_model=tts_model, max_concurrent=1)

    import tempfile
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmpdir, patch(
        "lue.tts_parallel.config.LOOKAHEAD_TEMP_DIR", tmpdir
    ):
        result = await gen._generate_one_sequential((0, 0, 0), "Hello there")

    assert result.skipped is False
    assert tts_model.spoken == ["Hello there"]
    await gen.shutdown()


@pytest.mark.asyncio
async def test_guard_precedes_cache_read_and_poisoned_entry_is_ignored():
    """Even an unconditional cache hit cannot resurrect unspeakable text."""
    tts_model = MagicMock()
    tts_model.name = "mock"
    tts_model.output_format = "mp3"
    tts_model.initialized = True

    cache = MagicMock()
    poisoned = MagicMock()
    poisoned.audio_path = "/tmp/poisoned.mp3"
    poisoned.duration = 1.0
    poisoned.timing_info = {}
    cache.lookup.return_value = poisoned  # unconditional hit

    gen = ParallelTTSGen(
        reader=MagicMock(), tts_model=tts_model, max_concurrent=2, cache=cache
    )
    gen.submit((0, 0, 0), "。。。")
    await gen.dispatch()
    result = await gen.drain_next()

    assert result.skipped is True
    assert result.success is False
    assert result.audio_path == ""
    # The guard runs before the cache lookup, so nothing was read or written.
    cache.lookup.assert_not_called()
    cache.store.assert_not_called()
    tts_model.generate_audio.assert_not_called()
    tts_model.generate_audio_with_timing.assert_not_called()
    await gen.shutdown()


# ============================================================================
# Test 3: LookaheadBuffer skips unspeakable text
# ============================================================================


def _make_buffer(paragraph: str, advance_fn, tts_cache=None) -> LookaheadBuffer:
    reader = type(
        "MockReader",
        (),
        {
            "chapter_idx": 0,
            "paragraph_idx": 0,
            "sentence_idx": 0,
            "chapters": [[paragraph]],
            "tts_model": MagicMock(),
            "tts_cache": tts_cache,
            "_advance_position": lambda self, pos, wrap=False: None,
        },
    )()
    # Instance-level assignment keeps it an unbound plain function.
    reader._advance_position = advance_fn
    return LookaheadBuffer(reader, target_sentences=2, max_errors=5)


@pytest.mark.asyncio
async def test_lookahead_generate_and_enqueue_skips_unspeakable():
    def advance(pos, mode="sentence", wrap=True):
        return None  # end of book after the first sentence

    buffer = _make_buffer("***", advance)
    buffer._is_at_end = False
    buffer._error_count = 1

    ok = await buffer._generate_and_enqueue()

    assert ok is True  # not a failure
    assert buffer._error_count == 1  # unchanged
    assert buffer._qsize_safe() == 0  # nothing enqueued
    assert buffer._is_at_end is True
    buffer._reader.tts_model.generate_audio.assert_not_called()


@pytest.mark.asyncio
async def test_lookahead_skip_bypasses_cache():
    """A skipped sentence is never looked up in (or stored to) the cache."""

    def advance(pos, mode="sentence", wrap=True):
        c, p, s = pos
        return (c, p, s + 1) if s < 2 else None

    cache = MagicMock()
    poisoned = MagicMock()
    poisoned.audio_path = "/tmp/poisoned.mp3"
    poisoned.duration = 1.0
    poisoned.timing_info = {}
    cache.lookup.return_value = poisoned  # unconditional hit

    buffer = _make_buffer("***", advance, tts_cache=cache)
    ok = await buffer._generate_and_enqueue()

    assert ok is True
    assert buffer._qsize_safe() == 0
    cache.lookup.assert_not_called()
    cache.store.assert_not_called()


@pytest.mark.asyncio
async def test_lookahead_generate_and_enqueue_advances_past_unspeakable():
    def advance(pos, mode="sentence", wrap=True):
        c, p, s = pos
        return (c, p, s + 1) if s < 2 else None

    buffer = _make_buffer("***", advance)
    buffer._lookahead_pos = (0, 0, 0)

    ok = await buffer._generate_and_enqueue()

    assert ok is True
    assert buffer._lookahead_pos == (0, 0, 1)
    assert buffer._is_at_end is False
    assert buffer._error_count == 0
    assert buffer._qsize_safe() == 0


@pytest.mark.asyncio
async def test_lookahead_refill_batch_skips_without_error_count():
    def advance(pos, mode="sentence", wrap=True):
        c, p, s = pos
        return (c, p, s + 1) if s < 1 else None

    buffer = _make_buffer("***", advance)

    class SkippingGen:
        def __init__(self):
            self._pending: list[tuple] = []

        def submit(self, sentence_idx, text):
            self._pending.append(sentence_idx)

        async def dispatch(self):
            pass

        async def drain_next(self):
            if not self._pending:
                return None
            idx = self._pending.pop(0)
            return _GenerationResult(
                sentence_idx=idx,
                audio_path="",
                duration=0.0,
                timing_info={},
                success=False,
                skipped=True,
            )

    gen = SkippingGen()
    buffer._error_count = 4

    from unittest.mock import patch

    with patch.object(content_parser, "split_into_sentences", return_value=["***"]):
        ok = await buffer._refill_batch_parallel(gen, 2)

    assert ok is True
    assert buffer._error_count == 4  # never incremented by a skip
    assert buffer._qsize_safe() == 0


@pytest.mark.asyncio
async def test_lookahead_refill_batch_mixed_skip_and_success():
    def advance(pos, mode="sentence", wrap=True):
        c, p, s = pos
        return (c, p, s + 1) if s < 1 else None

    buffer = _make_buffer("***", advance)

    class MixedGen:
        def __init__(self):
            self._pending: list[tuple] = []

        def submit(self, sentence_idx, text):
            self._pending.append(sentence_idx)

        async def dispatch(self):
            pass

        async def drain_next(self):
            if not self._pending:
                return None
            idx = self._pending.pop(0)
            if idx[2] == 0:
                return _GenerationResult(
                    sentence_idx=idx,
                    audio_path="",
                    duration=0.0,
                    timing_info={},
                    success=False,
                    skipped=True,
                )
            return _GenerationResult(
                sentence_idx=idx,
                audio_path="/tmp/x.mp3",
                duration=1.0,
                timing_info={},
                success=True,
            )

    gen = MixedGen()
    buffer._error_count = 4

    from unittest.mock import patch

    with patch.object(
        content_parser, "split_into_sentences", return_value=["***", "Real."]
    ):
        ok = await buffer._refill_batch_parallel(gen, 2)

    assert ok is True
    assert buffer._error_count == 0  # success reset it
    assert buffer._qsize_safe() == 1  # only the speakable sentence
    item = buffer._queue.get_nowait()
    assert item[0] == "/tmp/x.mp3"


# ============================================================================
# Test 4: persistent-sink producer loop skips unspeakable text
# ============================================================================


@pytest.mark.asyncio
async def test_sink_producer_skips_unspeakable_without_engine():
    tts_model = MagicMock()
    tts_model.initialized = True
    tts_model.output_format = "mp3"

    decode_queue: asyncio.Queue = asyncio.Queue(maxsize=8)

    reader = type("SinkReader", (), {})()
    reader.chapter_idx = 0
    reader.paragraph_idx = 0
    reader.sentence_idx = 0
    reader.running = True
    reader.audio_generation = 7
    reader.tts_model = tts_model
    reader.playback_speed = 1.0
    reader.chapters = [["***"]]
    reader.decode_queue = decode_queue
    reader._resume = None
    reader._sink_seg = None
    reader._session_dir = "/tmp"
    reader._advance_position = lambda pos, mode="sentence", wrap=True: None

    await audio._producer_loop_sink(reader, 7)

    tts_model.generate_audio.assert_not_called()
    tts_model.generate_audio_with_timing.assert_not_called()

    # Only the EOF sentinel was produced; no DecodeJob was enqueued.
    items = []
    while not decode_queue.empty():
        items.append(decode_queue.get_nowait())
    assert items == [audio.audio_sink.EOF_SENTINEL]


@pytest.mark.asyncio
async def test_sink_producer_advances_past_unspeakable_then_generates():
    """A skippable sentence is jumped over; the next sentence still renders."""

    class FakeTTS:
        initialized = True
        output_format = "mp3"

        def __init__(self):
            self.spoken: list[str] = []

        async def generate_audio_with_timing(self, text, path):
            self.spoken.append(text)
            with open(path, "wb") as fh:
                fh.write(b"\0" * 16)
            return {"total_duration": 0.1, "word_timings": []}

        async def generate_audio(self, text, path):
            self.spoken.append(text)
            with open(path, "wb") as fh:
                fh.write(b"\0" * 16)

    tts_model = FakeTTS()
    decode_queue: asyncio.Queue = asyncio.Queue(maxsize=8)

    reader = type("SinkReader", (), {})()
    reader.chapter_idx = 0
    reader.paragraph_idx = 0
    reader.sentence_idx = 0
    reader.running = True
    reader.audio_generation = 1
    reader.tts_model = tts_model
    reader.playback_speed = 1.0
    reader.chapters = [["placeholder paragraph"]]
    reader.decode_queue = decode_queue
    reader._resume = None
    reader._sink_seg = None
    reader._session_dir = "/tmp"
    reader._advance_position = lambda pos, mode="sentence", wrap=True: (
        (pos[0], pos[1], pos[2] + 1) if pos[2] < 1 else None
    )

    import tempfile
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmpdir, patch.object(
        content_parser,
        "split_into_sentences",
        return_value=["***", "Real sentence."],
    ):
        reader._session_dir = tmpdir
        await audio._producer_loop_sink(reader, 1)

        # The punctuation-only sentence never reached the engine.
        assert tts_model.spoken == ["Real sentence."]

        jobs = []
        while not decode_queue.empty():
            item = decode_queue.get_nowait()
            if item is audio.audio_sink.EOF_SENTINEL:
                continue
            jobs.append(item)
        assert len(jobs) == 1
        assert jobs[0].pos == (0, 0, 1)


# ============================================================================
# Test 5: sink producer — segment numbering, resume offset, progress
# ============================================================================


class _WritingTTS:
    """TTS double that writes a tiny file and records the spoken text."""

    initialized = True
    output_format = "mp3"

    def __init__(self):
        self.spoken: list[str] = []

    async def generate_audio_with_timing(self, text, path):
        self.spoken.append(text)
        with open(path, "wb") as fh:
            fh.write(b"\0" * 16)
        return {"total_duration": 0.1, "word_timings": []}

    async def generate_audio(self, text, path):
        self.spoken.append(text)
        with open(path, "wb") as fh:
            fh.write(b"\0" * 16)


class _HangingTTS:
    """TTS double that hangs for an hour if the engine is ever called."""

    initialized = True
    output_format = "mp3"

    def __init__(self):
        self.calls: list[str] = []

    async def generate_audio_with_timing(self, text, path):
        self.calls.append(text)
        await asyncio.sleep(3600)

    async def generate_audio(self, text, path):
        self.calls.append(text)
        await asyncio.sleep(3600)


def _make_sink_reader(tts_model, advance_fn, *, resume=None, session_dir="/tmp"):
    decode_queue: asyncio.Queue = asyncio.Queue(maxsize=8)
    reader = type("SinkReader", (), {})()
    reader.chapter_idx = 0
    reader.paragraph_idx = 0
    reader.sentence_idx = 0
    reader.running = True
    reader.audio_generation = 1
    reader.tts_model = tts_model
    reader.playback_speed = 1.0
    reader.chapters = [["placeholder paragraph"]]
    reader.decode_queue = decode_queue
    reader._resume = resume
    reader._sink_seg = None
    reader._session_dir = session_dir
    reader._advance_position = advance_fn
    return reader, decode_queue


def _drain_jobs(decode_queue):
    """Split queue contents into DecodeJobs and the EOF sentinel count."""
    jobs = []
    eofs = 0
    while not decode_queue.empty():
        item = decode_queue.get_nowait()
        if item is audio.audio_sink.EOF_SENTINEL:
            eofs += 1
        else:
            jobs.append(item)
    return jobs, eofs


@pytest.mark.asyncio
async def test_sink_skip_does_not_burn_segment_number():
    """Skipped sentences do not consume ``seg_N`` numbers."""
    import tempfile
    from unittest.mock import patch

    tts_model = _WritingTTS()

    def advance(pos, mode="sentence", wrap=True):
        return (pos[0], pos[1], pos[2] + 1) if pos[2] < 2 else None

    with tempfile.TemporaryDirectory() as tmpdir, patch.object(
        content_parser,
        "split_into_sentences",
        return_value=["***", "First real.", "Second real."],
    ):
        reader, decode_queue = _make_sink_reader(
            tts_model, advance, session_dir=tmpdir
        )
        await audio._producer_loop_sink(reader, 1)
        jobs, eofs = _drain_jobs(decode_queue)

    assert tts_model.spoken == ["First real.", "Second real."]
    assert eofs == 1
    assert [os.path.basename(job.file_path) for job in jobs] == [
        "seg_0.mp3",
        "seg_1.mp3",
    ]
    assert [job.src_offset for job in jobs] == [0.0, 0.0]


@pytest.mark.asyncio
async def test_sink_resume_offset_is_cleared_when_first_sentence_is_skipped():
    """A skipped resume sentence must not leak its offset to the next one."""
    import tempfile
    from unittest.mock import patch

    tts_model = _WritingTTS()

    def advance(pos, mode="sentence", wrap=True):
        return (pos[0], pos[1], pos[2] + 1) if pos[2] < 1 else None

    with tempfile.TemporaryDirectory() as tmpdir, patch.object(
        content_parser,
        "split_into_sentences",
        return_value=["***", "Real sentence."],
    ):
        reader, decode_queue = _make_sink_reader(
            tts_model,
            advance,
            resume=((0, 0, 0), 12.5),
            session_dir=tmpdir,
        )
        await audio._producer_loop_sink(reader, 1)
        jobs, eofs = _drain_jobs(decode_queue)

    assert eofs == 1
    assert len(jobs) == 1
    assert jobs[0].pos == (0, 0, 1)
    # Resume offset belonged to the skipped sentence and was cleared.
    assert jobs[0].src_offset == 0.0


@pytest.mark.asyncio
async def test_sink_resume_offset_survives_when_first_sentence_is_speakable():
    """Counter-test: a real resume sentence keeps its offset."""
    import tempfile
    from unittest.mock import patch

    tts_model = _WritingTTS()

    def advance(pos, mode="sentence", wrap=True):
        return None

    with tempfile.TemporaryDirectory() as tmpdir, patch.object(
        content_parser,
        "split_into_sentences",
        return_value=["Real sentence."],
    ):
        reader, decode_queue = _make_sink_reader(
            tts_model,
            advance,
            resume=((0, 0, 0), 12.5),
            session_dir=tmpdir,
        )
        await audio._producer_loop_sink(reader, 1)
        jobs, eofs = _drain_jobs(decode_queue)

    assert eofs == 1
    assert len(jobs) == 1
    assert jobs[0].src_offset == 12.5


@pytest.mark.asyncio
async def test_sink_long_garbage_run_terminates_with_progress():
    """300 skippable sentences finish quickly, advancing every time."""
    from unittest.mock import patch

    tts_model = _HangingTTS()
    advances = 0

    def advance(pos, mode="sentence", wrap=True):
        nonlocal advances
        advances += 1
        return (pos[0], pos[1], pos[2] + 1) if pos[2] < 299 else None

    reader, decode_queue = _make_sink_reader(tts_model, advance)

    with patch.object(
        content_parser, "split_into_sentences", return_value=["***"] * 300
    ):
        await asyncio.wait_for(audio._producer_loop_sink(reader, 1), timeout=5.0)

    jobs, eofs = _drain_jobs(decode_queue)
    assert advances == 300  # every skip made forward progress
    assert jobs == []
    assert eofs == 1
    assert tts_model.calls == []  # the engine was never touched


@pytest.mark.asyncio
async def test_engine_never_receives_blank_text():
    """Blank/unspeakable sentences never reach a hanging engine."""
    from unittest.mock import patch

    tts_model = _HangingTTS()

    def advance(pos, mode="sentence", wrap=True):
        return (pos[0], pos[1], pos[2] + 1) if pos[2] < 5 else None

    reader, decode_queue = _make_sink_reader(tts_model, advance)

    with patch.object(
        content_parser,
        "split_into_sentences",
        return_value=["", "   ", "***", "!!!", "。。。", "\u200b\u200d"],
    ):
        await asyncio.wait_for(audio._producer_loop_sink(reader, 1), timeout=5.0)

    jobs, eofs = _drain_jobs(decode_queue)
    assert tts_model.calls == []
    assert jobs == []
    assert eofs == 1
