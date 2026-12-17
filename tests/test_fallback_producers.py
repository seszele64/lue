"""Producer call sites must estimate from the text the engine was handed.

Providers that return no word timings (gTTS, Google Cloud TTS with
``timings=false``, ...) leave the producers to synthesise a schedule.  The
producers used to pass the *displayed* sentence to
``process_tts_timing_data``, but ``sanitize_text_for_tts`` splits
hyphen/dash-joined tokens before speaking, so that estimate described a word
list the audio never contained.  These tests exercise the real producer
functions with a provider that returns no timings and pin two things:

* the estimated words come from the sanitized text, and
* the measured audio duration is what paces the queue item -- the estimator's
  0.3 s/word guess is never adopted as the playback duration.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from lue import audio, audio_sink, config, content_parser, tts_parallel
from lue.lookahead_buffer import LookaheadBuffer
from lue.timing_calculator import (
    DURATION_SOURCE_ESTIMATED,
    DURATION_SOURCE_PROVIDED,
    DURATION_SOURCE_TIMINGS,
    DURATION_SOURCE_UNKNOWN,
    _get_highlightable_words,
    mapping_for_displayed_words,
    process_tts_timing_data,
)
from lue.tts_parallel import ParallelTTSGen

SENTENCE = "The state-of-the-art model waited… then it left."
MEASURED_DURATION = 4.75

#: Provider word boundaries for the sanitized sentence (10 words).  They are
#: contiguous so ``adjust_word_timings_for_continuity`` leaves them untouched,
#: and they end well before ``MEASURED_DURATION``: a preserved payload keeps its
#: own trailing silence, a rebuilt one closes exactly on the measurement.
NATIVE_TIMINGS = [
    ("The", 0.0, 0.25),
    ("state", 0.25, 0.65),
    ("of", 0.65, 0.80),
    ("the", 0.80, 0.95),
    ("art", 0.95, 1.25),
    ("model", 1.25, 1.70),
    ("waited", 1.70, 2.20),
    ("then", 2.20, 2.45),
    ("it", 2.45, 2.60),
    ("left", 2.60, 3.00),
]


def _native_info(source=DURATION_SOURCE_TIMINGS, total=None) -> dict:
    """A provider payload with real boundaries but an unusable total."""
    info = {
        "word_timings": list(NATIVE_TIMINGS),
        "speech_duration": NATIVE_TIMINGS[-1][2],
        "total_duration": total,
        "word_mapping": list(range(len(NATIVE_TIMINGS))),
    }
    if source is not None:  # ``None`` = pre-provenance (legacy) payload
        info["duration_source"] = source
    return info


# ── Provider doubles ───────────────────────────────────────────────────────


class _RaisingTimingTTS:
    """Advertises timing support, raises, and falls back to plain audio.

    A real provider that says it has timings but fails mid-call takes the
    producer's exception branch: ``generate_audio`` runs and the producer must
    synthesise the schedule itself.  That branch used to be untested because
    the prior doubles omitted ``generate_audio_with_timing`` entirely.
    """

    initialized = True
    output_format = "wav"

    def __init__(self) -> None:
        self.timing_calls: list[str] = []
        self.audio_calls: list[str] = []

    async def generate_audio_with_timing(self, text: str, path: str) -> dict:
        self.timing_calls.append(text)
        Path(path).write_bytes(b"\0" * 16)
        raise RuntimeError("timing endpoint exploded")

    async def generate_audio(self, text: str, path: str) -> None:
        self.audio_calls.append(text)
        Path(path).write_bytes(b"\0" * 16)


class _EmptyTimingTTS:
    """Returns ``{}`` instead of word timings; audio is still written."""

    initialized = True
    output_format = "wav"

    def __init__(self, timing_info=None) -> None:
        self.spoken: list[str] = []
        self.timing_info = timing_info if timing_info is not None else {}

    async def generate_audio_with_timing(self, text: str, path: str) -> dict:
        self.spoken.append(text)
        Path(path).write_bytes(b"\0" * 16)
        return self.timing_info

    async def generate_audio(self, text: str, path: str) -> None:
        self.spoken.append(text)
        Path(path).write_bytes(b"\0" * 16)


def _sanitized() -> str:
    return content_parser.sanitize_text_for_tts(SENTENCE)


def _estimated_info() -> dict:
    return process_tts_timing_data(_sanitized(), [], None)


def _fallback_words(sentence: str = SENTENCE) -> list[str]:
    return _get_highlightable_words(content_parser.sanitize_text_for_tts(sentence))


def _assert_estimated_text_and_measured_duration(info, sentence: str) -> None:
    """Common invariants for a producer's fallback timing dict."""
    displayed = content_parser.sentence_words(sentence)

    # The sanitizer split "state-of-the-art", so the original sentence and the
    # spoken text have different word counts.  This is the divergence the old
    # ``original_text`` call introduced.
    assert len(_get_highlightable_words(sentence)) != len(_fallback_words(sentence))

    assert [word for word, _s, _e in info["word_timings"]] == _fallback_words()
    assert "state-of-the-art" not in [word for word, _s, _e in info["word_timings"]]

    # The estimator still labels its own output as an estimate only when the
    # caller has no measurement; producers here do have one.
    assert info["duration_source"] == DURATION_SOURCE_PROVIDED
    assert info["total_duration"] == pytest.approx(MEASURED_DURATION)
    assert info["word_timings"][-1][2] == pytest.approx(MEASURED_DURATION)
    assert info["total_duration"] != pytest.approx(0.3 * len(info["word_timings"]))

    # Mapping for the reader's displayed tokens lands on the hyphenated token,
    # not one timing index ahead of it.
    assert mapping_for_displayed_words(displayed, info) == [0, 1, 5, 6, 7, 8, 9]


@pytest.mark.asyncio
async def test_sink_producer_fallback_uses_sanitized_text(monkeypatch, tmp_path):
    captured: list[audio_sink.DecodeJob] = []

    class _Queue:
        def put_nowait(self, item):
            captured.append(item)
            reader.running = False  # one job is enough; stop the loop

    tts = SimpleNamespace(
        initialized=True,
        output_format="wav",
        generate_audio=AsyncMock(),
    )
    reader = SimpleNamespace(
        tts_model=tts,
        chapters=[[SENTENCE]],
        chapter_idx=0,
        paragraph_idx=0,
        sentence_idx=0,
        running=True,
        audio_generation=7,
        _resume=None,
        _sink_seg=None,
        _session_dir=str(tmp_path),
        playback_speed=1.0,
        decode_queue=_Queue(),
        _advance_position=lambda pos, wrap=False: None,
    )

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(audio, "get_audio_duration", fake_duration)

    await audio._producer_loop_sink(reader, 7)

    assert len(captured) == 1
    job = captured[0]
    assert job.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(job.timing_info, SENTENCE)


@pytest.mark.asyncio
async def test_lookahead_producer_fallback_uses_sanitized_text(monkeypatch, tmp_path):
    reader = SimpleNamespace(
        chapter_idx=0,
        paragraph_idx=0,
        sentence_idx=0,
        chapters=[[SENTENCE]],
        tts_model=SimpleNamespace(
            output_format="wav",
            generate_audio=AsyncMock(),
        ),
        tts_cache=None,
        _advance_position=lambda pos, wrap=False: None,
    )
    buffer = LookaheadBuffer(reader, target_sentences=4)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(MEASURED_DURATION)
    assert info["total_duration"] == pytest.approx(duration)
    _assert_estimated_text_and_measured_duration(info, SENTENCE)


@pytest.mark.asyncio
async def test_parallel_sequential_fallback_uses_sanitized_text(
    monkeypatch, tmp_path
):
    tts = SimpleNamespace(
        output_format="wav",
        generate_audio=AsyncMock(),
    )
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.success is True
    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(result.timing_info, SENTENCE)


def _sink_reader(tmp_path, tts):
    """Reader double for the persistent-sink producer; one job then stop."""
    captured: list[audio_sink.DecodeJob] = []

    class _Queue:
        def put_nowait(self, item):
            captured.append(item)
            reader.running = False

    reader = SimpleNamespace(
        tts_model=tts,
        chapters=[[SENTENCE]],
        chapter_idx=0,
        paragraph_idx=0,
        sentence_idx=0,
        running=True,
        audio_generation=11,
        _resume=None,
        _sink_seg=None,
        _session_dir=str(tmp_path),
        playback_speed=1.0,
        decode_queue=_Queue(),
        _advance_position=lambda pos, wrap=False: None,
    )
    return reader, captured


def _lookahead_buffer(tmp_path, tts, cache=None) -> LookaheadBuffer:
    reader = SimpleNamespace(
        chapter_idx=0,
        paragraph_idx=0,
        sentence_idx=0,
        chapters=[[SENTENCE]],
        tts_model=tts,
        tts_cache=cache,
        _advance_position=lambda pos, wrap=False: None,
    )
    return LookaheadBuffer(reader, target_sentences=4)


# ── Raising generate_audio_with_timing → plain-audio fallback ──────────────


@pytest.mark.asyncio
async def test_sink_producer_raising_timing_falls_back(monkeypatch, tmp_path):
    tts = _RaisingTimingTTS()
    reader, captured = _sink_reader(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(audio, "get_audio_duration", fake_duration)

    await audio._producer_loop_sink(reader, 11)

    # Both calls got the sanitized text: the hyphen token was split and the
    # ellipsis rewritten before either engine path saw it.
    assert tts.timing_calls == [_sanitized()]
    assert tts.audio_calls == [_sanitized()]
    assert "state-of-the-art" not in tts.audio_calls[0]

    assert len(captured) == 1
    job = captured[0]
    assert job.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(job.timing_info, SENTENCE)


@pytest.mark.asyncio
async def test_legacy_producer_raising_timing_falls_back(monkeypatch, tmp_path):
    tts = _RaisingTimingTTS()
    items = []

    class _Queue:
        def full(self):
            return False

        async def put(self, item):
            items.append(item)

    reader = SimpleNamespace(
        running=True,
        chapters=[[SENTENCE]],
        chapter_idx=0,
        paragraph_idx=0,
        sentence_idx=0,
        tts_model=tts,
        audio_queue=_Queue(),
        _advance_position=lambda pos, wrap=False: None,
    )

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(audio, "get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "AUDIO_BUFFERS", [str(tmp_path / "legacy")])

    await audio._producer_loop(reader)

    assert tts.timing_calls == [_sanitized()]
    assert tts.audio_calls == [_sanitized()]

    jobs = [item for item in items if item is not None]
    assert len(jobs) == 1
    _path, _c, _p, _s, duration, info = jobs[0]
    assert duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(info, SENTENCE)


@pytest.mark.asyncio
async def test_lookahead_producer_raising_timing_falls_back(monkeypatch, tmp_path):
    tts = _RaisingTimingTTS()
    buffer = _lookahead_buffer(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    assert tts.timing_calls == [_sanitized()]
    assert tts.audio_calls == [_sanitized()]
    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(info, SENTENCE)


@pytest.mark.asyncio
async def test_parallel_worker_raising_timing_falls_back(monkeypatch, tmp_path):
    tts = _RaisingTimingTTS()
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    gen.submit((0, 0, 0), SENTENCE)
    await gen.dispatch()
    result = await gen.drain_next()
    await gen.shutdown()

    assert result.success is True
    assert tts.timing_calls == [_sanitized()]
    assert tts.audio_calls == [_sanitized()]
    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(result.timing_info, SENTENCE)


@pytest.mark.asyncio
async def test_parallel_sequential_raising_timing_falls_back(monkeypatch, tmp_path):
    tts = _RaisingTimingTTS()
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.success is True
    assert tts.timing_calls == [_sanitized()]
    assert tts.audio_calls == [_sanitized()]
    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(result.timing_info, SENTENCE)


# ── Produced ``{}`` payload → measured fallback ────────────────────────────


@pytest.mark.asyncio
async def test_sink_producer_empty_timing_dict_falls_back(monkeypatch, tmp_path):
    tts = _EmptyTimingTTS({})
    reader, captured = _sink_reader(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(audio, "get_audio_duration", fake_duration)

    await audio._producer_loop_sink(reader, 11)

    assert len(captured) == 1
    job = captured[0]
    assert job.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(job.timing_info, SENTENCE)


@pytest.mark.asyncio
async def test_lookahead_producer_empty_timing_dict_falls_back(monkeypatch, tmp_path):
    tts = _EmptyTimingTTS({})
    buffer = _lookahead_buffer(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(info, SENTENCE)


@pytest.mark.asyncio
async def test_parallel_sequential_empty_timing_dict_falls_back(
    monkeypatch, tmp_path
):
    tts = _EmptyTimingTTS({})
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(result.timing_info, SENTENCE)


# ── Estimated payload is not a measurement ────────────────────────────────


@pytest.mark.asyncio
async def test_lookahead_estimated_duration_is_replaced_by_ffprobe(
    monkeypatch, tmp_path
):
    estimated = _estimated_info()
    assert estimated["duration_source"] == DURATION_SOURCE_ESTIMATED
    assert estimated["total_duration"] == pytest.approx(3.0)
    tts = _EmptyTimingTTS(estimated)
    buffer = _lookahead_buffer(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    # The 0.3 s/word guess must not pace playback when the file is measurable.
    assert duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(info, SENTENCE)


@pytest.mark.asyncio
async def test_lookahead_estimated_duration_kept_when_unmeasurable(
    monkeypatch, tmp_path
):
    estimated = _estimated_info()
    tts = _EmptyTimingTTS(estimated)
    buffer = _lookahead_buffer(tmp_path, tts)

    async def no_measurement(_path):
        return 0.0

    monkeypatch.setattr(buffer, "_get_audio_duration", no_measurement)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(estimated["total_duration"])
    assert info["duration_source"] == DURATION_SOURCE_ESTIMATED
    assert info["total_duration"] == pytest.approx(estimated["total_duration"])


@pytest.mark.asyncio
async def test_parallel_sequential_estimated_duration_reestimated(
    monkeypatch, tmp_path
):
    estimated = _estimated_info()
    tts = _EmptyTimingTTS(estimated)
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(result.timing_info, SENTENCE)


@pytest.mark.asyncio
async def test_parallel_sequential_estimated_duration_kept_when_unmeasurable(
    monkeypatch, tmp_path
):
    estimated = _estimated_info()
    tts = _EmptyTimingTTS(estimated)
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return None

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.duration == pytest.approx(estimated["total_duration"])
    assert result.timing_info["duration_source"] == DURATION_SOURCE_ESTIMATED
    assert result.timing_info == estimated


@pytest.mark.asyncio
async def test_parallel_worker_reestimates_estimated_duration(
    monkeypatch, tmp_path
):
    estimated = _estimated_info()
    tts = _EmptyTimingTTS(estimated)
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    gen.submit((0, 0, 0), SENTENCE)
    await gen.dispatch()
    result = await gen.drain_next()
    await gen.shutdown()

    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_estimated_text_and_measured_duration(result.timing_info, SENTENCE)


# ── Native provider timings survive the duration probe ────────────────────
#
# Review fix: an unusable ``total_duration`` used to send every payload through
# ``process_tts_timing_data(sanitized, [], measured)`` -- including payloads
# whose word boundaries came from the provider.  A probe only supplies the
# missing *length*, so native boundaries must survive; only synthetic
# (``duration_source`` estimated/unknown) schedules are rebuilt.


def _assert_native_preserved(info) -> None:
    """Pin that ``info`` kept the provider's boundaries and adopted the probe."""
    assert info["duration_source"] == DURATION_SOURCE_PROVIDED
    assert info["total_duration"] == pytest.approx(MEASURED_DURATION)
    assert info["speech_duration"] == pytest.approx(NATIVE_TIMINGS[-1][2])
    assert info["word_timings"] == NATIVE_TIMINGS

    rebuilt = process_tts_timing_data(_sanitized(), [], MEASURED_DURATION)
    assert info["word_timings"] != rebuilt["word_timings"]
    # The measurement closes the queue item / dict, not the last word: the
    # provider's trailing silence is its own.
    assert info["word_timings"][-1][2] < info["total_duration"]


@pytest.mark.parametrize(
    "source", [DURATION_SOURCE_TIMINGS, DURATION_SOURCE_PROVIDED]
)
@pytest.mark.asyncio
async def test_lookahead_native_timings_survive_probe(
    monkeypatch, tmp_path, source
):
    tts = _EmptyTimingTTS(_native_info(source=source))
    buffer = _lookahead_buffer(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(MEASURED_DURATION)
    _assert_native_preserved(info)


@pytest.mark.asyncio
async def test_lookahead_legacy_native_payload_is_preserved(monkeypatch, tmp_path):
    """No provenance: keeping the boundaries is the conservative choice."""
    tts = _EmptyTimingTTS(_native_info(source=None))
    buffer = _lookahead_buffer(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(MEASURED_DURATION)
    _assert_native_preserved(info)


@pytest.mark.asyncio
async def test_lookahead_synthetic_payload_without_total_is_rebuilt(
    monkeypatch, tmp_path
):
    """A synthetic schedule is invalidated by the measurement, so rebuild it."""
    synthetic = process_tts_timing_data(_sanitized(), [], None)
    synthetic["total_duration"] = None  # sidecar lost the guess length
    synthetic["speech_duration"] = 0.0
    assert synthetic["duration_source"] == DURATION_SOURCE_ESTIMATED

    tts = _EmptyTimingTTS(synthetic)
    buffer = _lookahead_buffer(tmp_path, tts)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    rebuilt = process_tts_timing_data(_sanitized(), [], MEASURED_DURATION)
    assert duration == pytest.approx(MEASURED_DURATION)
    assert info["duration_source"] == DURATION_SOURCE_PROVIDED
    assert info["word_timings"] == rebuilt["word_timings"]
    assert info["word_timings"][-1][2] == pytest.approx(MEASURED_DURATION)


@pytest.mark.asyncio
async def test_parallel_sequential_native_timings_survive_probe(
    monkeypatch, tmp_path
):
    tts = _EmptyTimingTTS(_native_info())
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_native_preserved(result.timing_info)


@pytest.mark.asyncio
async def test_parallel_worker_native_timings_survive_probe(monkeypatch, tmp_path):
    tts = _EmptyTimingTTS(_native_info())
    gen = ParallelTTSGen(reader=SimpleNamespace(), tts_model=tts, cache=None)

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))

    gen.submit((0, 0, 0), SENTENCE)
    await gen.dispatch()
    result = await gen.drain_next()
    await gen.shutdown()

    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_native_preserved(result.timing_info)


@pytest.mark.asyncio
async def test_lookahead_cache_hit_native_timings_survive_probe(
    monkeypatch, tmp_path
):
    source_path = tmp_path / "cached.wav"
    source_path.write_bytes(b"\0" * 16)
    hit = SimpleNamespace(
        audio_path=str(source_path),
        timing_info=_native_info(),
        duration=0.0,
    )
    cache = MagicMock()
    cache.lookup.return_value = hit

    buffer = _lookahead_buffer(tmp_path, _EmptyTimingTTS(), cache=cache)

    async def fake_duration(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(buffer, "_get_audio_duration", fake_duration)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(MEASURED_DURATION)
    _assert_native_preserved(info)
    cache.store.assert_not_called()


@pytest.mark.asyncio
async def test_parallel_cache_hit_native_timings_survive_probe(
    monkeypatch, tmp_path
):
    hit = SimpleNamespace(
        audio_path=str(tmp_path / "cached.wav"),
        timing_info=_native_info(),
        duration=0.0,
    )
    cache = MagicMock()
    cache.lookup.return_value = hit
    gen = ParallelTTSGen(
        reader=SimpleNamespace(), tts_model=_EmptyTimingTTS(), cache=cache
    )

    async def fake_probe(_path):
        return MEASURED_DURATION

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.duration == pytest.approx(MEASURED_DURATION)
    _assert_native_preserved(result.timing_info)
    cache.store.assert_not_called()


# ── Legacy cache sidecars keep being trusted ──────────────────────────────


@pytest.mark.asyncio
async def test_lookahead_legacy_cache_sidecar_not_reprobed(monkeypatch, tmp_path):
    legacy = {
        "word_timings": [("cached", 0.0, 2.5)],
        "speech_duration": 2.5,
        "total_duration": 2.5,
        "word_mapping": [0],
    }
    source = tmp_path / "cached.wav"
    source.write_bytes(b"\0" * 16)
    hit = SimpleNamespace(
        audio_path=str(source), timing_info=legacy, duration=2.5
    )
    cache = MagicMock()
    cache.lookup.return_value = hit

    buffer = _lookahead_buffer(tmp_path, _EmptyTimingTTS(), cache=cache)

    async def must_not_probe(_path):
        raise AssertionError("legacy sidecar should not be re-probed")

    monkeypatch.setattr(buffer, "_get_audio_duration", must_not_probe)
    monkeypatch.setattr(config, "LOOKAHEAD_TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    assert await buffer._generate_and_enqueue() is True

    _path, _c, _p, _s, duration, info = buffer._queue.get_nowait()
    assert duration == pytest.approx(2.5)
    assert info is legacy


@pytest.mark.asyncio
async def test_parallel_legacy_cache_sidecar_not_reprobed(monkeypatch, tmp_path):
    legacy = {
        "word_timings": [("cached", 0.0, 2.5)],
        "speech_duration": 2.5,
        "total_duration": 2.5,
        "word_mapping": [0],
    }
    hit = SimpleNamespace(
        audio_path=str(tmp_path / "cached.wav"),
        timing_info=legacy,
        duration=2.5,
    )
    cache = MagicMock()
    cache.lookup.return_value = hit
    gen = ParallelTTSGen(
        reader=SimpleNamespace(), tts_model=_EmptyTimingTTS(), cache=cache
    )

    async def must_not_probe(_path):
        raise AssertionError("legacy sidecar should not be re-probed")

    monkeypatch.setattr(tts_parallel, "_probe_duration", must_not_probe)

    result = await gen._generate_one_sequential((0, 0, 0), SENTENCE)

    assert result.duration == pytest.approx(2.5)
    assert result.timing_info is legacy
    cache.store.assert_not_called()
