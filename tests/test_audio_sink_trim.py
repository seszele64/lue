"""ffmpeg-backed regression tests for the optional trailing silence trim.

The trim must be suffix-only: leading silence and internal pauses are part of
the affine output → source time map used by word highlighting and pause/resume,
so deleting them silently shifts every later word.  These tests synthesise
speech-like audio (tones with a lead-in, an internal pause, a long tail and a
very short terminal word) and verify the real ffmpeg filter chain rather than
only comparing filter strings.

Run with ffmpeg available; the pure-unit tests do not need it.

Isolation note: every test that drives ``Lue._update_highlight_from_sink`` is
``async def`` even though it never awaits.  That method reads
``asyncio.get_event_loop()``, and other modules end with ``asyncio.run()``,
which clears the thread's current loop.  Declaring these as asyncio tests (the
suite uses ``asyncio_mode = "auto"``) gives each one a live loop from
pytest-asyncio, so the module passes in any ordering instead of relying on a
loop left behind by an earlier test.
"""

from __future__ import annotations

import array
import math
import shutil
import subprocess
import sys
import wave
from types import MethodType, SimpleNamespace

import pytest

from lue import audio_sink, config
from lue.reader import Lue
from lue.timing_calculator import (
    process_tts_timing_data,
    timing_word_timings_source,
)

SR = 48000
TERMINAL_ONSET = 4.40  # source seconds: 0.7 lead + 1.0 + 0.9 pause + 1.0 + 0.8
TERMINAL_END = 4.48
SOURCE_ONSETS = (0.70, 2.60, 4.40)

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg is required"
)


# ── Synthetic fixture ──────────────────────────────────────────────────────


def _tone(freq: float, duration: float, amplitude: float) -> list[int]:
    return [
        int(32767 * amplitude * math.sin(2 * math.pi * freq * i / SR))
        for i in range(int(SR * duration))
    ]


def _silence(duration: float) -> list[int]:
    return [0] * int(SR * duration)


def _write_fixture(path) -> None:
    samples: list[int] = []
    samples += _silence(0.70)
    samples += _tone(440.0, 1.00, 0.30)
    samples += _silence(0.90)          # internal pause: must survive trimming
    samples += _tone(660.0, 1.00, 0.30)
    samples += _silence(0.80)
    samples += _tone(880.0, 0.08, 0.10)  # short terminal word: must not clip
    samples += _silence(0.90)          # removable tail

    pcm = array.array("h", samples)
    if sys.byteorder != "little":  # pragma: no cover - CI runs little-endian
        pcm.byteswap()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


@pytest.fixture(scope="module")
def speech_wav(tmp_path_factory):
    path = tmp_path_factory.mktemp("trim-audio") / "speech.wav"
    _write_fixture(path)
    return path


@pytest.fixture(scope="module")
def speech_mp3(speech_wav, tmp_path_factory):
    if shutil.which("ffmpeg") is None:  # pragma: no cover - marker handles it
        pytest.skip("ffmpeg is required")
    path = tmp_path_factory.mktemp("trim-mp3") / "speech.mp3"
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(speech_wav), "-codec:a", "libmp3lame", "-q:a", "2",
            str(path),
        ],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    return path


# ── PCM helpers (stdlib only, no numpy in the test extras) ─────────────────


def _decode(path, speed: float, src_offset: float = 0.0, trim: bool = True):
    """Decode with the production command and return interleaved s16 stereo."""
    proc = subprocess.run(
        audio_sink.build_decode_command(str(path), speed, src_offset, trim),
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    pcm = array.array("h")
    pcm.frombytes(proc.stdout[: len(proc.stdout) // 2 * 2])
    if sys.byteorder != "little":  # pragma: no cover
        pcm.byteswap()
    return pcm


def _mono(pcm) -> array.array:
    return array.array(
        "f", ((pcm[i] + pcm[i + 1]) / 2.0 for i in range(0, len(pcm) - 1, 2))
    )


def _duration(pcm) -> float:
    return len(pcm) / 2 / SR


def _onsets(mono, threshold: float = 100.0, step: int = 240) -> list[float]:
    """5 ms max-envelope onset detector; merges hits closer than 50 ms."""
    found: list[float] = []
    previously_active = False
    for start in range(0, len(mono), step):
        window = mono[start:start + step]
        if not window:
            break
        active = max(abs(sample) for sample in window) > threshold
        if active and not previously_active:
            onset = start / SR
            if not found or onset - found[-1] > 0.05:
                found.append(onset)
        previously_active = active
    return found


def _peak(mono, start: float, end: float) -> float:
    begin = max(0, int(start * SR))
    stop = min(len(mono), int(end * SR))
    window = mono[begin:stop]
    return max((abs(sample) for sample in window), default=0.0)


def _assert_onsets_match(untrimmed, trimmed, tolerance=0.010):
    assert len(trimmed) == len(untrimmed), (untrimmed, trimmed)
    for expected, actual in zip(untrimmed, trimmed):
        assert abs(actual - expected) <= tolerance, (untrimmed, trimmed)


# ── The real filter chain ──────────────────────────────────────────────────


def test_trim_filter_is_suffix_only_contract():
    chain = audio_sink._TRIM_FILTER
    assert chain.startswith(
        "areverse,silenceremove=start_periods=1:start_duration=0:"
    )
    assert "stop_" not in chain
    assert audio_sink.trim_filter_deletes_only_suffix(chain)

    # Forward trailing trim (stop_periods) stops at the first internal pause
    # and discards the rest of the sentence; it must never be accepted.
    assert not audio_sink.trim_filter_deletes_only_suffix(
        "silenceremove=stop_periods=1:stop_duration=0:stop_threshold=-60dB,"
    )
    assert not audio_sink.trim_filter_deletes_only_suffix(
        "silenceremove=start_periods=1:start_duration=0.3,"
    )

    for speed in (0.5, 1.0, 1.5, 2.0, 4.0):
        flt = audio_sink.build_decode_filter(speed, trim=True)
        assert flt.startswith(chain)
        assert flt.index(chain) < flt.index("aresample=48000")


def test_trim_happens_before_atempo():
    """Trailing trim must run in the source domain, before speed scaling.

    atempo has a look-ahead and changes sample positions; trimming after it
    would detect a shortened terminal word at the scaled length (and the kept
    tail would no longer be the configured 200 ms of source audio).  The
    suffix-only chain must therefore precede every atempo stage.
    """
    trim = audio_sink._TRIM_FILTER
    for speed in (0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
        chain = audio_sink.build_decode_filter(speed, trim=True)
        assert chain.index(trim) < chain.index("aresample=48000")
        if abs(speed - 1.0) > 1e-4:
            assert "atempo=" in chain
            assert chain.index(trim) < chain.index("atempo="), (
                f"trim must precede atempo at {speed}x: {chain}"
            )
            assert chain.index("atempo=") < chain.index("aresample=48000")


@requires_ffmpeg
@pytest.mark.parametrize("speed", [0.5, 1.0, 1.5, 2.0, 4.0])
def test_trim_keeps_internal_pauses_and_short_terminal_word(speech_wav, speed):
    untrimmed = _mono(_decode(speech_wav, speed, trim=False))
    trimmed = _mono(_decode(speech_wav, speed, trim=True))

    assert _duration(_decode(speech_wav, speed, trim=True)) < _duration(
        _decode(speech_wav, speed, trim=False)
    )

    expected = _onsets(untrimmed)
    actual = _onsets(trimmed)
    assert len(expected) == 3, expected
    _assert_onsets_match(expected, actual)

    # The harness would hide a wholesale mapping shift if only "trim equals
    # untrim" were checked, so pin the absolute output positions too.  atempo
    # has a small pre-echo at low speeds, hence the 80 ms allowance.
    for source_onset, measured in zip(SOURCE_ONSETS, actual):
        assert abs(measured - source_onset / speed) <= 0.08, (
            speed, source_onset, measured
        )

    # The 80 ms terminal word is still there at full level.
    terminal_peak = _peak(
        trimmed,
        TERMINAL_ONSET / speed - 0.03,
        TERMINAL_END / speed + 0.05,
    )
    untrimmed_peak = _peak(
        untrimmed,
        TERMINAL_ONSET / speed - 0.03,
        TERMINAL_END / speed + 0.05,
    )
    assert terminal_peak >= 0.5 * untrimmed_peak > 0
    assert terminal_peak > 1000

    # Everything before the terminal word is sample-identical up to one LSB,
    # which is the actual guarantee that no internal pause was removed.
    cut = int((TERMINAL_ONSET / speed - 0.02) * SR)
    differences = [
        abs(untrimmed[i] - trimmed[i]) for i in range(min(cut, len(trimmed)))
    ]
    assert differences
    assert max(differences) <= 2, max(differences)

    # The tail is shortened but a seek target remains after the terminal word.
    # atempo quantises its output and loses ~20 ms of the expected scaling at
    # 4x (the untrimmed reference is short by the same amount), so require a
    # 20 ms remainder rather than the full 50 ms kept-tail divided by speed.
    assert _duration(_decode(speech_wav, speed, trim=True)) >= (
        TERMINAL_END / speed + 0.02
    )


@requires_ffmpeg
@pytest.mark.parametrize("speed", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("src_offset", [0.30, 2.40])
def test_trim_with_seek_preserves_output_to_source_mapping(
    speech_wav, speed, src_offset
):
    untrimmed = _mono(_decode(speech_wav, speed, src_offset, trim=False))
    trimmed = _mono(_decode(speech_wav, speed, src_offset, trim=True))

    expected = _onsets(untrimmed)
    actual = _onsets(trimmed)
    assert len(expected) == len(actual), (expected, actual)
    _assert_onsets_match(expected, actual)

    first_source = next(onset for onset in SOURCE_ONSETS if onset > src_offset)
    assert abs(actual[0] - (first_source - src_offset) / speed) <= 0.08, (
        speed, src_offset, actual
    )
    # The terminal word survives a resume seek as well.
    assert abs(actual[-1] - (TERMINAL_ONSET - src_offset) / speed) <= 0.08

    cut = int(((TERMINAL_ONSET - src_offset) / speed - 0.02) * SR)
    differences = [
        abs(untrimmed[i] - trimmed[i]) for i in range(min(cut, len(trimmed)))
    ]
    assert differences
    assert max(differences) <= 2, max(differences)


@requires_ffmpeg
@pytest.mark.parametrize("speed", [1.0, 2.0])
def test_trim_preserves_compressed_mp3_onsets(speech_mp3, speed):
    untrimmed = _mono(_decode(speech_mp3, speed, trim=False))
    trimmed = _mono(_decode(speech_mp3, speed, trim=True))

    expected = _onsets(untrimmed)
    actual = _onsets(trimmed)
    assert len(expected) == len(actual), (expected, actual)
    _assert_onsets_match(expected, actual)
    assert _peak(
        trimmed,
        TERMINAL_ONSET / speed - 0.03,
        TERMINAL_END / speed + 0.05,
    ) > 1000


# ── Zero-output trim (resume inside the removed tail) ──────────────────────


def test_trimmed_to_empty_only_for_clean_zero_byte_decode(monkeypatch):
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    assert audio_sink._trimmed_to_empty(0, 0) is True
    assert audio_sink._trimmed_to_empty(0, 1) is False
    assert audio_sink._trimmed_to_empty(128, 0) is False

    monkeypatch.setattr(config, "TRIM_SILENCE", False)
    assert audio_sink._trimmed_to_empty(0, 0) is False


async def test_resume_in_trimmed_tail_is_skipped_without_error(
    monkeypatch, caplog, tmp_path
):
    """A resume seek inside removed silence must not retry or pad an error."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)

    calls: list[str] = []

    async def fake_decode(reader, gen, job, seg):  # noqa: ARG001
        calls.append(job.file_path)
        return 0, 0

    silence_pads: list[int] = []

    async def fake_silence(reader, gen, table, clock, stream, nbytes, seg):  # noqa: ARG001
        silence_pads.append(nbytes)
        return True, None

    monkeypatch.setattr(audio_sink, "_run_decode_once", fake_decode)
    monkeypatch.setattr(audio_sink, "_write_silence", fake_silence)

    table = audio_sink.SegmentTable()
    reader = SimpleNamespace(
        audio_generation=1,
        segment_table=table,
        sink_clock=audio_sink.SinkClock(),
        sink=SimpleNamespace(stdin=None),
    )
    job = audio_sink.DecodeJob(
        generation=1,
        file_path=str(tmp_path / "missing.wav"),
        pos=(0, 0, 0),
        timing_info={"word_timings": []},
        requested_speed=2.0,
        duration=1.0,
        src_offset=0.95,  # inside the trimmed-away trailing silence
    )

    with caplog.at_level("DEBUG"):
        await audio_sink._decode_and_write(reader, 1, job)

    assert calls == [job.file_path], "trimmed-empty must not be retried"
    assert silence_pads == [], "trimmed-empty must not insert error silence"
    assert "Decode failed" not in caplog.text
    assert len(table.segments) == 1
    assert table.segments[0].out_duration == 0.0


async def test_zero_output_without_trim_still_retries_and_pads(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "TRIM_SILENCE", False)

    calls: list[str] = []

    async def fake_decode(reader, gen, job, seg):  # noqa: ARG001
        calls.append(job.file_path)
        return 0, 0

    silence_pads: list[int] = []

    async def fake_silence(reader, gen, table, clock, stream, nbytes, seg):  # noqa: ARG001
        silence_pads.append(nbytes)
        return True, None

    monkeypatch.setattr(audio_sink, "_run_decode_once", fake_decode)
    monkeypatch.setattr(audio_sink, "_write_silence", fake_silence)

    reader = SimpleNamespace(
        audio_generation=1,
        segment_table=audio_sink.SegmentTable(),
        sink_clock=audio_sink.SinkClock(),
        sink=SimpleNamespace(stdin=None),
    )
    job = audio_sink.DecodeJob(
        generation=1,
        file_path=str(tmp_path / "missing.wav"),
        pos=(0, 0, 0),
        duration=1.0,
    )

    await audio_sink._decode_and_write(reader, 1, job)

    assert len(calls) == 2, "a real zero-byte failure must still be retried once"
    assert silence_pads, "a real zero-byte failure must insert failure silence"


# ── Real SegmentTable / reader semantics ───────────────────────────────────
#
# The zero-output tests above stub the decoder.  These use the production
# SegmentTable and the real reader lookup/snapshot methods, because the bug
# they guard lives in those lookups: a zero-length row must not become the
# active segment, and a pause at the produced end must not seek back into the
# tail that trimming removed.


class _FixedClock:
    def __init__(self, position: float):
        self._position = position

    def position(self, now=None):  # noqa: ARG002 - matches SinkClock
        return self._position


def _highlight_reader(table, clock, chapters):
    reader = SimpleNamespace(
        chapters=chapters,
        current_sentence_words=[],
        ui_word_idx=0,
        audio_generation=1,
        _sink_seg=None,
        pending_restart_task=None,
        segment_table=table,
        sink_clock=clock,
    )
    reader._load_segment_words = MethodType(Lue._load_segment_words, reader)
    reader._word_index_for_segment = MethodType(
        Lue._word_index_for_segment, reader
    )
    return reader


def _append(table, seg):
    table.open_segment(seg)
    table.close_segment()
    return seg


def test_find_skips_zero_length_rows():
    """A trimmed-to-nothing row covers no audio and must never be active."""
    table = audio_sink.SegmentTable()
    first = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.6, src_duration=1.0,
        ),
    )
    empty = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 1), out_start=0.6,
            src_duration=1.0, src_offset=0.7,
        ),
    )
    assert empty.out_duration == 0.0

    # At and past the trimmed row's position, the last audible row wins.
    assert table.find(0.6) is first
    assert table.find(0.9) is first

    # Between two real rows the zero-length row must not shadow the next one.
    table = audio_sink.SegmentTable()
    first = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.6, src_duration=1.0,
        ),
    )
    _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 1), out_start=0.6,
            src_duration=1.0, src_offset=0.7,
        ),
    )
    nxt = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 2), out_start=0.6,
            out_duration=0.4, src_duration=0.4,
        ),
    )
    assert table.find(0.6) is nxt
    assert table.find(0.2) is first

    # Only trimmed-empty rows means there is no audible segment at all.
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            src_duration=1.0, src_offset=0.9,
        ),
    )
    assert table.find(0.0) is None


async def test_pause_at_produced_end_advances_instead_of_sticking():
    """A pause on a fully trimmed tail must not resume inside that tail."""
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.6, src_duration=1.0,
        ),
    )
    # A resume at 0.7 s of this paragraph produced no audible samples, so the
    # row is zero-length.  Its src_offset (0.7 s) is in the removed tail.
    _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 1), out_start=0.6,
            src_duration=1.0, src_offset=0.7,
        ),
    )

    reader = SimpleNamespace(
        chapters=[["First sentence. Second sentence."]],
        _sink_seg=None,
        audio_generation=1,
    )
    reader._advance_position = MethodType(Lue._advance_position, reader)
    reader.sink_clock = _FixedClock(0.6)
    reader.segment_table = table

    # Old behaviour returned ((0, 0, 1), 0.7): decoding from 0.7 s trims to
    # nothing again, so the next pause snapshots the same unusable offset.
    assert Lue._snapshot_resume_position(reader) == ((0, 0, 1), 0.0)


async def test_pause_while_segment_is_still_open_keeps_the_seek_target():
    """The writer's head is not the audible end while a segment is open."""
    table = audio_sink.SegmentTable()
    table.open_segment(
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.6, src_duration=10.0,
        )
    )

    reader = SimpleNamespace(
        chapters=[["First sentence. Second sentence."]],
        _sink_seg=None,
        audio_generation=1,
    )
    reader._advance_position = MethodType(Lue._advance_position, reader)
    reader.sink_clock = _FixedClock(0.6)
    reader.segment_table = table

    assert Lue._snapshot_resume_position(reader) == ((0, 0, 0), 0.6)


async def test_highlight_never_activates_a_zero_length_tail_row():
    table = audio_sink.SegmentTable()
    first = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.6, src_duration=1.0,
        ),
    )
    _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 1), out_start=0.6,
            src_duration=1.0, src_offset=0.7,
        ),
    )

    reader = _highlight_reader(
        table, _FixedClock(0.6), [["Alpha beta gamma.", "Next sentence."]]
    )
    Lue._update_highlight_from_sink(reader)

    assert reader._sink_seg is first, "zero-length row became the active segment"
    assert (reader.chapter_idx, reader.paragraph_idx, reader.sentence_idx) == (
        0, 0, 0
    )
    assert reader.ui_word_idx == 2, "the last word of the audible sentence holds"


async def test_trimmed_estimated_schedule_holds_last_word_at_audible_end():
    """The estimator's untrimmed span must not freeze mid-sentence at the end."""
    timings = [
        ("alpha", 0.0, 1.0),
        ("beta", 1.0, 2.0),
        ("gamma", 2.0, 3.0),
        ("delta", 3.0, 4.0),
    ]
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=2.4,  # trimmed from the 4.0 s the schedule spans
            src_duration=4.0,
            word_timings=timings,
            word_mapping=[0, 1, 2, 3],
        ),
    )

    reader = _highlight_reader(
        table, _FixedClock(2.4), [["Alpha beta gamma delta."]]
    )
    Lue._update_highlight_from_sink(reader)

    # The lagging schedule alone lands on "gamma" (index 2) and never reaches
    # "delta"; at the produced end the reader must hold the final word.
    assert reader.ui_word_idx == 3


async def test_open_segment_writer_head_is_not_an_audible_end():
    """A writer that is ahead must not make the highlight jump to the last word."""
    timings = [
        ("alpha", 0.0, 1.0),
        ("beta", 1.0, 2.0),
        ("gamma", 2.0, 3.0),
        ("delta", 3.0, 4.0),
    ]
    table = audio_sink.SegmentTable()
    seg = table.open_segment(
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=2.4,  # bytes written so far; more are still coming
            src_duration=4.0,
            word_timings=timings,
            word_mapping=[0, 1, 2, 3],
        )
    )

    reader = _highlight_reader(
        table, _FixedClock(2.4), [["Alpha beta gamma delta."]]
    )
    Lue._update_highlight_from_sink(reader)

    assert table.is_open(seg)
    assert reader.ui_word_idx == 2, "an open segment must use its timing schedule"


# ── Estimated schedules under trimming: provenance-aware correction ────────
#
# The estimator spreads a sentence over the *whole* source file, trailing
# silence included, while trimming only shortens the produced clip.  Without a
# correction the schedule's tail falls past the produced end and the last
# words are never highlighted.  The correction may only apply to a schedule we
# know the estimator made: provider boundaries and unknown provenance must be
# left exactly as they are.

TRIM_SCHEDULE = [
    ("alpha", 0.0, 1.0),
    ("beta", 1.0, 2.0),
    ("gamma", 2.0, 3.0),
    ("delta", 3.0, 4.0),
]


def _trimmed_estimated_segment(**overrides):
    kwargs = dict(
        generation=1,
        pos=(0, 0, 0),
        out_start=0.0,
        out_duration=2.4,  # trimmed from the 4.0 s the schedule spans
        src_duration=4.0,
        src_offset=0.0,
        speed=1.0,
        word_timings=list(TRIM_SCHEDULE),
        word_mapping=[0, 1, 2, 3],
        timings_source="estimated",
    )
    kwargs.update(overrides)
    return audio_sink.Segment(**kwargs)


def _index_at_word_reader_resolution(seg, clock_position, words):
    table = audio_sink.SegmentTable()
    _append(table, seg)
    reader = _highlight_reader(table, _FixedClock(clock_position), [[words]])
    Lue._update_highlight_from_sink(reader)
    return reader.ui_word_idx


async def test_estimated_schedule_reaches_last_words_of_an_interior_sentence(monkeypatch):
    """A trimmed interior sentence must still show its final words."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    assert _index_at_word_reader_resolution(
        _trimmed_estimated_segment(), 2.35, "Alpha beta gamma delta."
    ) == 3

    # The schedule alone (no correction) lands on "gamma" here; guard the
    # guard so this test cannot pass vacuously if the geometry changes.
    unsourced = _trimmed_estimated_segment(timings_source=None)
    assert _index_at_word_reader_resolution(
        unsourced, 2.35, "Alpha beta gamma delta."
    ) == 2


async def test_corrected_interior_sentence_releases_the_highlight_to_the_next_row(
    monkeypatch,
):
    """The correction must not leak past the segment into the next sentence."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    table = audio_sink.SegmentTable()
    _append(table, _trimmed_estimated_segment())
    _append(
        table,
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 1),
            out_start=2.4,
            out_duration=0.9,
            src_duration=0.9,
            word_timings=[("next", 0.0, 0.5), ("sentence", 0.5, 0.9)],
            word_mapping=[0, 1],
            timings_source="engine",
        ),
    )

    reader = _highlight_reader(
        table,
        _FixedClock(2.35),
        [["Alpha beta gamma delta.", "Next sentence."]],
    )
    Lue._update_highlight_from_sink(reader)
    assert reader.ui_word_idx == 3
    assert (reader.chapter_idx, reader.paragraph_idx, reader.sentence_idx) == (
        0, 0, 0
    )

    reader.sink_clock = _FixedClock(2.45)
    Lue._update_highlight_from_sink(reader)
    assert (reader.chapter_idx, reader.paragraph_idx, reader.sentence_idx) == (
        0, 0, 1
    )
    assert reader.ui_word_idx == 0


async def test_native_bounds_are_never_rescaled(monkeypatch):
    """Engine boundaries are real onsets: trimming must not move them."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    seg = _trimmed_estimated_segment(timings_source="engine")
    assert _index_at_word_reader_resolution(
        seg, 2.35, "Alpha beta gamma delta."
    ) == 2


async def test_unknown_provenance_is_never_rescaled(monkeypatch):
    """A pre-provenance payload may hold native bounds, so leave it alone."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    seg = _trimmed_estimated_segment(timings_source=None)
    assert _index_at_word_reader_resolution(
        seg, 2.35, "Alpha beta gamma delta."
    ) == 2


async def test_no_trim_means_no_correction(monkeypatch):
    """With trimming off the produced clip is the source; nothing to rescale."""
    monkeypatch.setattr(config, "TRIM_SILENCE", False)
    seg = _trimmed_estimated_segment()
    assert _index_at_word_reader_resolution(
        seg, 2.35, "Alpha beta gamma delta."
    ) == 2


async def test_open_estimated_segment_is_not_rescaled_from_the_writer_head(
    monkeypatch,
):
    """The writer's head must not contract the schedule under the listener."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    table = audio_sink.SegmentTable()
    seg = table.open_segment(_trimmed_estimated_segment())
    reader = _highlight_reader(
        table, _FixedClock(2.35), [["Alpha beta gamma delta."]]
    )
    Lue._update_highlight_from_sink(reader)

    assert table.is_open(seg)
    assert reader.ui_word_idx == 2


async def test_resumed_estimated_segment_reaches_its_last_word(monkeypatch):
    """A resume starts part-way into the schedule; its offset seeds the span."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    # Resume at source 1.5 s; the trimmed clip ends at source 3.0 s.
    seg = _trimmed_estimated_segment(src_offset=1.5, out_duration=1.5)
    assert _index_at_word_reader_resolution(
        seg, 1.45, "Alpha beta gamma delta."
    ) == 3

    # Native boundaries in the same resumed geometry stay where the engine put
    # them (source 2.95 s is still inside "gamma").
    native = _trimmed_estimated_segment(
        src_offset=1.5, out_duration=1.5, timings_source="engine"
    )
    assert _index_at_word_reader_resolution(
        native, 1.45, "Alpha beta gamma delta."
    ) == 2


async def test_resume_offset_is_in_source_seconds_not_output_seconds(monkeypatch):
    """At 2x the produced span is halved; the offset is not."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    seg = _trimmed_estimated_segment(speed=2.0, out_duration=1.2)
    # local_src = 0 + 1.15 * 2 = 2.3 s; scaled schedule time is 3.83 s.
    assert _index_at_word_reader_resolution(
        seg, 1.15, "Alpha beta gamma delta."
    ) == 3


async def test_decode_segment_records_provenance_without_mutating_payload(
    monkeypatch, tmp_path
):
    """The writer copies provenance onto the row; the payload stays untouched."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)

    async def fake_decode(reader, gen, job, seg):  # noqa: ARG001
        return 0, 0  # clean decode trimmed to nothing: row is kept, no write

    monkeypatch.setattr(audio_sink, "_run_decode_once", fake_decode)

    table = audio_sink.SegmentTable()
    reader = SimpleNamespace(
        audio_generation=1,
        segment_table=table,
        sink_clock=audio_sink.SinkClock(),
        sink=SimpleNamespace(stdin=None),
    )

    estimated = process_tts_timing_data("Alpha beta gamma delta.", [], 4.0)
    before = {key: value for key, value in estimated.items()}
    job = audio_sink.DecodeJob(
        generation=1,
        file_path=str(tmp_path / "missing.wav"),
        pos=(0, 0, 0),
        timing_info=estimated,
        requested_speed=1.0,
        duration=4.0,
    )
    await audio_sink._decode_and_write(reader, 1, job)

    assert table.segments[0].timings_source == "estimated"
    assert estimated == before, "the timing payload must not gain keys"
    assert "timings_source" not in job.timing_info or (
        job.timing_info["timings_source"] == "estimated"
    )

    # Native payloads carry their own label through unchanged.
    native = process_tts_timing_data(
        "Alpha beta gamma delta.", list(TRIM_SCHEDULE), 4.0
    )
    table.clear()
    job = audio_sink.DecodeJob(
        generation=1,
        file_path=str(tmp_path / "missing.wav"),
        pos=(0, 0, 0),
        timing_info=native,
        duration=4.0,
    )
    await audio_sink._decode_and_write(reader, 1, job)
    assert table.segments[0].timings_source == "engine"


def test_cached_sidecar_keeps_word_timings_provenance(tmp_path):
    """Provenance must survive the cache round trip, including old sidecars."""
    from lue.tts_cache import TTSCache

    cache = TTSCache(str(tmp_path / "cache"), 10**9, "engine", "voice")
    source = tmp_path / "audio.wav"
    source.write_bytes(b"\x00\x00")

    fresh = process_tts_timing_data("Hello, world.", [], 2.0)
    assert cache.store("Hello, world.", str(source), fresh)
    hit = cache.lookup("Hello, world.")
    assert hit is not None
    assert timing_word_timings_source(hit.timing_info) == "estimated"

    # Pre-provenance sidecar whose duration was measured: provenance unknown,
    # so it is never assumed synthetic.
    legacy_native = {
        "word_timings": [("Hello", 0.0, 0.4), ("world", 0.4, 0.9)],
        "speech_duration": 0.9,
        "total_duration": 2.0,
        "word_mapping": [0, 1],
        "duration_source": "provided",
    }
    legacy_estimated = process_tts_timing_data("Hello, world.", [], 2.0)
    legacy_estimated.pop("timings_source")
    legacy_estimated["duration_source"] = "estimated"

    assert cache.store("Hello, world.", str(source), legacy_native)
    assert cache.store("Hello, world.", str(source), legacy_estimated)
    hit = cache.lookup("Hello, world.")
    assert hit is not None
    assert timing_word_timings_source(hit.timing_info) == "estimated"


# ── Open → closed transition under a trimmed estimated schedule ─────────────
#
# The correction can only be computed once the writer closes the segment (an
# open segment's ``out_duration`` is the writer's head, not the produced end).
# The first tick after the close therefore sees the full correction at once;
# without smoothing it jumps the displayed index over every word between the
# lagging identity schedule and the corrected one.  These tests drive the real
# reader update at 20 Hz across the transition and pin the two guarantees: the
# index never moves backwards and never skips a word.
#
# Like every other test here that drives the sink highlight, they are
# ``async def`` even without an ``await``: the reader timestamps ticks with
# ``asyncio.get_event_loop()``, and pytest-asyncio supplies a fresh loop per
# asyncio test.  Other modules end with ``asyncio.run()``, which clears the
# thread's current loop, so a plain ``def`` test here would only pass when it
# happened to run before one of them.




class _MutableClock:
    def __init__(self, position: float = 0.0):
        self._position = position

    def set(self, position: float) -> None:
        self._position = position

    def position(self, now=None):  # noqa: ARG002 - matches SinkClock
        return self._position


def _ten_word_schedule():
    words = [f"w{i}" for i in range(10)]
    timings = [(word, float(i), float(i + 1)) for i, word in enumerate(words)]
    return words, timings


def _drive_ticks(reader, clock, table, positions, close_at=None):
    """Advance the real reader loop over ``positions``; close at one of them."""
    indices = []
    for position in positions:
        if close_at is not None and abs(position - close_at) < 1e-9:
            table.close_segment()
        clock.set(position)
        Lue._update_highlight_from_sink(reader)
        indices.append(reader.ui_word_idx)
    return indices


async def test_open_to_closed_scale_jump_shows_every_word(monkeypatch):
    """The one-shot correction after close must not skip the lagging words."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    words, timings = _ten_word_schedule()
    table = audio_sink.SegmentTable()
    table.open_segment(
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=3.0,   # writer head while still open
            src_duration=10.0,  # estimator spread over the untrimmed clip
            word_timings=timings,
            word_mapping=list(range(10)),
            timings_source="estimated",
        )
    )
    clock = _MutableClock()
    reader = _highlight_reader(table, clock, [[" ".join(words) + "."]])

    open_positions = [i * 0.05 for i in range(41)]  # 0.00 .. 2.00
    closed_positions = [2.0 + i * 0.05 for i in range(1, 21)]  # .. 3.00
    indices = _drive_ticks(
        reader, clock, table, open_positions + closed_positions, close_at=2.0
    )

    assert indices == sorted(indices), "highlight regressed across the close"
    assert all(
        later - earlier <= 1
        for earlier, later in zip(indices, indices[1:])
    ), f"a word was skipped across the close: {indices}"
    assert indices[-1] == 9


async def test_resumed_open_to_closed_scale_jump_shows_every_word(monkeypatch):
    """The same smoothing must hold when the decode started at ``src_offset``."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    words = [f"w{i}" for i in range(6)]
    timings = [(word, float(i), float(i + 1)) for i, word in enumerate(words)]
    table = audio_sink.SegmentTable()
    table.open_segment(
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=1.5,   # produced span, writer head while open
            src_duration=6.0,
            src_offset=1.5,     # resume part-way into the sentence
            word_timings=timings,
            word_mapping=list(range(6)),
            timings_source="estimated",
        )
    )
    clock = _MutableClock()
    reader = _highlight_reader(table, clock, [[" ".join(words) + "."]])

    # local_out 0..1.4 while open, then 1.45..1.5 closed (produced end 3.0).
    positions = [i * 0.05 for i in range(31)]
    indices = _drive_ticks(reader, clock, table, positions, close_at=1.4)

    assert indices == sorted(indices)
    assert all(
        later - earlier <= 1
        for earlier, later in zip(indices, indices[1:])
    ), f"a word was skipped across the resume close: {indices}"
    assert indices[-1] == 5


# ── Failed rows ────────────────────────────────────────────────────────────


def test_find_skips_failed_rows_even_when_they_wrote_audio():
    """A failed sentence's partial clip must not become the active row."""
    table = audio_sink.SegmentTable()
    first = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.5, src_duration=1.0,
        ),
    )
    _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 1), out_start=0.5,
            out_duration=0.8, src_duration=1.0, is_failed=True,
        ),
    )
    nxt = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 2), out_start=1.3,
            out_duration=0.4, src_duration=0.4,
        ),
    )

    assert table.find(0.5) is first
    assert table.find(0.9) is first
    assert table.find(1.3) is nxt

    # Only a failed row with positive output: there is no audible sentence.
    only_failed = audio_sink.SegmentTable()
    _append(
        only_failed,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.6, src_duration=1.0, is_failed=True,
        ),
    )
    assert only_failed.find(0.3) is None


async def test_highlight_does_not_land_on_a_failed_row():
    table = audio_sink.SegmentTable()
    first = _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 0), out_start=0.0,
            out_duration=0.5, src_duration=1.0,
        ),
    )
    _append(
        table,
        audio_sink.Segment(
            generation=1, pos=(0, 0, 1), out_start=0.5,
            out_duration=0.8, src_duration=1.0, is_failed=True,
        ),
    )

    reader = _highlight_reader(
        table, _FixedClock(0.9), [["Alpha beta.", "Failed sentence."]]
    )
    Lue._update_highlight_from_sink(reader)

    assert reader._sink_seg is first
    assert (reader.chapter_idx, reader.paragraph_idx, reader.sentence_idx) == (
        0, 0, 0
    )
    assert reader.ui_word_idx == 1  # holds the first sentence's final word


# ── No-timing, invalid cached data and duration mismatch ───────────────────


async def test_no_timing_branch_holds_last_word_without_correction(monkeypatch):
    """Without a schedule there is nothing to rescale; the end hold remains."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=2.4,   # trimmed from 4.0 s of source
            src_duration=4.0,
            word_timings=None,
            word_mapping=None,
            timings_source="estimated",
        ),
    )
    clock = _MutableClock()
    reader = _highlight_reader(
        table, clock, [["Alpha beta gamma delta."]]
    )

    indices = _drive_ticks(reader, clock, table, [i * 0.05 for i in range(49)])

    assert indices == sorted(indices)
    assert all(
        later - earlier <= 1
        for earlier, later in zip(indices, indices[1:])
    )
    # The equal split still uses the measured source duration (no correction),
    # so it lags until the closed-segment end hold claims the final word.
    assert indices[-1] == 3


def test_invalid_cached_word_lists_are_sanitised_without_mutation():
    from lue.timing_calculator import (
        timing_usable_word_mapping,
        timing_usable_word_timings,
    )

    payload = {
        "word_timings": [
            ("ok", 0.0, 0.5),
            ("bad-end", 0.5, None),
            "junk",
            ("nan", float("nan"), 1.0),
            ("ok2", 1.0, 1.5),
        ],
        "word_mapping": [0, "1", True],
    }
    before = {key: list(value) if isinstance(value, list) else value
              for key, value in payload.items()}

    assert timing_usable_word_timings(payload) == [
        ("ok", 0.0, 0.5), ("ok2", 1.0, 1.5)
    ]
    assert timing_usable_word_mapping(payload) is None
    assert payload == before, "sanitising must not mutate a cache payload"


async def test_reader_survives_malformed_timings_and_falls_back_to_equal_split():
    """A direct (unsanitised) bad row must not freeze the real loop."""
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=4.0,
            src_duration=4.0,
            word_timings=[("bad", 0.0, None), "junk"],
            word_mapping=["not-an-int"],
            timings_source="engine",  # native boundaries must not be rescaled
        ),
    )
    clock = _MutableClock()
    reader = _highlight_reader(
        table, clock, [["Alpha beta gamma delta."]]
    )

    indices = []
    for i in range(81):
        clock.set(i * 0.05)
        Lue._update_highlight_from_sink(reader)  # must not raise
        indices.append(reader.ui_word_idx)

    assert indices == sorted(indices)
    assert indices[-1] == 3


async def test_schedule_longer_than_measured_source_never_exceeds_displayed_words(
    monkeypatch,
):
    """A cached schedule may outrun the measured file; the reader stays sane."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    words = [f"w{i}" for i in range(10)]
    timings = [(word, float(i), float(i + 1)) for i, word in enumerate(words)]
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=2.0,
            src_duration=4.0,   # measured clip is shorter than the schedule
            word_timings=timings,  # schedule claims 10 s
            word_mapping=list(range(10)),
            timings_source="estimated",
        ),
    )
    clock = _MutableClock()
    reader = _highlight_reader(table, clock, [[" ".join(words) + "."]])

    indices = _drive_ticks(reader, clock, table, [i * 0.05 for i in range(41)])

    assert all(0 <= idx <= 9 for idx in indices)
    assert indices == sorted(indices)
    assert all(
        later - earlier <= 1
        for earlier, later in zip(indices, indices[1:])
    )
    assert indices[-1] == 9
    # The final word arrives from the schedule itself before the end hold: the
    # produced end is anchored on the schedule's end, so this list is an even
    # walk to 9 rather than the identity schedule's "..., 2, 3, 9" jump.
    assert indices[-2] == 9


async def test_resumed_stale_schedule_maps_the_offset_into_the_schedule(monkeypatch):
    """A resume starts at the word its source offset points at, and ends well."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    words = [f"w{i}" for i in range(10)]
    timings = [(word, float(i), float(i + 1)) for i, word in enumerate(words)]
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=1.0,   # produced end = source second 3.0
            src_duration=4.0,   # measured clip is shorter than the schedule
            src_offset=2.0,     # resume part-way into the schedule
            word_timings=timings,  # schedule claims 10 s
            word_mapping=list(range(10)),
            timings_source="estimated",
        ),
    )
    clock = _MutableClock()
    reader = _highlight_reader(table, clock, [[" ".join(words) + "."]])

    indices = _drive_ticks(reader, clock, table, [i * 0.05 for i in range(21)])

    # Source 2.0 s of a schedule stretched onto the produced span is word 6.
    assert indices[0] == 6
    assert indices == sorted(indices)
    assert all(
        later - earlier <= 1
        for earlier, later in zip(indices, indices[1:])
    )
    assert indices[-1] == 9


async def test_open_to_closed_stale_schedule_shows_every_word(monkeypatch):
    """The schedule-end anchor must smooth exactly like the source anchor."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    words, timings = _ten_word_schedule()
    table = audio_sink.SegmentTable()
    table.open_segment(
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=2.0,   # writer head while open
            src_duration=4.0,   # measured clip; schedule claims 10 s
            word_timings=timings,
            word_mapping=list(range(10)),
            timings_source="estimated",
        )
    )
    clock = _MutableClock()
    reader = _highlight_reader(table, clock, [[" ".join(words) + "."]])

    open_positions = [i * 0.05 for i in range(21)]  # 0.00 .. 1.00
    closed_positions = [1.0 + i * 0.05 for i in range(1, 21)]  # .. 2.00
    indices = _drive_ticks(
        reader, clock, table, open_positions + closed_positions, close_at=1.0
    )

    assert indices == sorted(indices), "highlight regressed across the close"
    assert all(
        later - earlier <= 1
        for earlier, later in zip(indices, indices[1:])
    ), f"a word was skipped across the close: {indices}"
    assert indices[-1] == 9


async def test_schedule_shorter_than_the_measured_file_is_not_stretched(monkeypatch):
    """An early-ending schedule keeps its own clock and holds its final word."""
    monkeypatch.setattr(config, "TRIM_SILENCE", True)
    words = [f"w{i}" for i in range(10)]
    timings = [
        (word, i * 0.2, (i + 1) * 0.2) for i, word in enumerate(words)
    ]
    table = audio_sink.SegmentTable()
    _append(
        table,
        audio_sink.Segment(
            generation=1,
            pos=(0, 0, 0),
            out_start=0.0,
            out_duration=2.4,   # trimmed from 4.0 s of source
            src_duration=4.0,   # measured clip is *longer* than the schedule
            word_timings=timings,  # schedule closes on 2.0 s
            word_mapping=list(range(10)),
            timings_source="estimated",
        ),
    )
    clock = _MutableClock()
    reader = _highlight_reader(table, clock, [[" ".join(words) + "."]])

    indices = _drive_ticks(reader, clock, table, [i * 0.05 for i in range(49)])

    assert indices == sorted(indices)
    assert all(
        later - earlier <= 1
        for earlier, later in zip(indices, indices[1:])
    )
    # Word 9 starts at schedule second 1.8 and is held through the produced
    # silence; no correction may push it later than the schedule says.
    assert indices[36] == 9
    assert indices[-1] == 9


