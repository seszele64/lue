"""Persistent gapless audio sink (spec-v3).

This module implements the long-lived ``ffplay`` sink that is fed raw
``s16le / 48000 Hz / 2ch`` PCM over stdin by a single paced writer task, the
authoritative :class:`SinkClock`, the :class:`SegmentTable` used for word /
sentence highlighting, and the per-sentence decode chain.

Only the sink ``stdin`` StreamWriter is written here, and only by the
generation's ``writer_task`` (spec-v3 §3.1 / ADR-6).
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from dataclasses import dataclass

from . import config
from .timing_calculator import (
    timing_usable_word_mapping,
    timing_usable_word_timings,
    timing_word_timings_source,
)

log = logging.getLogger(__name__)

BYTES_PER_SEC = config.BYTES_PER_SEC

# All byte counts are rounded down to a whole 4-byte sample frame (s16 stereo).
_FRAME = 4


def _bytes_for_ms(ms: int) -> int:
    return max(_FRAME, (int(BYTES_PER_SEC * ms / 1000.0) // _FRAME) * _FRAME)


WRITER_CHUNK_BYTES = _bytes_for_ms(config.WRITER_CHUNK_MS)
PCM_RING_MAX_BYTES = _bytes_for_ms(config.PCM_RING_MAX_MS)
PCM_LOW_WATER_BYTES = _bytes_for_ms(config.PCM_LOW_WATER_MS)
UNDERRUN_PAD_BYTES = _bytes_for_ms(config.UNDERRUN_PAD_MS)
SINK_PRIME_BYTES = _bytes_for_ms(config.SINK_PRIME_MS)

EOF_SENTINEL = object()


class SinkWriteError(Exception):
    """Raised when the sink pipe stalls (drain timeout)."""


# ── Filter / command builders (§6.2, §7.2) ─────────────────────────────────


def build_atempo_chain(speed: float) -> str:
    """Return the ``atempo`` chain (including a trailing comma) or ``""``."""
    if abs(speed - 1.0) < 1e-4:
        return ""
    parts: list[str] = []
    r = float(speed)
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    if abs(r - 1.0) > 1e-4:
        parts.append(f"atempo={r:.4f}")
    if not parts:
        return ""
    return ",".join(parts) + ","


# ── Optional silence trim: TRAILING ONLY ───────────────────────────────────
#
# The sink maps the audible output clock back to source seconds with an
# *affine* map (``local_src = src_offset + local_out * speed``, spec-v3 §4.3).
# That map is only valid when the decoder's output is a time-scaled copy of the
# source: every sample deleted *before* the end of the sentence shifts all
# later words earlier by the deleted amount, while the map keeps reporting
# their original source timestamps.  Both the word highlight and the pause /
# resume snapshot read that map, so a leading or internal deletion would
# silently point at the wrong word or resume offset.
#
# The previous chain (``start_periods=1 ... stop_periods=-1``) removed the
# leading silence *and* internal pauses, and ``start_duration=0.30`` delayed
# the stop condition long enough to eat a short final word.  Do not bring that
# back: a plain forward ``stop_periods=1`` stage is not a substitute either --
# measured on the same fixture it stops at the first internal pause and
# discards everything after it.
#
# The chain below reverses the stream, trims one leading silence period on the
# reversed stream (i.e. only the sentence suffix), then reverses back.  Every
# audible frame therefore keeps its original output timestamp; only
# ``out_duration`` shrinks, which is safe because the map is derived from the
# bytes actually written.  It runs in the source domain, *before* ``atempo``,
# so a short terminal word is detected at its original length regardless of
# playback speed.  ``start_silence`` keeps enough of the tail for atempo's
# look-ahead and for a pause at the very end to remain a valid seek target.
#
# User-visible trade-off: ``areverse`` cannot emit anything until it has read
# the whole input, so the sentence clip is fully buffered before its first
# sample is written.  Trimming therefore adds first-audio latency and can let
# the sink underrun between sentences (it is not streaming).  This is the
# reason the flag is opt-in and why the CLI help, README and config spell the
# trade-off out.
#
# `start_duration=0` is deliberate: any positive value requires that much
# *non-silence* before trimming stops, which eats the final word.  The 5 ms RMS
# window is deliberate too: it still sees a compressed short word at high
# speed, while the -60 dB threshold is below audible speech and below the
# noise floor of the common TTS encoders.  Any trim is inherently threshold
# based; near-inaudible audio (below -60 dB RMS) is treated as silence.
TRIM_SILENCE_THRESHOLD_DB = -60
TRIM_SILENCE_KEEP_TAIL_S = 0.20
TRIM_SILENCE_WINDOW_S = 0.005


def _build_trim_filter() -> str:
    """Build the trailing-only trim chain and assert it stays affine-safe."""
    chain = (
        "areverse,"
        "silenceremove=start_periods=1:"
        "start_duration=0:"
        f"start_threshold={TRIM_SILENCE_THRESHOLD_DB}dB:"
        f"start_silence={TRIM_SILENCE_KEEP_TAIL_S}:"
        "detection=rms:"
        f"window={TRIM_SILENCE_WINDOW_S},"
        "areverse,"
    )
    if not trim_filter_deletes_only_suffix(chain):  # pragma: no cover - invariant
        raise RuntimeError(
            "silence trim must delete only the sentence suffix: a leading or "
            "internal deletion breaks the source/output time map"
        )
    return chain


def trim_filter_deletes_only_suffix(chain: str) -> bool:
    """True when ``chain`` can only remove samples after the last audible one.

    Guards the invariant documented above: no ``stop_periods`` (forward
    trailing trim, which ffmpeg applies from the first silence run), the
    ``silenceremove`` stage must be bracketed by exactly two ``areverse``
    stages, and the start trim must stop at the first non-silent sample.
    Exposed for the regression tests so a future edit to the filter string
    fails loudly.
    """
    stages = [stage for stage in chain.split(",") if stage]
    if any(stage.startswith("stop_") for stage in stages):
        return False
    if sum(1 for stage in stages if stage == "areverse") != 2:
        return False
    try:
        first = stages.index("areverse")
        trim = next(
            i for i, stage in enumerate(stages) if stage.startswith("silenceremove")
        )
        last = len(stages) - 1 - stages[::-1].index("areverse")
    except (ValueError, StopIteration):
        return False
    if not (first < trim < last):
        return False
    trim_stage = stages[trim]
    return (
        trim_stage.startswith("silenceremove=start_periods=1:")
        and ":start_duration=0:" in trim_stage
    )


_TRIM_FILTER = _build_trim_filter()


def build_decode_filter(speed: float, trim: bool = False) -> str:
    chain = build_atempo_chain(speed)
    prefix = _TRIM_FILTER if trim else ""
    return (
        prefix
        + chain
        + "aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo"
    )


def build_decode_command(
    src_file: str, speed: float, src_offset: float = 0.0, trim: bool = False
) -> list[str]:
    """Exact decode command (spec-v3 §7.2)."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    if src_offset and src_offset > 0:
        cmd += ["-ss", f"{src_offset:.6f}"]
    cmd += [
        "-i",
        src_file,
        "-map",
        "0:a:0",
        "-filter:a",
        build_decode_filter(speed, trim),
        "-ar",
        "48000",
        "-ch_layout",
        "stereo",
        "-f",
        "s16le",
        "pipe:1",
    ]
    return cmd


# ── Sink process (§3.1, ADR-6) ─────────────────────────────────────────────


class SinkProcess:
    """Wraps the persistent ``ffplay`` sink."""

    def __init__(self, generation: int):
        self.generation = generation
        self.proc: asyncio.subprocess.Process | None = None
        self._stdin = None
        self._closed = False

    @property
    def stdin(self):
        return self._stdin

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    async def start(self) -> "SinkProcess":
        gen = self.generation
        self.proc = await asyncio.create_subprocess_exec(
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "error",
            "-window_title",
            f"lue-audio-sink-{os.getpid()}-{gen}",
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ch_layout",
            "stereo",
            "-i",
            "pipe:0",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._stdin = self.proc.stdin
        return self

    def close_stdin(self) -> None:
        """Idempotent; may be called by writer_task or teardown (whichever first)."""
        if self._closed:
            return
        self._closed = True
        writer = self._stdin
        if writer is None:
            return
        try:
            writer.close()
        except Exception:  # noqa: BLE001 - tolerate already-closed / broken pipe
            pass

    async def wait(self):
        if self.proc is None:
            return None
        return await self.proc.wait()

    async def terminate(self) -> None:
        if self.proc is None or self.proc.returncode is not None:
            return
        try:
            self.proc.terminate()
        except (ProcessLookupError, AttributeError):
            return
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=config.SINK_TERM_TIMEOUT_S)
        except asyncio.TimeoutError:
            await self.kill()

    async def kill(self) -> None:
        if self.proc is None or self.proc.returncode is not None:
            return
        try:
            self.proc.kill()
        except (ProcessLookupError, AttributeError):
            return
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=config.SINK_KILL_TIMEOUT_S)
        except asyncio.TimeoutError:
            pass


# ── Segment table (§4.3) ───────────────────────────────────────────────────


@dataclass
class Segment:
    generation: int
    pos: tuple | None
    out_start: float
    out_duration: float = 0.0
    src_duration: float = 0.0
    src_offset: float = 0.0
    speed: float = 1.0
    word_timings: list | None = None
    word_mapping: list | None = None
    is_silence: bool = False
    written_bytes: int = 0
    is_failed: bool = False
    # Provenance of ``word_timings`` (see timing_calculator.timings_source):
    # "engine", "estimated", or ``None`` when unknown.  Copied from the timing
    # payload when the segment opens so the highlight can tell a synthetic
    # schedule from provider boundaries without consulting the payload again
    # (which may be a cache sidecar and must not be mutated).
    timings_source: str | None = None


@dataclass
class DecodeJob:
    generation: int
    file_path: str
    pos: tuple
    timing_info: dict | None = None
    requested_speed: float = 1.0
    duration: float = 0.0
    src_offset: float = 0.0


class SegmentTable:
    """Ordered segment timeline for the sink generation (§4.3).

    ``out_start`` values are monotonically non-decreasing, so the timeline end
    (the value callers care about for pacing and highlighting) is maintained
    incrementally instead of being rescanned: ``total_duration()`` is O(1) and
    is called on every 20 ms write chunk.
    """

    def __init__(self):
        self.segments: list[Segment] = []
        self._open: Segment | None = None
        self._end: float = 0.0

    def open_segment(self, seg: Segment) -> Segment:
        self._open = seg
        self.segments.append(seg)
        self._advance_end(seg)
        return seg

    def extend(self, nbytes: int) -> None:
        if self._open is None:
            return
        self._open.written_bytes += nbytes
        self._open.out_duration = self._open.written_bytes / BYTES_PER_SEC
        self._advance_end(self._open)

    def close_segment(self) -> Segment | None:
        seg = self._open
        self._open = None
        return seg

    def _advance_end(self, seg: Segment) -> None:
        end = seg.out_start + seg.out_duration
        if end > self._end:
            self._end = end

    def total_duration(self) -> float:
        return self._end

    def is_open(self, seg: Segment) -> bool:
        """True while *seg* is the row the writer is still appending to."""
        return seg is self._open

    def find(self, P: float) -> Segment | None:
        """Return the timeline row covering *P*, or ``None``.

        Zero-length rows are never returned.  A sentence whose audio was
        trimmed to nothing (``out_duration == 0``) covers no audio at all, so
        returning it would point the highlight and the pause snapshot at a
        sentence that was never heard.  Worse, its ``src_offset`` lies inside
        the removed tail: resuming there decodes to zero bytes again and the
        listener can stay stuck on the same silent row.  A decode that produced
        nothing for another reason also leaves a zero-length row.  Either way
        those rows stay in the table so the timeline stays monotonic, but this
        lookup skips them.

        Rows marked ``is_failed`` are skipped for the same reason: a failed
        sentence may have written a partial clip before the second decode
        failed too.  That partial audio must not become the active highlight
        sentence (its text was not read to the end) or the pause snapshot
        target (resuming there retries the failure).  The error-silence row
        that follows it keeps the timeline continuous.

        Silence padding rows (``is_silence=True``) are *not* skipped here:
        they have a positive ``out_duration`` and cover an underrun, so callers
        that must not offer one as a highlight or resume target check
        ``is_silence`` themselves (see ``Lue._snapshot_resume_position`` and
        ``Lue._update_highlight_from_sink``).

        When *P* is at or past the last audible non-failed row, that row is
        returned (it holds the final word); when *P* precedes the first one,
        the first one is returned, matching the old behaviour.  Only a table
        with no usable rows (or no rows at all) yields ``None``.
        """
        if not self.segments:
            return None
        found: Segment | None = None
        for seg in self.segments:
            if seg.out_start > P + 1e-9:
                break
            if seg.out_duration > 0.0 and not seg.is_failed:
                found = seg
        if found is not None:
            return found
        for seg in self.segments:
            if seg.out_duration > 0.0 and not seg.is_failed:
                return seg
        return None

    def clear(self) -> None:
        self.segments.clear()
        self._open = None
        self._end = 0.0

    def discard_generation(self, gen: int) -> None:
        self.segments = [s for s in self.segments if s.generation != gen]
        if self._open is not None and self._open.generation == gen:
            self._open = None
        # The removed generation could have been the timeline tail, so this
        # (rare) path has to rescan.
        self._end = max(
            (s.out_start + s.out_duration for s in self.segments), default=0.0
        )


# ── Sink clock (§4.3) ──────────────────────────────────────────────────────


class SinkClock:
    def __init__(self, lead: float | None = None):
        self.lead = config.SINK_LEAD if lead is None else lead
        self.t_first_write: float | None = None
        self.t_play_start: float | None = None
        self.p_end: float = 0.0

    def anchor(self, t_first_write: float) -> None:
        self.t_first_write = t_first_write
        self.t_play_start = t_first_write + self.lead

    def position(self, now: float) -> float:
        if self.t_play_start is None:
            return 0.0
        p = now - self.t_play_start
        if p < 0.0:
            return 0.0
        if self.p_end > 0.0 and p > self.p_end:
            return self.p_end
        return p

    def reset(self) -> None:
        self.t_first_write = None
        self.t_play_start = None
        self.p_end = 0.0


# ── Writer helpers ─────────────────────────────────────────────────────────


async def _write_chunk(table: SegmentTable, clock: SinkClock, stream, data: bytes) -> None:
    """Single write path for the sink stdin (sole owner: writer_task)."""
    if not data:
        return
    if clock.t_first_write is None:
        clock.anchor(asyncio.get_running_loop().time())
    stream.write(data)
    try:
        await asyncio.wait_for(stream.drain(), timeout=config.SINK_WRITE_TIMEOUT_S)
    except asyncio.TimeoutError as exc:
        raise SinkWriteError("sink drain timed out") from exc
    table.extend(len(data))
    clock.p_end = table.total_duration()


async def _pace(table: SegmentTable, clock: SinkClock) -> None:
    ahead = table.total_duration() - clock.position(asyncio.get_running_loop().time())
    limit = config.PCM_RING_MAX_MS / 1000.0
    if ahead > limit:
        await asyncio.sleep(min(0.05, ahead - limit))


async def _write_silence(
    reader,
    gen: int,
    table: SegmentTable,
    clock: SinkClock,
    stream,
    nbytes: int,
    silence_seg: Segment | None,
) -> tuple[bool, Segment | None]:
    if silence_seg is None:
        silence_seg = Segment(
            generation=gen,
            pos=None,
            out_start=table.total_duration(),
            speed=1.0,
            is_silence=True,
        )
        table.open_segment(silence_seg)
    remaining = nbytes
    while remaining > 0:
        if gen != reader.audio_generation:
            return False, silence_seg
        chunk = min(WRITER_CHUNK_BYTES, remaining)
        await _write_chunk(table, clock, stream, b"\x00" * chunk)
        remaining -= chunk
        await _pace(table, clock)
    silence_seg.src_duration = silence_seg.out_duration
    return True, silence_seg


async def _run_decode_once(reader, gen: int, job: DecodeJob, seg: Segment) -> tuple[int, int | str]:
    cmd = build_decode_command(
        job.file_path, job.requested_speed, job.src_offset, config.TRIM_SILENCE
    )
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    reader._current_decoder = proc
    produced = 0
    try:
        while True:
            if gen != reader.audio_generation:
                return produced, "cancelled"
            chunk = await proc.stdout.read(WRITER_CHUNK_BYTES)
            if not chunk:
                break
            produced += len(chunk)
            await _write_chunk(reader.segment_table, reader.sink_clock, reader.sink.stdin, chunk)
            await _pace(reader.segment_table, reader.sink_clock)
        rc = await proc.wait()
        return produced, rc
    finally:
        reader._current_decoder = None
        if proc.returncode is None:
            try:
                proc.terminate()
            except (ProcessLookupError, AttributeError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=config.DECODE_TERM_TIMEOUT_S)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except (ProcessLookupError, AttributeError):
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=config.DECODE_TERM_TIMEOUT_S)
                except asyncio.TimeoutError:
                    pass


async def _safe_remove(path: str) -> None:
    """Best-effort unlink with retries; must never block the event loop (§9.4)."""
    for _ in range(5):
        try:
            if os.path.exists(path):
                os.remove(path)
            return
        except OSError:
            await asyncio.sleep(0.02)


def _trimmed_to_empty(produced: int, rc: int | str) -> bool:
    """True for a *successful* decode whose audible samples were all trimmed.

    A resume snapshot can land in the trailing silence that
    :data:`_TRIM_FILTER` removes (the user paused during the kept tail).  The
    decoder then exits cleanly with zero bytes.  That is not a decode failure:
    retrying and inserting an error-silence segment would log a hidden error
    and delay the next sentence.  The zero-length segment is left in the table
    so the timeline stays monotonic; :meth:`SegmentTable.find` skips it, so it
    never becomes active and the writer moves straight on.
    """
    return bool(config.TRIM_SILENCE and rc == 0 and produced == 0)


async def _decode_and_write(reader, gen: int, job: DecodeJob) -> None:
    table: SegmentTable = reader.segment_table
    timing = job.timing_info or {}
    # Read-once provenance: the payload is not copied or mutated, so a cache
    # sidecar keeps whatever it was written with.  The word lists *are* copied
    # through the sanitisers because a sidecar may predate the current format
    # and one malformed entry would otherwise raise in the 20 Hz highlight
    # loop (where the exception is swallowed and the highlight freezes).
    timings_source = timing_word_timings_source(timing)
    word_timings = timing_usable_word_timings(timing) or None
    word_mapping = timing_usable_word_mapping(timing)
    seg = Segment(
        generation=gen,
        pos=job.pos,
        out_start=table.total_duration(),
        src_duration=float(job.duration or 0.0),
        src_offset=float(job.src_offset or 0.0),
        speed=float(job.requested_speed or 1.0),
        word_timings=word_timings,
        word_mapping=word_mapping,
        timings_source=timings_source,
    )
    table.open_segment(seg)
    try:
        produced, rc = await _run_decode_once(reader, gen, job, seg)
        if _trimmed_to_empty(produced, rc):
            log.debug(
                "Trailing-silence trim removed all audio for %s; skipping it",
                job.file_path,
            )
        else:
            if rc != 0 or produced == 0:
                # retry once (spec §7.5)
                if gen == reader.audio_generation:
                    log.error("Decode failed (rc=%s, bytes=%s) for %s; retrying", rc, produced, job.file_path)
                    table.close_segment()
                    seg = Segment(
                        generation=gen,
                        pos=job.pos,
                        out_start=table.total_duration(),
                        src_duration=float(job.duration or 0.0),
                        src_offset=float(job.src_offset or 0.0),
                        speed=float(job.requested_speed or 1.0),
                        word_timings=word_timings,
                        word_mapping=word_mapping,
                        is_failed=True,
                        timings_source=timings_source,
                    )
                    table.open_segment(seg)
                    produced, rc = await _run_decode_once(reader, gen, job, seg)
            if _trimmed_to_empty(produced, rc):
                log.debug(
                    "Trailing-silence trim removed all audio for %s; skipping it",
                    job.file_path,
                )
            elif rc != 0 or produced == 0:
                if gen == reader.audio_generation:
                    log.error("Decode failed twice for %s; inserting %d ms silence",
                              job.file_path, config.DECODE_FAIL_SILENCE_MS)
                    table.close_segment()
                    silence_ok, _ = await _write_silence(
                        reader, gen, table, reader.sink_clock, reader.sink.stdin,
                        _bytes_for_ms(config.DECODE_FAIL_SILENCE_MS), None,
                    )
                    table.close_segment()
    finally:
        if table._open is seg:
            table.close_segment()
        await _safe_remove(job.file_path)


# ── writer_task (§3.1, §8) ─────────────────────────────────────────────────


async def writer_task(reader, gen: int) -> None:
    sink: SinkProcess = reader.sink
    clock: SinkClock = reader.sink_clock
    table: SegmentTable = reader.segment_table
    queue = reader.decode_queue
    stream = sink.stdin
    loop = asyncio.get_running_loop()

    started = False
    silence_seg: Segment | None = None
    pad_episode_ms = 0
    warned = False
    intended_eof = False

    try:
        while True:
            if gen != reader.audio_generation:
                return
            try:
                job = await asyncio.wait_for(queue.get(), timeout=0.05)
            except asyncio.TimeoutError:
                job = None

            if job is EOF_SENTINEL:
                intended_eof = True
                try:
                    queue.task_done()
                except ValueError:
                    pass
                break

            if job is None:
                if not started:
                    continue
                ahead = table.total_duration() - clock.position(loop.time())
                if ahead * 1000.0 <= config.PCM_LOW_WATER_MS:
                    if silence_seg is None:
                        silence_seg = Segment(
                            generation=gen,
                            pos=None,
                            out_start=table.total_duration(),
                            speed=1.0,
                            is_silence=True,
                        )
                        table.open_segment(silence_seg)
                    pad_episode_ms += config.UNDERRUN_PAD_MS
                    if pad_episode_ms > config.MAX_UNDERRUN_PAD_MS and not warned:
                        log.warning(
                            "Sink starvation exceeded %d ms; padding silence (gen %s)",
                            config.MAX_UNDERRUN_PAD_MS, gen,
                        )
                        warned = True
                    remaining = UNDERRUN_PAD_BYTES
                    while remaining > 0:
                        if gen != reader.audio_generation:
                            return
                        chunk = min(WRITER_CHUNK_BYTES, remaining)
                        await _write_chunk(table, clock, stream, b"\x00" * chunk)
                        remaining -= chunk
                        await _pace(table, clock)
                    silence_seg.src_duration = silence_seg.out_duration
                continue

            # Real job: close any open silence segment first.
            if silence_seg is not None:
                table.close_segment()
                silence_seg = None
            pad_episode_ms = 0
            warned = False
            try:
                queue.task_done()
            except ValueError:
                pass
            try:
                await _decode_and_write(reader, gen, job)
            except SinkWriteError:
                raise
            started = True
            await _pace(table, clock)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - writer must fail closed
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, SinkWriteError)):
            log.warning("Sink pipe closed / stalled (gen %s): %s", gen, exc)
        else:
            log.exception("Writer failed (gen %s): %s", gen, exc)
        # A crash (e.g. FileNotFoundError spawning ffmpeg) must not leave the
        # sink alive with an open stdin: the supervisor waits on sink.wait()
        # forever, wedging playback.  Close the pipe and terminate the sink so
        # the supervisor observes the exit and restarts the generation.
        try:
            sink.close_stdin()
        except Exception:  # noqa: BLE001
            pass
        try:
            await sink.terminate()
        except Exception:  # noqa: BLE001
            pass
        return

    if gen != reader.audio_generation:
        return
    if intended_eof:
        reader._sink_eof_intended = True
    try:
        sink.close_stdin()
    except Exception:  # noqa: BLE001
        pass

    # Drain + exit are both time-bounded: ffplay that stops reading stdin
    # (permanent device/decoder fault) must not leave the supervisor waiting
    # on ``sink.wait()`` forever.  On timeout escalate SIGTERM → SIGKILL so
    # the process exits and ``playback_finished_event`` is still set.
    stdin = sink.stdin
    drained = True
    if stdin is not None:
        try:
            await asyncio.wait_for(
                stdin.wait_closed(), timeout=config.SINK_EOF_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            drained = False
            log.warning(
                "Sink did not drain stdin within %.1fs of EOF (gen %s)",
                config.SINK_EOF_TIMEOUT_S, gen,
            )
        except Exception:  # noqa: BLE001 - already-closed / broken pipe
            pass

    wait = getattr(sink, "wait", None)
    if wait is not None:
        timeout = (
            config.SINK_EOF_TIMEOUT_S if drained else config.SINK_TERM_TIMEOUT_S
        )
        try:
            await asyncio.wait_for(wait(), timeout=timeout)
        except asyncio.TimeoutError:
            log.warning(
                "Sink did not exit after EOF (gen %s); terminating", gen
            )
            try:
                await sink.terminate()
            except Exception:  # noqa: BLE001 - teardown must never raise
                pass
        except Exception:  # noqa: BLE001
            pass


# ── Temp session dirs (§9.4) ───────────────────────────────────────────────


def sweep_stale_sessions() -> None:
    root = config.AUDIO_TMP_ROOT
    try:
        entries = os.listdir(root)
    except OSError:
        return
    now = time.time()
    for name in entries:
        if not name.startswith("session-"):
            continue
        path = os.path.join(root, name)
        try:
            if now - os.path.getmtime(path) > config.AUDIO_TMP_MAX_AGE_S:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass


def make_session_dir(gen: int) -> str:
    path = os.path.join(config.AUDIO_TMP_ROOT, f"session-{os.getpid()}-{gen}")
    os.makedirs(path, exist_ok=True)
    return path