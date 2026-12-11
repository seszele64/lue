"""Audio pipeline for Lue.

Two paths coexist (spec-v3 §9.5):

* **Persistent sink** (default): a single long-lived ``ffplay`` sink fed raw
  ``s16le/48000/2`` PCM over stdin by :func:`lue.audio_sink.writer_task`, with
  an authoritative :class:`~lue.audio_sink.SinkClock` and a
  :class:`~lue.audio_sink.SegmentTable` driving the highlight.
* **Legacy per-file**: the original ``_producer_loop`` / ``_player_loop`` that
  spawns one ``ffplay`` per sentence.  Preserved behind
  ``config.USE_PERSISTENT_SINK`` / ``--legacy-audio`` for one release.

Both paths share :func:`stop_and_clear_audio` (the 10-step teardown, §5.2) and
the same reader state names.
"""

import asyncio
import collections
import json
import math
import os
import re
import shutil
import logging
import time

from . import config, content_parser, audio_sink
from .tts_pipeline import create_pipeline

# Single source of truth lives in content_parser.ABBREVIATIONS, so the
# sentence splitter and this pattern can never drift apart.
ABBREVIATION_PATTERN = content_parser.ABBREVIATION_PATTERN
INITIAL_PATTERN = r'\b([A-Z])\.(?=\s[A-Z])'


# Word mapping functionality moved to timing_calculator.py
# Import it here for backward compatibility
from .timing_calculator import create_word_mapping as _create_word_mapping


# ── Playback facade ────────────────────────────────────────────────────────


class AudioPlaybackController:
    """Owns the generation token and the two audio queues.

    The reader exposes ``audio_generation`` / ``audio_queue`` / ``decode_queue``
    as delegating properties so existing call sites keep working unchanged.
    """

    def __init__(self):
        self.generation = 0
        # Legacy per-file queue (``MAX_QUEUE_SIZE`` items).
        self.audio_queue = asyncio.Queue(maxsize=config.MAX_QUEUE_SIZE)
        # Persistent-sink decode-job queue (``MAX_QUEUED_SENTENCES`` items).
        self.decode_queue = asyncio.Queue(maxsize=config.MAX_QUEUED_SENTENCES)


def clean_tts_text(text: str) -> str:
    """
    Removes periods from specific English abbreviations and single initials
    to prevent unnatural pauses in TTS engines. Also removes loose punctuation
    marks that are not connected to any word.
    """
    # Remove periods from abbreviations and initials
    text = re.sub(ABBREVIATION_PATTERN, r'\1', text)
    text = re.sub(INITIAL_PATTERN, r'\1 ', text)

    # Remove loose punctuation marks that are standalone (not connected to words)
    # This pattern matches punctuation that is surrounded by whitespace or at string boundaries
    text = re.sub(r'(?:^|\s)[.,:;!?]+(?=\s|$)', ' ', text)

    # Remove standalone dashes that are followed by quotation marks
    # This prevents TTS engines from reading "-" as "dash" in cases like: -"
    text = re.sub(r'(?:^|\s)-(?=")', ' ', text)

    # Clean up any extra whitespace that might result from removing punctuation
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ── Teardown helpers (spec-v3 §5.2) ────────────────────────────────────────


async def _cancel_task(task):
    """Cancel ``task`` and await it with a bounded timeout (tolerate anything)."""
    if task is None:
        return
    if task.done():
        # A finished task that raised (or was already cancelled) would otherwise
        # never have its exception retrieved, so asyncio logs "Task exception
        # was never retrieved" during teardown.  Consume it here.
        if not task.cancelled():
            try:
                task.exception()
            except asyncio.CancelledError:
                pass
        return
    task.cancel()
    try:
        await asyncio.wait_for(task, timeout=config.TASK_CANCEL_TIMEOUT_S)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass
    except Exception:  # noqa: BLE001 - teardown must never raise
        pass


async def _drain_queue(queue):
    if queue is None:
        return
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        try:
            queue.task_done()
        except ValueError:
            pass


def _remove_session_dir(reader):
    """Best-effort delete of the generation's session temp dir (§9.4)."""
    path = getattr(reader, '_session_dir', None)
    if not path:
        return
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass
    reader._session_dir = None


async def stop_and_clear_audio(reader, *, preserve_resume: bool = False):
    """Single-source-of-truth teardown (spec-v3 §5.2).

    Runs the ten steps in order.  Shared by ``_restart_audio_after_navigation``,
    ``_handle_pause_toggle``, ``_switch_book`` and ``_shutdown``.

    ``_resume`` ownership: a pause snapshots it *before* calling this function
    and passes ``preserve_resume=True`` so the snapshot survives until the
    producer of the resumed generation consumes and clears it.  Every other
    caller (book switch, navigation restart, shutdown, stop) uses the default
    and drops the snapshot so a stale position can never leak across books or
    generations.
    """
    # 1. Invalidate every in-flight loop.
    reader.audio_generation += 1

    # 2. Cancel + await the producer.
    await _cancel_task(getattr(reader, 'producer_task', None))
    reader.producer_task = None

    # 3. Cancel + await the writer (may be inside drain(); CancelledError is ok).
    await _cancel_task(getattr(reader, 'writer_task', None))
    reader.writer_task = None

    # 4. Cancel + await decoder tasks (normally empty on the sink path), then
    #    make sure any inline decoder process is gone.
    for task in list(getattr(reader, 'decoder_tasks', None) or []):
        await _cancel_task(task)
    reader.decoder_tasks = []
    decoder_proc = getattr(reader, '_current_decoder', None)
    if decoder_proc is not None:
        try:
            if decoder_proc.returncode is None:
                decoder_proc.kill()
        except (ProcessLookupError, AttributeError):
            pass
        try:
            await asyncio.wait_for(decoder_proc.wait(), timeout=config.DECODE_TERM_TIMEOUT_S)
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001
            pass
        reader._current_decoder = None

    # 5-6. Close stdin (delivers EOF) then terminate/kill the sink.
    sink = getattr(reader, 'sink', None)
    if sink is not None:
        try:
            sink.close_stdin()
        except Exception:  # noqa: BLE001
            pass
        try:
            await sink.terminate()
        except Exception:  # noqa: BLE001
            pass
        try:
            if sink.proc is not None and sink.proc.returncode is None:
                await sink.kill()
        except Exception:  # noqa: BLE001
            pass

    # 7. Cancel + await the supervisor.
    await _cancel_task(getattr(reader, 'player_task', None))
    reader.player_task = None

    # 8. Drain both queues and any legacy processes/tasks.
    await _drain_queue(getattr(reader, 'decode_queue', None))
    await _drain_queue(getattr(reader, 'audio_queue', None))

    for process in list(getattr(reader, 'playback_processes', None) or []):
        try:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=config.SINK_KILL_TIMEOUT_S)
                except asyncio.TimeoutError:
                    process.kill()
                    await asyncio.wait_for(process.wait(), timeout=config.SINK_KILL_TIMEOUT_S)
        except (ProcessLookupError, AttributeError, asyncio.TimeoutError):
            pass
    reader.playback_processes = []

    # Legacy TTS pipeline teardown (buffer → parallel, cleans temp files).
    # The branch sink path has already been stopped in steps 5-6 above.
    pipeline = getattr(reader, 'pipeline', None)
    if pipeline is not None:
        try:
            await pipeline.stop()
        except Exception:  # noqa: BLE001 - teardown must never raise
            pass
        try:
            reader._pipeline_state = pipeline.state.name
        except Exception:  # noqa: BLE001
            pass

    # Give the legacy per-file players a moment to release their buffers.
    await asyncio.sleep(0.1)

    # Legacy per-file buffer cleanup with retries for slow filesystems.
    for buf_base in config.AUDIO_BUFFERS:
        for ext in ['.mp3', '.wav']:
            buf = f"{buf_base}{ext}"
            for attempt in range(5):
                try:
                    if os.path.exists(buf):
                        os.remove(buf)
                    break
                except OSError:
                    if attempt < 4:
                        await asyncio.sleep(0.1)

    # Clean up any remaining lookahead temp files.
    import glob
    for la_file in glob.glob(os.path.join(config.LOOKAHEAD_TEMP_DIR, "la_*")):
        try:
            if os.path.isfile(la_file):
                os.remove(la_file)
        except OSError:
            pass

    for task in list(getattr(reader, 'active_playback_tasks', None) or []):
        await _cancel_task(task)
    reader.active_playback_tasks = []

    # 9. Reset state for the next generation.
    reader.sink = None
    reader.sink_clock = None
    table = getattr(reader, 'segment_table', None)
    if table is not None:
        table.clear()
    reader.playback_finished_event.clear()
    reader._sink_eof_intended = False
    reader._current_decoder = None
    # Book switch / navigation / pause teardown: the cached highlight segment
    # belongs to the torn-down generation.
    reader._sink_seg = None

    # A pause snapshot is handed to the next producer; everything else
    # invalidates it (see the docstring).
    if not preserve_resume:
        reader._resume = None

    # 10. Delete the session temp dir.
    _remove_session_dir(reader)


# ── Duration measurement ───────────────────────────────────────────────────
#
# ``ffprobe``'s container ``format=duration`` is a header estimate, not a
# measurement.  For a concatenated MP3 -- several encodes' frames written back
# to back, which is exactly how the Google Cloud provider assembles chunked
# synthesis -- the container reports the first header's frame count or an
# average-bitrate guess.  That can be many seconds short of what a decoder
# produces (observed: 13.292 s reported vs 20.066 s of decoded audio).  Pacing
# and the word highlight are derived from this number, so the error is audible:
# sentences start early and the highlight drifts ahead of the voice.
#
# The decoded sample count is the length every player agrees on.  For MP3 (and
# whenever the fast probe yields no usable duration) the file's per-frame
# sample counts are therefore summed and divided by the sample rate.  The scan
# is bounded by file size and by the header's own length estimate, so an
# unusually long MP3 degrades to the old behaviour instead of turning a
# per-sentence measurement into a stall.  Results are memoised per file
# identity (device, inode, size, mtime) because several call sites probe the
# same file: a provider's ``generate_audio_with_timing`` probes the clip it
# just wrote, and the producer probes it again a moment later.

#: Upper bound for the header-only probe.
_DURATION_PROBE_TIMEOUT_S = 10.0
#: Upper bound for the sample-count scan (decodes the file).
_DURATION_SCAN_TIMEOUT_S = 20.0
#: Do not scan files above this size (~35 min of 128 kbps MP3).
_DURATION_SCAN_MAX_BYTES = 32 * 1024 * 1024
#: Do not scan files whose header claims more than this many seconds.
_DURATION_SCAN_MAX_SECONDS = 1800.0
#: Memoised measurements kept per process.
_DURATION_CACHE_MAX_ENTRIES = 256

#: Codecs whose container duration comes from a VBR header that can lie about
#: the true (decoded) length.
_FRAME_SCAN_CODECS = frozenset({"mp1", "mp2", "mp3"})

#: (st_dev, st_ino, st_size, st_mtime_ns) -> measured seconds.  Insertion
#: ordered so the oldest entry is evicted first.  Only successful, positive
#: measurements are stored; a failed probe must be retried (the file may still
#: be being written).
_DURATION_CACHE: "collections.OrderedDict[tuple, float]" = collections.OrderedDict()


#: Two lengths closer than this are treated as the same measurement.  Frame
#: granularity and encoder padding differ by milliseconds, while the
#: container-vs-decoded bug this module fixes differs by whole seconds.
DURATION_AGREEMENT_TOLERANCE_S = 0.25


def durations_agree(first, second, tolerance: float = DURATION_AGREEMENT_TOLERANCE_S) -> bool:
    """Return ``True`` when two duration values describe the same audio.

    Non-positive values never agree with anything: they mean "unmeasured",
    not "zero seconds", so a caller must not treat them as equal.
    """
    first = _positive_float(first)
    second = _positive_float(second)
    if first <= 0 or second <= 0:
        return False
    return abs(first - second) <= tolerance


def clear_audio_duration_cache() -> None:
    """Forget every memoised duration (tests and diagnostics only)."""
    _DURATION_CACHE.clear()


def _duration_cache_key(file_path):
    """Return a file-identity key for the duration cache, or ``None``."""
    try:
        st = os.stat(file_path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _cache_duration(key, duration: float) -> None:
    _DURATION_CACHE[key] = duration
    _DURATION_CACHE.move_to_end(key)
    while len(_DURATION_CACHE) > _DURATION_CACHE_MAX_ENTRIES:
        _DURATION_CACHE.popitem(last=False)


def _positive_float(value) -> float:
    """Coerce an ffprobe field to a finite, positive float (else 0.0)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number) or number <= 0:
        return 0.0
    return number


async def _terminate_process(process) -> None:
    """Kill a probe that overran its timeout and reap it; never raises."""
    try:
        if process.returncode is None:
            process.kill()
    except (ProcessLookupError, AttributeError):
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=2.0)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass
    except Exception:  # noqa: BLE001 - cleanup must never mask a failure
        pass


async def _probe_container(file_path):
    """Fast, header-only probe: ``{'codec_name', 'sample_rate', 'duration'}``.

    Returns an empty dict when ffprobe is unavailable or cannot read the file.
    Never raises for a missing binary, a bad file or an overrun.
    """
    command = [
        'ffprobe', '-v', 'error',
        '-show_entries',
        'stream=codec_type,codec_name,sample_rate,duration:format=duration',
        '-of', 'json',
        file_path,
    ]
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except (FileNotFoundError, OSError):
        return {}
    try:
        stdout, _ = await asyncio.wait_for(
            process.communicate(), timeout=_DURATION_PROBE_TIMEOUT_S
        )
    except asyncio.TimeoutError:
        logging.debug("ffprobe header probe timed out for %s", file_path)
        await _terminate_process(process)
        return {}
    except asyncio.CancelledError:
        await _terminate_process(process)
        raise
    if process.returncode != 0:
        return {}
    try:
        payload = json.loads(stdout.decode('utf-8', 'replace'))
    except (TypeError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}

    stream = {}
    for candidate in payload.get('streams') or []:
        if isinstance(candidate, dict) and candidate.get('codec_type') == 'audio':
            stream = candidate
            break

    return {
        'codec_name': stream.get('codec_name'),
        'sample_rate': int(_positive_float(stream.get('sample_rate'))),
        'duration': _positive_float(stream.get('duration'))
        or _positive_float((payload.get('format') or {}).get('duration')),
    }


async def _sum_frame_samples(file_path, timeout: float):
    """Decode ``file_path`` and return ``(samples, frames)``, or ``None``.

    Reads ffprobe's per-frame ``nb_samples`` line by line instead of buffering
    the whole listing, so memory stays constant for long files.  ``None``
    means "no usable measurement": ffprobe failed, timed out, or produced no
    frames at all.  A non-zero exit status is also treated as unusable because
    a partial decode would under-report the length.
    """
    command = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'a:0',
        '-show_entries', 'frame=nb_samples',
        '-of', 'csv=p=0',
        file_path,
    ]
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except (FileNotFoundError, OSError):
        return None

    samples = 0
    frames = 0

    async def _consume() -> None:
        nonlocal samples, frames
        stream = process.stdout
        if stream is None:  # pragma: no cover - PIPE is always set above
            return
        while True:
            line = await stream.readline()
            if not line:
                break
            token = line.decode('utf-8', 'replace').strip().split(',')[0]
            if not token:
                continue
            try:
                value = int(token)
            except ValueError:
                continue
            if value > 0:
                samples += value
                frames += 1

    try:
        await asyncio.wait_for(_consume(), timeout=timeout)
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            await _terminate_process(process)
            return None
    except asyncio.TimeoutError:
        logging.debug("ffprobe frame scan timed out for %s", file_path)
        await _terminate_process(process)
        return None
    except asyncio.CancelledError:
        await _terminate_process(process)
        raise

    if process.returncode != 0 or frames == 0:
        return None
    return samples, frames


async def get_audio_duration(file_path):
    """Return ``file_path``'s duration in seconds via ffprobe, or ``None``.

    Used for pacing/segment metadata (spec-v3 §7.4) — never as a gate: a
    ``None`` result must not drop a sentence.  ffprobe failures and
    unparseable output both return ``None`` instead of raising.

    The returned length is the *decoded* length whenever it can be measured.
    For MP3 the container duration is only a header estimate and a
    concatenated file (see :data:`_FRAME_SCAN_CODECS`) can report a value
    seconds short of what every player actually plays, so the frame sample
    counts are summed and used instead.  The scan is bounded by
    :data:`_DURATION_SCAN_MAX_BYTES` and :data:`_DURATION_SCAN_MAX_SECONDS`;
    outside those bounds the header value is returned unchanged, which keeps
    the worst case for a per-sentence clip in the low milliseconds.

    Successful measurements are memoised under the file's identity, so the
    repeated probes of one clip (provider timing call + producer) cost a
    single ffprobe run.  All subprocess work is asynchronous and bounded by
    timeouts; the event loop is never blocked.
    """
    cache_key = _duration_cache_key(file_path)
    if cache_key is None:
        return None

    cached = _DURATION_CACHE.get(cache_key)
    if cached is not None:
        _DURATION_CACHE.move_to_end(cache_key)
        return cached

    info = await _probe_container(file_path)
    header_duration = info.get('duration') or 0.0
    codec_name = info.get('codec_name')
    sample_rate = info.get('sample_rate') or 0

    needs_scan = codec_name in _FRAME_SCAN_CODECS or not header_duration
    size = cache_key[2]
    if needs_scan and size > _DURATION_SCAN_MAX_BYTES:
        needs_scan = False
    if needs_scan and header_duration > _DURATION_SCAN_MAX_SECONDS:
        needs_scan = False

    duration = header_duration
    if needs_scan and sample_rate > 0:
        scanned = await _sum_frame_samples(file_path, _DURATION_SCAN_TIMEOUT_S)
        if scanned is not None:
            samples, _frames = scanned
            measured = samples / float(sample_rate)
            if _positive_float(measured) > 0:
                if header_duration and abs(measured - header_duration) > 0.25:
                    logging.debug(
                        "ffprobe container duration %.3fs disagrees with the "
                        "decoded sample count %.3fs for %s; using the decoded "
                        "length",
                        header_duration, measured, file_path,
                    )
                duration = measured

    if duration <= 0:
        return None

    _cache_duration(cache_key, duration)
    return duration


# ── Start / restart ────────────────────────────────────────────────────────


async def play_from_current_position(reader):
    """Start audio playback, routing to the active pipeline (§9.5).

    ``reader.sink_disabled`` is the sticky fail-open switch set by
    :func:`_fail_open_to_legacy` once the restart budget is exhausted: the
    session then stays on the legacy path even though
    ``config.USE_PERSISTENT_SINK`` is still true.  Both are checked so the
    fallback can never be a silent no-op.
    """
    if reader.is_paused or not reader.running or not reader.tts_model:
        return
    if config.USE_PERSISTENT_SINK and not getattr(reader, "sink_disabled", False):
        await _start_persistent(reader)
    else:
        await _start_legacy(reader)


def _notify_console(reader, message: str) -> None:
    """Best-effort user-visible warning; never raises."""
    console = getattr(reader, "console", None)
    if console is None:
        return
    try:
        console.print(message)
    except Exception:  # noqa: BLE001 - console must never break the pipeline
        pass


def _reset_sink_state(reader) -> None:
    """Forget a sink generation so the highlight loop falls back to legacy.

    Used when the persistent sink fails to start (missing ``ffplay``) or dies
    during the startup health-check.  The failed sink's clock/table must not
    survive: ``_word_update_loop`` selects the sink path from ``sink_clock``,
    so leaving a stale clock would highlight the dead generation.
    """
    reader.sink = None
    reader.sink_clock = None
    table = getattr(reader, "segment_table", None)
    if table is not None:
        table.clear()
    reader.segment_table = None
    # The cached segment belongs to the dead generation; a stale ``pos`` must
    # not seed a pause snapshot (``_snapshot_resume_position``).
    reader._sink_seg = None


async def _start_persistent(reader):
    """Spawn sink + writer + producer + supervisor for one generation."""
    # Cancel any lingering tasks from a previous (already-invalidated) generation.
    await _cancel_task(reader.producer_task)
    await _cancel_task(reader.writer_task)
    await _cancel_task(reader.player_task)
    reader.producer_task = None
    reader.writer_task = None
    reader.player_task = None

    reader.playback_finished_event.clear()
    reader._sink_eof_intended = False
    # New generation: the previous generation's cached highlight segment must
    # not survive (``_snapshot_resume_position`` reads it as a fallback).
    reader._sink_seg = None

    gen = reader.audio_generation
    reader.sink_clock = audio_sink.SinkClock()
    reader.segment_table = audio_sink.SegmentTable()

    session_dir = audio_sink.make_session_dir(gen)
    reader._session_dir = session_dir

    sink = audio_sink.SinkProcess(gen)
    try:
        await sink.start()
    except (FileNotFoundError, OSError) as exc:
        logging.error("Failed to start persistent audio sink: %s", exc)
        _notify_console(
            reader,
            f"[bold red]Audio sink failed to start: {exc}[/bold red]\n"
            "[yellow]Falling back to legacy audio.[/yellow]",
        )
        _reset_sink_state(reader)
        await _start_legacy(reader)
        return

    # Startup health-check (§3.1): ffplay exits immediately on a bad argv
    # (e.g. a removed/renamed option). Give it a moment, then verify it is
    # still alive before wiring up the writer.
    await asyncio.sleep(config.SINK_STARTUP_GRACE_S)
    rc = sink.proc.returncode if sink.proc is not None else None
    if rc is not None:
        logging.error(
            "Persistent audio sink exited immediately (rc=%s) for gen %s; "
            "falling back to legacy audio",
            rc, gen,
        )
        _notify_console(
            reader,
            f"[bold red]Audio sink exited immediately (rc={rc}).[/bold red]\n"
            "[yellow]Falling back to legacy audio.[/yellow]",
        )
        # The sink may have died before the writer was wired up; close the
        # write end anyway so a failed spawn never leaks an fd (the process
        # itself is already gone, so there is nothing left to reap).
        try:
            sink.close_stdin()
        except Exception:  # noqa: BLE001 - cleanup must never mask the fallback
            pass
        _reset_sink_state(reader)
        await _start_legacy(reader)
        return
    reader.sink = sink

    reader.writer_task = asyncio.create_task(audio_sink.writer_task(reader, gen))
    reader.producer_task = asyncio.create_task(_producer_loop_sink(reader, gen))
    reader.player_task = asyncio.create_task(_sink_supervisor(reader, gen))


async def _start_legacy(reader):
    """Deploy's lookahead/cache/parallel pipeline (``--legacy-audio`` fallback).

    ``create_pipeline`` builds TTSCache → ParallelTTSGen → LookaheadBuffer and
    starts its producer; :func:`_player_loop` below consumes the buffered files
    with per-sentence pacing and the legacy overlap calculation.
    """
    for task in (reader.producer_task, reader.player_task):
        if task and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
    reader.producer_task = None
    reader.player_task = None
    await asyncio.sleep(0.05)

    # The legacy player cannot seek into a sentence; a resume snapshot taken
    # on the sink path (or one surviving a pause across a fallback) would
    # otherwise leak into a later sink generation.  Drop it here.
    reader._resume = None

    reader.pipeline = create_pipeline(reader)
    reader.tts_cache = reader.pipeline.cache
    reader.lookahead_buffer = reader.pipeline.buffer
    reader.producer_task = reader.pipeline.start()
    reader._pipeline_state = reader.pipeline.state.name

    # Wait for pre-buffer threshold before starting the player.
    # Two thresholds: minimum item count OR minimum seconds of audio,
    # whichever is reached first (plus a 30-second safety timeout).
    import time as _time
    _buffer_start = _time.monotonic()
    _total_duration_buffered = 0.0
    while (reader.running
           and reader.lookahead_buffer.qsize < config.PREBUFFER_MIN_ITEMS
           and _total_duration_buffered < config.PREBUFFER_MIN_SECONDS
           and reader.lookahead_buffer._is_running
           and not reader.producer_task.done()):
        _total_duration_buffered = getattr(
            reader.lookahead_buffer, '_buffered_duration', 0.0
        )
        if _time.monotonic() - _buffer_start > 30.0:
            break
        await asyncio.sleep(0.05)

    # Start player regardless of whether the threshold was reached
    # (producer may have finished early or the reader may have been stopped).
    reader.player_task = asyncio.create_task(_player_loop(reader))


async def _sink_supervisor(reader, gen):
    """Await the sink's exit; set ``playback_finished_event`` on real completion."""
    sink = reader.sink
    if sink is None:
        return
    try:
        await sink.wait()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logging.warning("Sink wait failed (gen %s): %s", gen, exc)

    if gen != reader.audio_generation:
        return

    if not reader._sink_eof_intended:
        logging.warning("Audio sink exited before EOF (gen %s); scheduling restart", gen)
        if reader.running and not reader.is_paused:
            allowed, delay = _sink_restart_budget(reader)
            if allowed:
                reader.pending_restart_task = asyncio.create_task(
                    _restart_sink_with_backoff(reader, gen, delay)
                )
            else:
                _fail_open_to_legacy(reader)
    reader.playback_finished_event.set()


def _sink_restart_budget(reader) -> tuple[bool, float]:
    """Record one restart attempt; return ``(allowed, backoff_seconds)``.

    A permanently broken sink (bad device, crashing ffmpeg) exits again right
    after every restart, and each generation re-runs TTS for the sentences it
    gets through.  Cap the attempts inside a sliding window so a hard fault
    costs at most ``SINK_RESTART_MAX`` generations, and back off exponentially
    between them instead of restarting immediately.
    """
    now = time.monotonic()
    times = [
        t for t in getattr(reader, "_sink_restart_times", [])
        if now - t < config.SINK_RESTART_WINDOW_S
    ]
    if len(times) >= config.SINK_RESTART_MAX:
        reader._sink_restart_times = times
        return False, 0.0
    times.append(now)
    reader._sink_restart_times = times
    attempt = len(times) - 1
    delay = min(
        config.SINK_RESTART_BACKOFF_S * (2 ** attempt),
        config.SINK_RESTART_BACKOFF_MAX_S,
    )
    return True, delay


async def _restart_sink_with_backoff(reader, gen: int, delay: float) -> None:
    """Back off, then restart the generation via the reader's restart path."""
    try:
        if delay > 0:
            await asyncio.sleep(delay)
        if gen != reader.audio_generation or not reader.running or reader.is_paused:
            return
        await reader._restart_audio_after_navigation()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - a restart failure must not kill the UI
        logging.error("Sink restart failed (gen %s): %s", gen, exc)


def _fail_open_to_legacy(reader) -> None:
    """Stop retrying a permanently broken sink; keep playing on the legacy path.

    The restart budget is exhausted, so further generations would only burn
    TTS.  Mark the sink disabled for the rest of the session — this is sticky
    and read by ``play_from_current_position``, which then routes every later
    start to ``_start_legacy`` — and restart once through the normal path.
    """
    logging.error(
        "Persistent audio sink failed %d times in %.0fs; falling back to legacy audio",
        config.SINK_RESTART_MAX, config.SINK_RESTART_WINDOW_S,
    )
    reader.sink_disabled = True
    _reset_sink_state(reader)
    _notify_console(
        reader,
        "[bold red]Persistent audio sink keeps failing.[/bold red]\n"
        "[yellow]Falling back to legacy audio for the rest of this session.[/yellow]",
    )
    if reader.running and not reader.is_paused:
        reader.pending_restart_task = asyncio.create_task(
            reader._restart_audio_after_navigation()
        )


# ── Persistent producer (§13) ──────────────────────────────────────────────


async def _put_eof_sentinel(reader, gen):
    """Hand ``EOF_SENTINEL`` to the writer, retrying until it is accepted.

    The decode queue is bounded, so a single ``wait_for`` put can time out
    while the writer is busy with a sentence.  Dropping that sentinel leaves
    the writer padding silence forever (playback never finishes), so retry
    every 50 ms until there is room.  The wait is bounded by the generation
    token and ``reader.running``: teardown bumps the generation *before*
    cancelling the producer, so shutdown never blocks here.
    """
    while reader.running and gen == reader.audio_generation:
        try:
            reader.decode_queue.put_nowait(audio_sink.EOF_SENTINEL)
            return
        except asyncio.QueueFull:
            await asyncio.sleep(0.05)


async def _producer_loop_sink(reader, gen):
    """Generate TTS files and enqueue :class:`DecodeJob` objects."""
    if not reader.tts_model or not reader.tts_model.initialized:
        await _put_eof_sentinel(reader, gen)
        return

    resume = reader._resume
    reader._resume = None
    # Consuming the snapshot starts a fresh generation's highlight: drop the
    # segment cached for the paused one.
    reader._sink_seg = None
    if resume:
        producer_pos = resume[0]
        resume_src = float(resume[1] or 0.0)
    else:
        producer_pos = (reader.chapter_idx, reader.paragraph_idx, reader.sentence_idx)
        resume_src = 0.0

    seq = 0
    try:
        while reader.running and gen == reader.audio_generation:
            try:
                c, p, s = producer_pos
                sentences = content_parser.split_into_sentences(reader.chapters[c][p])
                text = sentences[s]
            except IndexError:
                break
            if not text or not text.strip():
                next_pos = reader._advance_position(producer_pos, wrap=False)
                if not next_pos:
                    break
                producer_pos = next_pos
                continue

            # --- Fragment merging (abbreviation-only "sentences") ---
            # Defensive only: ``split_into_sentences`` protects abbreviation
            # periods before splitting, so a bare "Mr." fragment cannot come
            # out of it and this merge does not fire (reader._load_segment_words
            # documents the same assumption). Kept so a future splitter change
            # cannot silently start speaking "Mr." as its own sentence.
            merged = False
            is_abbrev_fragment = re.fullmatch(ABBREVIATION_PATTERN, text.strip())
            if is_abbrev_fragment and s + 1 < len(sentences):
                text += " " + sentences[s + 1]
                merged = True

            original_text = text

            try:
                if gen != reader.audio_generation:
                    break

                sanitized_text = content_parser.sanitize_text_for_tts(original_text)

                # Nothing speakable (punctuation/emoji-only): skip the
                # engine, cache and sequence counter entirely.  This is a
                # normal condition, not an error.  The segment number is
                # only reserved below, so skipped sentences never burn one.
                if not content_parser.is_speakable_for_tts(sanitized_text):
                    logging.debug(
                        "Skipping unspeakable sentence at %s: '%s...'",
                        producer_pos, original_text[:50],
                    )
                    next_pos = reader._advance_position(producer_pos, wrap=False)
                    if merged and next_pos:
                        next_pos = reader._advance_position(next_pos, wrap=False)
                    if not next_pos:
                        break
                    producer_pos = next_pos
                    resume_src = 0.0
                    await asyncio.sleep(0)
                    continue

                output_format = reader.tts_model.output_format
                output_filename = os.path.join(
                    reader._session_dir, f"seg_{seq}.{output_format}"
                )
                seq += 1

                for attempt in range(3):
                    try:
                        if os.path.exists(output_filename):
                            os.remove(output_filename)
                        break
                    except OSError:
                        if attempt < 2:
                            await asyncio.sleep(0.05)

                timing_info = None
                if hasattr(reader.tts_model, 'generate_audio_with_timing'):
                    try:
                        timing_info = await reader.tts_model.generate_audio_with_timing(sanitized_text, output_filename)
                    except Exception as exc:  # noqa: BLE001
                        logging.error(
                            "TTS timing generation failed for text '%s...' (sanitized: '%s...'): %s",
                            original_text[:50], sanitized_text[:50], exc,
                        )
                        await reader.tts_model.generate_audio(sanitized_text, output_filename)
                else:
                    await reader.tts_model.generate_audio(sanitized_text, output_filename)

                if gen != reader.audio_generation:
                    break

                duration = await get_audio_duration(output_filename)

                if not timing_info:
                    from .timing_calculator import process_tts_timing_data
                    # The estimator must see exactly the text the engine was
                    # handed, not the displayed sentence: ``sanitize_text_for_tts``
                    # splits hyphen/dash-joined tokens before speaking, so
                    # estimating from the original text would produce a
                    # different word list (and a different word count) than the
                    # audio that was actually generated.
                    timing_info = process_tts_timing_data(sanitized_text, [], duration)

                job = audio_sink.DecodeJob(
                    generation=gen,
                    file_path=output_filename,
                    pos=producer_pos,
                    timing_info=timing_info,
                    requested_speed=reader.playback_speed,
                    duration=float(duration or 0.0),
                    src_offset=resume_src,
                )
                resume_src = 0.0

                # Bounded enqueue: backpressure while the writer drains the pipe.
                while reader.running and gen == reader.audio_generation:
                    try:
                        reader.decode_queue.put_nowait(job)
                        break
                    except asyncio.QueueFull:
                        await asyncio.sleep(0.05)

                next_pos = reader._advance_position(producer_pos, wrap=False)
                if merged and next_pos:
                    next_pos = reader._advance_position(next_pos, wrap=False)
                if not next_pos:
                    break
                producer_pos = next_pos
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001
                if reader.running:
                    try:
                        sanitized_for_log = content_parser.sanitize_text_for_tts(original_text)
                        logging.error(
                            "TTS Error in producer: %s\nOriginal text: '%s...'\nSanitized text: '%s...'",
                            exc, original_text[:100], sanitized_for_log[:100],
                        )
                    except Exception:  # noqa: BLE001
                        logging.error("TTS Error in producer: %s", exc, exc_info=True)
                    await asyncio.sleep(2)
                continue
    except asyncio.CancelledError:
        pass
    finally:
        # Only signal EOF for the still-current generation (teardown bumps
        # the generation *before* cancelling us, so a stale producer does not
        # block).  The writer must always see the sentinel, otherwise it keeps
        # padding silence and playback never ends.
        if gen == reader.audio_generation:
            await _put_eof_sentinel(reader, gen)


# ── Legacy per-file loops (preserved behind the flag) ──────────────────────


async def _producer_loop(reader):
    """Producer loop to generate audio files."""
    if not reader.tts_model or not reader.tts_model.initialized:
        try: await asyncio.wait_for(reader.audio_queue.put(None), timeout=0.5)
        except (asyncio.TimeoutError, asyncio.CancelledError): pass
        return

    producer_pos = (reader.chapter_idx, reader.paragraph_idx, reader.sentence_idx)
    buffer_index = 0
    try:
        while reader.running:
            if reader.audio_queue.full():
                await asyncio.sleep(0.1)
                continue
            try:
                c, p, s = producer_pos
                sentences = content_parser.split_into_sentences(reader.chapters[c][p])
                text = sentences[s]
            except IndexError: break
            if not text or not text.strip():
                next_pos = reader._advance_position(producer_pos, wrap=False)
                if not next_pos: break
                producer_pos = next_pos
                continue

            # --- Start of fragment merging logic ---
            # Defensive only; see the note in the persistent-sink producer
            # above: split_into_sentences never yields a bare abbreviation
            # fragment.
            merged = False
            is_abbrev_fragment = re.fullmatch(ABBREVIATION_PATTERN, text.strip())

            if is_abbrev_fragment and s + 1 < len(sentences):
                text += " " + sentences[s+1]
                merged = True
            # --- End of fragment merging logic ---

            original_text = text

            try:
                if not reader.running: break

                sanitized_text = content_parser.sanitize_text_for_tts(original_text)

                # Nothing speakable: skip engine/cache and advance.  The
                # buffer slot is only consumed below, so skipped sentences
                # never burn a segment number.
                if not content_parser.is_speakable_for_tts(sanitized_text):
                    logging.debug(
                        "Skipping unspeakable sentence at %s: '%s...'",
                        producer_pos, original_text[:50],
                    )
                    next_pos = reader._advance_position(producer_pos, wrap=False)
                    if merged and next_pos:
                        next_pos = reader._advance_position(next_pos, wrap=False)
                    if not next_pos: break
                    producer_pos = next_pos
                    await asyncio.sleep(0)
                    continue

                output_format = reader.tts_model.output_format
                output_filename = f"{config.AUDIO_BUFFERS[buffer_index]}.{output_format}"

                for attempt in range(3):
                    try:
                        if os.path.exists(output_filename): os.remove(output_filename)
                        break
                    except OSError:
                        if attempt < 2: await asyncio.sleep(0.05)

                timing_info = None

                if hasattr(reader.tts_model, 'generate_audio_with_timing'):
                    try:
                        timing_info = await reader.tts_model.generate_audio_with_timing(sanitized_text, output_filename)
                    except Exception as e:
                        logging.error(f"TTS timing generation failed for text '{original_text[:50]}...' (sanitized: '{sanitized_text[:50]}...'): {e}")
                        await reader.tts_model.generate_audio(sanitized_text, output_filename)
                else:
                    await reader.tts_model.generate_audio(sanitized_text, output_filename)

                duration = await get_audio_duration(output_filename)

                if not reader.running: break

                if not timing_info:
                    from .timing_calculator import process_tts_timing_data
                    # The estimator must see exactly the text the engine was
                    # handed, not the displayed sentence: ``sanitize_text_for_tts``
                    # splits hyphen/dash-joined tokens before speaking, so
                    # estimating from the original text would produce a
                    # different word list (and a different word count) than the
                    # audio that was actually generated.
                    timing_info = process_tts_timing_data(sanitized_text, [], duration)

                await asyncio.wait_for(reader.audio_queue.put((output_filename, *producer_pos, duration, timing_info)), timeout=1.0)

                next_pos = reader._advance_position(producer_pos, wrap=False)
                if merged:
                    if next_pos:
                        next_pos = reader._advance_position(next_pos, wrap=False)

                if not next_pos: break
                producer_pos = next_pos
                buffer_index = (buffer_index + 1) % len(config.AUDIO_BUFFERS)
            except asyncio.CancelledError: break
            except Exception as e:
                if reader.running:
                    try:
                        sanitized_for_log = content_parser.sanitize_text_for_tts(original_text) if 'original_text' in locals() else 'N/A'
                        original_for_log = original_text if 'original_text' in locals() else 'N/A'
                        logging.error(f"TTS Error in producer: {e}\nOriginal text: '{original_for_log[:100]}...'\nSanitized text: '{sanitized_for_log[:100]}...'", exc_info=True)
                    except:
                        logging.error(f"TTS Error in producer: {e}", exc_info=True)
                    await asyncio.sleep(2)
                continue
    except asyncio.CancelledError: pass
    finally:
        try: await asyncio.wait_for(reader.audio_queue.put(None), timeout=0.5)
        except (asyncio.TimeoutError, asyncio.CancelledError): pass


async def _player_loop(reader):
    """Legacy player loop: play audio files from the lookahead buffer."""
    buf = getattr(reader, 'lookahead_buffer', None)
    use_buffer = buf is not None

    def mark_done():
        """Call task_done on the appropriate queue."""
        if use_buffer:
            buf.task_done()
        else:
            try:
                reader.audio_queue.task_done()
            except ValueError:
                pass  # too many task_done calls

    async def signal_refill():
        """Signal the lookahead buffer producer to refill."""
        if use_buffer:
            try:
                await buf.signal_refill()
            except Exception:
                pass

    # Last per-sentence ffplay task.  The legacy path must never overlap two
    # ``ffplay`` processes: the pacing sleep is measured from spawn time, not
    # from the moment ffplay actually starts, so a slow start (or cached
    # audio) could otherwise stack the next sentence on top of the previous
    # one.  Every iteration awaits this before spawning a replacement.
    last_playback_task = None

    try:
        while reader.running:
            try:
                if use_buffer:
                    item = await buf.get()
                else:
                    item = await asyncio.wait_for(reader.audio_queue.get(), timeout=1.0)

                if item is None:
                    mark_done()
                    if reader.active_playback_tasks:
                        await asyncio.gather(*reader.active_playback_tasks, return_exceptions=True)
                    reader.playback_finished_event.set()
                    break
                # Unpack the queue item
                audio_file, c, p, s, duration, timing_data = item
                if isinstance(timing_data, dict):
                    timing_info = timing_data
                else:
                    timing_info = {"word_timings": timing_data, "speech_duration": duration, "total_duration": duration}

                word_timings = timing_info.get("word_timings", [])

                if not os.path.exists(audio_file):
                    mark_done()
                    await signal_refill()
                    continue
                if duration is None or duration <= 0:
                    mark_done()
                    await signal_refill()
                    continue
                try:
                    reader.loop.call_soon_threadsafe(
                        reader._post_command_sync,
                        ('_new_sentence_started', (c, p, s, duration, timing_data))
                    )
                except RuntimeError:
                    mark_done()
                    break
                try:
                    cmd = ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'error']

                    if abs(reader.playback_speed - 1.0) > 0.01:
                        speed = reader.playback_speed
                        filters = []

                        while speed > 2.0:
                            filters.append('atempo=2.0')
                            speed /= 2.0
                        while speed < 0.5:
                            filters.append('atempo=0.5')
                            speed /= 0.5
                        if abs(speed - 1.0) > 0.01:
                            filters.append(f'atempo={speed:.3f}')

                        if filters:
                            filter_chain = ','.join(filters)
                            cmd.extend(['-af', filter_chain])

                    cmd.append(audio_file)
                    # Serialise ffplay instances: wait for the previous
                    # sentence's process to exit before starting this one.
                    if last_playback_task is not None:
                        try:
                            await last_playback_task
                        except asyncio.CancelledError:
                            raise
                        except Exception:  # noqa: BLE001 - a dead player is not fatal
                            pass
                    process = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                    reader.playback_processes.append(process)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    mark_done()
                    await signal_refill()
                    continue

                async def await_and_remove(proc, file):
                    task = asyncio.current_task()
                    try:
                        await proc.wait()
                    except asyncio.CancelledError:
                        # Awaiting this task is how the player serialises
                        # ffplay; a pause/stop cancels the player, so stop the
                        # sentence immediately instead of letting it finish.
                        try:
                            if proc.returncode is None:
                                proc.terminate()
                        except (ProcessLookupError, AttributeError):
                            pass
                        raise
                    except Exception: pass
                    finally:
                        try:
                            if proc in reader.playback_processes: reader.playback_processes.remove(proc)
                        except ValueError: pass
                        for attempt in range(3):
                            try:
                                if os.path.exists(file): os.remove(file)
                                break
                            except OSError:
                                if attempt < 2: await asyncio.sleep(0.05)
                        if task in reader.active_playback_tasks:
                            reader.active_playback_tasks.remove(task)

                playback_task = asyncio.create_task(await_and_remove(process, audio_file))
                reader.active_playback_tasks.append(playback_task)
                last_playback_task = playback_task

                # The legacy path is strictly serial: per-sentence ``ffplay``
                # has no gapless crossfade, so overlapping two files would
                # play them at the same time.  Pace by the full sentence
                # duration at the current speed (0.1 s floor so the UI and
                # command loop keep breathing).  The next iteration awaits
                # ``last_playback_task`` before spawning, so a slow ffplay
                # start can never stack up.
                speed = reader.playback_speed or 1.0
                actual_duration = duration / speed

                await asyncio.sleep(max(0.1, actual_duration))
                mark_done()
                await signal_refill()
            except asyncio.TimeoutError:
                if not reader.running: break
                continue
            except asyncio.CancelledError: break
    except asyncio.CancelledError: pass
    finally:
        for process in reader.playback_processes.copy():
            try:
                if process.returncode is None: process.terminate()
            except (ProcessLookupError, AttributeError): pass
