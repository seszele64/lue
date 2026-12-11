"""Parallel TTS generation using asyncio workers gated by a Semaphore.

Provides ordered output guaranteed by an internal ``_OrderedBuffer``
that accepts out-of-order completions and returns them in strict
submission order. Integrates with :class:`TTSCache` for instant cache-hit
resolution and :class:`LookaheadBuffer` for deep pre-fetch pipelines.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from . import config, content_parser
from .timing_calculator import (
    process_tts_timing_data,
    timing_has_measured_duration,
    timing_native_word_timings,
    timing_total_duration,
)

log = logging.getLogger(__name__)

# --- Constants -----------------------------------------------------------

_DEFAULT_MAX_CONCURRENT = 3
_POP_TIMEOUT = 1.0


async def _probe_duration(file_path: str) -> Optional[float]:
    """Return *file_path*'s measured duration via ffprobe, or ``None``.

    Delegates to :func:`lue.audio.get_audio_duration`, the single source of
    truth: it normalises unusable output (``N/A``, ``nan``, empty) to ``None``
    and sums decoded MP3 frames, so a concatenated/VBR file cannot report a
    header estimate seconds short of the audio a player actually produces.
    """
    from .audio import get_audio_duration

    try:
        measured = await get_audio_duration(file_path)
    except Exception:  # noqa: BLE001 - a probe failure is a miss, not an error
        return None
    if measured is None:
        return None
    return timing_total_duration({"total_duration": measured})


async def _revalidate_cached_duration(
    timing_info: dict,
    sanitized: str,
    audio_path: str,
) -> tuple[float, dict, bool]:
    """Re-measure a stale cached duration and say whether it was verified.

    A sidecar written before the frame-sum probe carries a header estimate
    stamped as a measurement (see :attr:`lue.tts_cache.CacheHit.
    stale_duration`).  Returning ``(duration, timing_info, verified)`` keeps
    the caller honest about *stamping*:

    * ``verified`` is ``True`` only when the probe actually produced a
      measurement.  Then the sidecar may be rewritten, which stamps it with
      the current probe version and makes later hits probe-free.
    * A failed probe (``None``/``0``) returns the stored payload unchanged with
      ``verified`` ``False``.  Rewriting it then would falsely mark the entry
      as re-measured, so the next hit would trust a number that was never
      checked -- exactly the bug this function exists to prevent.  The entry
      stays stale and is retried later (the file may still be unreadable).

    Agreeing measurements are reported as verified without rebuilding, so a
    false alarm costs one probe and nothing else.  A real disagreement
    re-derives the schedule against the measured length.
    """
    stored = timing_total_duration(timing_info) or 0.0
    measured = await _probe_duration(audio_path)
    if measured is None or measured <= 0:
        return stored, timing_info, False

    from .audio import durations_agree

    if durations_agree(measured, stored):
        return stored, timing_info, True
    log.debug(
        "Cached duration %.3fs disagrees with the measured %.3fs for "
        "'%s...'; re-deriving the schedule",
        stored, measured, sanitized[:50],
    )
    return measured, process_tts_timing_data(
        sanitized, timing_native_word_timings(timing_info), measured
    ), True


async def _resolve_duration(
    timing_info: dict,
    sanitized: str,
    audio_path: str,
    *,
    revalidate: bool = False,
) -> tuple[float, dict]:
    """Resolve a queue-item duration and a self-consistent timing dict.

    An estimator payload (``{}``, no usable ``total_duration``, or
    ``duration_source`` "estimated"/"unknown") must not have its 0.3 s/word
    guess adopted as the clip length.  Probe the audio file instead and, when a
    measurement is obtained, re-derive the schedule against it so the returned
    duration and ``timing_info["total_duration"]`` agree.  The measurement only
    fills in the *length*: a payload with provider word timings keeps them,
    while a synthetic (estimated/unknown) schedule is rebuilt -- see
    :func:`timing_native_word_timings`.  When the probe yields nothing, a
    payload with a usable ``total_duration`` is kept as-is (the existing
    fallback) and one without it is re-derived from its own boundaries so the
    queue item never gets a fabricated zero length; legacy cache sidecars
    without ``duration_source`` are trusted unchanged.

    ``revalidate`` is for cache hits whose sidecar claims a measured duration
    written before the frame-sum probe (:attr:`lue.tts_cache.CacheHit.
    stale_duration`).  Such a payload is probed once more; when the real length
    disagrees, the schedule is re-derived against the measurement and a new
    payload is returned.  Agreeing measurements are trusted without rebuilding,
    so a false alarm costs one probe and nothing else.  Callers that need to
    know whether the sidecar may be rewritten must use
    :func:`_revalidate_cached_duration` directly: this wrapper drops that bit,
    and a failed probe therefore looks like an agreeing one here.

    Returns:
        ``(duration, timing_info)``.  A rebuilt payload is a *new* dict;
        ``timing_info`` is returned unchanged (same object) whenever it is
        trusted.
    """
    if timing_has_measured_duration(timing_info):
        if not revalidate:
            return timing_total_duration(timing_info) or 0.0, timing_info
        duration, resolved, _verified = await _revalidate_cached_duration(
            timing_info, sanitized, audio_path
        )
        return duration, resolved

    measured = await _probe_duration(audio_path)
    if measured is not None and measured > 0:
        return measured, process_tts_timing_data(
            sanitized, timing_native_word_timings(timing_info), measured
        )

    if timing_info:
        stored = timing_total_duration(timing_info)
        if stored is not None:
            return stored, timing_info
        # Non-empty but without a usable length: keep the provider's own
        # boundaries and let the calculator derive the bound from the last
        # word end, instead of reporting a queue duration of zero.
        info = process_tts_timing_data(
            sanitized, timing_native_word_timings(timing_info), None
        )
        return timing_total_duration(info) or 0.0, info

    info = process_tts_timing_data(sanitized, [], 0.0)
    return timing_total_duration(info) or 0.0, info


# ---------------------------------------------------------------------------
# Component 1: _GenerationResult
# ---------------------------------------------------------------------------


@dataclass
class _GenerationResult:
    """Result of generating audio for a single sentence.

    Attributes:
        sentence_idx: Tuple ``(chapter_idx, paragraph_idx, sentence_idx)``
            identifying the sentence position in the book.
        audio_path: Absolute path to the generated audio file on disk.
        duration: Length of the generated audio in seconds.
        timing_info: Dict with ``word_timings``, ``total_duration``, etc.
        success: ``True`` if generation completed without error.
        skipped: ``True`` when the text held nothing speakable and generation
            was intentionally bypassed (no semaphore, cache, or temp file).
    """

    sentence_idx: tuple
    audio_path: str
    duration: float
    timing_info: dict
    success: bool
    skipped: bool = False


# ---------------------------------------------------------------------------
# Component 2: _OrderedBuffer
# ---------------------------------------------------------------------------


class _OrderedBuffer:
    """In-memory buffer that returns results in strict submission order.

    Each result is stored under a monotonically incrementing submission
    index (not its ``(c, p, s)`` position).  The consumer drains results
    starting at index 0 and advancing by 1 each time :meth:`pop_next`
    succeeds, guaranteeing strict FIFO ordering regardless of the order
    in which workers complete.
    """

    def __init__(self) -> None:
        self._buffer: dict[int, _GenerationResult] = {}
        self._next_pos: int = 0
        self._submission_counter: int = 0
        self._pending_count: int = 0
        self._expected_total: int = 0
        self._event: asyncio.Event = asyncio.Event()
        self._lock: asyncio.Lock = asyncio.Lock()

    # -- Public API -------------------------------------------------------

    async def submit(
        self, result: _GenerationResult, index: int | None = None
    ) -> None:
        """Submit a completed result.

        If *index* is provided, the result is stored at that index.
        Otherwise the internal ``_submission_counter`` is used and
        incremented (for cases where submission order IS the correct
        ordering, e.g. sequential single-item dispatch).
        """
        async with self._lock:
            if index is not None:
                idx = index
            else:
                idx = self._submission_counter
                self._submission_counter += 1
            self._buffer[idx] = result
            self._pending_count += 1

            if idx == self._next_pos:
                self._event.set()

    async def pop_next(self) -> Optional[_GenerationResult]:
        """Block until the next in-order result is available, then return it.

        Uses a loop with :func:`asyncio.wait_for` on the internal event
        so that it does not block indefinitely when the producer has
        stopped.  Returns ``None`` when the buffer is empty **and** no
        pending items remain.
        """
        while True:
            async with self._lock:
                if self._next_pos in self._buffer:
                    result = self._buffer.pop(self._next_pos)
                    self._next_pos += 1
                    self._pending_count -= 1
                    # If the next position is already buffered, keep the
                    # event set so the next call returns immediately.
                    if self._next_pos in self._buffer:
                        self._event.set()
                    else:
                        self._event.clear()
                    return result

                # All expected items have been drained
                if self._next_pos >= self._expected_total:
                    return None

            # Wait for the next completion
            try:
                await asyncio.wait_for(self._event.wait(), timeout=_POP_TIMEOUT)
            except asyncio.TimeoutError:
                # Re-check under lock; could have been signalled between
                # the lock release above and wait_for.
                continue

    def clear(self) -> None:
        """Reset the buffer.

        Discards all buffered results, resets counters, and creates a
        fresh event.  Intended for use on navigation.
        """
        self._buffer.clear()
        self._next_pos = 0
        self._submission_counter = 0
        self._pending_count = 0
        self._expected_total = 0
        # Replace the event so any waiting pop_next gets a fresh start.
        self._event = asyncio.Event()

    @property
    def pending_count(self) -> int:
        """Number of results submitted but not yet drained by the consumer."""
        return self._pending_count


# ---------------------------------------------------------------------------
# GPU detection helper
# ---------------------------------------------------------------------------


def _detect_kokoro_gpu() -> bool:
    """Return ``True`` if a CUDA-capable GPU is available via PyTorch."""
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Component 3: ParallelTTSGen
# ---------------------------------------------------------------------------


class ParallelTTSGen:
    """Orchestrates parallel TTS generation with ordered output delivery.

    Manages a pool of concurrent worker coroutines gated by an
    ``asyncio.Semaphore``.  Cache hits resolve instantly **without**
    consuming a semaphore slot.  Completed results are submitted to an
    internal :class:`_OrderedBuffer` which guarantees the consumer
    receives them in strict submission order.

    Parameters
    ----------
    reader:
        Lue Reader instance (provides chapter/paragraph/sentence access).
    tts_model:
        TTS model instance (e.g. :class:`~lue.tts.edge_tts.EdgeTTS`,
        :class:`~lue.tts.kokoro_tts.KokoroTTS`).
    max_concurrent:
        Maximum number of simultaneous TTS generation workers.
        Defaults to ``config.TTS_MAX_CONCURRENT``.
    cache:
        Optional :class:`~lue.tts_cache.TTSCache` instance.  When
        provided, cache hits bypass the semaphore entirely.
    """

    def __init__(
        self,
        reader,
        tts_model,
        max_concurrent: int | None = None,
        cache=None,
    ) -> None:
        self._reader = reader
        self._tts_model = tts_model

        # Determine effective concurrency limit ---------------------------
        if max_concurrent is not None:
            effective = max_concurrent
        else:
            effective = config.TTS_MAX_CONCURRENT

        # Kokoro GPU detection: reduce to 1 on GPU, unless user overrode.
        model_name = getattr(tts_model, "name", "")
        if model_name == "kokoro" and _detect_kokoro_gpu():
            # The default in config is 3.  If the user has explicitly set
            # a different value via env-var, respect their choice.
            if config.TTS_MAX_CONCURRENT == _DEFAULT_MAX_CONCURRENT:
                log.warning(
                    "Kokoro GPU detected, reducing max_concurrent from %d to 1",
                    effective,
                )
                effective = 1
            else:
                log.info(
                    "Kokoro GPU detected but TTS_MAX_CONCURRENT=%d "
                    "(env override) — using configured value",
                    config.TTS_MAX_CONCURRENT,
                )

        self._max_concurrent = effective
        self._semaphore = asyncio.Semaphore(effective)
        self._buffer = _OrderedBuffer()
        self._cache = cache

        # Pending sentences waiting to be dispatched.
        self._pending: list[tuple[tuple, str]] = []  # (sentence_idx, text)

        # Tracks spawned worker tasks for lifecycle management.
        self._worker_tasks: list[asyncio.Task] = []

        # State
        self._is_running = True
        self._seq_counter = 0
        self._submission_counter = 0
        self._error_count = 0

        log.info("ParallelTTSGen created (max_concurrent=%d)", effective)

    # -- Public API -------------------------------------------------------

    def submit(self, sentence_idx: tuple, text: str) -> None:
        """Queue a sentence for generation.

        Does **not** dispatch immediately; call :meth:`dispatch` to spawn
        worker tasks for all queued sentences.

        Parameters
        ----------
        sentence_idx:
            ``(chapter_idx, paragraph_idx, sentence_idx)`` tuple.
        text:
            The sentence text to generate audio for.
        """
        self._pending.append((sentence_idx, text))

    async def dispatch(self) -> None:
        """Spawn worker tasks for all currently pending sentences.

        Pre-assigns submission indexes from ``_buffer._submission_counter``
        so that workers store results in dispatch order regardless of which
        worker completes first.
        """
        items = self._pending[:]
        self._pending.clear()

        self._buffer._expected_total += len(items)

        for sentence_idx, text in items:
            # Pre-assign the submission index before spawning the worker.
            # This ensures the ordered buffer returns results in dispatch
            # order, not completion order.
            idx = self._buffer._submission_counter
            self._buffer._submission_counter += 1
            task = asyncio.create_task(
                self._generate_one(sentence_idx, text, idx)
            )
            self._worker_tasks.append(task)

        log.info(
            "Dispatched %d workers (max_concurrent=%d)",
            len(items),
            self._max_concurrent,
        )

    async def drain_next(self) -> Optional[_GenerationResult]:
        """Block until the next in-order result is ready, then return it.

        Returns
        -------
        _GenerationResult or None
            The next buffered result, or ``None`` when the buffer is fully
            drained and no pending work remains.
        """
        return await self._buffer.pop_next()

    async def shutdown(self) -> None:
        """Cancel all running workers and reset the buffer.

        Safe to call multiple times.
        """
        self._is_running = False

        if self._worker_tasks:
            for t in self._worker_tasks:
                t.cancel()
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
            self._worker_tasks.clear()

        self._buffer.clear()
        self._pending.clear()
        log.info("ParallelTTSGen shut down")

    @property
    def pending_submitted(self) -> int:
        """Total number of unprocessed items across all stages.

        Includes pending (not yet dispatched), in-flight (worker tasks),
        and buffered (completed but not yet drained) items.
        """
        return (
            len(self._pending)
            + len(self._worker_tasks)
            + self._buffer.pending_count
        )

    # -- Internal helpers -------------------------------------------------

    async def _generate_one(
        self, sentence_idx: tuple, text: str, order_idx: int
    ) -> None:
        """Core worker: check cache, acquire semaphore, generate, submit.

        If a cache hit occurs the result is submitted immediately without
        consuming a semaphore slot.  Otherwise the semaphore is acquired
        for TTS generation.

        Parameters
        ----------
        order_idx:
            Pre-assigned dispatch-order index used to place the result
            in the correct position in ``_OrderedBuffer``.
        """
        sanitized = content_parser.sanitize_text_for_tts(text)

        # --- Nothing speakable: skip without touching semaphore/cache ----
        if not content_parser.is_speakable_for_tts(sanitized):
            log.debug("Skipping unspeakable text: '%s...'", text[:50])
            await self._buffer.submit(
                _GenerationResult(
                    sentence_idx=sentence_idx,
                    audio_path="",
                    duration=0.0,
                    timing_info={},
                    success=False,
                    skipped=True,
                ),
                index=order_idx,
            )
            return

        # --- Cache check (BEFORE semaphore) ------------------------------
        if self._cache is not None:
            try:
                hit = self._cache.lookup(sanitized)
                if hit is not None:
                    revalidate = bool(getattr(hit, "stale_duration", False))
                    verified = False
                    if revalidate:
                        # Probed once, and only a successful probe may rewrite
                        # the sidecar: a failed one must not stamp the entry as
                        # verified (see _revalidate_cached_duration).
                        (
                            duration,
                            timing_info,
                            verified,
                        ) = await _revalidate_cached_duration(
                            hit.timing_info, sanitized, hit.audio_path
                        )
                    else:
                        duration, timing_info = await _resolve_duration(
                            hit.timing_info, sanitized, hit.audio_path
                        )
                    if verified:
                        # Rewrite the sidecar with the measured length (and the
                        # probe-version stamp) so this entry is probed once,
                        # not on every hit.
                        try:
                            self._cache.store(
                                sanitized, hit.audio_path, timing_info
                            )
                        except Exception:
                            log.warning(
                                "Cache refresh failed for '%s...'", text[:50]
                            )
                    result = _GenerationResult(
                        sentence_idx=sentence_idx,
                        audio_path=hit.audio_path,
                        duration=duration,
                        timing_info=timing_info,
                        success=True,
                    )
                    await self._buffer.submit(result, index=order_idx)
                    return
            except Exception:
                log.warning("Cache lookup failed for '%s...'", text[:50])

        # --- Acquire semaphore for actual generation ---------------------
        async with self._semaphore:
            self._seq_counter += 1
            output_format = self._tts_model.output_format
            temp_path = os.path.join(
                config.LOOKAHEAD_TEMP_DIR,
                f"la_{self._seq_counter:04d}.{output_format}",
            )

            timing_info: dict = {}
            duration: float = 0.0
            success: bool = False

            try:
                # Attempt generation with timing
                tts = self._tts_model
                if hasattr(tts, "generate_audio_with_timing"):
                    try:
                        timing_info = await tts.generate_audio_with_timing(
                            sanitized, temp_path
                        )
                    except Exception as e:
                        log.error(
                            "TTS timing generation failed for '%s...': %s",
                            text[:50],
                            e,
                        )
                        await tts.generate_audio(sanitized, temp_path)
                else:
                    await tts.generate_audio(sanitized, temp_path)

                # Duration and timing payload must describe one length: a
                # provider's estimated schedule is re-estimated here against
                # the measured file, while an unmeasurable file keeps the
                # existing payload (fallback).
                duration, timing_info = await _resolve_duration(
                    timing_info, sanitized, temp_path
                )

                # Store in cache
                if self._cache is not None and timing_info:
                    try:
                        self._cache.store(sanitized, temp_path, timing_info)
                    except Exception:
                        log.warning(
                            "Cache store failed for '%s...'", text[:50]
                        )

                # Submit success
                result = _GenerationResult(
                    sentence_idx=sentence_idx,
                    audio_path=temp_path,
                    duration=duration,
                    timing_info=timing_info,
                    success=True,
                )
                await self._buffer.submit(result, index=order_idx)
                self._error_count = 0

            except asyncio.CancelledError:
                # Clean up temp file on cancellation
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                raise

            except Exception as e:
                self._error_count += 1
                log.error(
                    "TTS generation error (%d) for sentence %s "
                    "('%s...'): %s",
                    self._error_count,
                    sentence_idx,
                    text[:50],
                    e,
                )

                # Clean up temp file on error
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

                # Submit failed result so the consumer can handle the gap.
                result = _GenerationResult(
                    sentence_idx=sentence_idx,
                    audio_path="",
                    duration=0.0,
                    timing_info={},
                    success=False,
                )
                await self._buffer.submit(result, index=order_idx)

    async def _generate_one_sequential(
        self, sentence_idx: tuple, text: str
    ) -> _GenerationResult:
        """Generate audio for a single sentence without semaphore gating.

        Returns the result directly instead of submitting to the buffer.
        Used as a fallback when parallel generation is disabled.

        Parameters
        ----------
        sentence_idx:
            ``(chapter_idx, paragraph_idx, sentence_idx)`` tuple.
        text:
            The sentence text to generate.

        Returns
        -------
        _GenerationResult
            The generation result (success or failure).
        """
        sanitized = content_parser.sanitize_text_for_tts(text)

        # --- Nothing speakable: nothing to generate ----------------------
        if not content_parser.is_speakable_for_tts(sanitized):
            log.debug("Skipping unspeakable text: '%s...'", text[:50])
            return _GenerationResult(
                sentence_idx=sentence_idx,
                audio_path="",
                duration=0.0,
                timing_info={},
                success=False,
                skipped=True,
            )

        # --- Cache check -------------------------------------------------
        if self._cache is not None:
            try:
                hit = self._cache.lookup(sanitized)
                if hit is not None:
                    revalidate = bool(getattr(hit, "stale_duration", False))
                    verified = False
                    if revalidate:
                        # See the worker above: only a successful re-measurement
                        # may stamp the sidecar as verified.
                        (
                            duration,
                            timing_info,
                            verified,
                        ) = await _revalidate_cached_duration(
                            hit.timing_info, sanitized, hit.audio_path
                        )
                    else:
                        duration, timing_info = await _resolve_duration(
                            hit.timing_info, sanitized, hit.audio_path
                        )
                    if verified:
                        try:
                            self._cache.store(
                                sanitized, hit.audio_path, timing_info
                            )
                        except Exception:
                            log.warning(
                                "Cache refresh failed for '%s...'", text[:50]
                            )
                    return _GenerationResult(
                        sentence_idx=sentence_idx,
                        audio_path=hit.audio_path,
                        duration=duration,
                        timing_info=timing_info,
                        success=True,
                    )
            except Exception:
                log.warning("Cache lookup failed for '%s...'", text[:50])

        # --- Generate audio ----------------------------------------------
        self._seq_counter += 1
        output_format = self._tts_model.output_format
        temp_path = os.path.join(
            config.LOOKAHEAD_TEMP_DIR,
            f"la_{self._seq_counter:04d}.{output_format}",
        )

        timing_info: dict = {}
        duration: float = 0.0

        try:
            tts = self._tts_model
            if hasattr(tts, "generate_audio_with_timing"):
                try:
                    timing_info = await tts.generate_audio_with_timing(
                        sanitized, temp_path
                    )
                except Exception as e:
                    log.error(
                        "TTS timing generation failed for '%s...': %s",
                        text[:50],
                        e,
                    )
                    await tts.generate_audio(sanitized, temp_path)
            else:
                await tts.generate_audio(sanitized, temp_path)

            # Duration and timing payload must describe one length (see the
            # parallel worker above): measured when possible, otherwise keep
            # the provider payload as the fallback.
            duration, timing_info = await _resolve_duration(
                timing_info, sanitized, temp_path
            )

            # Cache store
            if self._cache is not None and timing_info:
                try:
                    self._cache.store(sanitized, temp_path, timing_info)
                except Exception:
                    log.warning("Cache store failed for '%s...'", text[:50])

            return _GenerationResult(
                sentence_idx=sentence_idx,
                audio_path=temp_path,
                duration=duration,
                timing_info=timing_info,
                success=True,
            )

        except asyncio.CancelledError:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            raise

        except Exception as e:
            log.error(
                "TTS generation error for sentence %s ('%s...'): %s",
                sentence_idx,
                text[:50],
                e,
            )
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            return _GenerationResult(
                sentence_idx=sentence_idx,
                audio_path="",
                duration=0.0,
                timing_info={},
                success=False,
            )
