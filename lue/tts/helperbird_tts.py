"""Helperbird TTS provider (``GET https://tts2.harhara.eu/tts``) for Lue.

Talks to the legacy Helperbird TTS proxy with a plain query string::

    GET {base}/tts?voice=en-US-AriaNeural&text=Hello&speed=50

The key is sent in the ``X-API-Key`` header.  Deployments that strip or
reject custom headers are handled by falling back to the MultiTTS-style
``&key=KEY`` query parameter (once, then remembered for the session).

Word-level timings are **opt-in**: adding ``&timings=true`` switches the
route to a JSON response (``{"audio_base64", "mime", "words",
"timings_available"}``) that carries the audio *and* per-word
``start_ms``/``end_ms`` in one request.  Without the flag the route keeps
answering raw ``audio/mpeg``, which is what :meth:`HelperbirdTTS.generate_audio`
still asks for so the plain playback path costs no extra bandwidth::

    GET {base}/tts?voice=..&text=..&speed=50&timings=true

Transport choice: the GET route stays primary (it is the legacy, universally
deployed one, and it already carries the header/``&key=`` auth dance).  The
JSON route ``POST {base}/v1/tts`` with ``{"text", "voice", "timings": true}``
is used as a **fallback** when the GET route rejects the flag (400/404/405/422)
or answers ``200`` JSON without ``audio_base64``.  A GET that simply ignores
``&timings=true`` and returns raw audio is accepted as-is and degrades to
duration-spread timings — no second request, no second bill.

Notes:
- This is a drop-in for the MultiTTS template of the same endpoint, so the
  ``speed`` value is the endpoint's own 0-100 slider, **not** lue's
  ``--speed``.  Lue's ``--speed`` is applied at playback time (an ffmpeg
  ``atempo`` filter, see ``audio.py``), so nothing here reads it; the server
  speed comes from ``LUE_HELPERBIRD_TTS_SPEED`` (default ``50``).
- Exactly **one** HTTP request per chunk is made on the timing path:
  :meth:`HelperbirdTTS.generate_audio_with_timing` is overridden so the audio
  and the words come from the same response instead of billing ``generate_audio``
  and ``get_raw_timing_data`` separately.
- ``timings_available: false`` (REST fallback) is not an error: the audio is
  kept and the timing calculator spreads the words over the real duration.
- The text travels in the URL, so long input is chunked to keep the request
  line inside common proxy limits; the MP3 segments are concatenated and later
  chunks' word timings are offset by the preceding audio duration (probed with
  ffprobe, so the concatenated timeline stays exact).  Offsets returned by the
  server are used verbatim (a deployment may already have shifted them, e.g.
  ``-80ms`` per seam on its own ``long`` path); lue adds only the cumulative
  audio duration and never re-shifts them.  A negative start is a seam
  artefact: :meth:`HelperbirdTTS._decode_words` shifts the whole chunk up so
  the relative timing survives, and clamps only when the value cannot be a
  seam shift (see there).
- A deployment that silently ignores ``&timings=true``, or answers
  ``timings_available: false``, yields no word timings and the calculator
  spreads the words over the audio.  Every such degradation logs a structured
  WARNING (``reason``, content type, word count, ``timings_available``, voice
  and a text preview) so a timing path that quietly turned into
  duration-spread is visible in the log instead of looking healthy.  The
  ``timings_available_false`` reason is per-voice state, not per-chunk noise:
  voices without boundaries (e.g. the DragonHD base voice, unlike its Omni
  sibling) answer that way for every chunk, so the first occurrence logs a
  WARNING and later ones drop to DEBUG on the same instance.
- The ``words`` list is decoded **before** the flag is trusted.  A deployment
  may answer ``timings_available: false`` while still filling ``words``; those
  timings are used (reason ``flag_false_but_words_present``) instead of being
  discarded and replaced by duration-spread estimates.
- The response body is validated before it is published: a proxy that
  answers ``200`` with an HTML error page — or with a base64 blob that is not
  audio — must not end up as a playable ``.mp3``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
import random
import re
import uuid

from rich.console import Console

from .base import TTSBase
from .. import config

# Values the backend (and this client) treat as ``true`` for the opt-in flag.
_TRUTHY = frozenset({"true", "1", "yes"})

# GET statuses that mean "this deployment does not understand timings", where
# the JSON ``POST /v1/tts`` route is worth one try.
_TIMINGS_UNSUPPORTED_STATUSES = frozenset({400, 404, 405, 422})

# Trailing frames the encoder adds after the last word.  Only used when
# ffprobe cannot measure the real file, so it is never added twice.
_ENCODER_PAD_SECONDS = 0.15

# A bare timestamp above this is milliseconds, not seconds: no single chunk of
# ``HELPERBIRD_TTS_MAX_CHARS`` characters runs 100 s of speech.
_MS_MAGNITUDE_THRESHOLD = 100.0

# Largest negative start still read as a seam artefact and shifted up rather
# than clamped (a deployment's own ``-80ms`` per-seam shift).
_MAX_SEAM_SHIFT_SECONDS = 1.0

# ``"320"``, ``"320ms"``, ``"0.32s"``, ``" 0.32 sec "`` -> number + unit.
_TIMESTAMP_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*"
    r"(ms|millis|milliseconds?|s|sec|secs|seconds?)?\s*$",
    re.IGNORECASE,
)


def _is_truthy(value) -> bool:
    """Return True for the backend's truthy spellings (``true``/``1``/``yes``).

    Case-insensitive, and tolerant of booleans, numbers and ``None`` because
    deployments differ on whether ``timings_available`` is serialised as a
    JSON boolean or as a string.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in _TRUTHY


class HelperbirdAPIError(Exception):
    """Raised for failed or unusable responses from the Helperbird TTS API.

    Carries ``status_code`` so the retry heuristic can distinguish
    transient failures (429/5xx) from permanent ones (400/401/404).
    """

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class HelperbirdTTS(TTSBase):
    """TTS implementation for the Helperbird ``/tts`` GET route."""

    @property
    def name(self) -> str:
        return "helperbird"

    @property
    def output_format(self) -> str:
        return "mp3"

    @property
    def supports_word_timing(self) -> bool:
        """Word timings are available through the opt-in ``timings=true`` flag."""
        return True

    def __init__(self, console: Console, voice: str = None, lang: str = None):
        super().__init__(console, voice, lang)
        self.client = None
        self._base_url = os.environ.get(
            "HELPERBIRD_BASE_URL", "https://tts2.harhara.eu"
        ).rstrip("/")
        # ``lang`` is intentionally ignored: the voice name carries the
        # locale (``en-US-AriaNeural``) and the endpoint has no language knob.
        self.voice = (voice or "").strip() or config.HELPERBIRD_TTS_VOICE
        self._speed = config.HELPERBIRD_TTS_SPEED
        self._api_key: str | None = None
        # Set once a 401/403 has shown that this deployment ignores the
        # ``X-API-Key`` header; later requests go straight to ``&key=``.
        self._use_query_key = False
        # Voices that already logged a ``timings_available_false`` WARNING (or
        # a flag/payload mismatch one).  A voice's timing capability does not
        # change between chunks, so repeats drop to DEBUG instead of warning
        # once per chunk.  Plain ``set.add`` keeps this safe when
        # ``tts_parallel`` calls the same instance concurrently.
        self._timings_voices_without_words: set[str] = set()
        self._timings_flag_mismatch_voices: set[str] = set()

    @property
    def _endpoint(self) -> str:
        """Absolute URL of the legacy TTS route (tolerates a ``/tts`` base URL)."""
        if self._base_url.endswith("/tts"):
            return self._base_url
        return f"{self._base_url}/tts"

    @property
    def _post_endpoint(self) -> str:
        """Absolute URL of the JSON ``POST /v1/tts`` fallback route.

        A base URL that already points at the legacy route
        (``https://host/tts``) is unwrapped first, so both
        ``https://host`` and ``https://host/tts`` resolve to
        ``https://host/v1/tts``.
        """
        base = self._base_url
        if base.endswith("/tts"):
            base = base[: -len("/tts")]
        if base.endswith("/v1"):
            return f"{base}/tts"
        return f"{base}/v1/tts"

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def initialize(self) -> bool:
        """Check for the httpx package and the HELPERBIRD_API_KEY variable."""
        try:
            import httpx
        except ImportError:
            self.console.print("[bold red]Error: 'httpx' package not found.[/bold red]")
            self.console.print(
                "[yellow]Please run 'pip install httpx' (or 'pip install lue[helperbird]') "
                "to use this TTS model.[/yellow]"
            )
            logging.error("'httpx' is not installed.")
            return False

        api_key = os.environ.get("HELPERBIRD_API_KEY", "").strip()
        if not api_key:
            self.console.print(
                "[bold red]Error: HELPERBIRD_API_KEY environment variable is not set.[/bold red]"
            )
            self.console.print(
                "[yellow]Please set your Helperbird API key: "
                "export HELPERBIRD_API_KEY='your-key'[/yellow]"
            )
            logging.error("HELPERBIRD_API_KEY is not set.")
            return False

        self._api_key = api_key
        self.client = httpx.AsyncClient(
            headers={"X-API-Key": api_key},
            timeout=config.HELPERBIRD_TTS_TIMEOUT,
        )

        self.initialized = True
        self.console.print("[green]Helperbird TTS model is available.[/green]")
        logging.info(
            "Helperbird TTS initialised (voice=%s, speed=%s, endpoint=%s, timings=opt-in).",
            self.voice,
            self._speed,
            self._endpoint,
        )
        return True

    # ── Generation ─────────────────────────────────────────────────────────

    async def generate_audio(self, text: str, output_path: str):
        """Generate audio from ``text`` and save it to ``output_path``.

        Uses the legacy raw-``audio/mpeg`` response (no ``timings`` flag), so
        the plain playback path keeps its old bandwidth and wire format.

        Long input is chunked so the GET request line stays small; each chunk
        gets a per-request timeout and exponential-backoff retry, and the
        resulting MP3 segments are concatenated.  The file is written to a
        temporary ``.part`` sibling and published with :func:`os.replace`, so
        a failed or cancelled attempt never leaves a half-written MP3 at
        ``output_path``.
        """
        await self._synthesize_to_file(text, output_path, timings=False)

    async def get_raw_timing_data(self, text: str, output_path: str):
        """Generate audio *and* return ``(word, start, end)`` timings in seconds.

        Mirrors the edge/kokoro/speechify contract: the audio file is written
        as a side effect, so both artefacts come from a single billed request.
        ``start_ms``/``end_ms`` are converted to the seconds lue's timing
        calculator expects; later chunks are offset by the preceding audio
        duration.
        """
        return await self._synthesize_to_file(text, output_path, timings=True)

    async def generate_audio_with_timing(self, text: str, output_path: str):
        """Generate audio and word timings from **one** request.

        The base class would call ``generate_audio`` and then
        ``get_raw_timing_data``, i.e. two billed HTTP calls for the same
        sentence.  Both artefacts come from the same ``timings=true``
        response here.

        The total duration is the real ffprobe duration whenever the written
        file is readable — that is exact even for concatenated chunks, where a
        per-word estimate drifts by the encoder pad of every seam.  The last
        word end plus :data:`_ENCODER_PAD_SECONDS` is only the fallback.  Both
        numbers, the timing statistics and the fallback reasons are logged so
        a server that stopped sending words is visible without a debugger.
        """
        report: dict = {
            "chunks": 0,
            "server_words": 0,
            "decoded_words": 0,
            "timings_available": None,
            "reasons": [],
        }
        raw_timings = await self._synthesize_to_file(
            text, output_path, timings=True, report=report
        )

        measured = await self._audio_duration(output_path)
        last_end = raw_timings[-1][2] if raw_timings else 0.0
        estimated = last_end + _ENCODER_PAD_SECONDS if raw_timings else None

        if raw_timings:
            if measured and measured > 0:
                # Never advertise less audio than the last word covers: words
                # and audio came from the same response.
                duration = max(float(measured), last_end)
                if duration > measured:
                    logging.warning(
                        "Helperbird TTS timings overshoot the audio: last word "
                        "ends at %.3fs but ffprobe measured %.3fs for '%s...'",
                        last_end,
                        float(measured),
                        text[:50],
                        extra={
                            "reason": "timings_overshoot_audio",
                            "last_word_end": last_end,
                            "ffprobe_duration": float(measured),
                            "voice": self.voice,
                            "text_preview": text[:50],
                        },
                    )
            else:
                duration = estimated
        else:
            # REST fallback (``timings_available: false``): spread the words
            # over the real audio duration, exactly like the no-timing path.
            duration = measured
            if not duration or duration <= 0:
                duration = max(0.3, len(text.split()) * 0.3)

        delta = None
        if measured and measured > 0 and estimated is not None:
            delta = float(measured) - estimated
        logging.info(
            "Helperbird TTS timing summary: timings_available=%r, words=%d, "
            "decoded_words=%d, chunks=%d, reasons=%s, total_duration=%.3fs, "
            "ffprobe=%s, delta=%s, voice=%s, text='%s...'",
            report.get("timings_available"),
            report.get("server_words", 0),
            report.get("decoded_words", len(raw_timings)),
            report.get("chunks", 0),
            ",".join(report.get("reasons") or []) or "none",
            duration,
            f"{float(measured):.3f}s"
            if measured and measured > 0
            else "unavailable",
            f"{delta:+.3f}s" if delta is not None else "n/a",
            self.voice,
            text[:50],
            extra={
                "timings_available": report.get("timings_available"),
                "server_words": report.get("server_words", 0),
                "decoded_words": report.get("decoded_words", len(raw_timings)),
                "chunks": report.get("chunks", 0),
                "timing_reasons": list(report.get("reasons") or []),
                "total_duration": duration,
                "ffprobe_duration": float(measured)
                if measured and measured > 0
                else None,
                "duration_delta": delta,
                "voice": self.voice,
                "text_preview": text[:50],
            },
        )

        try:
            from ..timing_calculator import process_tts_timing_data
        except ImportError:
            import sys

            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            import timing_calculator

            process_tts_timing_data = timing_calculator.process_tts_timing_data

        return process_tts_timing_data(text, raw_timings, duration)

    async def _synthesize_to_file(
        self,
        text: str,
        output_path: str,
        *,
        timings: bool,
        report: dict | None = None,
    ) -> list:
        """Synthesise ``text`` (chunked), write the MP3, return merged timings.

        Returns a list of ``(word, start_seconds, end_seconds)`` tuples, empty
        when ``timings`` is false or the backend answered with the REST
        fallback.  ``report``, when given, is filled in place with per-chunk
        statistics (server word count, ``timings_available``, fallback
        reasons) for the caller's summary log; it is a local dict rather than
        instance state because ``tts_parallel`` may call this concurrently.
        """
        if not self.initialized:
            raise RuntimeError("Helperbird TTS has not been initialized.")

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        chunks = self._chunk_text(text, config.HELPERBIRD_TTS_MAX_CHARS)
        if report is not None:
            report["chunks"] = len(chunks)
        segments: list[tuple[bytes, list, str]] = []
        for chunk in chunks:
            audio_bytes, chunk_timings = await self._synthesize_chunk(
                chunk, timings=timings, report=report
            )
            segments.append((audio_bytes, chunk_timings, chunk))

        tmp_path = f"{output_path}.{os.getpid()}-{uuid.uuid4().hex[:12]}.part"
        try:
            with open(tmp_path, "wb") as f:
                for audio_bytes, _chunk_timings, _chunk_text in segments:
                    f.write(audio_bytes)
            os.replace(tmp_path, output_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        if not timings:
            return []

        merged: list[tuple[str, float, float]] = []
        offset = 0.0
        last = len(segments) - 1
        for index, (audio_bytes, chunk_timings, chunk_text) in enumerate(segments):
            for word, start, end in chunk_timings:
                merged.append((word, start + offset, end + offset))
            if index == last:
                break
            # Server offsets are used verbatim; only the cumulative audio
            # duration is added, so a backend seam shift is preserved.
            offset += await self._segment_duration(
                audio_bytes, output_path, index, chunk_timings, chunk_text
            )
        return merged

    async def _segment_duration(
        self,
        audio_bytes: bytes,
        output_path: str,
        index: int,
        chunk_timings: list,
        chunk_text: str,
    ) -> float:
        """Measure one MP3 segment so later chunks' timings can be offset.

        Probing the segment (rather than estimating from the words) keeps the
        concatenated file's timeline exact, including any leading/trailing
        silence the proxy adds.  When ffprobe is unavailable or refuses the
        partial file, fall back to the last word's end (plus the encoder pad)
        and finally to a words-per-second estimate.

        A probed duration shorter than the chunk's own last word is raised to
        that end: an MP3 frame count can under-report by a frame or two, and
        starting the next chunk before the previous one stopped speaking
        overlaps two highlighted words — worse than a few milliseconds of gap.
        """
        seg_path = f"{output_path}.{os.getpid()}-{index}.seg"
        duration = None
        try:
            with open(seg_path, "wb") as f:
                f.write(audio_bytes)
            from .. import audio as audio_module

            duration = await audio_module.get_audio_duration(seg_path)
        except Exception:
            logging.debug(
                "Helperbird TTS could not measure segment %d duration", index,
                exc_info=True,
            )
        finally:
            if os.path.exists(seg_path):
                try:
                    os.remove(seg_path)
                except OSError:
                    pass

        if duration and duration > 0:
            measured = float(duration)
            if chunk_timings and measured < chunk_timings[-1][2]:
                logging.debug(
                    "Helperbird TTS segment %d measured %.3fs but its last word "
                    "ends at %.3fs; offsetting by the word end.",
                    index,
                    measured,
                    chunk_timings[-1][2],
                )
                return float(chunk_timings[-1][2])
            return measured
        if chunk_timings:
            return float(chunk_timings[-1][2]) + _ENCODER_PAD_SECONDS
        return max(0.3, len(chunk_text.split()) * 0.3)

    @staticmethod
    async def _audio_duration(output_path: str) -> float | None:
        """Return the file's duration via ffprobe, or ``None`` if unreadable."""
        try:
            from .. import audio as audio_module

            return await audio_module.get_audio_duration(output_path)
        except Exception:
            logging.debug(
                "Helperbird TTS could not read audio duration for '%s'",
                output_path,
                exc_info=True,
            )
            return None

    async def _synthesize_chunk(
        self, text: str, *, timings: bool = False, report: dict | None = None
    ) -> tuple:
        """Request one chunk with timeout + exponential-backoff retry.

        Returns ``(audio_bytes, word_timings_seconds)``; the timing list is
        empty for the legacy path and for a REST-fallback response.
        """
        from ..config import (
            HELPERBIRD_TTS_TIMEOUT,
            HELPERBIRD_TTS_MAX_RETRIES,
            HELPERBIRD_TTS_RETRY_BASE_DELAY,
        )

        last_exception = None

        for attempt in range(HELPERBIRD_TTS_MAX_RETRIES + 1):
            try:
                result = await asyncio.wait_for(
                    self._request_tts(text, timings=timings, report=report),
                    timeout=HELPERBIRD_TTS_TIMEOUT,
                )

                if attempt > 0:
                    logging.info(
                        "Helperbird TTS recovered after %d retries for '%s...'",
                        attempt,
                        text[:50],
                    )
                return result

            except asyncio.TimeoutError:
                last_exception = asyncio.TimeoutError(
                    f"Helperbird TTS timed out after {HELPERBIRD_TTS_TIMEOUT}s "
                    f"for text: '{text[:50]}...'"
                )
            except Exception as e:
                last_exception = e

            # --- Should we retry? -----------------------------------------
            if not self._should_retry(last_exception):
                logging.error(
                    "Helperbird TTS non-retryable error (attempt %d/%d) "
                    "for '%s...': %s",
                    attempt + 1,
                    HELPERBIRD_TTS_MAX_RETRIES + 1,
                    text[:50],
                    last_exception,
                    exc_info=True,
                )
                raise last_exception

            # --- Exhausted retries? ---------------------------------------
            if attempt >= HELPERBIRD_TTS_MAX_RETRIES:
                logging.error(
                    "Helperbird TTS exhausted %d retries for '%s...': %s",
                    HELPERBIRD_TTS_MAX_RETRIES + 1,
                    text[:50],
                    last_exception,
                    exc_info=True,
                )
                raise last_exception

            # --- Backoff and retry ----------------------------------------
            delay = HELPERBIRD_TTS_RETRY_BASE_DELAY * (2 ** attempt)
            jitter = delay * 0.25 * (2 * random.random() - 1)  # ±25%
            wait_time = max(0.1, delay + jitter)

            logging.warning(
                "Helperbird TTS retry %d/%d in %.1fs for '%s...': %s",
                attempt + 1,
                HELPERBIRD_TTS_MAX_RETRIES,
                wait_time,
                text[:50],
                type(last_exception).__name__,
            )
            await asyncio.sleep(wait_time)

    async def _request_tts(
        self, text: str, *, timings: bool, report: dict | None = None
    ) -> tuple:
        """Perform one request and return ``(audio_bytes, timings)``.

        Legacy path: one GET, raw audio.  Timing path: GET with
        ``&timings=true``; if that deployment does not understand the flag,
        the JSON ``POST /v1/tts`` route gets exactly one try.  A GET that
        ignored the flag but returned audio is accepted without a second
        request (no double billing), with timings left empty.
        """
        if not timings:
            resp = await self._get_tts(text)
            return self._parse_response(resp), []

        resp = await self._get_tts(text, timings=True)
        if self._timings_unsupported(resp):
            logging.info(
                "Helperbird TTS GET did not return timings (HTTP %d); "
                "retrying once against POST %s.",
                resp.status_code,
                self._post_endpoint,
            )
            resp = await self._post_tts(text)
        return self._parse_timings_response(resp, text, report=report)

    def _params(self, text: str, *, query_key: bool = False, timings: bool = False) -> dict:
        """Build the query string for one chunk.

        ``speed`` is the endpoint's own 0-100 slider, not lue's playback
        speed (see the module docstring).  ``timings`` is only added when the
        caller opted in, so the legacy request stays byte-identical.
        """
        params = {"voice": self.voice, "text": text, "speed": self._speed}
        if timings:
            params["timings"] = "true"
        if query_key and self._api_key:
            params["key"] = self._api_key
        return params

    async def _get_tts(self, text: str, *, timings: bool = False):
        """Send one GET request, falling back to ``&key=`` on an auth rejection.

        The key normally travels in the ``X-API-Key`` header.  Some proxy
        deployments drop custom headers, so a 401/403 triggers exactly one
        retry with the key in the query string — the MultiTTS template's
        contract.  Once that works the choice is remembered, so later chunks
        skip the header attempt that is known to fail.

        A genuinely invalid key also answers 403, so the fallback request is
        made once per session before the error surfaces; the second response
        is the one that is raised.
        """
        from ..config import HELPERBIRD_TTS_TIMEOUT

        resp = await self.client.get(
            self._endpoint,
            params=self._params(
                text, query_key=self._use_query_key, timings=timings
            ),
        )
        if resp.status_code in (401, 403) and not self._use_query_key and self._api_key:
            logging.info(
                "Helperbird TTS rejected the X-API-Key header (HTTP %d); "
                "retrying with the key as a query parameter.",
                resp.status_code,
            )
            self._use_query_key = True
            resp = await asyncio.wait_for(
                self.client.get(
                    self._endpoint,
                    params=self._params(text, query_key=True, timings=timings),
                ),
                timeout=HELPERBIRD_TTS_TIMEOUT,
            )
        return resp

    async def _post_tts(self, text: str):
        """Send the JSON fallback request to ``POST /v1/tts``.

        Mirrors the GET auth dance: header first, then one ``?key=`` retry on
        a 401/403 (and the choice is remembered for later chunks).
        """
        from ..config import HELPERBIRD_TTS_TIMEOUT

        payload = {"text": text, "voice": self.voice, "timings": True}
        params = (
            {"key": self._api_key}
            if (self._use_query_key and self._api_key)
            else None
        )
        resp = await self.client.post(self._post_endpoint, json=payload, params=params)
        if resp.status_code in (401, 403) and not self._use_query_key and self._api_key:
            logging.info(
                "Helperbird TTS rejected the X-API-Key header on POST (HTTP %d); "
                "retrying with the key as a query parameter.",
                resp.status_code,
            )
            self._use_query_key = True
            resp = await asyncio.wait_for(
                self.client.post(
                    self._post_endpoint,
                    json=payload,
                    params={"key": self._api_key},
                ),
                timeout=HELPERBIRD_TTS_TIMEOUT,
            )
        return resp

    def _parse_response(self, resp) -> bytes:
        """Validate a 200 legacy response and return its audio bytes."""
        if resp.status_code != 200:
            raise HelperbirdAPIError(
                self._error_message(resp),
                status_code=resp.status_code,
            )

        payload = resp.content or b""
        if not payload:
            raise HelperbirdAPIError(
                "Helperbird TTS returned an empty response body.",
                status_code=resp.status_code,
            )

        if not self._looks_like_audio(payload):
            content_type = resp.headers.get("content-type", "unknown")
            snippet = payload[:120].decode("utf-8", "replace").strip()
            raise HelperbirdAPIError(
                "Helperbird TTS returned a non-audio response "
                f"(content-type: {content_type}): {snippet}",
                status_code=resp.status_code,
            )

        return payload

    def _parse_timings_response(
        self, resp, text: str, *, report: dict | None = None
    ) -> tuple:
        """Decode a ``timings=true`` response into ``(mp3_bytes, timings)``.

        Handles both shapes a deployment may answer with:

        - the documented JSON envelope (``audio_base64`` + ``words``), and
        - raw audio from a proxy that ignored the flag (accepted as-is, with
          empty timings so the calculator spreads the words over the audio).

        ``timings_available: false`` with ``words: []`` is the documented REST
        fallback, not an error: the audio is still usable.  Every path that
        returns no timings warns with a structured ``reason``
        (``ignored_flag`` / ``timings_available_false`` / ``malformed_words``)
        so silent degradation is visible in the log.

        The flag is never trusted over the payload: ``words`` is decoded first
        and, when it yields timings, those are returned even if
        ``timings_available`` is explicitly false (reason
        ``flag_false_but_words_present``).  A ``200`` response — with or
        without words — is the final answer for the chunk: no POST retry.
        """
        if resp.status_code != 200:
            raise HelperbirdAPIError(
                self._error_message(resp),
                status_code=resp.status_code,
            )

        payload = resp.content or b""
        if not payload:
            raise HelperbirdAPIError(
                "Helperbird TTS returned an empty response body.",
                status_code=resp.status_code,
            )

        if not self._looks_like_json(resp, payload):
            # The deployment ignored ``timings``; keep the audio, no words.
            if not self._looks_like_audio(payload):
                content_type = resp.headers.get("content-type", "unknown")
                snippet = payload[:120].decode("utf-8", "replace").strip()
                raise HelperbirdAPIError(
                    "Helperbird TTS returned a non-audio response "
                    f"(content-type: {content_type}): {snippet}",
                    status_code=resp.status_code,
                )
            self._log_missing_timings(
                "ignored_flag",
                text=text,
                resp=resp,
                words=None,
                timings_available=None,
                report=report,
            )
            return payload, []

        try:
            data = resp.json()
        except Exception as e:
            raise HelperbirdAPIError(
                f"Helperbird TTS returned invalid JSON for text: '{text[:50]}...'",
                status_code=resp.status_code,
            ) from e

        if not isinstance(data, dict):
            raise HelperbirdAPIError(
                "Helperbird TTS returned an unexpected JSON payload.",
                status_code=resp.status_code,
            )

        audio_b64 = data.get("audio_base64")
        if not audio_b64:
            raise HelperbirdAPIError(
                "Helperbird TTS timing response contained no audio_base64.",
                status_code=resp.status_code,
            )

        try:
            # Tolerate line-wrapped base64 while still rejecting junk.
            compact = "".join(str(audio_b64).split())
            audio_bytes = base64.b64decode(compact, validate=True)
        except (binascii.Error, ValueError) as e:
            raise HelperbirdAPIError(
                "Helperbird TTS timing response contained undecodable audio_base64.",
                status_code=resp.status_code,
            ) from e

        if not self._looks_like_audio(audio_bytes):
            raise HelperbirdAPIError(
                "Helperbird TTS timing response decoded to non-audio data "
                f"(mime: {data.get('mime', 'unknown')}).",
                status_code=resp.status_code,
            )

        words = data.get("words")
        raw_available = data.get("timings_available")

        # Decode before consulting the flag.  The flag and the payload can
        # disagree: a deployment (or a single voice of it) may answer
        # ``timings_available: false`` and still fill ``words``.  Trusting the
        # flag there throws away timings that are right in front of us and
        # silently degrades to duration-spread, so the decodable words win.
        timings = self._decode_words(words)

        if timings:
            if raw_available is not None and not _is_truthy(raw_available):
                self._log_flag_mismatch(
                    text=text,
                    resp=resp,
                    words=words,
                    timings_available=raw_available,
                    report=report,
                )
            if report is not None:
                report["timings_available"] = raw_available
                report["server_words"] = report.get("server_words", 0) + (
                    len(words) if isinstance(words, list) else 0
                )
                report["decoded_words"] = report.get("decoded_words", 0) + len(timings)
            return audio_bytes, timings

        # Nothing decodable.  ``timings_available: false`` (or a missing flag
        # with an empty ``words``) is the documented REST fallback; a flag that
        # promised timings but carried none is a malformed payload.  Either
        # way the audio is kept and the calculator spreads the words.
        promised = _is_truthy(raw_available) or (
            raw_available is None and bool(words)
        )
        reason = "malformed_words" if promised else "timings_available_false"
        self._log_missing_timings(
            reason,
            text=text,
            resp=resp,
            words=words,
            timings_available=raw_available,
            report=report,
            # Only the documented fallback is a per-voice property worth
            # logging once; a malformed payload is a per-response defect.
            bucket=(
                self._timings_voices_without_words
                if reason == "timings_available_false"
                else None
            ),
        )
        return audio_bytes, []

    def _timing_log_fields(
        self, *, text: str, resp=None, words=None, timings_available=None
    ) -> dict:
        """Build the flat structured fields shared by the timing log records.

        Flat keys (rather than a nested object) so a JSON log formatter can
        index them without parsing the message.
        """
        content_type = "unknown"
        if resp is not None:
            content_type = resp.headers.get("content-type") or "unknown"
        return {
            "content_type": content_type,
            "words": len(words) if isinstance(words, list) else 0,
            "timings_available": timings_available,
            "voice": self.voice,
            "text_preview": (text or "")[:50],
        }

    def _first_voice_report(self, bucket: set[str]) -> bool:
        """Return True the first time this voice is recorded in ``bucket``.

        ``set.add`` is idempotent, so a race between concurrent
        ``tts_parallel`` tasks can at worst emit one duplicate WARNING — it
        never corrupts the set or drops the first report.
        """
        if self.voice in bucket:
            return False
        bucket.add(self.voice)
        return True

    def _log_missing_timings(
        self,
        reason: str,
        *,
        text: str,
        resp=None,
        words=None,
        timings_available=None,
        report: dict | None = None,
        bucket: set[str] | None = None,
    ) -> None:
        """Warn that one chunk produced no word timings, with structured fields.

        ``reason`` is one of ``ignored_flag`` (raw audio from a deployment
        that ignored ``&timings=true``), ``timings_available_false`` (the
        documented REST fallback) or ``malformed_words`` (a JSON envelope
        whose ``words`` could not be decoded).

        ``bucket``, when given, makes the record per-voice rather than
        per-chunk: the first occurrence logs a WARNING (voice and text preview
        included) and later ones drop to DEBUG, because a voice that cannot
        produce boundaries does so for every chunk.
        """
        fields = self._timing_log_fields(
            text=text,
            resp=resp,
            words=words,
            timings_available=timings_available,
        )
        level = logging.WARNING
        if bucket is not None and not self._first_voice_report(bucket):
            level = logging.DEBUG
        logging.log(
            level,
            "Helperbird TTS returned no word timings (%s): "
            "content-type=%s, words=%d, timings_available=%r, voice=%s, "
            "text='%s...'; falling back to duration-spread timings.",
            reason,
            fields["content_type"],
            fields["words"],
            fields["timings_available"],
            self.voice,
            fields["text_preview"],
            extra={"reason": reason, **fields},
        )
        if report is not None:
            report.setdefault("reasons", []).append(reason)
            report["timings_available"] = timings_available

    def _log_flag_mismatch(
        self,
        *,
        text: str,
        resp=None,
        words=None,
        timings_available=None,
        report: dict | None = None,
    ) -> None:
        """Note that ``timings_available`` said no while ``words`` decoded.

        The timings are used (dropping them would be silent data loss), but the
        disagreement is a deployment defect worth one WARNING per voice.  The
        reason is distinct from ``timings_available_false`` so a log query can
        tell "no boundaries" apart from "flag lied, words recovered".
        """
        reason = "flag_false_but_words_present"
        fields = self._timing_log_fields(
            text=text,
            resp=resp,
            words=words,
            timings_available=timings_available,
        )
        level = logging.WARNING
        if not self._first_voice_report(self._timings_flag_mismatch_voices):
            level = logging.DEBUG
        logging.log(
            level,
            "Helperbird TTS reported timings_available=%r but %d word "
            "timing(s) decoded; using the words (voice=%s, text='%s...').",
            fields["timings_available"],
            fields["words"],
            self.voice,
            fields["text_preview"],
            extra={"reason": reason, **fields},
        )
        if report is not None:
            report.setdefault("reasons", []).append(reason)
            report["timings_available"] = timings_available

    @staticmethod
    def _parse_timestamp(value) -> tuple[float, str | None] | None:
        """Parse one timestamp into ``(number, unit)``; ``None`` if unusable.

        ``unit`` is ``"ms"``/``"s"`` when the value spelled it out
        (``"320ms"``, ``"0.32 s"``) and ``None`` for a bare number, whose unit
        :meth:`_decode_words` infers from magnitude.
        """
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value), None
        if not isinstance(value, str):
            return None
        match = _TIMESTAMP_RE.match(value)
        if match is None:
            return None
        number = float(match.group(1))
        suffix = (match.group(2) or "").lower()
        if not suffix:
            return number, None
        if suffix.startswith("m"):
            return number, "ms"
        return number, "s"

    @classmethod
    def _decode_words(cls, words) -> list[tuple[str, float, float]]:
        """Convert the server's word list to ``(word, start_s, end_s)`` tuples.

        Timestamps are accepted as bare numbers in **either** milliseconds or
        seconds (``start_ms``/``end_ms`` is the documented name, but some
        deployments fill it with seconds), as numeric strings, and with an
        explicit ``ms``/``s`` suffix.  A bare number is milliseconds when the
        largest one exceeds :data:`_MS_MAGNITUDE_THRESHOLD` (no chunk of
        ``HELPERBIRD_TTS_MAX_CHARS`` characters runs that many seconds).

        A negative start is a seam artefact (a deployment's own ``-80ms``
        shift on its ``long`` path).  Rather than flattening it to zero — which
        silently shortens the first word and rewrites the gap after it — the
        whole chunk is shifted up so the relative timing survives.  Only a
        shift larger than :data:`_MAX_SEAM_SHIFT_SECONDS` (clearly broken data,
        not a seam) falls back to per-word clamping.

        Malformed entries are skipped with a debug log rather than failing the
        whole sentence: one odd word must not cost the audio that arrived.
        """
        if not isinstance(words, list):
            logging.debug(
                "Helperbird TTS word list is %s, not a list; ignoring it.",
                type(words).__name__,
            )
            return []

        # (word, start_value, start_unit, end_value, end_unit)
        parsed: list[tuple[str, float, str | None, float, str | None]] = []
        skipped = 0
        for index, entry in enumerate(words):
            if not isinstance(entry, dict):
                skipped += 1
                logging.debug(
                    "Helperbird TTS skipping word %d: expected an object, got %s.",
                    index,
                    type(entry).__name__,
                )
                continue
            word = entry.get("word")
            start_raw = entry.get("start_ms")
            end_raw = entry.get("end_ms")
            if not isinstance(word, str) or not word.strip():
                skipped += 1
                logging.debug(
                    "Helperbird TTS skipping word %d: missing/blank word (%r).",
                    index,
                    word,
                )
                continue
            if start_raw is None or end_raw is None:
                skipped += 1
                logging.debug(
                    "Helperbird TTS skipping word %d (%r): missing start_ms/end_ms.",
                    index,
                    word,
                )
                continue
            start = cls._parse_timestamp(start_raw)
            end = cls._parse_timestamp(end_raw)
            if start is None or end is None:
                skipped += 1
                logging.debug(
                    "Helperbird TTS skipping word %d (%r): unparseable "
                    "timestamps %r/%r.",
                    index,
                    word,
                    start_raw,
                    end_raw,
                )
                continue
            parsed.append((word.strip(), start[0], start[1], end[0], end[1]))

        if not parsed:
            if skipped:
                logging.debug(
                    "Helperbird TTS decoded 0 of %d word entries.", len(words)
                )
            return []

        # One unit for every value that did not spell one out: a chunk's
        # timestamps all come from the same clock.
        bare = [
            value
            for _word, s_val, s_unit, e_val, e_unit in parsed
            for value, unit in ((s_val, s_unit), (e_val, e_unit))
            if unit is None
        ]
        max_bare = max((abs(v) for v in bare), default=0.0)
        bare_is_ms = bool(bare) and max_bare > _MS_MAGNITUDE_THRESHOLD
        if bare:
            logging.debug(
                "Helperbird TTS treating %d bare timestamp(s) as %s "
                "(max magnitude %.3f).",
                len(bare),
                "milliseconds" if bare_is_ms else "seconds",
                max_bare,
            )

        seconds: list[tuple[str, float, float]] = []
        for word, s_val, s_unit, e_val, e_unit in parsed:
            start = (
                s_val / 1000.0
                if (s_unit == "ms" or (s_unit is None and bare_is_ms))
                else s_val
            )
            end = (
                e_val / 1000.0
                if (e_unit == "ms" or (e_unit is None and bare_is_ms))
                else e_val
            )
            seconds.append((word, start, end))

        # Preserve a leading negative seam by shifting the chunk, not by
        # flattening the first word to zero.
        min_start = min(start for _w, start, _end in seconds)
        if min_start < 0:
            if -min_start <= _MAX_SEAM_SHIFT_SECONDS:
                shift = -min_start
                logging.debug(
                    "Helperbird TTS shifting chunk by +%.3fs to absorb a "
                    "negative seam start (%.3fs).",
                    shift,
                    min_start,
                )
                seconds = [
                    (word, start + shift, end + shift) for word, start, end in seconds
                ]
            else:
                logging.warning(
                    "Helperbird TTS ignoring an implausible negative start "
                    "(%.3fs, beyond the %.1fs seam budget); clamping.",
                    min_start,
                    _MAX_SEAM_SHIFT_SECONDS,
                    extra={
                        "reason": "negative_start_clamped",
                        "min_start": min_start,
                    },
                )
                seconds = [
                    (word, max(0.0, start), max(0.0, end))
                    for word, start, end in seconds
                ]

        timings: list[tuple[str, float, float]] = []
        for word, start, end in seconds:
            if end < start:
                logging.debug(
                    "Helperbird TTS flattening inverted timing for %r "
                    "(start=%.3fs, end=%.3fs).",
                    word,
                    start,
                    end,
                )
                end = start
            timings.append((word, start, end))

        if skipped:
            logging.debug(
                "Helperbird TTS decoded %d of %d word entries (%d skipped).",
                len(timings),
                len(words),
                skipped,
            )
        return timings

    @staticmethod
    def _looks_like_json(resp, payload: bytes) -> bool:
        """Return True when the body should be parsed as the JSON envelope."""
        content_type = (resp.headers.get("content-type") or "").lower()
        if "json" in content_type:
            return True
        return payload.lstrip()[:1] == b"{"

    @classmethod
    def _timings_unsupported(cls, resp) -> bool:
        """Return True when the GET route evidently cannot serve timings.

        Covers an explicit rejection (400/404/405/422) and a ``200`` JSON
        body without ``audio_base64`` (an error envelope from a deployment
        that routes ``timings`` differently).  A plain audio response is
        *not* unsupported: it is a usable REST fallback.
        """
        if resp.status_code in _TIMINGS_UNSUPPORTED_STATUSES:
            return True
        if resp.status_code != 200:
            return False
        payload = resp.content or b""
        if not cls._looks_like_json(resp, payload):
            return False
        try:
            data = resp.json()
        except Exception:
            return False
        if not isinstance(data, dict):
            return False
        return not data.get("audio_base64")

    @staticmethod
    def _looks_like_audio(payload: bytes) -> bool:
        """Return True when ``payload`` starts like MP3 (or MP4/M4A) audio.

        Accepts the three shapes this endpoint can legitimately return:
        an ``ID3``-tagged MP3, a bare MPEG frame sync (``0xFF 0xEx``), and
        an ``ftyp`` container box (MP4/M4A, reported by some deployments).
        """
        if payload.startswith(b"ID3"):
            return True
        if payload[4:8] == b"ftyp":
            return True
        if len(payload) >= 2 and payload[0] == 0xFF and (payload[1] & 0xE0) == 0xE0:
            return True
        return False

    @staticmethod
    def _error_message(resp) -> str:
        """Extract a readable error message from an error response."""
        try:
            data = resp.json()
        except Exception:
            return (
                f"Helperbird TTS request failed: HTTP {resp.status_code} "
                f"{resp.text[:200]}"
            ).strip()

        if not isinstance(data, dict):
            return (
                f"Helperbird TTS request failed: HTTP {resp.status_code} "
                f"{resp.text[:200]}"
            ).strip()

        error = data.get("error")
        if isinstance(error, dict):
            error = error.get("message") or error.get("code") or str(error)
        message = data.get("message") or error
        return (
            f"Helperbird TTS request failed: HTTP {resp.status_code} "
            f"{message if message else resp.text[:200]}"
        )

    # ── Text chunking ──────────────────────────────────────────────────────

    @staticmethod
    def _chunk_text(text: str, max_chars: int) -> list[str]:
        """Split ``text`` into pieces of at most ``max_chars`` characters.

        Prefers sentence boundaries (``.``, ``!``, ``?``), then any
        whitespace, and only hard-splits when a single token exceeds the
        limit.
        """
        if len(text) <= max_chars:
            return [text]

        chunks: list[str] = []
        remaining = text
        while remaining:
            if len(remaining) <= max_chars:
                chunks.append(remaining)
                break

            window = remaining[:max_chars]

            # Prefer the last sentence boundary so cuts don't break prosody;
            # fall back to whitespace, then to a hard split.
            sentence_ends = list(re.finditer(r"[.!?]\s", window))
            if sentence_ends:
                cut = sentence_ends[-1].end()
            else:
                whitespace = list(re.finditer(r"\s", window))
                cut = whitespace[-1].end() if whitespace else max_chars

            if cut <= 0:
                cut = max_chars

            chunk = remaining[:cut]
            rest = remaining[cut:]
            # Keep exact concatenation: only strip a separator when the cut
            # already landed on/after it.
            if rest.startswith((" ", "\t", "\n")):
                rest = rest[1:]
            chunks.append(chunk)
            remaining = rest or chunk[-1:]  # guarantee progress on empty rest

        return chunks

    # ── Retry heuristic ────────────────────────────────────────────────────

    @staticmethod
    def _should_retry(exc: Exception) -> bool:
        """Return True if the exception should trigger a retry.

        Retries on:
        - asyncio.TimeoutError (our own per-request timeout)
        - httpx network/timeout errors
        - Connection-level and SSL errors
        - HTTP 429 rate limit and 5xx server errors
        Non-retryable: other 4xx (400 bad input, 401 auth, 404 unknown voice)
        and a 200 that did not contain audio.
        """
        exc_name = type(exc).__name__

        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            return True

        if exc_name in (
            "TimeoutException",
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "WriteTimeout",
            "PoolTimeout",
            "RemoteProtocolError",
            "NetworkError",
        ):
            return True

        if isinstance(exc, (ConnectionError, BrokenPipeError)):
            return True

        try:
            from ssl import SSLError
            if isinstance(exc, SSLError):
                return True
        except ImportError:
            pass

        # HTTP status code errors (429 rate limit, 5xx server errors)
        if hasattr(exc, "status_code"):
            status = getattr(exc, "status_code", None)
            if status is not None:
                if status == 429 or (500 <= status < 600):
                    return True
                return False  # 4xx (except 429) are non-retryable

        if exc_name == "HTTPStatusError":
            if hasattr(exc, "response") and hasattr(exc.response, "status_code"):
                status = exc.response.status_code
                if status == 429 or (500 <= status < 600):
                    return True
            return False

        return False
