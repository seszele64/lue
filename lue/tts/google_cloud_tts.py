"""Google Cloud Text-to-Speech provider for Lue.

Synthesises speech with Google Cloud TTS over its REST API, authenticated
with an **API key** carried in the ``key`` query parameter.  The request body
is the documented JSON shape::

    {
      "input":       {"text": "..."},
      "voice":       {"languageCode": "en-US",
                      "name": "en-US-Chirp3-HD-Aoede"},
      "audioConfig": {"audioEncoding": "MP3"}
    }

and the response's base64 ``audioContent`` is decoded into the MP3 written at
``output_path``.

Notes:
- The default voice is ``en-US-Chirp3-HD-Aoede`` (Chirp 3 HD, American
  English).  ``--voice`` / ``TTS_VOICES["googlecloud"]`` override it; the
  ``languageCode`` follows the *current* voice name (``en-US-Chirp3-HD-Aoede``
  -> ``en-US``) at synthesis time, so changing the voice from the reader's
  selector also changes the locale.  An explicit ``--lang`` locale or
  ``LUE_GOOGLE_TTS_LANGUAGE_CODE`` still wins over the voice-derived prefix.
- The v1 endpoint accepts at most **5000 bytes** of UTF-8 input per request
  (not characters), so longer text is chunked at sentence boundaries, every
  chunk is measured in bytes, and the resulting MP3 segments are
  concatenated.
- The input limit is **not** the only limit.  Google also rejects a body whose
  individual *sentences* are too long with HTTP 400 ("This request contains
  sentences that are too long...") even when the whole body is far under 5000
  bytes -- a single 1058-character sentence fails at 1066 bytes.  Sentences are
  therefore capped independently of bytes at ``MAX_SENTENCE_CHARS`` (400 by
  default, override with ``LUE_GOOGLE_TTS_MAX_SENTENCE_CHARS``): any longer
  sentence is cut at clause punctuation (``;``, ``:``, an em dash), then at a
  comma, then at whitespace, and each piece becomes its own request so the
  limit is not merely hidden inside a packed chunk.  Words are never rewritten
  and only inter-piece whitespace is dropped, so the spoken content is
  preserved.  If a chunk is still rejected with the long-sentence 400 (an
  unknown or tighter server-side limit), it is split in half and retried
  **once per piece**, at most ``MAX_SENTENCE_SPLIT_DEPTH`` levels deep, so a
  failure surfaces instead of looping.  Every piece is a normal segment for
  the timing path, so its seam is measured (or bounded) exactly like a chunk
  seam.
- Word-level timepoints are **opt-in** (``LUE_GOOGLE_TTS_WORD_TIMEPOINTS=1``)
  and only attempted for voices whose family supports SSML ``<mark>``:
  Standard, WaveNet, Neural2 and News.  Chirp 3 HD / Chirp HD do not support
  timepoint marks (Chirp HD does not support SSML at all), Studio explicitly
  excludes ``<mark>``, and unknown/new families stay on sentence timing.  On
  the timepoint path the provider calls ``v1beta1/text:synthesize`` (the v1
  route has no ``enableTimePointing`` field), sends SSML marks, and takes the
  audio **and** marks from that one response -- ``generate_audio_with_timing``
  is overridden so the base class cannot bill a second request.
- Billing: Google's pricing page says every character of the input string is
  counted, including spaces, newlines and all SSML tags **except**
  ``<mark>``.  The marks themselves are therefore exempt, but the
  ``<speak>`` wrapper and XML escaping are part of the counted input, so the
  opt-in path can add a few billable characters per chunk.  It never adds a
  second synthesis request.
- A response whose marks are missing, partial, duplicated, out of range,
  non-finite or non-increasing is **discarded as a whole**: the audio is kept,
  no timing tuples are returned, and the reader's existing duration-based
  estimator supplies the schedule.  This is safer than aligning a subset of
  words to the wrong slots.  A missing ``timeSeconds`` is read as the proto3
  default ``0.0`` (Google omits default-valued fields in JSON), but a zero
  timestamp is only accepted for the first mark: two marks at the same instant
  mean no audio was generated between them, so their boundaries cannot be
  trusted.
- ``supports_word_timing`` is dynamic: it flips with the live ``voice`` and
  the config flag.  The default Chirp 3 HD voice therefore keeps sentence
  highlighting even if the opt-in flag is set.
- Requests are bounded by a per-request timeout, retried with jittered
  exponential backoff on transient failures (timeouts, 429, 5xx) and
  serialised through a semaphore.  All knobs live in ``lue/config.py`` as
  ``GOOGLE_TTS_*`` / ``LUE_GOOGLE_TTS_*``.
- No API key is ever hard-coded: it is read from ``LUE_GOOGLE_TTS_API_KEY``
  (falling back to ``GOOGLE_CLOUD_TTS_API_KEY``) at ``initialize()`` time.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import os
import random
import re
import uuid
from collections import deque
from html import escape as _escape_xml

from rich.console import Console

from .base import TTSBase
from .. import config

#: Environment variable that carries the API key, in order of precedence.
#: Not interpolated anywhere else -- the value is only ever read from the
#: environment.
API_KEY_ENV_VARS = ("LUE_GOOGLE_TTS_API_KEY", "GOOGLE_CLOUD_TTS_API_KEY")

DEFAULT_BASE_URL = "https://texttospeech.googleapis.com"

#: Default voice (Chirp 3 HD, American English) and its locale.  Kept in sync
#: with ``config.TTS_VOICES["googlecloud"]``.
DEFAULT_VOICE = "en-US-Chirp3-HD-Aoede"
DEFAULT_LANGUAGE_CODE = "en-US"

#: Voice families documented to support SSML ``<mark>`` timepoints.  Studio is
#: deliberately absent (Google documents SSML support *except* ``<mark>``), as
#: are Chirp/Chirp3-HD (no SSML timepoints) and every unlisted/new family.
TIMEPOINT_VOICE_FAMILIES = frozenset({"standard", "wavenet", "neural2", "news"})

#: Trailing encoder frames after the last timed word.  Only used when ffprobe
#: cannot measure a segment, so it is never added to a real measurement.
_ENCODER_PAD_SECONDS = 0.15

#: Practical ceiling on the length of one *sentence* inside a request.
#:
#: Google's 5000-byte input limit is not the only bound: a body whose
#: individual sentences are too long is rejected with HTTP 400 ("This request
#: contains sentences that are too long...") even when the body is a fraction
#: of the byte budget.  A reported failure was a single 1058-character sentence
#: (1066 UTF-8 bytes).  400 characters (~70 words) is a deliberately
#: conservative ceiling that leaves headroom for Google's undocumented limit
#: while still letting ordinary prose keep whole sentences together.  Override
#: with ``LUE_GOOGLE_TTS_MAX_SENTENCE_CHARS``.
MAX_SENTENCE_CHARS = 400

#: Shortest fragment accepted when a long sentence is cut at a clause or word
#: boundary.  Shorter units are merged with the following one while the merged
#: unit still fits ``MAX_SENTENCE_CHARS``, which keeps abbreviations such as
#: ``e.g.`` or ``Dr.`` from becoming cut points on their own.
MIN_SENTENCE_CHARS = 120

#: Maximum number of times one chunk may be split further in reaction to the
#: API's long-sentence 400.  Bounds a single failing chunk to at most
#: ``2 ** MAX_SENTENCE_SPLIT_DEPTH`` extra requests and guarantees the fallback
#: terminates even if the server rejects every size.
MAX_SENTENCE_SPLIT_DEPTH = 4

#: Environment variable overriding :data:`MAX_SENTENCE_CHARS`.
SENTENCE_CHARS_ENV = "LUE_GOOGLE_TTS_MAX_SENTENCE_CHARS"

#: A token that ends a sentence, allowing trailing closing quotes/brackets.
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*$")

#: A cut point that keeps a sentence intact in the plain-text chunker: a
#: terminator with its closing quotes and the following space (the space
#: belongs to the cut, exactly as before the long-sentence guard existed), or
#: a CJK terminator, which is not followed by a space.
_SENTENCE_CUT_RE = re.compile(r"[.!?…][\"'”’)\]]*\s|[。！？]")

#: One run of sentence-ending punctuation plus any closing quotes/brackets
#: that belong to the same sentence (``."``, ``?)``, ``。”``).
_SENTENCE_TERMINATOR_RE = re.compile(r"([.!?…。！？]+)([\"'”’)\]]*)")

#: Terminators that end a sentence without a following space (CJK scripts).
_CJK_SENTENCE_TERMINATORS = frozenset("。！？")

#: Clause boundaries a long sentence is preferably cut after.  Semicolons,
#: colons and dashes are the strongest pause; a dash only counts when a space
#: follows (``admit—with`` is one word and must not be cut in half), and an
#: ASCII comma only counts when whitespace follows, so ``1,000`` and ``3,14``
#: are not cut points either.
_STRONG_CLAUSE_RE = re.compile(r"[;:](?=\s)|[—–](?=\s)|[；：]")
_COMMA_CLAUSE_RE = re.compile(r",(?=\s)|[，、]")

#: Google's wording when a sentence is too long for one request.
_LONG_SENTENCE_ERROR_RE = re.compile(
    r"sentences?\s+(?:that\s+(?:are|is)\s+|are\s+|is\s+)?too\s+long",
    re.IGNORECASE,
)

#: Mark names are generated as ``w<index>``; parsing accepts nothing else.
_MARK_NAME_RE = re.compile(r"w(\d+)\Z")

#: A BCP-47-ish locale (``en-US``, ``zh-Hant-TW``), used to decide whether an
#: explicit ``--lang`` is a locale rather than a language name.
_LOCALE_RE = re.compile(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8}){1,2}")

#: Exception *class names* of transient transport failures, matched by name so
#: duck-typed stand-ins classify correctly even when httpx cannot be imported.
_RETRYABLE_TRANSPORT_NAMES = frozenset(
    {
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "NetworkError",
        "ProxyError",
        "ReadError",
        "WriteError",
        "CloseError",
        "RemoteProtocolError",
        "ProtocolError",
        "UnsupportedProtocol",
    }
)


class GoogleCloudAPIError(Exception):
    """Raised for non-success HTTP responses from Google Cloud TTS.

    Carries ``status_code`` so the retry heuristic can tell transient failures
    (429 quota/rate limiting, 5xx) from permanent ones (400 bad input, 401/403
    auth or billing), and ``retry_after`` so a server-provided backoff wins
    over the local schedule.
    """

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class GoogleCloudTTS(TTSBase):
    """TTS implementation for the Google Cloud ``v1/text:synthesize`` route."""

    @property
    def name(self) -> str:
        return "googlecloud"

    @property
    def output_format(self) -> str:
        return "mp3"

    @property
    def supports_word_timing(self) -> bool:
        """Whether the current voice can return native SSML mark timepoints.

        Dynamic on purpose: the reader can change ``self.voice`` at runtime,
        and the opt-in flag alone must not make the default Chirp 3 HD voice
        claim word timing it cannot provide.  When this is false every caller
        takes the plain ``v1`` audio path and the existing sentence/word
        estimator.
        """
        return (
            bool(getattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False))
            and self._voice_supports_timepoints(self.voice)
        )

    @property
    def cache_variant(self) -> str:
        """Extra discriminator for the persistent TTS cache key.

        The base key already contains engine and voice, but the *request* also
        depends on two settings that can change without changing the voice:
        the resolved ``languageCode`` (``LUE_GOOGLE_TTS_LANGUAGE_CODE`` or
        ``--lang``) and whether the opt-in SSML timepoint path is active.
        Hashing both here prevents a cached clip (and its timing sidecar) from
        being reused for a different request.  The value is stable within a
        run and recomputed on every lookup, so a runtime voice change also
        updates the derived locale.
        """
        return (
            f"lang={self._current_language_code()};"
            f"timepoints={int(self.supports_word_timing)}"
        )

    def __init__(self, console: Console, voice: str = None, lang: str = None):
        super().__init__(console, voice, lang)
        self.client = None
        self._api_key: str | None = None
        self._base_url = os.environ.get(
            "LUE_GOOGLE_TTS_BASE_URL", DEFAULT_BASE_URL
        ).rstrip("/")
        if self.voice is None:
            self.voice = config.TTS_VOICES.get(self.name) or DEFAULT_VOICE
        # ``lang`` is honoured when it looks like a BCP-47 locale (``en-GB``);
        # otherwise the locale comes from the voice name.
        self._language_code = self._resolve_language_code(self.voice, lang)
        # Bound the number of in-flight requests.  Created here (not in
        # ``initialize``) so the guard also exists for tests and for callers
        # that drive the client directly.
        self._semaphore = asyncio.Semaphore(config.GOOGLE_TTS_MAX_CONCURRENT)

    @property
    def _endpoint(self) -> str:
        """Absolute URL of the plain synthesis route (key is a query param)."""
        return f"{self._base_url}/v1/text:synthesize"

    @property
    def _timepoints_endpoint(self) -> str:
        """Absolute URL of the route that can return SSML mark timepoints.

        ``v1`` has no ``enableTimePointing`` field; Google documents native
        marks only on ``v1beta1``.  Used exclusively on the opt-in path, so
        ordinary generation keeps the stable ``v1`` route.
        """
        return f"{self._base_url}/v1beta1/text:synthesize"

    @staticmethod
    def _voice_supports_timepoints(voice: str | None) -> bool:
        """Return True for documented SSML ``<mark>`` voice families.

        Google voice names are ``<language>-<region>-<family>-<variant>``, so
        the family token is the third component.  Checking only that position
        (rather than *any* later token) keeps an unfamiliar voice from being
        enabled by an accidental token match; unknown families and bare Gemini
        speaker names fail closed and stay on the sentence path.
        """
        parts = (voice or "").split("-")
        if len(parts) < 3:
            return False
        return parts[2].lower() in TIMEPOINT_VOICE_FAMILIES

    @staticmethod
    def _explicit_language_code(lang: str | None) -> str | None:
        """Return a forced locale from the environment or ``--lang``.

        ``LUE_GOOGLE_TTS_LANGUAGE_CODE`` wins (it is the documented hard
        override), then an explicit ``--lang`` that looks like a BCP-47 locale.
        A non-locale ``--lang`` (``english``) is ignored, as before.  ``None``
        means "let the current voice decide", which is what makes a voice
        change from the reader's selector also change the locale.
        """
        override = (os.environ.get("LUE_GOOGLE_TTS_LANGUAGE_CODE", "") or "").strip()
        if override:
            return override
        candidate = (lang or "").strip()
        if candidate and _LOCALE_RE.fullmatch(candidate):
            return candidate
        return None

    @staticmethod
    def _voice_language_code(voice: str | None) -> str | None:
        """Derive ``languageCode`` from a voice name (``en-GB-...`` -> ``en-GB``).

        The region subtag is upper-cased because the catalogue sometimes spells
        it in lower case (``fil-ph-Neural2-A`` is listed with ``fil-PH`` as its
        language code), and the request must agree with the documented locale.
        """
        if voice:
            parts = voice.split("-")
            if len(parts) >= 2 and re.fullmatch(r"[A-Za-z]{2,3}", parts[0]):
                region = parts[1]
                if re.fullmatch(r"[A-Za-z]{2}", region):
                    region = region.upper()
                return f"{parts[0]}-{region}"
        return None

    @classmethod
    def _resolve_language_code(cls, voice: str | None, lang: str | None) -> str:
        """Pick the ``languageCode`` for *voice* and *lang*.

        Precedence: ``LUE_GOOGLE_TTS_LANGUAGE_CODE``, then an explicit
        ``--lang`` locale, then the voice name's own prefix
        (``en-GB-Chirp3-HD-...`` -> ``en-GB``), then the default ``en-US``.
        """
        return (
            cls._explicit_language_code(lang)
            or cls._voice_language_code(voice)
            or DEFAULT_LANGUAGE_CODE
        )

    def _current_language_code(self) -> str:
        """Return the locale for the voice selected *right now*.

        Resolved per request rather than cached at construction: the reader
        can switch ``self.voice`` while the model is running, and Google
        requires ``languageCode`` to agree with the voice name.  ``self.lang``
        / the environment remain explicit overrides, so ``--lang en-AU`` keeps
        asking for ``en-AU`` even after the voice changes.
        """
        code = self._resolve_language_code(self.voice, self.lang)
        # Keep the attribute meaningful for callers that inspect it, but the
        # payload always uses the freshly resolved value.
        self._language_code = code
        return code

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def initialize(self) -> bool:
        """Check for httpx and a Google Cloud TTS API key."""
        try:
            import httpx
        except ImportError:
            self.console.print("[bold red]Error: 'httpx' package not found.[/bold red]")
            self.console.print(
                "[yellow]Please run 'pip install httpx' "
                "(or 'pip install lue-reader\\[googlecloud]') to use this TTS "
                "model.[/yellow]"
            )
            logging.error("'httpx' is not installed.")
            return False

        api_key = ""
        for env_var in API_KEY_ENV_VARS:
            api_key = (os.environ.get(env_var) or "").strip()
            if api_key:
                break

        if not api_key:
            self.console.print(
                "[bold red]Error: no Google Cloud TTS API key found.[/bold red]"
            )
            self.console.print(
                "[yellow]Please set your API key: "
                "export LUE_GOOGLE_TTS_API_KEY='your-key'[/yellow]"
            )
            self.console.print(
                f"[yellow]({' or '.join(API_KEY_ENV_VARS)} is read from the "
                "environment; see VOICES.md for setup.)[/yellow]"
            )
            logging.error(
                "%s is not set.", " / ".join(API_KEY_ENV_VARS)
            )
            return False

        self._api_key = api_key
        # The key travels as a query parameter per request (Google's documented
        # REST auth), never as a static header, so it is not stored on the
        # client.
        self.client = httpx.AsyncClient(
            headers={"Content-Type": "application/json"},
            timeout=config.GOOGLE_TTS_TIMEOUT,
        )

        self.initialized = True
        self.console.print("[green]Google Cloud TTS model is available.[/green]")
        return True

    # ── Generation ─────────────────────────────────────────────────────────

    async def generate_audio(self, text: str, output_path: str):
        """Synthesise ``text`` to MP3 at ``output_path``.

        Input over the endpoint's 5000-byte limit **or** containing a sentence
        longer than ``MAX_SENTENCE_CHARS`` is chunked; each chunk gets its own
        timeout and retry budget and the MP3 segments are concatenated in
        order.  A chunk Google still calls "sentences that are too long" is
        split and re-requested piece by piece (bounded depth), never replayed
        unchanged.
        """
        if not self.initialized:
            raise RuntimeError("Google Cloud TTS has not been initialized.")

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        chunks = self._chunk_text(text, config.GOOGLE_TTS_MAX_BYTES)

        segments: list[bytes] = []
        for chunk in chunks:
            results = await self._request_with_long_sentence_split(
                chunk, self._request, self._split_text_once
            )
            segments.extend(audio_bytes for _piece, audio_bytes in results)

        with open(output_path, "wb") as f:
            for audio_bytes in segments:
                f.write(audio_bytes)

    async def get_raw_timing_data(self, text: str, output_path: str):
        """Return native word timings, synthesising audio when enabled.

        On the opt-in timepoint path a single ``v1beta1`` request produces both
        the MP3 at ``output_path`` and the word boundaries (the same contract
        Helperbird/Speechify use).  Callers that need both should prefer
        :meth:`generate_audio_with_timing`, which is what the reader does; this
        method exists for the base-class contract.  Without the opt-in flag or
        for an incompatible voice it returns ``[]`` and makes no request.
        """
        if not self.supports_word_timing:
            return []
        return await self._synthesize_with_timepoints(text, output_path)

    async def generate_audio_with_timing(self, text: str, output_path: str):
        """Generate audio and word timings from **one** request per chunk.

        Overriding the base implementation is essential: the base would call
        ``generate_audio`` and then ``get_raw_timing_data``, billing the same
        sentence twice.  Here the audio and the SSML marks come from the same
        ``v1beta1`` response.

        When the feature is off, or the current voice cannot provide marks,
        this delegates to the base implementation (which makes exactly one
        plain ``v1`` request and returns the estimator's schedule).

        The return value is always the processed timing dict the reader and
        the TTS cache expect -- never the raw ``(word, start, end)`` list.
        ``_synthesize_with_timepoints`` deliberately returns raw boundaries
        (same contract as ``get_raw_timing_data``), so this wrapper probes the
        written file and runs the shared timing calculator, exactly like the
        base implementation does.  A probe that does not cover the last timed
        word is not passed as a measurement; the calculator then reports
        ``duration_source == "timings"`` for the derived bound.  Without this
        step the reader would receive a list where it expects ``word_timings``
        / ``total_duration``, and the cache sidecar would be written with the
        wrong shape.
        """
        if not self.supports_word_timing:
            return await super().generate_audio_with_timing(text, output_path)

        raw_timings = await self._synthesize_with_timepoints(text, output_path)

        probed = await self._audio_duration(output_path)
        last_end = raw_timings[-1][2] if raw_timings else 0.0
        duration: float | None
        if probed and probed > 0 and float(probed) >= last_end:
            # Only a probe that covers the timed words is a real measurement of
            # the clip.  Passing it as ``total_duration`` lets the timing
            # calculator label ``duration_source`` as "provided" truthfully.
            duration = float(probed)
        else:
            # No probe, or the probe is shorter than the last timed word (an
            # MP3 frame-count artefact).  Do not pass the derived upper bound
            # as if it were measured: ``None`` makes the calculator report
            # ``duration_source == "timings"`` and close on the last word end.
            duration = None
            if probed and probed > 0:
                logging.debug(
                    "Google Cloud TTS probe %.3fs is shorter than the last "
                    "timed word end %.3fs for '%s...'; reporting the timing "
                    "bound instead of a measured duration.",
                    float(probed),
                    last_end,
                    text[:50],
                )

        from ..timing_calculator import process_tts_timing_data

        return process_tts_timing_data(text, raw_timings, duration)

    async def _synthesize_with_timepoints(self, text: str, output_path: str) -> list:
        """Synthesise chunked SSML with marks, write MP3, return word timings.

        Every chunk's audio is kept even when its marks are unusable; only the
        returned tuples are dropped, so a Google hiccup costs highlighting
        precision, never playback.  Chunk seams use a probed segment duration
        when ffprobe can read the partial file; otherwise a bound derived from
        the chunk's last mark is used and is never presented as a measurement.

        A chunk the API rejects as containing a sentence that is too long is
        re-split (see :meth:`_request_with_long_sentence_split`).  Each piece is
        appended as its own segment, so its seam is measured like any other
        chunk seam and the marks of the pieces stay aligned with the words of
        the original chunk.
        """
        if not self.initialized:
            raise RuntimeError("Google Cloud TTS has not been initialized.")

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        chunks = self._chunk_ssml(text, config.GOOGLE_TTS_MAX_BYTES)
        segments: list[tuple[bytes, list[str], list[float] | None]] = []
        all_complete = True

        for chunk in chunks:
            results = await self._request_with_long_sentence_split(
                chunk,
                lambda item: self._request_timepoints(item[0]),
                self._split_ssml_chunk,
            )
            for (_piece_text, words, complete), (audio_bytes, data) in results:
                mark_times = (
                    self._decode_timepoints(data, words) if complete else None
                )
                if mark_times is None:
                    all_complete = False
                segments.append((audio_bytes, words, mark_times))

        tmp_path = f"{output_path}.{os.getpid()}-{uuid.uuid4().hex[:12]}.part"
        try:
            with open(tmp_path, "wb") as f:
                for audio_bytes, _words, _times in segments:
                    f.write(audio_bytes)
            os.replace(tmp_path, output_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        if not all_complete:
            logging.info(
                "Google Cloud TTS timepoints were incomplete or missing for "
                "'%s...'; using duration-based timing.",
                text[:50],
            )
            return []

        merged: list[tuple[str, float, float]] = []
        offset = 0.0
        for index, (audio_bytes, words, mark_times) in enumerate(segments):
            last_mark = mark_times[-1] if mark_times else None
            segment_span = await self._segment_duration(
                audio_bytes, output_path, index, last_mark
            )
            if segment_span is None:
                # Unmeasurable audio with no timed word: do not invent a seam.
                logging.info(
                    "Google Cloud TTS could not measure segment %d for "
                    "'%s...'; using duration-based timing.",
                    index,
                    text[:50],
                )
                return []
            for word_index, word in enumerate(words):
                # Marks are the *start* of each word.  The next mark closes
                # this one; the last word closes on the segment span, so
                # trailing silence is not attributed to the previous word.
                start = offset + mark_times[word_index]
                end = (
                    offset + mark_times[word_index + 1]
                    if word_index + 1 < len(words)
                    else offset + segment_span
                )
                if end < start:
                    end = start
                merged.append((word, start, end))
            offset += segment_span

        return merged

    @staticmethod
    async def _audio_duration(output_path: str) -> float | None:
        """Return the written file's duration via ffprobe, or ``None``.

        The measurement is what makes ``generate_audio_with_timing`` return a
        schedule whose ``total_duration`` matches the concatenated MP3, not a
        per-chunk estimate that drifts by the encoder pad at every seam.
        """
        try:
            from .. import audio as audio_module

            return await audio_module.get_audio_duration(output_path)
        except Exception:
            logging.debug(
                "Google Cloud TTS could not measure '%s'", output_path,
                exc_info=True,
            )
            return None

    async def _segment_duration(
        self,
        audio_bytes: bytes,
        output_path: str,
        index: int,
        last_mark: float | None,
    ) -> float | None:
        """Return a span for one MP3 segment so later chunks stay aligned.

        The preferred value is an ffprobe **measurement** of the partial file.
        A probe shorter than the chunk's last mark start is raised to that mark:
        an MP3 frame count can under-report by a frame or two, and starting the
        next chunk before the previous one stopped speaking would make two
        highlighted words overlap.  When ffprobe cannot read the partial file,
        the last mark plus a small encoder pad is a **derived bound**, not a
        measurement -- callers only use it as a timeline offset.  With no marks
        at all, ``None`` tells the caller to drop timings instead of guessing a
        seam.

        Each call writes to a process-, index- and UUID-qualified sibling, so
        concurrent generations for the same ``output_path`` cannot overwrite
        each other's probe file.
        """
        seg_path = (
            f"{output_path}.{os.getpid()}-{index}-"
            f"{uuid.uuid4().hex[:12]}.seg"
        )
        probed = None
        try:
            with open(seg_path, "wb") as f:
                f.write(audio_bytes)
            from .. import audio as audio_module

            probed = await audio_module.get_audio_duration(seg_path)
        except Exception:
            logging.debug(
                "Google Cloud TTS could not measure segment %d duration",
                index,
                exc_info=True,
            )
        finally:
            if os.path.exists(seg_path):
                try:
                    os.remove(seg_path)
                except OSError:
                    pass

        if probed and probed > 0:
            probe = float(probed)
            if last_mark is not None and probe < last_mark:
                logging.debug(
                    "Google Cloud TTS segment %d probe %.3fs is shorter than "
                    "its last mark start %.3fs; using the mark bound.",
                    index,
                    probe,
                    last_mark,
                )
                return float(last_mark)
            return probe
        if last_mark is not None:
            # Derived, not measured: the last timed word starts here, so it
            # cannot be earlier; the pad covers the word itself and the encoder.
            return float(last_mark) + _ENCODER_PAD_SECONDS
        return None

    @staticmethod
    def _decode_timepoints(data, words: list[str]) -> list[float] | None:
        """Extract one increasing start time per marked word, or ``None``.

        ``None`` means "discard this chunk's marks": missing/extra marks,
        duplicate names, non-numeric or non-finite times, negative offsets and
        non-increasing ordering all fail closed.  A partial list must never be
        aligned to the full word list -- that would shift every later word.

        Google's JSON uses proto3 conventions, so a ``timeSeconds`` of exactly
        ``0.0`` may be omitted.  A missing field is therefore read as the
        documented default ``0.0``, but a zero timestamp is only plausible for
        the first mark; a later mark at zero (explicit or defaulted) means no
        audio was generated between the marks, so the alignment is untrusted.
        Equal timestamps are rejected for the same reason, even though they are
        technically "monotonic": the API does not emit a mark whose word had no
        audio before it.
        """
        if not words:
            return []

        if not isinstance(data, dict):
            return None
        raw = data.get("timepoints")
        if not isinstance(raw, list):
            return None

        values: dict[int, float] = {}
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            name = entry.get("markName", entry.get("mark_name"))
            if not isinstance(name, str):
                continue
            match = _MARK_NAME_RE.fullmatch(name)
            if not match:
                continue
            index = int(match.group(1))
            if index >= len(words) or index in values:
                # A mark we never generated (or a duplicate) means Google's
                # alignment no longer matches our word list.  Discard the
                # whole chunk rather than guess which marks are real.
                return None
            if "timeSeconds" in entry:
                raw_seconds = entry["timeSeconds"]
            elif "time_seconds" in entry:
                raw_seconds = entry["time_seconds"]
            else:
                # proto3 JSON omits default-valued doubles; the API documents
                # this field as starting at zero.
                raw_seconds = 0.0
            if isinstance(raw_seconds, bool):
                # ``True`` is an int, but never a valid timestamp.
                continue
            try:
                seconds = float(raw_seconds)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(seconds) or seconds < 0:
                continue
            if seconds == 0.0 and index != 0:
                # Only the first word can legitimately start at time zero.
                return None
            values[index] = seconds

        if len(values) != len(words):
            return None

        times = [values[index] for index in range(len(words))]
        for previous, current in zip(times, times[1:]):
            if current <= previous:
                return None
        return times

    @classmethod
    def _build_ssml(cls, text: str) -> str:
        """Wrap *text* in ``<speak>`` and put a mark before every spoken word.

        Word selection is exactly the estimator's (whitespace-delimited tokens
        that contain a speakable character), so one mark exists per word the
        timing calculator will later map.  XML metacharacters are escaped;
        escaping is semantically transparent, so the spoken text is unchanged.
        """
        from ..content_parser import is_speakable_for_tts

        normalized = " ".join((text or "").split())
        if not normalized:
            return "<speak></speak>"

        pieces: list[str] = []
        mark_index = 0
        for token in normalized.split(" "):
            if is_speakable_for_tts(token):
                pieces.append(f'<mark name="w{mark_index}"/>')
                mark_index += 1
            pieces.append(_escape_xml(token))
        return "<speak>" + " ".join(pieces) + "</speak>"

    @classmethod
    def _chunk_ssml(
        cls, text: str, max_bytes: int = 5000
    ) -> list[tuple[str, list[str], bool]]:
        """Split text into chunks whose *SSML request* fits ``max_bytes``.

        Marks, XML escaping and the ``<speak>`` wrapper count toward Google's
        input limit, so measuring only the plain text (as the non-timepoint
        path does) could overflow the limit on a long chunk.  This walker packs
        whole words with their mark overhead, prefers the last sentence
        boundary in the window, and only hard-splits a single oversized token
        -- marking that chunk incomplete so its marks are discarded downstream.

        A sentence longer than ``MAX_SENTENCE_CHARS`` is cut by
        :meth:`_unit_spans`, and each piece after the first **must** start a
        new chunk: packing the pieces back together would reproduce the
        over-long sentence the API rejects.  Because a chunk is a request, the
        long-sentence limit applies to the chunk's own sentences, not to any
        larger passage.

        Returns ``(chunk_text, words, complete)`` with ``words`` in mark order.
        """
        from ..content_parser import is_speakable_for_tts

        tokens = (text or "").split()
        if not tokens:
            return []

        max_bytes = max(int(max_bytes), 1)
        base_bytes = len("<speak></speak>".encode("utf-8"))

        # Token indexes (exclusive) where a unit ends.  Every unit end is a
        # good cut; a unit flagged "starts new request" must begin at this
        # token index, so that index is a *required* cut.
        boundaries: set[int] = set()
        forced: set[int] = set()
        count = 0
        for unit_start, unit_end, starts_new in cls._unit_spans(text):
            if starts_new:
                forced.add(count)
            count += len(text[unit_start:unit_end].split())
            boundaries.add(count)

        chunks: list[tuple[str, list[str], bool]] = []

        index = 0
        while index < len(tokens):
            start = index
            size = base_bytes
            last_boundary: int | None = None

            while index < len(tokens):
                if index > start and index in forced:
                    break
                token = tokens[index]
                separator = 1 if index > start else 0
                speakable = is_speakable_for_tts(token)
                # A mark is rendered as ``<mark .../> token``, i.e. one extra
                # joining space per mark on top of the token separator.  That
                # byte must be budgeted or a full chunk can exceed Google's
                # byte limit by one byte per marked word.
                mark = (
                    len(f'<mark name="w{index - start}"/>'.encode("utf-8")) + 1
                    if speakable
                    else 0
                )
                addition = (
                    separator
                    + mark
                    + len(_escape_xml(token).encode("utf-8"))
                )
                if size + addition > max_bytes:
                    break
                size += addition
                index += 1
                if index in boundaries or _SENTENCE_END_RE.search(token):
                    last_boundary = index

            if index == start:
                # One token is larger than the budget even alone.  Split it by
                # UTF-8 bytes, mark the chunk incomplete (a word cannot span
                # two marks), and keep the remainder for the next chunk.
                token = tokens[index]
                overhead = base_bytes
                if is_speakable_for_tts(token):
                    # ``<mark .../> piece`` also spends one joining space.
                    overhead += len('<mark name="w0"/>'.encode("utf-8")) + 1
                budget = max(max_bytes - overhead, 1)
                fit = cls._fit_bytes(token, budget)
                piece = token[:fit]
                rest = token[fit:]
                chunks.append(
                    (piece, [piece] if is_speakable_for_tts(piece) else [], False)
                )
                if rest:
                    # The remainder keeps this slot, so token indexes (and the
                    # ``boundaries``/``forced`` sets) stay valid.
                    tokens[index] = rest
                    continue
                index += 1
                continue

            if (
                index < len(tokens)
                and last_boundary is not None
                and start < last_boundary < index
            ):
                index = last_boundary

            chunk_tokens = tokens[start:index]
            words = [token for token in chunk_tokens if is_speakable_for_tts(token)]
            chunks.append((" ".join(chunk_tokens), words, True))

        return chunks

    async def _request(self, text: str) -> bytes:
        """POST one plain-text chunk; retry transient failures."""
        audio_bytes, _data = await self._request_with(
            lambda: self._post_tts(text), text
        )
        return audio_bytes

    async def _request_timepoints(self, text: str) -> tuple[bytes, dict]:
        """POST one SSML-mark chunk; return its audio and response body."""
        return await self._request_with(
            lambda: self._post_timepoints(text), text
        )

    async def _request_with_long_sentence_split(self, item, request, splitter):
        """Run ``request(item)``, halving any chunk the API calls too long.

        Google rejects a body containing an over-long *sentence* with HTTP 400
        even when our own chunking thought the input was acceptable (an
        undocumented or tighter server-side limit, or a language whose sentence
        boundaries we cannot see).  Such a chunk is split at a clause/word
        boundary and the **pieces** are requested instead; the failing text is
        never sent again unchanged, so a rejection cannot turn into a retry
        loop or a duplicate billed request.

        ``splitter`` returns two or more strictly shorter items, or ``None``
        when no boundary exists.  Splitting is depth-first and in order, capped
        at ``MAX_SENTENCE_SPLIT_DEPTH`` levels, so one failing chunk produces at
        most ``2 ** MAX_SENTENCE_SPLIT_DEPTH`` requests and the original 400 is
        re-raised when the budget or the boundaries run out.

        Returns ``[(item, response), ...]`` in the original content order.
        """
        results: list[tuple[object, tuple[bytes, dict]]] = []
        queue: deque[tuple[object, int]] = deque([(item, 0)])

        while queue:
            current, depth = queue.popleft()
            try:
                results.append((current, await request(current)))
            except GoogleCloudAPIError as exc:
                if not self._is_long_sentence_error(exc):
                    raise
                pieces = (
                    splitter(current)
                    if depth < MAX_SENTENCE_SPLIT_DEPTH
                    else None
                )
                if not pieces or len(pieces) < 2:
                    logging.error(
                        "Google Cloud TTS reports a sentence that is too long "
                        "but the chunk cannot be split further (depth %d): %s",
                        depth,
                        exc,
                    )
                    raise
                logging.info(
                    "Google Cloud TTS rejected a chunk as containing a "
                    "sentence that is too long (depth %d); retrying it as %d "
                    "smaller requests.",
                    depth,
                    len(pieces),
                )
                # ``extendleft`` with the reversed pieces makes the queue pop
                # them in their original order, ahead of any later chunk.
                queue.extendleft(
                    (piece, depth + 1) for piece in reversed(pieces)
                )

        return results

    @classmethod
    def _split_ssml_chunk(cls, chunk):
        """Split one ``(text, words, complete)`` SSML chunk into smaller ones.

        Returns ``None`` when no boundary exists.  Words are recomputed from
        each piece with the same predicate :meth:`_build_ssml` uses, so the
        marks of the pieces line up one-for-one with the words that will be
        spoken, and concatenating the pieces in order reproduces the original
        word sequence.  An already-incomplete chunk stays incomplete: its
        marks are discarded downstream either way.
        """
        from ..content_parser import is_speakable_for_tts

        text, _words, complete = chunk
        pieces = cls._split_text_once(text)
        if not pieces:
            return None
        return [
            (
                piece,
                [token for token in piece.split() if is_speakable_for_tts(token)],
                complete,
            )
            for piece in pieces
        ]

    @staticmethod
    def _is_long_sentence_error(exc: BaseException) -> bool:
        """Return True only for Google's "sentences that are too long" 400.

        The status is required to be 400 (or absent on a locally built error),
        so an unrelated bad-input 400 -- an invalid voice, malformed SSML, a
        bad key -- is never answered by slicing the text and billing more
        requests.
        """
        status = getattr(exc, "status_code", None)
        if status is not None and status != 400:
            return False
        return bool(_LONG_SENTENCE_ERROR_RE.search(str(exc)))

    async def _request_with(self, post_factory, text: str) -> tuple[bytes, dict]:
        """Run one request under the semaphore + retry loop.

        ``post_factory`` builds a fresh coroutine per attempt (a coroutine
        object cannot be awaited twice, and this must not silently replay the
        plain-text request when the timepoint request is the one retrying).
        """
        from ..config import (
            GOOGLE_TTS_TIMEOUT,
            GOOGLE_TTS_MAX_RETRIES,
            GOOGLE_TTS_RETRY_BASE_DELAY,
        )

        last_exception: BaseException | None = None

        for attempt in range(GOOGLE_TTS_MAX_RETRIES + 1):
            try:
                async with self._semaphore:
                    resp = await asyncio.wait_for(
                        post_factory(),
                        timeout=GOOGLE_TTS_TIMEOUT,
                    )
                audio_bytes, data = self._parse_synthesis_response(resp, text)

                if attempt > 0:
                    logging.info(
                        "Google Cloud TTS recovered after %d retries for '%s...'",
                        attempt,
                        text[:50],
                    )
                return audio_bytes, data

            except asyncio.TimeoutError:
                last_exception = asyncio.TimeoutError(
                    f"Google Cloud TTS timed out after {GOOGLE_TTS_TIMEOUT}s "
                    f"for text: '{text[:50]}...'"
                )
            except Exception as e:
                last_exception = e

            # --- Should we retry? -----------------------------------------
            if not self._should_retry(last_exception):
                logging.error(
                    "Google Cloud TTS non-retryable error (attempt %d/%d) "
                    "for '%s...': %s",
                    attempt + 1,
                    GOOGLE_TTS_MAX_RETRIES + 1,
                    text[:50],
                    last_exception,
                    exc_info=True,
                )
                raise last_exception

            # --- Exhausted retries? ---------------------------------------
            if attempt >= GOOGLE_TTS_MAX_RETRIES:
                logging.error(
                    "Google Cloud TTS exhausted %d retries for '%s...': %s",
                    GOOGLE_TTS_MAX_RETRIES + 1,
                    text[:50],
                    last_exception,
                    exc_info=True,
                )
                raise last_exception

            # --- Backoff and retry ----------------------------------------
            delay = GOOGLE_TTS_RETRY_BASE_DELAY * (2 ** attempt)
            jitter = delay * 0.25 * (2 * random.random() - 1)  # ±25%
            wait_time = max(0.1, delay + jitter)

            # Honour the server's Retry-After when it is longer.
            retry_after = getattr(last_exception, "retry_after", None)
            if retry_after:
                wait_time = max(wait_time, float(retry_after))

            logging.warning(
                "Google Cloud TTS retry %d/%d in %.1fs for '%s...': %s",
                attempt + 1,
                GOOGLE_TTS_MAX_RETRIES,
                wait_time,
                text[:50],
                type(last_exception).__name__,
            )
            await asyncio.sleep(wait_time)
            # ``post_factory`` is called again at the top of the loop, so each
            # attempt gets a fresh coroutine (and the timepoint path cannot
            # silently replay a plain-text request).

    async def _post_tts(self, text: str):
        """Send one plain-text synthesis request (API key in the query)."""
        payload = {
            "input": {"text": text},
            "voice": {
                # Resolved from the voice selected now, not the one that
                # existed at construction: the reader rebuilds the request
                # after a voice change and Google requires the two to agree.
                "languageCode": self._current_language_code(),
                "name": self.voice,
            },
            "audioConfig": {"audioEncoding": "MP3"},
        }
        return await self.client.post(
            self._endpoint,
            json=payload,
            params={"key": self._api_key},
        )

    async def _post_timepoints(self, text: str):
        """Send one SSML mark request to the beta route.

        The body asks for ``SSML_MARK`` timepoints on ``v1beta1`` because the
        stable ``v1`` route has no such field.  Marks are generated from the
        same text that is spoken, so the returned names line up one-for-one
        with the estimator's word list.
        """
        payload = {
            "input": {"ssml": self._build_ssml(text)},
            "voice": {
                "languageCode": self._current_language_code(),
                "name": self.voice,
            },
            "audioConfig": {"audioEncoding": "MP3"},
            "enableTimePointing": ["SSML_MARK"],
        }
        return await self.client.post(
            self._timepoints_endpoint,
            json=payload,
            params={"key": self._api_key},
        )

    def _parse_synthesis_response(self, resp, text: str) -> tuple[bytes, dict]:
        """Decode one response into ``(mp3_bytes, json_body)``.

        The body is returned alongside the audio so the timepoint path can read
        ``timepoints`` from the **same** response that produced the MP3 -- no
        second request and no chance of the two disagreeing.
        """
        if resp.status_code != 200:
            raise GoogleCloudAPIError(
                self._error_message(resp),
                status_code=resp.status_code,
                retry_after=self._retry_after(resp),
            )

        try:
            data = resp.json()
        except Exception as e:
            raise GoogleCloudAPIError(
                f"Google Cloud TTS returned invalid JSON for text: "
                f"'{text[:50]}...'",
                status_code=200,
            ) from e

        if not isinstance(data, dict):
            data = {}
        audio_b64 = data.get("audioContent")
        if not audio_b64:
            raise GoogleCloudAPIError(
                "Google Cloud TTS response contained no audioContent.",
                status_code=200,
            )

        try:
            audio_bytes = base64.b64decode(audio_b64)
        except Exception as e:
            raise GoogleCloudAPIError(
                "Google Cloud TTS response contained undecodable audioContent.",
                status_code=200,
            ) from e

        if not audio_bytes:
            raise GoogleCloudAPIError(
                "Google Cloud TTS returned empty audioContent.",
                status_code=200,
            )
        return audio_bytes, data

    def _parse_response(self, resp, text: str) -> bytes:
        """Decode one response into MP3 bytes (compatibility wrapper)."""
        audio_bytes, _data = self._parse_synthesis_response(resp, text)
        return audio_bytes

    @staticmethod
    def _retry_after(resp) -> float | None:
        """Parse a ``Retry-After`` header into seconds, if present."""
        raw = resp.headers.get("retry-after")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _error_message(resp) -> str:
        """Extract a readable message from a Google API error response."""
        try:
            data = resp.json()
        except Exception:
            return f"Google Cloud TTS request failed: HTTP {resp.status_code}"

        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            message = error.get("message") or error.get("status")
        else:
            message = error
        if not message:
            message = getattr(resp, "text", "")[:200]
        return (
            f"Google Cloud TTS request failed: HTTP {resp.status_code} "
            f"{message if message else ''}"
        ).rstrip()

    # ── Text chunking ──────────────────────────────────────────────────────

    @staticmethod
    def _max_sentence_chars() -> int:
        """Return the per-sentence character ceiling for one request.

        Read at call time (not import time) so ``--`` or environment changes in
        a long-lived process, and tests, take effect immediately.  Values that
        are not positive integers are ignored; the useful range is clamped so a
        typo cannot make every word its own request or disable the guard.
        """
        raw = (os.environ.get(SENTENCE_CHARS_ENV) or "").strip()
        if raw:
            try:
                value = int(raw)
            except ValueError:
                value = 0
            if value > 0:
                return max(min(value, 5000), 40)
        return MAX_SENTENCE_CHARS

    @staticmethod
    def _strip_span(text: str, start: int, end: int) -> tuple[int, int] | None:
        """Return ``(start, end)`` without surrounding whitespace, or ``None``."""
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            return None
        return start, end

    @classmethod
    def _sentence_spans(cls, text: str) -> list[tuple[int, int]]:
        """Return ``(start, end)`` spans, one per sentence, without whitespace.

        A terminator only ends a sentence when whitespace follows it (so
        ``3.14``, ``U.S.A.`` and ``von.Neumann`` are not split) -- except for
        CJK terminators, which are not followed by spaces.  Closing quotes and
        brackets belong to the sentence that precedes them.  Text after the
        last terminator is a span of its own.
        """
        spans: list[tuple[int, int]] = []
        start = 0
        for match in _SENTENCE_TERMINATOR_RE.finditer(text):
            end = match.end()
            if end < len(text):
                terminator = match.group(1)[-1]
                if (
                    not text[end].isspace()
                    and terminator not in _CJK_SENTENCE_TERMINATORS
                ):
                    continue
            span = cls._strip_span(text, start, end)
            if span:
                spans.append(span)
            start = end

        tail = cls._strip_span(text, start, len(text))
        if tail:
            spans.append(tail)
        return spans

    @classmethod
    def _best_clause_cut(cls, window: str) -> int | None:
        """Return the best place to end a piece inside ``window``, or ``None``.

        Prosody first: the last strong clause boundary (``;``, ``:``, a dash)
        that leaves at least ``MIN_SENTENCE_CHARS`` behind, then the last comma,
        then the last whitespace run.  If no boundary is far enough into the
        window, the furthest boundary of any kind is used; if the window has no
        boundary at all (one giant token) ``None`` is returned and the caller
        keeps the text whole for the byte-based splitter to handle.
        """
        tiers = (
            [match.end() for match in _STRONG_CLAUSE_RE.finditer(window)],
            [match.end() for match in _COMMA_CLAUSE_RE.finditer(window)],
            [match.end() for match in re.finditer(r"\s+", window)],
        )
        for tier in tiers:
            usable = [pos for pos in tier if pos >= MIN_SENTENCE_CHARS]
            if usable:
                return usable[-1]
        for tier in tiers:
            if tier:
                return tier[-1]
        return None

    @classmethod
    def _split_long_span(
        cls, text: str, start: int, end: int, max_chars: int
    ) -> list[tuple[int, int]]:
        """Cut one over-long sentence span at clause/word boundaries.

        The original characters are only ever sliced, never rewritten or
        reordered; the whitespace at a seam is dropped, which is not spoken.
        A window with no boundary is left whole (no mid-word cut) so the
        byte-based chunker decides, exactly as before this guard existed.
        """
        spans: list[tuple[int, int]] = []
        while end - start > max_chars:
            window = text[start:start + max_chars]
            cut = cls._best_clause_cut(window)
            if cut is None:
                break
            piece_end = start + cut
            while piece_end > start and text[piece_end - 1].isspace():
                piece_end -= 1
            if piece_end <= start:
                break
            spans.append((start, piece_end))
            start = piece_end
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            spans.append((start, end))
        return spans

    @classmethod
    def _unit_spans(
        cls, text: str, max_chars: int | None = None
    ) -> list[tuple[int, int, bool]]:
        """Return ``(start, end, starts_new_request)`` units for ``text``.

        A unit is a sentence, except that a sentence longer than ``max_chars``
        is cut into several units and every unit after the first is flagged
        ``starts_new_request``: re-packing pieces of one sentence back into a
        single body would hand Google the same over-long sentence again, so
        the flag is a hard request boundary, not just a preferred cut point.

        Very short sentences (``Dr.``, ``e.g.``) are merged with the following
        sentence while the result still fits, so an abbreviation does not
        become a cut point by itself.
        """
        max_chars = max(int(max_chars or cls._max_sentence_chars()), 1)
        spans = cls._sentence_spans(text)
        if not spans:
            return []

        merged: list[list[int]] = []
        for start, end in spans:
            if merged and merged[-1][1] - merged[-1][0] < MIN_SENTENCE_CHARS:
                if end - merged[-1][0] <= max_chars:
                    merged[-1][1] = end
                    continue
            merged.append([start, end])

        units: list[tuple[int, int, bool]] = []
        for start, end in merged:
            pieces = cls._split_long_span(text, start, end, max_chars)
            for index, (piece_start, piece_end) in enumerate(pieces):
                units.append((piece_start, piece_end, index > 0))
        return units

    @classmethod
    def _split_text_once(cls, text: str) -> list[str] | None:
        """Split ``text`` into two smaller pieces, or return ``None``.

        Used when the API itself rejects a chunk as containing an over-long
        sentence.  The cut is chosen as close to the midpoint as possible
        within the strongest available pause (clause punctuation, then comma,
        then whitespace), so repeated halving converges quickly and keeps
        prosody acceptable.  ``None`` means there is no boundary left: the
        chunk is a single word and no amount of retrying can shorten it.
        """
        normalized = " ".join((text or "").split())
        if len(normalized.split()) < 2:
            return None

        midpoint = len(normalized) // 2
        tiers = (
            [match.end() for match in _STRONG_CLAUSE_RE.finditer(normalized)],
            [match.end() for match in _COMMA_CLAUSE_RE.finditer(normalized)],
            [match.end() for match in re.finditer(r"\s+", normalized)],
        )
        for tier in tiers:
            usable = [
                pos
                for pos in tier
                if 0 < pos < len(normalized)
                and normalized[:pos].strip()
                and normalized[pos:].strip()
            ]
            if not usable:
                continue
            cut = min(usable, key=lambda pos: abs(pos - midpoint))
            left, right = normalized[:cut].strip(), normalized[cut:].strip()
            if (
                left
                and right
                and len(left) < len(normalized)
                and len(right) < len(normalized)
            ):
                return [left, right]
        return None

    @staticmethod
    def _fit_bytes(text: str, max_bytes: int) -> int:
        """Return the largest ``k`` so ``text[:k]`` fits in ``max_bytes`` UTF-8.

        Always returns at least 1 (and never more than ``len(text)``), so a
        single over-long character still advances the chunker.
        """
        total = 0
        for index, char in enumerate(text):
            total += len(char.encode("utf-8"))
            if total > max_bytes:
                return max(index, 1)
        return len(text)

    @classmethod
    def _preferred_cut(
        cls, window: str, forced: set[int], start: int
    ) -> int | None:
        """Return the best cut inside ``window`` (relative to ``start``).

        A forced long-sentence seam wins over a sentence end: both bound the
        sentences Google sees, but the seam is the one our scanner produced
        when the sentence had no terminal punctuation to cut at.  A sentence
        end (``. ``, ``! ``, ``? ``, ``。”``) wins over whitespace, preserving
        the previous behaviour for ordinary prose.
        """
        local = [
            boundary - start
            for boundary in forced
            if start < boundary <= start + len(window)
        ]
        if local:
            return max(local)

        sentence_ends = list(_SENTENCE_CUT_RE.finditer(window))
        if sentence_ends:
            return sentence_ends[-1].end()

        whitespace = list(re.finditer(r"\s", window))
        if whitespace:
            return whitespace[-1].end()
        return None

    @classmethod
    def _chunk_text(cls, text: str, max_bytes: int = 5000) -> list[str]:
        """Split ``text`` into request-sized pieces.

        Two independent limits apply.  The endpoint counts **bytes**, not
        characters, so a CJK or accented passage must be measured after
        encoding; and Google also rejects a body whose individual *sentences*
        are too long, so a sentence longer than ``MAX_SENTENCE_CHARS`` is cut
        into its own pieces even when the whole body fits in one request.

        Cuts prefer a forced long-sentence seam, then a sentence boundary
        (``.``, ``!``, ``?``), then any whitespace, and only hard-split when a
        single token exceeds the budget.  Concatenating the returned chunks
        reproduces ``text`` except for the whitespace dropped at each cut (as
        in the Speechify provider).
        """
        if not text:
            return []
        max_bytes = max(int(max_bytes), 1)

        forced = {
            start
            for start, _end, starts_new in cls._unit_spans(text)
            if starts_new
        }
        if not forced and len(text.encode("utf-8")) <= max_bytes:
            return [text]

        chunks: list[str] = []
        pos = 0
        length = len(text)
        while pos < length:
            if chunks:
                # Whitespace at a seam is not spoken; drop it like the cut it
                # belongs to instead of starting a chunk with a space.
                while pos < length and text[pos].isspace():
                    pos += 1
                if pos >= length:
                    break

            next_forced = min(
                (boundary for boundary in forced if boundary > pos),
                default=None,
            )
            fits = len(text[pos:].encode("utf-8")) <= max_bytes
            if fits and next_forced is None:
                chunks.append(text[pos:])
                break

            fit = cls._fit_bytes(text[pos:], max_bytes)
            if fits:
                # The tail fits, but a long-sentence seam must still start a
                # fresh request or Google sees one over-long sentence again.
                cut = next_forced - pos
            else:
                cut = cls._preferred_cut(text[pos:pos + fit], forced, pos)
                if not cut:
                    cut = fit

            chunks.append(text[pos:pos + cut])
            pos += cut

        return chunks

    # ── Retry heuristic ────────────────────────────────────────────────────

    @staticmethod
    def _should_retry(exc: BaseException) -> bool:
        """Return True if ``exc`` is a transient failure worth retrying.

        Retries on: our own ``asyncio.TimeoutError``, httpx transport faults
        (matched by type *and* by class name, so duck-typed stand-ins work
        without httpx), connection/SSL errors, HTTP 429 (quota / rate limit)
        and 5xx.  Other 4xx (400 bad input, 401 invalid key, 403 permission or
        billing) are terminal.
        """
        exc_name = type(exc).__name__

        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            return True

        if exc_name in _RETRYABLE_TRANSPORT_NAMES:
            return True

        if isinstance(exc, (ConnectionError, BrokenPipeError)):
            return True

        try:
            from ssl import SSLError

            if isinstance(exc, SSLError):
                return True
        except ImportError:
            pass

        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            if status == 429 or (500 <= status < 600):
                return True
            if 400 <= status < 500:
                return False

        return False

    # ── Warm-up ────────────────────────────────────────────────────────────

    async def warm_up(self):
        """Warm up the model with a short request to reduce first-call latency."""
        if not self.initialized:
            return

        self.console.print(
            "[bold cyan]Warming up the Google Cloud TTS model...[/bold cyan]"
        )
        warmup_file = os.path.join(
            config.AUDIO_DATA_DIR, f".warmup_googlecloud.{self.output_format}"
        )
        try:
            await self.generate_audio("Ready.", warmup_file)
            self.console.print("[green]Google Cloud TTS model is ready.[/green]")
        except Exception as e:
            self.console.print(
                "[bold yellow]Warning: Google Cloud TTS model warm-up failed."
                "[/bold yellow]"
            )
            self.console.print(
                f"[yellow]This may indicate an API issue or invalid voice name: "
                f"{self.voice}[/yellow]"
            )
            logging.warning(
                "Google Cloud TTS model warm-up failed: %s", e, exc_info=True
            )
        finally:
            if os.path.exists(warmup_file):
                try:
                    os.remove(warmup_file)
                except OSError:
                    pass
