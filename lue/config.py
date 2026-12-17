"""Configuration settings for the Lue eBook reader."""

import logging
import math
import os
from platformdirs import user_data_dir, user_cache_dir


def _env_int(name, default):
    """Read an integer environment override, falling back on any bad value.

    ``int()`` raises on a typo, and config is imported during startup, so an
    unguarded parse would turn a bad environment variable into a fatal error
    before the reader can even print a warning.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        logging.getLogger(__name__).warning(
            "Invalid %s=%r; falling back to %s.", name, raw, default
        )
        return default


def _env_float(name, default):
    """Read a finite float environment override, falling back on a bad value.

    ``float()`` accepts ``nan``/``inf``; those pass a simple ``> 0`` check but
    poison comparisons and clamps, so they are treated as invalid too.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value):
        logging.getLogger(__name__).warning(
            "Invalid %s=%r; falling back to %s.", name, raw, default
        )
        return default
    return value


def _env_bool(name, default=False):
    """Read a boolean environment override.

    Only the usual truthy spellings turn a flag on; everything else keeps the
    default, so an unset or misspelled variable never flips a flag away from
    its documented default.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")

# Default TTS model
DEFAULT_TTS_MODEL = "edge"

# Default voices for TTS models
TTS_VOICES = {
    "edge": "en-US-JennyNeural",
    "kokoro": "af_heart",
    "openai": "alloy",
    "nanogpt": "Rex",
    "speechify": "wren",
    "gtts": "en",  # free Google Translate TTS: default language code
    # CapCut's built-in streaming voice. Matches the SDK's fallback resource
    # (7102355709945188865), so it works even when Voice.json is unavailable.
    "capcut": "BV074_streaming",
    # Google Cloud TTS: a Chirp 3 HD voice; the locale is derived from the
    # name (``en-US``).  The provider module is ``tts/google_cloud_tts.py``,
    # so discovery also exposes it on the CLI as ``--tts google_cloud``.
    # Helperbird TTS (legacy MultiTTS-compatible proxy): an Edge voice name.
    "helperbird": "en-US-AriaNeural",
    "googlecloud": "en-US-Chirp3-HD-Aoede",
}

# Language codes for TTS models that require them
TTS_LANGUAGE_CODES = {
    "kokoro": "a",  # a=English, e=Spanish, j=Japanese, etc.
    "gtts": "en",  # fallback alias for TTS_VOICES["gtts"]
}

# TTS model-specific seconds of overlap between sentences.
# DEPRECATED (spec-v3 §9.1): crossfade/overlap was removed in favour of a gapless
# persistent sink. The mapping is kept as an empty dict for config compatibility
# only; its values are ignored and `get_overlap_seconds()` now returns ``None``.
TTS_OVERLAP_SECONDS = {}

# ── Free TTS providers (no API key required) ───────────────────────────────

# gTTS (Google Translate TTS).


def _resolve_gtts_lang(env_lang: str, voices: dict, codes: dict) -> str:
    """Resolve the default gTTS language code.

    Precedence: ``LUE_GTTS_LANG``, then ``TTS_VOICES["gtts"]`` (the knob
    documented in VOICES.md), then ``TTS_LANGUAGE_CODES["gtts"]`` (fallback
    alias).  ``--lang``/``--voice`` are applied later by the provider and take
    priority over everything resolved here.
    """
    return (
        (env_lang or "").strip()
        or voices.get("gtts")
        or codes.get("gtts")
        or "en"
    )


GTTS_LANG = _resolve_gtts_lang(
    os.environ.get("LUE_GTTS_LANG", ""), TTS_VOICES, TTS_LANGUAGE_CODES
)
# Endpoint top-level domain: "com" is Google's default, regional variants
# ("co.uk", "co.in", "de") change the accent.  Normalised here, validated by
# the provider at startup because a typo would otherwise fail on every
# sentence (see gtts_tts.py).
GTTS_TLD = (os.environ.get("LUE_GTTS_TLD", "com") or "").strip().lower() or "com"
GTTS_SLOW = os.environ.get("LUE_GTTS_SLOW", "false").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Per-request timeout (seconds) for the blocking gTTS network call.  gTTS
# splits text into ~100-character chunks and fetches each one separately, so
# the provider derives its overall budget from this value (one timeout per
# chunk plus a small margin).  The call runs in a worker thread, so a hung
# request is abandoned instead of stalling the audio producer; the pipeline's
# error path then takes over.
_gtts_timeout_raw = float(os.environ.get("LUE_GTTS_TIMEOUT", "30"))
GTTS_TIMEOUT = max(_gtts_timeout_raw, 5.0) if _gtts_timeout_raw > 0 else 30.0

# OpenAI TTS retry settings
# Per-request generation timeout (seconds). Requests that exceed this
# are cancelled and retried if retries remain.
_tts_timeout_raw = float(os.environ.get("LUE_OPENAI_TTS_TIMEOUT", "30"))
OPENAI_TTS_TIMEOUT = max(_tts_timeout_raw, 5.0) if _tts_timeout_raw > 0 else 30.0

# Maximum retry attempts for transient failures (timeouts, connection
# errors, server errors, rate limits).
_tts_retries_raw = int(os.environ.get("LUE_OPENAI_TTS_MAX_RETRIES", "3"))
OPENAI_TTS_MAX_RETRIES = max(min(_tts_retries_raw, 10), 0) if _tts_retries_raw >= 0 else 3

# Base delay in seconds for exponential backoff.  Attempt n waits
# base * 2**(n-1) seconds before retrying.
_tts_retry_delay_raw = float(os.environ.get("LUE_OPENAI_TTS_RETRY_BASE_DELAY", "1.0"))
OPENAI_TTS_RETRY_BASE_DELAY = max(_tts_retry_delay_raw, 0.1) if _tts_retry_delay_raw > 0 else 1.0

# ── CapCut TTS (K07VN/capcut-tts-api) ──────────────────────────────────────

# Per-request wall-clock timeout (seconds). The task creation + polling +
# download must finish within this window, otherwise the request is retried
# if retries remain. Defaults to 2 minutes, with a 30 second floor.
_capcut_timeout_raw = float(os.environ.get("LUE_CAPCUT_TTS_TIMEOUT", "120"))
CAPCUT_TTS_TIMEOUT = max(_capcut_timeout_raw, 30.0) if _capcut_timeout_raw > 0 else 120.0

# Maximum retry attempts for transient failures (network errors, task
# failures, rate limits).
_capcut_retries_raw = int(os.environ.get("LUE_CAPCUT_TTS_MAX_RETRIES", "2"))
CAPCUT_TTS_MAX_RETRIES = max(min(_capcut_retries_raw, 10), 0) if _capcut_retries_raw >= 0 else 2

# Base delay in seconds for exponential backoff. Attempt n waits
# base * 2**(n-1) seconds before retrying.
_capcut_retry_delay_raw = float(os.environ.get("LUE_CAPCUT_TTS_RETRY_BASE_DELAY", "2.0"))
CAPCUT_TTS_RETRY_BASE_DELAY = max(_capcut_retry_delay_raw, 0.5) if _capcut_retry_delay_raw > 0 else 2.0

# Speaking rate passed through to CapCut as a string (e.g. "1.0", "1.2").
# Parsed as a float and clamped to the range CapCut accepts (0.5-2.0).  An
# unparseable or non-finite value ("nan", "inf") falls back to 1.0: float()
# accepts those, and they would otherwise poison the clamp below (nan compares
# false against every bound, so it would survive as "nan").
try:
    _capcut_rate_raw = float(os.environ.get("LUE_CAPCUT_TTS_RATE", "1.0"))
except (TypeError, ValueError):
    _capcut_rate_raw = float("nan")

if not math.isfinite(_capcut_rate_raw):
    logging.getLogger(__name__).warning(
        "Invalid LUE_CAPCUT_TTS_RATE=%r; falling back to 1.0.",
        os.environ.get("LUE_CAPCUT_TTS_RATE"),
    )
    _capcut_rate_raw = 1.0
CAPCUT_TTS_RATE = str(min(max(_capcut_rate_raw, 0.5), 2.0))

# Optional CapCut resource id override. ``None`` lets the SDK use its default.
CAPCUT_RESOURCE_ID = os.environ.get("LUE_CAPCUT_RESOURCE_ID") or None

# Whether to synthesize a throwaway sentence on warm-up to prime the session.
CAPCUT_TTS_WARMUP = os.environ.get("LUE_CAPCUT_TTS_WARMUP", "false").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Audio processing settings
AUDIO_DATA_DIR = user_cache_dir("lue")
os.makedirs(AUDIO_DATA_DIR, exist_ok=True)
# Legacy per-file buffers (only used on the ``--legacy-audio`` path).
AUDIO_BUFFERS = [os.path.join(AUDIO_DATA_DIR, f"buffer_{i}") for i in range(6)]
MAX_QUEUE_SIZE = 12  # legacy player queue bound (items)

# ── Persistent sink (spec-v3 §11) ──────────────────────────────────────────
AUDIO_SINK_RATE = 48000
AUDIO_SINK_CHANNELS = 2
AUDIO_SINK_SAMPLE_FMT = "s16le"
BYTES_PER_SEC = AUDIO_SINK_RATE * 2 * AUDIO_SINK_CHANNELS  # 192000
SINK_PRIME_MS = 150  # buffering watermark ONLY; no sleep (§4.5)
SINK_DEVICE_LATENCY_MS = 100
# Defensive parse: a malformed LUE_SINK_LEAD_MS must not break import.
try:
    SINK_LEAD_MS = int(os.environ.get("LUE_SINK_LEAD_MS", "250"))
except (TypeError, ValueError):
    logging.getLogger(__name__).warning(
        "Invalid LUE_SINK_LEAD_MS=%r; falling back to 250.",
        os.environ.get("LUE_SINK_LEAD_MS"),
    )
    SINK_LEAD_MS = 250
SINK_LEAD_MS = max(SINK_LEAD_MS, 0)
SINK_LEAD = SINK_LEAD_MS / 1000.0
SINK_WRITE_TIMEOUT_S = 5.0
SINK_TERM_TIMEOUT_S = 0.5
SINK_KILL_TIMEOUT_S = 0.2
SINK_EOF_TIMEOUT_S = 3.0
SINK_STARTUP_GRACE_S = 0.1  # health-check delay after ffplay spawn (§3.1)
# Restart budget (§5.7): a sink that dies before EOF is restarted, but a
# permanent ffmpeg/device fault must not loop kill→restart forever — every
# generation re-runs TTS.  Give up after N restarts inside the window and fail
# open to the legacy per-file pipeline; back off exponentially in between.
SINK_RESTART_MAX = 3
SINK_RESTART_WINDOW_S = 60.0
SINK_RESTART_BACKOFF_S = 0.25
SINK_RESTART_BACKOFF_MAX_S = 5.0
WRITER_CHUNK_MS = 20  # 3840 B/chunk
PCM_RING_MAX_MS = 2000  # 384000 B
PCM_LOW_WATER_MS = 300
UNDERRUN_PAD_MS = 100
MAX_UNDERRUN_PAD_MS = 2000
MAX_QUEUED_SENTENCES = 8
DECODE_FAIL_SILENCE_MS = 500
DECODE_TERM_TIMEOUT_S = 0.3
TASK_CANCEL_TIMEOUT_S = 1.0

# ── Speed (spec-v3 §6.3) ───────────────────────────────────────────────────
SPEED_MIN = 0.5
SPEED_MAX = 4.0
SPEED_STEP = 0.1
DEFAULT_SPEED = 1.0

# ── Sentences / overlap (P1-1) ─────────────────────────────────────────────
SENTENCE_GAP_SECONDS = 0.0
OVERLAP_SECONDS = 0.0  # DEPRECATED alias; kept for config compat

# ── Temp lifecycle (P1-4) ──────────────────────────────────────────────────
AUDIO_TMP_ROOT = user_cache_dir("lue")
AUDIO_TMP_MAX_AGE_S = 3600

# ── Migration flag (P1-5) ──────────────────────────────────────────────────
USE_PERSISTENT_SINK = os.environ.get("LUE_PERSISTENT_SINK", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

# ── Optional conservative silence trimming (P1-4 / §7.3) ───────────────────
# Trailing-only and suffix-preserving: leading silence and internal pauses are
# part of the source/output time map (word highlighting and resume offsets), so
# they must never be removed.  See lue/audio_sink.py for the invariant guard.
#
# User-visible trade-off: the suffix-only trim runs ``areverse``, and areverse
# cannot emit anything until it has read the whole input.  Each sentence clip
# is therefore fully buffered by ffmpeg before its first sample reaches the
# sink.  Enabling this adds first-audio latency and can introduce gaps between
# sentences (decode/trim is no longer streamed); leave it off when gapless,
# lowest-latency playback matters more than removing a long silent tail.
TRIM_SILENCE = False

# Pre-buffering settings (controls when playback starts)
# Playback begins once either threshold is reached
PREBUFFER_MIN_ITEMS = 4       # Minimum sentences to pre-generate
PREBUFFER_MIN_SECONDS = 10.0  # Minimum seconds of audio to pre-generate

# TTS cache settings
TTS_CACHE_ENABLED = True  # When False, skip all cache operations
TTS_CACHE_DIR = os.path.join(AUDIO_DATA_DIR, "tts_cache")
os.makedirs(TTS_CACHE_DIR, exist_ok=True)
TTS_CACHE_MAX_SIZE_MB = 100
TTS_CACHE_MAX_SIZE_BYTES = TTS_CACHE_MAX_SIZE_MB * 1024 * 1024

# Lookahead pre-fetch buffer settings
_log = logging.getLogger(__name__)
_la_raw = int(os.environ.get("LUE_LOOKAHEAD_SENTENCES", "30"))
if _la_raw < 5:
    _log.warning("LUE_LOOKAHEAD_SENTENCES=%d clamped to lower bound 5", _la_raw)
    _la_raw = 5
elif _la_raw > 100:
    _log.warning("LUE_LOOKAHEAD_SENTENCES=%d clamped to upper bound 100", _la_raw)
    _la_raw = 100
LOOKAHEAD_SENTENCES = _la_raw
LOOKAHEAD_MAX_ERRORS = int(os.environ.get("LUE_LOOKAHEAD_MAX_ERRORS", "5"))
LOOKAHEAD_TEMP_DIR = os.path.join(AUDIO_DATA_DIR, "lookahead")
os.makedirs(LOOKAHEAD_TEMP_DIR, exist_ok=True)

# Clean up stale lookahead temp files from previous sessions on startup
for stale_file in os.listdir(LOOKAHEAD_TEMP_DIR):
    if stale_file.startswith("la_") and (stale_file.endswith(".mp3") or stale_file.endswith(".wav")):
        try:
            os.remove(os.path.join(LOOKAHEAD_TEMP_DIR, stale_file))
        except OSError:
            pass

# ═══════════════════════════════════════════════════════════════════════════
# TTS Pipeline Configuration
# ═══════════════════════════════════════════════════════════════════════════
# These settings control the audio generation and playback pipeline.
# See LOOKAHEAD_TEMP_DIR for session temp files.

_tts_parallel_raw = os.environ.get("LUE_TTS_PARALLEL_ENABLED", "True")
TTS_PARALLEL_ENABLED = _tts_parallel_raw.lower() not in ("0", "false", "no")

_tts_max_raw = int(os.environ.get("LUE_TTS_MAX_CONCURRENT", "3"))
if _tts_max_raw < 1:
    _log.warning("LUE_TTS_MAX_CONCURRENT=%d clamped to lower bound 1", _tts_max_raw)
    _tts_max_raw = 1
elif _tts_max_raw > 8:
    _log.warning("LUE_TTS_MAX_CONCURRENT=%d clamped to upper bound 8", _tts_max_raw)
    _tts_max_raw = 8
TTS_MAX_CONCURRENT = _tts_max_raw

TTS_MAX_CONCURRENT_FALLBACK = 1

# NanoGPT TTS settings (xai-tts via https://nano-gpt.com/api/tts)
# The route rejects input longer than 5000 characters per request
# (error code TTS_INVALID_TEXT), so longer text is chunked by the provider.
NANOGPT_TTS_MAX_CHARS = 5000

# Synthesis speed multiplier (xai-tts accepts 0.7 - 1.5; default 1.0).
try:
    _ng_speed_raw = float(os.environ.get("LUE_NANOGPT_TTS_SPEED", "1"))
except ValueError:
    _ng_speed_raw = 1.0
NANOGPT_TTS_SPEED = min(max(_ng_speed_raw, 0.7), 1.5)

# Per-request generation timeout (seconds).
_ng_timeout_raw = float(os.environ.get("LUE_NANOGPT_TTS_TIMEOUT", "30"))
NANOGPT_TTS_TIMEOUT = max(_ng_timeout_raw, 5.0) if _ng_timeout_raw > 0 else 30.0

# Maximum retry attempts for transient failures (timeouts, connection
# errors, server errors, rate limits).
_ng_retries_raw = int(os.environ.get("LUE_NANOGPT_TTS_MAX_RETRIES", "3"))
NANOGPT_TTS_MAX_RETRIES = max(min(_ng_retries_raw, 10), 0) if _ng_retries_raw >= 0 else 3

# Base delay in seconds for exponential backoff.
_ng_retry_delay_raw = float(os.environ.get("LUE_NANOGPT_TTS_RETRY_BASE_DELAY", "1.0"))
NANOGPT_TTS_RETRY_BASE_DELAY = max(_ng_retry_delay_raw, 0.1) if _ng_retry_delay_raw > 0 else 1.0

# Async (HTTP 202) job polling for models that do not respond synchronously.
NANOGPT_TTS_POLL_INTERVAL = float(os.environ.get("LUE_NANOGPT_TTS_POLL_INTERVAL", "3"))
NANOGPT_TTS_POLL_MAX_ATTEMPTS = int(os.environ.get("LUE_NANOGPT_TTS_POLL_MAX_ATTEMPTS", "60"))

# Speechify TTS settings (POST https://api.speechify.ai/v1/audio/speech)
# The endpoint rejects input longer than 2000 characters per request
# (HTTP 400 "Field input must not exceed 2000 characters"), so longer text
# is chunked by the provider.
SPEECHIFY_TTS_MAX_CHARS = 2000

# Maximum simultaneous in-flight requests. The API enforces a per-plan
# concurrency limit (1 request on the free plan); raising this above your
# plan's limit produces HTTP 429 concurrency_limit_reached responses.
_spc_raw = int(os.environ.get("LUE_SPEECHIFY_TTS_MAX_CONCURRENT", "1"))
SPEECHIFY_TTS_MAX_CONCURRENT = max(min(_spc_raw, 8), 1) if _spc_raw >= 1 else 1

# Whether to run Speechify's text normalization (expand numbers,
# abbreviations) before synthesis.
_spc_norm_raw = os.environ.get("LUE_SPEECHIFY_TTS_TEXT_NORMALIZATION", "False")
SPEECHIFY_TTS_TEXT_NORMALIZATION = _spc_norm_raw.lower() in ("1", "true", "yes")

# Per-request generation timeout (seconds).
_spc_timeout_raw = float(os.environ.get("LUE_SPEECHIFY_TTS_TIMEOUT", "30"))
SPEECHIFY_TTS_TIMEOUT = max(_spc_timeout_raw, 5.0) if _spc_timeout_raw > 0 else 30.0

# Maximum retry attempts for transient failures (timeouts, connection
# errors, server errors, rate/concurrency limits).
_spc_retries_raw = int(os.environ.get("LUE_SPEECHIFY_TTS_MAX_RETRIES", "3"))
SPEECHIFY_TTS_MAX_RETRIES = max(min(_spc_retries_raw, 10), 0) if _spc_retries_raw >= 0 else 3

# Base delay in seconds for exponential backoff. Retry-After is honoured
# when the server sends one and is longer than this schedule.
_spc_delay_raw = float(os.environ.get("LUE_SPEECHIFY_TTS_RETRY_BASE_DELAY", "1.0"))
SPEECHIFY_TTS_RETRY_BASE_DELAY = max(_spc_delay_raw, 0.1) if _spc_delay_raw > 0 else 1.0

# Helperbird TTS settings (GET https://tts2.harhara.eu/tts)
# Legacy, MultiTTS-compatible query-string endpoint.  The text travels in the
# URL, so long input is chunked to keep the request line within the ~8 KB that
# proxies commonly accept (worst case here is CJK, which percent-encodes to
# nine characters per source character).
HELPERBIRD_TTS_MAX_CHARS = 800

# Default voice (an Edge voice name such as ``en-US-AriaNeural``).  The
# ``HELPERBIRD_TTS_VOICE`` environment variable wins over the mapping, and
# ``--voice`` wins over both (applied by the provider).
HELPERBIRD_TTS_VOICE = (
    (os.environ.get("HELPERBIRD_TTS_VOICE", "") or "").strip()
    or TTS_VOICES.get("helperbird")
    or "en-US-AriaNeural"
)

# The endpoint's own speed slider (0-100), NOT lue's ``--speed``: lue applies
# playback speed with an ffmpeg atempo filter, so this value only controls how
# the server synthesises the audio.  50 is the neutral setting used by the
# MultiTTS template.
try:
    _hb_speed_raw = int(os.environ.get("LUE_HELPERBIRD_TTS_SPEED", "50"))
except ValueError:
    _hb_speed_raw = 50
HELPERBIRD_TTS_SPEED = min(max(_hb_speed_raw, 0), 100)

# Per-request generation timeout (seconds).
try:
    _hb_timeout_raw = float(os.environ.get("HELPERBIRD_TTS_TIMEOUT", "30"))
except ValueError:
    _hb_timeout_raw = 30.0
HELPERBIRD_TTS_TIMEOUT = max(_hb_timeout_raw, 5.0) if _hb_timeout_raw > 0 else 30.0

# Maximum retry attempts for transient failures (timeouts, connection
# errors, server errors, rate limits).
try:
    _hb_retries_raw = int(os.environ.get("LUE_HELPERBIRD_TTS_MAX_RETRIES", "3"))
except ValueError:
    _hb_retries_raw = 3
HELPERBIRD_TTS_MAX_RETRIES = (
    max(min(_hb_retries_raw, 10), 0) if _hb_retries_raw >= 0 else 3
)

# Base delay in seconds for exponential backoff.
try:
    _hb_delay_raw = float(os.environ.get("LUE_HELPERBIRD_TTS_RETRY_BASE_DELAY", "1.0"))
except ValueError:
    _hb_delay_raw = 1.0
HELPERBIRD_TTS_RETRY_BASE_DELAY = max(_hb_delay_raw, 0.1) if _hb_delay_raw > 0 else 1.0

# Google Cloud TTS settings (POST
# https://texttospeech.googleapis.com/v1/text:synthesize)
# The v1 endpoint accepts at most 5000 *bytes* of UTF-8 ``input.text`` per
# request (Google documents the limit in bytes, not characters), so longer
# text is chunked by the provider at sentence boundaries.
GOOGLE_TTS_MAX_BYTES = 5000

# Maximum simultaneous in-flight requests.  Cloud TTS quota is per project and
# per minute, so a small pool is plenty; the semaphore keeps a burst of
# sentence generations from tripping 429 quota errors.
_ggl_conc_raw = _env_int("LUE_GOOGLE_TTS_MAX_CONCURRENT", 4)
GOOGLE_TTS_MAX_CONCURRENT = max(min(_ggl_conc_raw, 16), 1) if _ggl_conc_raw >= 1 else 4

# Per-request generation timeout (seconds).  Synthesis time scales with output
# length at roughly 6-7 ms per input byte on Chirp 3: HD, so a full 5000-byte
# chunk needs ~35 s; 90 s leaves headroom for network and queueing.
_ggl_timeout_raw = _env_float("LUE_GOOGLE_TTS_TIMEOUT", 90.0)
GOOGLE_TTS_TIMEOUT = max(_ggl_timeout_raw, 10.0) if _ggl_timeout_raw > 0 else 90.0

# Maximum retry attempts for transient failures (timeouts, connection errors,
# server errors, quota/rate limits).
_ggl_retries_raw = _env_int("LUE_GOOGLE_TTS_MAX_RETRIES", 3)
GOOGLE_TTS_MAX_RETRIES = max(min(_ggl_retries_raw, 10), 0) if _ggl_retries_raw >= 0 else 3

# Base delay in seconds for exponential backoff.  Retry-After is honoured
# when the server sends one and it is longer than this schedule.
_ggl_delay_raw = _env_float("LUE_GOOGLE_TTS_RETRY_BASE_DELAY", 1.0)
GOOGLE_TTS_RETRY_BASE_DELAY = max(_ggl_delay_raw, 0.1) if _ggl_delay_raw > 0 else 1.0

# Opt-in native SSML `<mark>` timepoints.  Off by default: the default Chirp 3
# HD voices do not support `<mark>` (and Chirp-HD/Studio voices either ignore
# it or do not support SSML at all), so enabling this without selecting a
# compatible Standard/WaveNet/Neural2/News voice would only add markup to a
# request.  When enabled for a compatible voice, the provider uses the
# `v1beta1/text:synthesize` route (the v1 route has no `enableTimePointing`
# field) and returns word-level boundaries from the same response as the audio
# -- no second billed request.  If Google omits or partially returns the marks,
# the provider discards them and the existing duration-based timing fallback
# runs instead.
GOOGLE_TTS_WORD_TIMEPOINTS = _env_bool("LUE_GOOGLE_TTS_WORD_TIMEPOINTS", False)

# TTS pipeline UI settings
SHOW_BUFFER_STATUS = os.environ.get("LUE_SHOW_BUFFER_STATUS", "").lower() in ("1", "true", "yes")

# Progress tracking settings
PROGRESS_FILE_DIR = user_data_dir("lue")
os.makedirs(PROGRESS_FILE_DIR, exist_ok=True)

# Voice catalogue and selection persistence.
# The catalogue is fetched from the active provider (Edge TTS today), cached
# here and reused when the network is unavailable.  The selection file stores
# the last voice chosen in the reader, per provider, so it survives restarts.
VOICE_CACHE_FILE = os.path.join(PROGRESS_FILE_DIR, "voices.json")
VOICE_PREF_FILE = os.path.join(PROGRESS_FILE_DIR, "voice_preferences.json")

# How long a cached catalogue is considered fresh.  A stale catalogue is still
# shown immediately (offline fallback) and refreshed in the background.
_voice_ttl_raw = _env_float("LUE_VOICE_CACHE_TTL", float(24 * 60 * 60))
VOICE_CACHE_TTL_SECONDS = (
    _voice_ttl_raw if _voice_ttl_raw > 0 else float(24 * 60 * 60)
)

# Wall-clock budget for one catalogue request.  The fetch runs in the event
# loop as a task, so a slow provider never blocks the UI.
_voice_timeout_raw = _env_float("LUE_VOICE_CATALOGUE_TIMEOUT", 20.0)
VOICE_CATALOGUE_TIMEOUT = (
    max(_voice_timeout_raw, 5.0) if _voice_timeout_raw > 0 else 20.0
)

# General settings
SHOW_ERRORS_ON_EXIT = True

# PDF parsing settings
PDF_FILTERS_ENABLED = (
    False  # You can also enable this with the --filter or -f command-line option
)
PDF_FILTER_HEADERS = True  # Filter headers in top margin of pages
PDF_FILTER_FOOTNOTES = (
    True  # Filter page numbers and footnotes in bottom margin of pages
)

# PDF filtering thresholds (only used when respective filters are enabled)
PDF_HEADER_MARGIN = 0.1  # Top 10% of page considered header area
PDF_FOOTNOTE_MARGIN = 0.1  # Bottom 10% of page considered footnote area

# UI settings
SMOOTH_SCROLLING_ENABLED = True  # Enable smooth scrolling for keyboard navigation
# Sleep timer: pause playback when the deadline passes so falling asleep never
# lets the book run on.  The countdown is shown in the panel title; the cycle
# hotkey walks ``SLEEP_TIMER_PRESETS_MINUTES`` and ``[``/``]`` step by
# ``SLEEP_TIMER_STEP_MINUTES`` within ``MIN``/``MAX``.
SLEEP_TIMER_PRESETS_MINUTES = [15, 30, 45, 60, 90]
SLEEP_TIMER_STEP_MINUTES = 5
SLEEP_TIMER_MIN_MINUTES = 5
SLEEP_TIMER_MAX_MINUTES = 480
SLEEP_TIMER_TOAST_SECONDS = 2.5
# Minutes armed at startup (``--sleep``); 0 leaves the timer off.
SLEEP_TIMER_INITIAL_MINUTES = 0

# ``LUE_SLEEP_PRESETS`` overrides the preset cycle (comma/space separated
# minutes, e.g. "10,20,40").  A malformed value is logged and ignored: a typo
# must not make the reader unusable.
_sleep_presets_env = (os.environ.get("LUE_SLEEP_PRESETS", "") or "").strip()
if _sleep_presets_env:
    from .sleep_timer import parse_preset_list as _parse_sleep_presets

    _sleep_presets_parsed = _parse_sleep_presets(_sleep_presets_env)
    if _sleep_presets_parsed:
        SLEEP_TIMER_PRESETS_MINUTES = _sleep_presets_parsed
    else:
        _log.warning(
            "LUE_SLEEP_PRESETS=%r is not a valid list of minutes; keeping %s",
            _sleep_presets_env,
            SLEEP_TIMER_PRESETS_MINUTES,
        )

UI_MODE = 2  # 0=minimal (text only), 1=medium (top bar only), 2=full (default), 3=speed reading
UI_MODE_NAMES = ["minimal", "medium", "full", "speed"]


def ui_mode_value(value):
    """Resolve an int, numeric string or layout name into a 0..3 index."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value < len(UI_MODE_NAMES) else None
    if isinstance(value, str):
        key = value.strip().lower()
        if key in UI_MODE_NAMES:
            return UI_MODE_NAMES.index(key)
        try:
            index = int(key)
        except ValueError:
            return None
        return index if 0 <= index < len(UI_MODE_NAMES) else None
    return None

# Highlighting settings
SENTENCE_HIGHLIGHTING_ENABLED = True  # Enable sentence-level highlighting
WORD_HIGHLIGHT_MODE = 1  # 0=off, 1=normal highlighting, 2=standout highlighting
SENTENCE_HIGHLIGHT_STYLE = "underline magenta"
WORD_HIGHLIGHT_STYLES = ("off", "bold", "background", "underline", "reverse", "outline")

# Word highlighting for providers without native word timings.  Their word
# list is spread evenly over the measured clip (see
# ``timing_calculator.estimate_word_timings_from_duration``), so the highlight
# approximates the speech rather than following it exactly.  Enabled by
# default: word highlighting is what the reader is expected to show, and a
# provider (or a single clip) without boundaries should degrade to an
# approximate highlight rather than silently dropping to sentence level.
# Native engine boundaries are never replaced by the estimate.  Set
# ``LUE_ESTIMATED_WORD_HIGHLIGHT=0`` to opt out and use sentence-level
# highlighting instead.
ALLOW_ESTIMATED_WORD_HIGHLIGHT = _env_bool(
    "LUE_ESTIMATED_WORD_HIGHLIGHT", True
)

# Keyboard settings
# Can be set to "default", "vim", or a path to a custom keyboard shortcuts JSON file
CUSTOM_KEYBOARD_SHORTCUTS = "default"

# Theme selection (CLI layer survives an in-place reload).
THEME_CLI = None
THEME_STRICT = False
THEME_NAME = "default"
