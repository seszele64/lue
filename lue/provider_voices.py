"""Live voice catalogues for providers that expose a listing endpoint.

``lue.voices`` owns caching, preferences and the overlay contract; this module
owns the *provider-specific* network calls and the conversion into the small
record shape the overlay renders::

    {"name": str, "locale": str, "gender": str, "friendly_name": str}

Two providers are implemented:

* **Google Cloud TTS** — ``GET {base}/v1/voices`` authenticated with the API
  key in the ``key`` query parameter.  This is the documented route behind the
  same credential the synthesis provider uses (``LUE_GOOGLE_TTS_API_KEY``,
  falling back to ``GOOGLE_CLOUD_TTS_API_KEY``) and the same base URL override
  (``LUE_GOOGLE_TTS_BASE_URL``).  Response shape::

      {"voices": [{"name": "en-US-Chirp3-HD-Aoede",
                   "languageCodes": ["en-US"],
                   "ssmlGender": "FEMALE",
                   "naturalSampleRateHertz": 24000}, ...]}

  The catalogue also carries 30 *bare* Gemini speaker names (``Achernar``,
  ``Aoede``, …).  Those need the ``modelName`` request field, which
  ``GoogleCloudTTS`` does not send, so they would fail synthesis; they are
  filtered out of the selectable list.  Every voice the provider can actually
  synthesise has a BCP-47 prefix (``en-US-…``), and those are kept.

* **Helperbird** — ``GET {base}/v1/voices`` authenticated with the
  ``X-API-Key`` header, mirroring ``HelperbirdTTS`` (``HELPERBIRD_API_KEY`` /
  ``HELPERBIRD_BASE_URL``).  The endpoint's OpenAPI document describes a
  top-level JSON **array** of objects with free-form keys, so the normaliser
  accepts several plausible spellings (Azure-style ``ShortName``/``Locale``/
  ``Gender``/``FriendlyName``/``LocaleName``, lower-case
  ``name``/``locale``/``gender``, string-only lists, and envelopes such as
  ``{"voices": [...]}`` or ``{"data": {"voices": [...]}}``).  The relay
  forwards Azure's list verbatim: PascalCase ``ShortName``/``Locale``/
  ``Gender`` and ``LocaleName``, with ``FriendlyName`` usually absent, so
  ``LocaleName`` is used as the display label when there is no explicit
  friendly name.  The catalogue request is **header-only**: the relay
  authenticates ``/v1/voices`` exclusively through ``X-API-Key`` and ignores
  (or rejects) a ``?key=`` query parameter, so unlike the synthesis route
  there is no query fallback.  That is also the safer contract — a key in a
  URL can leak into proxy logs, shell history and crash reports.

Design constraints:

* ``httpx`` is imported lazily, so a missing optional dependency is a
  catalogue error the overlay can explain instead of an import failure.
* Every request has a bounded wall-clock budget (``timeout`` argument, or
  ``config.VOICE_CATALOGUE_TIMEOUT``).
* Errors never contain the API key.  Response bodies and transport messages
  are redacted before they are interpolated into an exception or a log line,
  request URLs are never included, and a provider rejection names the
  environment variable to check instead of echoing credentials.

This module deliberately contains **no caching and no preference handling**.
Callers (``lue.voices``) decide when to fetch, what to persist and how to fall
back to a cached list, so there is exactly one source of truth for the cache
format.  Integration is::

    from . import provider_voices

    if provider_voices.supports_catalogue(provider):
        try:
            fresh = await provider_voices.fetch_catalogue(provider)
        except provider_voices.ProviderVoicesError as exc:
            raise voices.VoiceCatalogueError(str(exc)) from exc
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
from typing import Any, AsyncIterator, Iterable, Mapping, Optional

from . import config

log = logging.getLogger(__name__)

__all__ = [
    "GOOGLE_PROVIDER",
    "HELPERBIRD_PROVIDER",
    "SUPPORTED_PROVIDERS",
    "ProviderVoicesError",
    "UnsupportedProviderVoices",
    "ProviderVoicesAuthError",
    "canonical_provider_key",
    "supports_catalogue",
    "catalogue_providers",
    "provider_label",
    "google_api_key",
    "helperbird_api_key",
    "google_base_url",
    "helperbird_base_url",
    "google_voices_url",
    "helperbird_voices_url",
    "normalize_google_voices",
    "normalize_helperbird_voices",
    "normalize_voices",
    "fetch_google_voices",
    "fetch_helperbird_voices",
    "fetch_catalogue",
]

# ── Provider identity ──────────────────────────────────────────────────────

GOOGLE_PROVIDER = "googlecloud"
HELPERBIRD_PROVIDER = "helperbird"

#: Providers this module can list, using the canonical names ``lue.voices``
#: stores (``--tts google_cloud`` is normalised to ``googlecloud``).
SUPPORTED_PROVIDERS = frozenset({GOOGLE_PROVIDER, HELPERBIRD_PROVIDER})

#: CLI/model token -> canonical provider name.  Kept identical to the aliases
#: in ``lue.voices`` so a catalogue fetched under one spelling can be cached
#: and restored under the other.
_PROVIDER_ALIASES = {
    "google_cloud": GOOGLE_PROVIDER,
    "google-cloud": GOOGLE_PROVIDER,
}

#: Env vars that may carry the Google Cloud TTS API key, in precedence order.
GOOGLE_API_KEY_ENV_VARS = ("LUE_GOOGLE_TTS_API_KEY", "GOOGLE_CLOUD_TTS_API_KEY")
GOOGLE_API_KEY_HINT = "LUE_GOOGLE_TTS_API_KEY (or GOOGLE_CLOUD_TTS_API_KEY)"
GOOGLE_BASE_URL_ENV = "LUE_GOOGLE_TTS_BASE_URL"
GOOGLE_DEFAULT_BASE_URL = "https://texttospeech.googleapis.com"

HELPERBIRD_API_KEY_ENV = "HELPERBIRD_API_KEY"
HELPERBIRD_API_KEY_HINT = HELPERBIRD_API_KEY_ENV
HELPERBIRD_BASE_URL_ENV = "HELPERBIRD_BASE_URL"
HELPERBIRD_DEFAULT_BASE_URL = "https://tts2.harhara.eu"

_PROVIDER_LABELS = {
    GOOGLE_PROVIDER: "Google Cloud TTS",
    HELPERBIRD_PROVIDER: "Helperbird TTS",
}

#: Fallback wall-clock budget when neither the caller nor ``config`` supplies
#: one.  ``config.VOICE_CATALOGUE_TIMEOUT`` is the normal source.
_DEFAULT_TIMEOUT = 20.0

#: Query-parameter names that carry a secret, used when redacting free-form
#: text (transport exception messages, error bodies, response snippets).
_SECRET_QUERY_RE = re.compile(
    r"([?&](?:key|api[_-]?key|apikey|token|access_token)=)[^&\s\"']+",
    re.IGNORECASE,
)

#: Shape of a BCP-47-ish locale prefix (``en-US``, ``zh-Hant-TW``).
_LOCALE_PREFIX_RE = re.compile(
    r"^([A-Za-z]{2,3})[-_]([A-Za-z0-9]{2,8})(?:[-_]|$)"
)

#: Keys that identify one voice record.  ``Name`` (capital N) is deliberately
#: *not* here: Azure-style payloads use ``ShortName`` as the identifier and
#: ``Name``/``FriendlyName`` as the human-readable label.
_NAME_KEYS = (
    "name",
    "short_name",
    "shortName",
    "ShortName",
    "voice",
    "voice_id",
    "voiceId",
    "id",
)

_LOCALE_KEYS = (
    "locale",
    "Locale",
    "language_code",
    "languageCode",
    "languageCodes",
    "language",
    "lang",
    "locale_code",
    "localeCode",
)

_GENDER_KEYS = (
    "gender",
    "Gender",
    "ssmlGender",
    "ssml_gender",
    "sex",
)

_FRIENDLY_KEYS = (
    "friendly_name",
    "friendlyName",
    "FriendlyName",
    # Azure's relayed catalogue usually omits FriendlyName but always carries
    # LocaleName ("English (United States)"); it makes a usable label.
    "LocaleName",
    "localeName",
    "display_name",
    "displayName",
    "DisplayName",
    "Name",
    "label",
    "title",
)

#: Envelope keys that may wrap the list of voice records.
_CONTAINER_KEYS = (
    "voices",
    "data",
    "items",
    "results",
    "list",
    "available",
    "languages",
    "locales",
)

#: Keys that never contain voices, so a locale->voices mapping fallback must
#: not descend into an error envelope (``{"error": {"message": ...}}``).
_NON_RECORD_KEYS = frozenset(
    {"error", "errors", "detail", "message", "status", "code", "reason"}
)

_GENDER_CANONICAL = {
    "female": "Female",
    "male": "Male",
    "neutral": "Neutral",
}


# ── Errors ────────────────────────────────────────────────────────────────


class ProviderVoicesError(RuntimeError):
    """A provider's voice catalogue could not be fetched or parsed.

    Carries ``status_code`` for HTTP failures so a caller may distinguish a
    permanent rejection (400/401/403/404) from a transient one (429/5xx) and
    decide whether a retry is worthwhile.  The message is safe to display: it
    never contains the API key or a request URL.
    """

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class UnsupportedProviderVoices(ProviderVoicesError):
    """The provider has no live catalogue this module knows how to fetch."""


class ProviderVoicesAuthError(ProviderVoicesError):
    """The provider rejected the credential, or no credential was configured."""


# ── Provider identity helpers ─────────────────────────────────────────────


def canonical_provider_key(provider: Optional[str]) -> str:
    """Return the canonical provider key used by ``lue.voices``.

    Unknown providers are lower-cased and stripped rather than rejected, so
    they still get an isolated cache entry.  The alias table matches
    ``lue.voices._PROVIDER_ALIASES`` exactly: ``--tts google_cloud`` and the
    provider's own ``name == "googlecloud"`` must address the same catalogue.
    """
    key = (provider or "").strip().lower()
    if not key:
        return ""
    return _PROVIDER_ALIASES.get(key, key)


def supports_catalogue(provider: Optional[str]) -> bool:
    """Return True when this module can fetch *provider*'s voice list."""
    return canonical_provider_key(provider) in SUPPORTED_PROVIDERS


def catalogue_providers() -> tuple[str, ...]:
    """Return the canonical names this module can list, sorted."""
    return tuple(sorted(SUPPORTED_PROVIDERS))


def provider_label(provider: Optional[str]) -> str:
    """Return a human-readable provider name for messages."""
    return _PROVIDER_LABELS.get(canonical_provider_key(provider), "TTS provider")


# ── Credentials and endpoints (read lazily so monkeypatched env works) ────


def google_api_key() -> Optional[str]:
    """Return the configured Google Cloud TTS API key, or ``None``.

    Mirrors ``GoogleCloudTTS.initialize``: the first non-blank variable in
    :data:`GOOGLE_API_KEY_ENV_VARS` wins.
    """
    for env_var in GOOGLE_API_KEY_ENV_VARS:
        value = (os.environ.get(env_var) or "").strip()
        if value:
            return value
    return None


def helperbird_api_key() -> Optional[str]:
    """Return the configured Helperbird API key, or ``None``."""
    return (os.environ.get(HELPERBIRD_API_KEY_ENV) or "").strip() or None


def google_base_url() -> str:
    """Return the Google Cloud base URL (``LUE_GOOGLE_TTS_BASE_URL``)."""
    configured = (os.environ.get(GOOGLE_BASE_URL_ENV) or "").strip()
    return (configured or GOOGLE_DEFAULT_BASE_URL).rstrip("/")


def helperbird_base_url() -> str:
    """Return the Helperbird base URL (``HELPERBIRD_BASE_URL``)."""
    configured = (os.environ.get(HELPERBIRD_BASE_URL_ENV) or "").strip()
    return (configured or HELPERBIRD_DEFAULT_BASE_URL).rstrip("/")


def google_voices_url(base_url: Optional[str] = None) -> str:
    """Return the absolute Google ``v1/voices`` URL for *base_url*."""
    base = (base_url or google_base_url()).rstrip("/")
    if base.endswith("/voices"):
        return base
    if base.endswith("/v1"):
        return f"{base}/voices"
    return f"{base}/v1/voices"


def helperbird_voices_url(base_url: Optional[str] = None) -> str:
    """Return the absolute Helperbird ``v1/voices`` URL for *base_url*.

    A base that already points at the legacy synthesis route
    (``https://host/tts``) or at the version prefix (``https://host/v1``) is
    normalised first, exactly like ``HelperbirdTTS._post_endpoint``.
    """
    base = (base_url or helperbird_base_url()).rstrip("/")
    if base.endswith("/tts"):
        base = base[: -len("/tts")]
    if base.endswith("/voices"):
        return base
    if base.endswith("/v1"):
        return f"{base}/voices"
    return f"{base}/v1/voices"


# ── Normalisation ─────────────────────────────────────────────────────────


def _as_text(value: Any) -> str:
    """Return a stripped string for a scalar, or ``""``.

    Lists are searched for their first usable scalar (Google's
    ``languageCodes`` is a list).  Booleans, mappings and other containers are
    ignored rather than rendered as ``"True"``/``"{...}"``.
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, (list, tuple)):
        for entry in value:
            text = _as_text(entry)
            if text:
                return text
    return ""


def _first_text(record: Mapping[str, Any], keys: Iterable[str]) -> str:
    """Return the first non-empty textual field from *keys*."""
    for key in keys:
        if key in record:
            text = _as_text(record[key])
            if text:
                return text
    return ""


def _normalise_gender(value: str) -> str:
    """Map ``FEMALE``/``MALE``/``NEUTRAL`` to the overlay's title-case form."""
    if not value:
        return ""
    return _GENDER_CANONICAL.get(value.lower(), value)


def _locale_from_name(name: str) -> str:
    """Derive a locale prefix from a voice name (``en-GB-SoniaNeural``)."""
    match = _LOCALE_PREFIX_RE.match(name or "")
    if not match:
        return ""
    return f"{match.group(1)}-{match.group(2)}"


def _looks_like_voice_record(value: Any) -> bool:
    """Return True when *value* is a mapping carrying a voice identifier."""
    return isinstance(value, Mapping) and any(key in value for key in _NAME_KEYS)


def _extract_records(raw: Any, depth: int = 0) -> Optional[list[Any]]:
    """Locate the list of voice entries inside a provider payload.

    Returns ``None`` when the payload is not a recognisable catalogue shape,
    and a (possibly empty) list otherwise.  Recognised shapes:

    - a top-level list (Helperbird's documented shape);
    - a list of plain strings (voice names);
    - an envelope object under ``voices``/``data``/``items``/``results``/…;
    - a locale-keyed mapping, e.g. ``{"en-US": [...], "en-GB": [...]}``;
    - a single voice object, returned as a one-element list.

    ``None`` matters: an error envelope such as
    ``{"error": {"message": "..."}}`` must become a catalogue error, not an
    empty list that looks like a successful fetch of zero voices.
    """
    if depth > 4:
        return None

    if isinstance(raw, str):
        # A bare string is a valid *entry* inside a list, but not a catalogue
        # payload on its own.
        return None
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if not isinstance(raw, Mapping):
        return None

    # The object may be one voice record rather than a container.
    if _looks_like_voice_record(raw):
        return [raw]

    for key in _CONTAINER_KEYS:
        if key in raw:
            found = _extract_records(raw[key], depth + 1)
            if found is not None:
                return found

    # Locale-keyed mapping: {"en-US": [...], ...}.  Only descend into
    # containers, never into scalar values (that would turn an error
    # envelope's "unauthorized" string into a voice name).
    collected: list[Any] = []
    for key, value in raw.items():
        if str(key).strip().lower() in _NON_RECORD_KEYS:
            continue
        if not isinstance(value, (list, tuple, Mapping)):
            continue
        found = _extract_records(value, depth + 1)
        if found:
            collected.extend(found)
    if collected:
        return collected

    if not raw:
        return []
    return None


def _record_from_entry(entry: Any, friendly_fallback) -> Optional[dict]:
    """Convert one raw entry into the overlay record, or ``None`` to skip it.

    Plain strings are accepted as voice names (some deployments answer
    ``["en-US-AriaNeural", ...]``).  Malformed mappings are skipped rather than
    failing the whole catalogue: one odd row must not hide the usable ones.
    """
    if isinstance(entry, str):
        name = entry.strip()
        if not name:
            return None
        return {
            "name": name,
            "locale": _locale_from_name(name),
            "gender": "",
            "friendly_name": friendly_fallback(name, "") if friendly_fallback else name,
        }

    if not isinstance(entry, Mapping):
        return None

    name = _first_text(entry, _NAME_KEYS)
    if not name:
        return None

    locale = _first_text(entry, _LOCALE_KEYS) or _locale_from_name(name)
    gender = _normalise_gender(_first_text(entry, _GENDER_KEYS))
    friendly = _first_text(entry, _FRIENDLY_KEYS)
    if not friendly:
        friendly = (
            friendly_fallback(name, locale) if friendly_fallback else name
        )

    return {
        "name": name,
        "locale": locale,
        "gender": gender,
        "friendly_name": friendly or name,
    }


def _normalise_records(raw: Any, friendly_fallback=None) -> list[dict]:
    """Normalise an arbitrary provider payload into sorted, unique records."""
    entries = _extract_records(raw)
    if not entries:
        return []

    voices: list[dict] = []
    seen: set[str] = set()
    for entry in entries:
        record = _record_from_entry(entry, friendly_fallback)
        if record is None:
            continue
        name = record["name"]
        if name in seen:
            continue
        seen.add(name)
        voices.append(record)

    voices.sort(
        key=lambda v: ((v.get("locale") or "").lower(), v.get("name", "").lower())
    )
    return voices


def _google_friendly_name(name: str, locale: str) -> str:
    """Use the part after the locale as Google's display label.

    Google's catalogue has no friendly-name field.  ``en-US-Chirp3-HD-Aoede``
    becomes ``Chirp3-HD-Aoede``, which reads better in a narrow overlay than
    the full identifier; a name without the locale prefix is left untouched.
    """
    if locale and name.lower().startswith(locale.lower()):
        suffix = name[len(locale):].lstrip("-_")
        if suffix:
            return suffix
    return name


def _has_locale_prefix(name: str) -> bool:
    """Return True when a Google voice name starts with a BCP-47 locale tag.

    ``en-US-Chirp3-HD-Aoede`` and ``cmn-CN-Wavenet-A`` do; the bare Gemini
    speaker names (``Achernar``, ``Aoede``, …) do not.  The bare names need a
    ``modelName`` in the synthesis request, which ``GoogleCloudTTS`` does not
    send, so they cannot be used through the existing provider and must not be
    offered as selectable voices.
    """
    return bool(_LOCALE_PREFIX_RE.match(name or ""))


def normalize_google_voices(raw: Any) -> list[dict]:
    """Normalise a Google Cloud ``v1/voices`` payload.

    Records are de-duplicated by name and sorted by locale then name.
    ``languageCodes`` (a list) and ``ssmlGender`` are understood; missing
    fields fall back to the name (and its locale prefix).

    Bare Gemini speaker names are dropped: they are listed by the API but the
    existing synthesizer does not send the ``modelName`` they require, so
    selecting one would only produce a failed request.  Prefixed names
    (everything ``text:synthesize`` accepts today) are kept unchanged.
    """
    records = _normalise_records(raw, friendly_fallback=_google_friendly_name)
    selectable = [record for record in records if _has_locale_prefix(record["name"])]
    if len(selectable) != len(records):
        log.debug(
            "Google Cloud TTS catalogue: filtered %d voice(s) without a locale "
            "prefix (Gemini speaker names need 'modelName', which this provider "
            "does not send).",
            len(records) - len(selectable),
        )
    return selectable


def normalize_helperbird_voices(raw: Any) -> list[dict]:
    """Normalise a Helperbird ``v1/voices`` payload.

    The response shape is not formally fixed, so Azure-style PascalCase keys,
    lower-case keys, string-only lists, envelopes and locale-keyed mappings
    are all accepted.  Unknown shapes yield an empty list; per-entry defects
    are skipped.
    """
    return _normalise_records(raw)


def normalize_voices(raw: Any, provider: Optional[str] = None) -> list[dict]:
    """Normalise *raw* for *provider* (generic normaliser when unknown)."""
    if canonical_provider_key(provider) == GOOGLE_PROVIDER:
        return normalize_google_voices(raw)
    return normalize_helperbird_voices(raw)


# ── HTTP plumbing ─────────────────────────────────────────────────────────


def _timeout_budget(timeout: Optional[float]) -> float:
    """Resolve the wall-clock budget for one catalogue request."""
    if timeout is None:
        timeout = getattr(config, "VOICE_CATALOGUE_TIMEOUT", _DEFAULT_TIMEOUT)
    try:
        budget = float(timeout)
    except (TypeError, ValueError):
        budget = _DEFAULT_TIMEOUT
    return max(budget, 0.001)


def _redact(text: Any, secrets: Iterable[Optional[str]] = ()) -> str:
    """Remove credentials from free-form text before display or logging.

    Two layers: every known secret value is replaced verbatim (covers a
    transport library echoing a header), and URL-style ``key=``/``token=``
    parameters are masked even when the value is unknown.
    """
    result = str(text or "")
    for secret in secrets:
        if secret and len(secret) >= 4:
            result = result.replace(secret, "***")
    return _SECRET_QUERY_RE.sub(r"\1***", result)


def _response_detail(resp: Any, secrets: Iterable[Optional[str]] = ()) -> str:
    """Extract a readable, redacted error detail from a response."""
    detail = ""
    try:
        data = resp.json()
    except Exception:
        data = None

    if isinstance(data, Mapping):
        error = data.get("error")
        if isinstance(error, Mapping):
            detail = _as_text(error.get("message")) or _as_text(error.get("status"))
        elif isinstance(error, str):
            detail = error.strip()
        if not detail:
            raw_detail = data.get("detail") or data.get("message")
            if raw_detail is not None:
                detail = _as_text(raw_detail) or str(raw_detail)
    elif data is not None:
        detail = str(data)

    if not detail:
        detail = getattr(resp, "text", "") or ""

    detail = _redact(detail, secrets).strip()
    return detail[:200]


def _status_error(
    label: str,
    resp: Any,
    *,
    env_hint: str,
    secrets: Iterable[Optional[str]] = (),
) -> ProviderVoicesError:
    """Build a safe error for a non-200 catalogue response."""
    status = int(getattr(resp, "status_code", 0) or 0)
    detail = _response_detail(resp, secrets)
    suffix = f": {detail}" if detail else ""

    if status in (401, 403):
        return ProviderVoicesAuthError(
            f"{label} rejected the voice list request (HTTP {status}){suffix}. "
            f"Check {env_hint}.",
            status_code=status,
        )
    return ProviderVoicesError(
        f"{label} voice list request failed: HTTP {status}{suffix}",
        status_code=status,
    )


@contextlib.asynccontextmanager
async def _client_scope(client: Any, budget: float) -> AsyncIterator[Any]:
    """Yield *client*, creating (and closing) an httpx client when omitted.

    ``httpx`` is imported here so a missing optional dependency is reported as
    a catalogue error instead of breaking import of the reader.
    """
    if client is not None:
        yield client
        return

    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - httpx is a dependency
        raise ProviderVoicesError(
            "The 'httpx' package is not installed, so provider voices cannot "
            "be listed. Install it with 'pip install httpx'."
        ) from exc

    created = httpx.AsyncClient(timeout=budget)
    try:
        yield created
    finally:
        with contextlib.suppress(Exception):
            await created.aclose()


async def _get(
    client: Any,
    url: str,
    *,
    params: Optional[dict],
    headers: Optional[dict],
    budget: float,
    label: str,
    secrets: Iterable[Optional[str]],
) -> Any:
    """Perform one bounded GET, converting transport faults to our error.

    The URL is never included in the message (Google carries the key in its
    query string), and any secret that a library might echo is redacted.
    """
    try:
        return await asyncio.wait_for(
            client.get(url, params=params, headers=headers),
            timeout=budget,
        )
    except asyncio.CancelledError:
        raise
    except asyncio.TimeoutError:
        raise ProviderVoicesError(
            f"Timed out after {budget:g}s while fetching the {label} voice list."
        ) from None
    except Exception as exc:
        detail = _redact(f"{type(exc).__name__}: {exc}", secrets)
        raise ProviderVoicesError(
            f"Could not fetch the {label} voice list: {detail}"
        ) from None


async def _fetch_json(
    label: str,
    url: str,
    *,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    timeout: Optional[float] = None,
    client: Any = None,
    env_hint: str = "",
    secrets: Iterable[Optional[str]] = (),
) -> Any:
    """GET and decode one catalogue response.

    Credentials travel in headers or provider-documented query parameters;
    this helper never retries with a key in the URL.
    """
    budget = _timeout_budget(timeout)
    secrets = tuple(s for s in secrets if s)

    async with _client_scope(client, budget) as http:
        resp = await _get(
            http,
            url,
            params=params,
            headers=headers,
            budget=budget,
            label=label,
            secrets=secrets,
        )

        if int(getattr(resp, "status_code", 0) or 0) != 200:
            raise _status_error(
                label,
                resp,
                env_hint=env_hint,
                secrets=secrets,
            )

        try:
            return resp.json()
        except Exception:
            raise ProviderVoicesError(
                f"{label} returned invalid JSON for the voice list."
            ) from None


def _finalise(
    label: str, raw: Any, normalizer, empty_message: str
) -> list[dict]:
    """Normalise *raw* and turn a missing/unrecognisable shape into an error."""
    if _extract_records(raw) is None:
        raise ProviderVoicesError(
            f"{label} returned an unrecognised voice list payload."
        )
    voices = normalizer(raw)
    if not voices:
        raise ProviderVoicesError(empty_message)
    return voices


# ── Public fetchers ───────────────────────────────────────────────────────


async def fetch_google_voices(
    *,
    timeout: Optional[float] = None,
    client: Any = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    locale: Optional[str] = None,
) -> list[dict]:
    """Fetch and normalise Google Cloud's live voice list.

    ``GET {base}/v1/voices?key=...`` (optionally filtered with
    ``languageCode``).  Raises :class:`ProviderVoicesAuthError` when no key is
    configured, and :class:`ProviderVoicesError` for HTTP, timeout or parsing
    failures.
    """
    key = (api_key or google_api_key() or "").strip()
    if not key:
        raise ProviderVoicesAuthError(
            "No Google Cloud TTS API key found. Set "
            f"{GOOGLE_API_KEY_HINT} to list voices."
        )

    params: dict[str, str] = {"key": key}
    if locale:
        params["languageCode"] = locale.strip()

    raw = await _fetch_json(
        "Google Cloud TTS",
        google_voices_url(base_url),
        params=params,
        headers={"Accept": "application/json"},
        timeout=timeout,
        client=client,
        env_hint=GOOGLE_API_KEY_HINT,
        secrets=(key,),
    )
    return _finalise(
        "Google Cloud TTS",
        raw,
        normalize_google_voices,
        "Google Cloud TTS returned an empty voice list.",
    )


async def fetch_helperbird_voices(
    *,
    timeout: Optional[float] = None,
    client: Any = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    locale: Optional[str] = None,
) -> list[dict]:
    """Fetch and normalise Helperbird's live voice list.

    ``GET {base}/v1/voices`` authenticated **only** with ``X-API-Key``.  The
    relay's catalogue endpoint does not accept the MultiTTS ``?key=``
    parameter, and Lue deliberately never places the credential in a URL for
    this call.  Raise messages name the environment variable, never the
    credential.
    """
    key = (api_key or helperbird_api_key() or "").strip()
    if not key:
        raise ProviderVoicesAuthError(
            "No Helperbird API key found. Set "
            f"{HELPERBIRD_API_KEY_HINT} to list voices."
        )

    params: dict[str, str] = {}
    if locale:
        params["locale"] = locale.strip()

    raw = await _fetch_json(
        "Helperbird TTS",
        helperbird_voices_url(base_url),
        params=params or None,
        headers={"Accept": "application/json", "X-API-Key": key},
        timeout=timeout,
        client=client,
        env_hint=HELPERBIRD_API_KEY_HINT,
        secrets=(key,),
    )
    return _finalise(
        "Helperbird TTS",
        raw,
        normalize_helperbird_voices,
        "Helperbird TTS returned an empty voice list.",
    )


async def fetch_catalogue(
    provider: str,
    timeout: Optional[float] = None,
    *,
    client: Any = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    locale: Optional[str] = None,
) -> list[dict]:
    """Fetch *provider*'s catalogue using the same signature as ``voices``.

    Raises :class:`UnsupportedProviderVoices` for providers without an
    implemented endpoint.  Exceptions are *not* translated into
    ``lue.voices.VoiceCatalogueError`` here: this module does not import the
    cache/overlay layer, and the caller owns that mapping (see the module
    docstring).
    """
    canonical = canonical_provider_key(provider)

    if canonical == GOOGLE_PROVIDER:
        return await fetch_google_voices(
            timeout=timeout,
            client=client,
            api_key=api_key,
            base_url=base_url,
            locale=locale,
        )

    if canonical == HELPERBIRD_PROVIDER:
        return await fetch_helperbird_voices(
            timeout=timeout,
            client=client,
            api_key=api_key,
            base_url=base_url,
            locale=locale,
        )

    raise UnsupportedProviderVoices(
        f"No live voice catalogue is available for provider '{provider}'."
    )
