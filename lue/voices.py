"""Voice catalogue discovery and selection persistence for Lue.

The reader can list the voices a provider actually offers, instead of asking
the user to memorise names from ``VOICES.md``.  The catalogue is provider
specific:

* :data:`SUPPORTED_PROVIDERS` lists the providers with a live catalogue we can
  fetch without guessing: Edge TTS (``edge_tts.list_voices()``), plus Google
  Cloud TTS and Helperbird, whose provider-specific listing calls live in
  :mod:`lue.provider_voices`.  Other providers keep working exactly as before
  with ``--voice``/config defaults; they simply report that no live catalogue
  is available.

Provider-specific network access belongs to :mod:`lue.provider_voices`; this
module owns the cache, the per-provider preference and the exception contract
the reader sees.  :class:`VoiceCatalogueError` is what the overlay renders, so
provider failures are translated here instead of leaking the provider module's
exceptions into the UI.

The fetched list is cached on disk as JSON so opening the overlay is instant
and still works offline.  A successful fetch refreshes the cache; a failed one
falls back to whatever was cached previously.  The voice chosen in the reader
is stored separately (per provider) and is used at startup when the user did
not pass an explicit ``--voice``.

Nothing in this module blocks the event loop: network access is asynchronous
and disk writes are small atomic JSON replacements.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from typing import Any, Iterable, Optional

from . import config, provider_voices

log = logging.getLogger(__name__)

#: Providers that expose a reliable live voice catalogue.
#:
#: ``googlecloud`` and ``helperbird`` are served by :mod:`lue.provider_voices`
#: (live HTTP listing, normalised to the same record shape as Edge).  The
#: canonical name is stored here, so ``--tts google_cloud`` resolves through
#: :data:`_PROVIDER_ALIASES` before this set is consulted.
SUPPORTED_PROVIDERS = frozenset({"edge", "googlecloud", "helperbird"})

#: CLI token -> canonical provider name.
#:
#: The model name used to discover a provider is the module stem
#: (``tts/google_cloud_tts.py`` -> ``--tts google_cloud``), while the provider
#: itself reports ``name == "googlecloud"`` (the key used by ``TTS_VOICES`` and
#: ``Reader.tts_provider_name``).  Both spellings must address the same cache
#: and preference entry, or a voice picked in the reader is never restored by
#: the CLI that wrote it.  Keep this list explicit: guessing aliases (for
#: example by stripping underscores) would silently merge providers that only
#: look similar.
_PROVIDER_ALIASES = {
    "google_cloud": "googlecloud",
    "google-cloud": "googlecloud",
}


def canonical_provider_key(provider: Optional[str]) -> str:
    """Return the stable, lower-case key used for cache and preferences.

    Unknown providers are returned lower-cased and stripped (never rejected),
    so a new provider still gets its own isolated entry.
    """
    key = (provider or "").strip().lower()
    if not key:
        return ""
    return _PROVIDER_ALIASES.get(key, key)

#: Cache schema version.  Bump it only for an incompatible shape; the loader
#: ignores unknown versions and treats them as a miss so a future format can
#: never crash an older reader.
_CACHE_VERSION = 1

#: Preference file schema version (see ``_read_prefs``).
_PREF_VERSION = 1


class VoiceCatalogueError(RuntimeError):
    """The provider's catalogue could not be fetched."""


class UnsupportedVoiceCatalogue(VoiceCatalogueError):
    """The provider has no live catalogue Lue knows how to fetch."""


# ── Small filesystem helpers ───────────────────────────────────────────────


def _atomic_write_json(path: str, payload: Any) -> None:
    """Write *payload* to *path* atomically.

    A crash or a full disk must not truncate the existing catalogue or
    preferences file, so the data goes to a sibling temp file first and is
    moved into place with :func:`os.replace`.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".lue-voices-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _read_json(path: str) -> Optional[dict]:
    """Read a JSON object, returning ``None`` for any unusable file.

    A corrupt or unreadable file is a normal offline/edge condition here: the
    caller can still fetch a fresh catalogue, so this must never raise.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("Could not read %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


# ── Catalogue normalisation and fetching ───────────────────────────────────


def normalize_edge_voices(raw: Iterable[Any]) -> list[dict]:
    """Turn ``edge_tts.list_voices()`` output into Lue's small record shape.

    Records are de-duplicated by ``ShortName`` and sorted by locale then name
    so keyboard navigation is stable between fetches.  Malformed entries are
    skipped instead of failing the whole catalogue.
    """
    voices: list[dict] = []
    seen: set[str] = set()

    for item in raw or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("ShortName") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        voices.append(
            {
                "name": name,
                "locale": str(item.get("Locale") or "").strip(),
                "gender": str(item.get("Gender") or "").strip(),
                "friendly_name": str(
                    item.get("FriendlyName") or item.get("LocaleName") or name
                ).strip(),
            }
        )

    voices.sort(key=lambda v: ((v.get("locale") or "").lower(), v.get("name", "").lower()))
    return voices


async def _list_edge_voices(timeout: Optional[float] = None) -> list[Any]:
    """Call the Edge TTS catalogue endpoint with a bounded wait.

    Imported lazily so a missing optional dependency is reported as a
    catalogue failure (the overlay explains it) rather than breaking import of
    the reader itself.
    """
    try:
        import edge_tts
    except ImportError as exc:  # pragma: no cover - edge-tts is a dependency
        raise VoiceCatalogueError(
            "The 'edge-tts' package is not installed, so voices cannot be listed."
        ) from exc

    budget = config.VOICE_CATALOGUE_TIMEOUT if timeout is None else timeout
    try:
        return await asyncio.wait_for(edge_tts.list_voices(), timeout=budget)
    except asyncio.TimeoutError as exc:
        raise VoiceCatalogueError(
            "Timed out while fetching the Edge voice list."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - network errors are user-facing
        raise VoiceCatalogueError(
            f"Could not fetch the Edge voice list: {exc}"
        ) from exc


async def fetch_catalogue(
    provider: str, timeout: Optional[float] = None
) -> list[dict]:
    """Fetch and normalise the live catalogue for *provider*.

    Edge is handled here; Google Cloud and Helperbird are delegated to
    :mod:`lue.provider_voices`.  That module raises its own exception types,
    which are translated into the two errors the overlay already understands:

    * :class:`UnsupportedVoiceCatalogue` — Lue has no reliable way to list the
      provider's voices;
    * :class:`VoiceCatalogueError` — network, credential or parsing failure
      (the caller keeps its cached list and shows the message).

    The translation is deliberate: the reader must never need to know about
    the provider module's class hierarchy, and a provider error must not leak
    a credential (``provider_voices`` redacts them before raising).
    """
    canonical = canonical_provider_key(provider)

    if canonical == "edge":
        raw = await _list_edge_voices(timeout=timeout)
        voices = normalize_edge_voices(raw)
        if not voices:
            raise VoiceCatalogueError("The Edge voice list was empty.")
        return voices

    if provider_voices.supports_catalogue(canonical):
        try:
            return await provider_voices.fetch_catalogue(
                canonical, timeout=timeout
            )
        except provider_voices.UnsupportedProviderVoices as exc:
            raise UnsupportedVoiceCatalogue(str(exc)) from exc
        except provider_voices.ProviderVoicesError as exc:
            raise VoiceCatalogueError(str(exc)) from exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never crash the reader loop
            raise VoiceCatalogueError(
                f"Could not fetch the {canonical} voice list: {exc}"
            ) from exc

    raise UnsupportedVoiceCatalogue(
        f"No live voice catalogue is available for provider '{provider}'."
    )


def supports_catalogue(provider: Optional[str]) -> bool:
    """Return True when *provider* has a catalogue Lue can fetch."""
    return canonical_provider_key(provider) in SUPPORTED_PROVIDERS


# ── Catalogue cache ────────────────────────────────────────────────────────


def load_cached_catalogue(
    provider: str, cache_file: Optional[str] = None
) -> tuple[list[dict], Optional[float]]:
    """Return ``(voices, fetched_at)`` for *provider* from the disk cache.

    ``([], None)`` is returned when no usable cache exists.  Any malformed
    record is dropped rather than surfaced to the overlay.
    """
    path = cache_file or config.VOICE_CACHE_FILE
    data = _read_json(path)
    if not data or data.get("version") != _CACHE_VERSION:
        return [], None

    providers = data.get("providers")
    if not isinstance(providers, dict):
        return [], None
    entry = providers.get(canonical_provider_key(provider))
    if not isinstance(entry, dict):
        return [], None

    raw_voices = entry.get("voices")
    if not isinstance(raw_voices, list):
        return [], None

    voices: list[dict] = []
    seen: set[str] = set()
    for item in raw_voices:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        voices.append(
            {
                "name": name,
                "locale": str(item.get("locale") or "").strip(),
                "gender": str(item.get("gender") or "").strip(),
                "friendly_name": str(item.get("friendly_name") or name).strip(),
            }
        )

    fetched_at: Optional[float] = None
    raw_time = entry.get("fetched_at")
    if isinstance(raw_time, (int, float)) and raw_time > 0:
        fetched_at = float(raw_time)

    return voices, fetched_at


def save_catalogue(
    provider: str,
    voices: Iterable[dict],
    fetched_at: Optional[float] = None,
    cache_file: Optional[str] = None,
) -> None:
    """Persist *voices* for *provider*, preserving other providers' entries."""
    path = cache_file or config.VOICE_CACHE_FILE
    data = _read_json(path) or {}
    if data.get("version") != _CACHE_VERSION:
        data = {"version": _CACHE_VERSION, "providers": {}}

    providers = data.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    providers[canonical_provider_key(provider)] = {
        "fetched_at": float(fetched_at if fetched_at is not None else time.time()),
        "voices": list(voices),
    }
    data["providers"] = providers
    _atomic_write_json(path, data)


def catalogue_is_stale(
    fetched_at: Optional[float], ttl: Optional[float] = None
) -> bool:
    """Return True when a cached catalogue should be refreshed."""
    if fetched_at is None:
        return True
    if ttl is None:
        ttl = config.VOICE_CACHE_TTL_SECONDS
    return (time.time() - fetched_at) > max(0.0, float(ttl))


# ── Selected voice preferences ────────────────────────────────────────────


def _read_prefs(pref_file: Optional[str]) -> dict:
    path = pref_file or config.VOICE_PREF_FILE
    data = _read_json(path)
    if not data or data.get("version") != _PREF_VERSION:
        return {"version": _PREF_VERSION, "selected": {}}
    selected = data.get("selected")
    if not isinstance(selected, dict):
        selected = {}
    return {"version": _PREF_VERSION, "selected": selected}


def load_selected_voice(
    provider: str, pref_file: Optional[str] = None
) -> Optional[str]:
    """Return the voice last chosen in the reader for *provider*, if any.

    ``provider`` may be either the CLI token or the provider's canonical name;
    both address the same entry (see :func:`canonical_provider_key`).
    """
    key = canonical_provider_key(provider)
    if not key:
        return None
    selected = _read_prefs(pref_file).get("selected", {})
    value = selected.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def save_selected_voice(
    provider: str, voice: str, pref_file: Optional[str] = None
) -> None:
    """Remember *voice* as the reader's choice for *provider*.

    Callers validate/normalise the name; an empty value is ignored so a bad
    selection can never wipe a previously good one.  The provider is stored
    under its canonical key, so ``--tts google_cloud`` and the reader's
    ``googlecloud`` see the same choice.
    """
    name = (voice or "").strip()
    key = canonical_provider_key(provider)
    if not key or not name:
        return
    path = pref_file or config.VOICE_PREF_FILE
    data = _read_prefs(pref_file)
    selected = data.get("selected")
    if not isinstance(selected, dict):
        selected = {}
    selected[key] = name
    data["selected"] = selected
    _atomic_write_json(path, data)


def resolve_startup_voice(
    provider: Optional[str],
    cli_voice: Optional[str] = None,
    pref_file: Optional[str] = None,
) -> Optional[str]:
    """Resolve the voice to open with.

    Precedence is explicit and testable: ``--voice`` on the command line wins
    over the voice saved by the in-reader selector, which in turn leaves the
    provider's own default in place when neither is present.

    An explicit ``--voice`` is returned verbatim and is never checked against
    the catalogue: the cache may be stale, offline or for another provider, and
    a valid name the provider accepts must not be rejected because Lue could
    not list it.
    """
    explicit = (cli_voice or "").strip()
    if explicit:
        return explicit
    if provider:
        return load_selected_voice(provider, pref_file=pref_file)
    return None
