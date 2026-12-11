"""Tests for the voice catalogue and selection persistence (``lue.voices``).

The picker is only trustworthy if three things hold, and each is covered here
without touching the network or the real user data directory:

  - fetching: the provider response is normalised and failures are reported as
    catalogue errors instead of escaping;
  - caching: a fetched list survives restarts, refreshes atomically, tolerates
    corrupt/older files, and keeps other providers' entries;
  - precedence: an explicit ``--voice`` beats a saved selection, which beats
    the provider default (represented by ``None``).
"""

from __future__ import annotations

import asyncio
import json
import os
import time

import pytest

from lue import config, provider_voices, voices


# ── helpers ────────────────────────────────────────────────────────────────


@pytest.fixture
def voice_files(tmp_path, monkeypatch):
    """Point the module defaults at throwaway files."""
    cache_file = tmp_path / "voices.json"
    pref_file = tmp_path / "voice_preferences.json"
    monkeypatch.setattr(config, "VOICE_CACHE_FILE", str(cache_file))
    monkeypatch.setattr(config, "VOICE_PREF_FILE", str(pref_file))
    return cache_file, pref_file


RAW_EDGE = [
    {
        "ShortName": "en-US-JennyNeural",
        "Locale": "en-US",
        "Gender": "Female",
        "FriendlyName": "Microsoft Jenny Online (Natural) - English (United States)",
    },
    {
        "ShortName": "en-GB-RyanNeural",
        "Locale": "en-GB",
        "Gender": "Male",
        "FriendlyName": "Microsoft Ryan Online (Natural) - English (United Kingdom)",
    },
    # Duplicate of the first entry; must be dropped, not shown twice.
    {"ShortName": "en-US-JennyNeural", "Locale": "en-US", "Gender": "Female"},
    # Malformed entries: no usable name.
    {"ShortName": "", "Locale": "en-US"},
    "not a dict",
    {"Locale": "en-US"},
]


# ── normalisation ──────────────────────────────────────────────────────────


class TestNormalisation:
    def test_drops_malformed_and_duplicate_entries(self):
        result = voices.normalize_edge_voices(RAW_EDGE)
        assert [v["name"] for v in result] == [
            "en-GB-RyanNeural",
            "en-US-JennyNeural",
        ]

    def test_sorts_by_locale_then_name(self):
        raw = [
            {"ShortName": "en-US-Zed", "Locale": "en-US"},
            {"ShortName": "de-DE-Alpha", "Locale": "de-DE"},
            {"ShortName": "en-US-Alpha", "Locale": "en-US"},
        ]
        assert [v["name"] for v in voices.normalize_edge_voices(raw)] == [
            "de-DE-Alpha",
            "en-US-Alpha",
            "en-US-Zed",
        ]

    def test_friendly_name_falls_back_to_locale_name_then_name(self):
        result = voices.normalize_edge_voices(
            [
                {"ShortName": "a", "Locale": "en-US", "LocaleName": "English"},
                {"ShortName": "b", "Locale": "en-US"},
            ]
        )
        by_name = {v["name"]: v for v in result}
        assert by_name["a"]["friendly_name"] == "English"
        assert by_name["b"]["friendly_name"] == "b"

    def test_empty_input_is_empty(self):
        assert voices.normalize_edge_voices(None) == []
        assert voices.normalize_edge_voices([]) == []


# ── fetching ───────────────────────────────────────────────────────────────


class TestFetching:
    @pytest.mark.asyncio
    async def test_edge_fetch_normalises_provider_output(self, monkeypatch):
        async def fake_list(timeout=None):
            return RAW_EDGE

        monkeypatch.setattr(voices, "_list_edge_voices", fake_list)
        result = await voices.fetch_catalogue("edge")
        assert [v["name"] for v in result] == [
            "en-GB-RyanNeural",
            "en-US-JennyNeural",
        ]

    @pytest.mark.asyncio
    async def test_empty_provider_response_is_an_error(self, monkeypatch):
        async def fake_list(timeout=None):
            return []

        monkeypatch.setattr(voices, "_list_edge_voices", fake_list)
        with pytest.raises(voices.VoiceCatalogueError, match="empty"):
            await voices.fetch_catalogue("edge")

    @pytest.mark.asyncio
    async def test_unknown_provider_raises_unsupported(self):
        with pytest.raises(voices.UnsupportedVoiceCatalogue):
            await voices.fetch_catalogue("kokoro")

    @pytest.mark.asyncio
    async def test_provider_exception_becomes_catalogue_error(self, monkeypatch):
        import edge_tts

        async def boom():
            raise RuntimeError("network down")

        monkeypatch.setattr(edge_tts, "list_voices", boom)
        with pytest.raises(voices.VoiceCatalogueError, match="network down"):
            await voices.fetch_catalogue("edge")

    @pytest.mark.asyncio
    async def test_timeout_is_bounded_and_reported(self, monkeypatch):
        import edge_tts

        async def hangs():
            await asyncio.sleep(5)

        monkeypatch.setattr(edge_tts, "list_voices", hangs)
        with pytest.raises(voices.VoiceCatalogueError, match="Timed out"):
            await voices.fetch_catalogue("edge", timeout=0.01)

    def test_supports_catalogue_matches_supported_providers(self):
        assert voices.supports_catalogue("edge")
        assert voices.supports_catalogue("googlecloud")
        assert voices.supports_catalogue("google_cloud")
        assert voices.supports_catalogue("helperbird")
        assert not voices.supports_catalogue("kokoro")
        assert not voices.supports_catalogue("")
        assert not voices.supports_catalogue(None)

    @pytest.mark.asyncio
    async def test_provider_catalogue_is_delegated_and_key_is_canonical(
        self, monkeypatch
    ):
        calls = []

        async def fake_fetch(provider, timeout=None):
            calls.append((provider, timeout))
            return [
                {
                    "name": "en-US-Chirp3-HD-Aoede",
                    "locale": "en-US",
                    "gender": "Female",
                    "friendly_name": "Chirp3-HD-Aoede",
                }
            ]

        monkeypatch.setattr(
            provider_voices, "fetch_catalogue", fake_fetch
        )

        result = await voices.fetch_catalogue("google_cloud", timeout=7)

        # One entry point, canonical provider, timeout forwarded.
        assert calls == [("googlecloud", 7)]
        assert [v["name"] for v in result] == ["en-US-Chirp3-HD-Aoede"]

    @pytest.mark.asyncio
    async def test_provider_auth_error_becomes_catalogue_error(
        self, monkeypatch
    ):
        async def fake_fetch(provider, timeout=None):
            raise provider_voices.ProviderVoicesAuthError(
                "No Helperbird API key found. Set HELPERBIRD_API_KEY to list voices."
            )

        monkeypatch.setattr(
            provider_voices, "fetch_catalogue", fake_fetch
        )

        with pytest.raises(voices.VoiceCatalogueError) as excinfo:
            await voices.fetch_catalogue("helperbird")

        # The reader only knows VoiceCatalogueError; the provider type must
        # not escape (and the message stays actionable).
        assert not isinstance(excinfo.value, voices.UnsupportedVoiceCatalogue)
        assert "HELPERBIRD_API_KEY" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_google_without_key_reports_the_env_var(
        self, monkeypatch
    ):
        for var in ("LUE_GOOGLE_TTS_API_KEY", "GOOGLE_CLOUD_TTS_API_KEY"):
            monkeypatch.delenv(var, raising=False)

        with pytest.raises(voices.VoiceCatalogueError) as excinfo:
            await voices.fetch_catalogue("googlecloud")

        message = str(excinfo.value)
        assert "LUE_GOOGLE_TTS_API_KEY" in message
        assert "GOOGLE_CLOUD_TTS_API_KEY" in message

    @pytest.mark.asyncio
    async def test_provider_unsupported_error_becomes_unsupported_catalogue(
        self, monkeypatch
    ):
        async def fake_fetch(provider, timeout=None):
            raise provider_voices.UnsupportedProviderVoices(
                f"No live voice catalogue is available for provider '{provider}'."
            )

        monkeypatch.setattr(
            provider_voices, "fetch_catalogue", fake_fetch
        )

        with pytest.raises(voices.UnsupportedVoiceCatalogue):
            await voices.fetch_catalogue("googlecloud")


# ── catalogue cache ────────────────────────────────────────────────────────


class TestCatalogueCache:
    def test_round_trip(self, voice_files):
        now = time.time()
        records = voices.normalize_edge_voices(RAW_EDGE)
        voices.save_catalogue("edge", records, fetched_at=now)

        loaded, fetched_at = voices.load_cached_catalogue("edge")
        assert [v["name"] for v in loaded] == [v["name"] for v in records]
        assert fetched_at == pytest.approx(now)

    def test_missing_cache_is_a_miss(self, voice_files):
        assert voices.load_cached_catalogue("edge") == ([], None)

    def test_corrupt_cache_is_a_miss(self, voice_files):
        cache_file, _ = voice_files
        cache_file.write_text("{ this is not json", encoding="utf-8")
        assert voices.load_cached_catalogue("edge") == ([], None)

    def test_unknown_version_is_a_miss(self, voice_files):
        cache_file, _ = voice_files
        cache_file.write_text(
            json.dumps({"version": 999, "providers": {"edge": {"voices": [
                {"name": "en-US-JennyNeural"}]}}}),
            encoding="utf-8",
        )
        assert voices.load_cached_catalogue("edge") == ([], None)

    def test_duplicate_and_malformed_records_are_dropped_on_load(self, voice_files):
        cache_file, _ = voice_files
        cache_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "providers": {
                        "edge": {
                            "fetched_at": time.time(),
                            "voices": [
                                {"name": "en-US-JennyNeural", "locale": "en-US"},
                                {"name": "en-US-JennyNeural", "locale": "en-US"},
                                {"name": ""},
                                {"name": "de-DE-KatjaNeural"},
                                "junk",
                            ],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        loaded, _ = voices.load_cached_catalogue("edge")
        assert [v["name"] for v in loaded] == [
            "en-US-JennyNeural",
            "de-DE-KatjaNeural",
        ]

    def test_saving_one_provider_preserves_another(self, voice_files):
        voices.save_catalogue(
            "edge", [{"name": "en-US-JennyNeural", "locale": "en-US"}]
        )
        voices.save_catalogue(
            "helperbird", [{"name": "en-US-AriaNeural", "locale": "en-US"}]
        )

        edge, _ = voices.load_cached_catalogue("edge")
        helperbird, _ = voices.load_cached_catalogue("helperbird")
        assert [v["name"] for v in edge] == ["en-US-JennyNeural"]
        assert [v["name"] for v in helperbird] == ["en-US-AriaNeural"]

    def test_atomic_write_leaves_no_temp_files(self, voice_files):
        cache_file, _ = voice_files
        voices.save_catalogue("edge", [{"name": "en-US-JennyNeural"}])
        leftovers = [
            name
            for name in os.listdir(cache_file.parent)
            if name.startswith(".lue-voices-")
        ]
        assert leftovers == []
        assert cache_file.exists()

    def test_staleness_uses_ttl(self):
        now = time.time()
        assert not voices.catalogue_is_stale(now, ttl=60)
        assert voices.catalogue_is_stale(now - 61, ttl=60)
        assert voices.catalogue_is_stale(None, ttl=60)
        # Negative TTLs are clamped: an ancient timestamp is still stale.
        assert voices.catalogue_is_stale(now - 1, ttl=-5)

    def test_ttl_defaults_to_config(self, monkeypatch):
        monkeypatch.setattr(config, "VOICE_CACHE_TTL_SECONDS", 10)
        assert voices.catalogue_is_stale(time.time() - 11)
        assert not voices.catalogue_is_stale(time.time())


# ── selected-voice preferences ─────────────────────────────────────────────


class TestPreferences:
    def test_round_trip_per_provider(self, voice_files):
        voices.save_selected_voice("edge", "en-GB-RyanNeural")
        voices.save_selected_voice("edge", "en-US-JennyNeural")
        voices.save_selected_voice("helperbird", "en-US-AriaNeural")

        assert voices.load_selected_voice("edge") == "en-US-JennyNeural"
        assert voices.load_selected_voice("helperbird") == "en-US-AriaNeural"
        assert voices.load_selected_voice("kokoro") is None
        assert voices.load_selected_voice("") is None

    def test_empty_values_never_wipe_a_good_choice(self, voice_files):
        voices.save_selected_voice("edge", "en-US-JennyNeural")
        voices.save_selected_voice("edge", "   ")
        voices.save_selected_voice("", "en-US-AriaNeural")
        assert voices.load_selected_voice("edge") == "en-US-JennyNeural"

    def test_missing_and_corrupt_files_read_as_none(self, voice_files):
        assert voices.load_selected_voice("edge") is None
        pref_file, _ = voice_files
        pref_file.write_text("not json at all", encoding="utf-8")
        assert voices.load_selected_voice("edge") is None

    def test_unknown_version_is_ignored(self, voice_files):
        pref_file, _ = voice_files
        pref_file.write_text(
            json.dumps({"version": 999, "selected": {"edge": "old"}}),
            encoding="utf-8",
        )
        assert voices.load_selected_voice("edge") is None

    def test_save_creates_missing_parent_directory(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "prefs.json"
        voices.save_selected_voice("edge", "en-US-JennyNeural", pref_file=str(path))
        assert voices.load_selected_voice("edge", pref_file=str(path)) == (
            "en-US-JennyNeural"
        )


# ── startup precedence ─────────────────────────────────────────────────────


class TestStartupPrecedence:
    def test_explicit_voice_wins_over_saved_selection(self, voice_files):
        voices.save_selected_voice("edge", "en-US-JennyNeural")
        assert (
            voices.resolve_startup_voice("edge", "en-GB-RyanNeural")
            == "en-GB-RyanNeural"
        )

    def test_explicit_voice_is_used_even_for_unsupported_providers(self, voice_files):
        assert voices.resolve_startup_voice("kokoro", "af_heart") == "af_heart"

    def test_saved_selection_is_used_when_no_explicit_voice(self, voice_files):
        voices.save_selected_voice("edge", "en-US-JennyNeural")
        assert voices.resolve_startup_voice("edge", None) == "en-US-JennyNeural"
        assert voices.resolve_startup_voice("edge", "   ") == "en-US-JennyNeural"

    def test_saved_selection_is_scoped_to_its_provider(self, voice_files):
        voices.save_selected_voice("edge", "en-US-JennyNeural")
        assert voices.resolve_startup_voice("kokoro", None) is None

    def test_no_voice_leaves_provider_default(self, voice_files):
        assert voices.resolve_startup_voice("edge", None) is None
        assert voices.resolve_startup_voice(None, None) is None


# ── provider aliases ───────────────────────────────────────────────────────


class TestProviderAliases:
    """``--tts google_cloud`` and the provider's ``googlecloud`` must agree.

    The CLI discovers providers from the module stem, while the provider
    reports ``name == "googlecloud"``.  If the two spellings did not share one
    key, a voice picked in the reader would never be restored on the next
    launch -- silently, because both writes succeed.
    """

    def test_canonical_key_normalises_case_whitespace_and_aliases(self):
        assert voices.canonical_provider_key("google_cloud") == "googlecloud"
        assert voices.canonical_provider_key("google-cloud") == "googlecloud"
        assert voices.canonical_provider_key(" Google_Cloud ") == "googlecloud"
        assert voices.canonical_provider_key("EDGE") == "edge"
        # Unknown providers are normalised, never merged by guessing.
        assert voices.canonical_provider_key("google") == "google"
        assert voices.canonical_provider_key("piper_tts") == "piper_tts"

    def test_empty_provider_has_no_key(self):
        assert voices.canonical_provider_key(None) == ""
        assert voices.canonical_provider_key("") == ""
        assert voices.canonical_provider_key("   ") == ""

    def test_selection_saved_from_the_cli_token_is_read_by_the_reader(
        self, voice_files
    ):
        voices.save_selected_voice("google_cloud", "en-US-Chirp3-HD-Aoede")
        # The reader's provider name, and the reverse direction.
        assert voices.load_selected_voice("googlecloud") == "en-US-Chirp3-HD-Aoede"
        assert (
            voices.resolve_startup_voice("google_cloud", None)
            == "en-US-Chirp3-HD-Aoede"
        )

        voices.save_selected_voice("googlecloud", "en-GB-Chirp3-HD-Charon")
        assert voices.resolve_startup_voice("google_cloud", None) == (
            "en-GB-Chirp3-HD-Charon"
        )

    def test_cache_is_shared_between_the_two_spellings(self, voice_files):
        voices.save_catalogue(
            "google_cloud",
            [{"name": "en-US-Chirp3-HD-Aoede", "locale": "en-US",
              "gender": "Female", "friendly_name": "Aoede"}],
        )
        cached, _ = voices.load_cached_catalogue("googlecloud")
        assert [v["name"] for v in cached] == ["en-US-Chirp3-HD-Aoede"]

    def test_alias_does_not_merge_a_different_provider(self, voice_files):
        voices.save_selected_voice("google_cloud", "en-US-Chirp3-HD-Aoede")
        assert voices.load_selected_voice("google") is None
        assert voices.load_selected_voice("edge") is None
