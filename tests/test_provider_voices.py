"""Tests for the live provider catalogue fetchers (``lue.provider_voices``).

Everything here is offline: requests go through a fake client, so the suite
verifies the wire contract (URL, auth placement, timeout, error mapping)
without a credential or a network round trip.  The shared cache/preferences
layer is deliberately *not* exercised — ``lue.voices`` owns it and has its own
tests; this module is only fetch + normalise.

Coverage focuses on the things that would silently produce a bad picker:

  - Google: ``languageCodes``/``ssmlGender`` normalisation, and filtering the
    bare Gemini speaker names that need a ``modelName`` the synthesizer does
    not send;
  - Helperbird: Azure PascalCase records (``ShortName``/``Locale``/``Gender``/
    ``LocaleName``), the usual missing ``FriendlyName``, and the plausible
    envelope variations;
  - error handling: no key, rejected key, invalid JSON, unexpected payload,
    timeout, and redaction of a key echoed by a transport exception.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from lue import provider_voices as pv


# ── Fakes ──────────────────────────────────────────────────────────────────


class FakeResponse:
    """Minimal httpx-like response with a configurable JSON body."""

    def __init__(
        self,
        status_code: int = 200,
        payload: Any = None,
        *,
        json_error: Exception | None = None,
        text: str | None = None,
    ):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


class FakeClient:
    """Records GET calls and replays queued responses/exceptions."""

    def __init__(self, *responses: Any):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []
        self.closed = False

    async def get(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        if not self.responses:
            raise AssertionError("unexpected extra HTTP request")
        result = self.responses.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    async def aclose(self):
        self.closed = True


class HangingClient:
    """A client whose request never completes within a test's budget."""

    async def get(self, url: str, **kwargs):
        await asyncio.sleep(5)


@pytest.fixture
def clean_keys(monkeypatch):
    """Ensure no real credential is used and a test starts from a blank slate."""
    for var in (*pv.GOOGLE_API_KEY_ENV_VARS, pv.HELPERBIRD_API_KEY_ENV):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(pv.GOOGLE_BASE_URL_ENV, raising=False)
    monkeypatch.delenv(pv.HELPERBIRD_BASE_URL_ENV, raising=False)


# ── Google payloads ────────────────────────────────────────────────────────

GOOGLE_RAW = {
    "voices": [
        {
            "name": "en-US-Chirp3-HD-Aoede",
            "languageCodes": ["en-US"],
            "ssmlGender": "FEMALE",
            "naturalSampleRateHertz": 24000,
        },
        {
            "name": "en-GB-Chirp3-HD-Kore",
            "languageCodes": ["en-GB"],
            "ssmlGender": "FEMALE",
            "naturalSampleRateHertz": 24000,
        },
        {
            "name": "de-DE-Standard-A",
            "languageCodes": ["de-DE"],
            "ssmlGender": "MALE",
            "naturalSampleRateHertz": 24000,
        },
        # Duplicate: the catalogue must not list the same name twice.
        {
            "name": "en-GB-Chirp3-HD-Kore",
            "languageCodes": ["en-GB"],
            "ssmlGender": "FEMALE",
        },
        # Bare Gemini speaker: listed by the API but unusable without
        # modelName in the synthesis request, so it must not be selectable.
        {
            "name": "Achernar",
            "languageCodes": ["en-US"],
            "ssmlGender": "FEMALE",
            "naturalSampleRateHertz": 24000,
        },
        {
            "name": "Aoede",
            "languageCodes": ["en-US"],
            "ssmlGender": "FEMALE",
            "naturalSampleRateHertz": 24000,
        },
        # Malformed entries are skipped, not fatal.
        "not a voice",
        {"languageCodes": ["en-US"]},
        42,
    ]
}


class TestGoogleNormalisation:
    def test_prefixed_voices_are_normalised_and_sorted(self):
        result = pv.normalize_google_voices(GOOGLE_RAW)
        assert [v["name"] for v in result] == [
            "de-DE-Standard-A",
            "en-GB-Chirp3-HD-Kore",
            "en-US-Chirp3-HD-Aoede",
        ]

    def test_bare_gemini_speaker_names_are_filtered(self):
        """Bare names need ``modelName``; the synthesizer only sends a name."""
        names = {v["name"] for v in pv.normalize_google_voices(GOOGLE_RAW)}
        assert "Achernar" not in names
        assert "Aoede" not in names

    def test_language_codes_and_gender_are_read(self):
        by_name = {v["name"]: v for v in pv.normalize_google_voices(GOOGLE_RAW)}
        aoede = by_name["en-US-Chirp3-HD-Aoede"]
        assert aoede["locale"] == "en-US"
        assert aoede["gender"] == "Female"
        # Google has no friendly-name field: the locale-free suffix is used.
        assert aoede["friendly_name"] == "Chirp3-HD-Aoede"

        assert by_name["de-DE-Standard-A"]["gender"] == "Male"

    def test_only_bare_voices_yields_an_empty_list(self):
        raw = {"voices": [{"name": "Achernar", "languageCodes": ["en-US"]}]}
        assert pv.normalize_google_voices(raw) == []

    def test_lowercase_region_name_keeps_its_catalogue_locale(self):
        """``fil-ph-Neural2-A`` is listed with ``fil-PH``; both stay usable."""
        result = pv.normalize_google_voices(
            {
                "voices": [
                    {
                        "name": "fil-ph-Neural2-A",
                        "languageCodes": ["fil-PH"],
                        "ssmlGender": "FEMALE",
                    }
                ]
            }
        )
        assert result == [
            {
                "name": "fil-ph-Neural2-A",
                "locale": "fil-PH",
                "gender": "Female",
                "friendly_name": "Neural2-A",
            }
        ]

    def test_every_record_has_exactly_the_overlay_keys(self):
        for record in pv.normalize_google_voices(GOOGLE_RAW):
            assert set(record) == {"name", "locale", "gender", "friendly_name"}

    def test_flat_voice_list_and_single_record_are_accepted(self):
        single = pv.normalize_google_voices(
            {"name": "en-AU-Standard-B", "languageCodes": ["en-AU"]}
        )
        assert [v["name"] for v in single] == ["en-AU-Standard-B"]
        flat = pv.normalize_google_voices([{"name": "en-NZ-Standard-A"}])
        assert [v["name"] for v in flat] == ["en-NZ-Standard-A"]
        assert flat[0]["locale"] == "en-NZ"


# ── Helperbird payloads ────────────────────────────────────────────────────

# The relay forwards Azure's voice objects verbatim: PascalCase keys and
# LocaleName, with FriendlyName usually absent.
HELPERBIRD_RAW = [
    {
        "Name": "Microsoft Aria Online (Natural) - English (United States)",
        "ShortName": "en-US-AriaNeural",
        "Gender": "Female",
        "Locale": "en-US",
        "LocaleName": "English (United States)",
        "SuggestedCodec": "audio-24khz-48kbitrate-mono-mp3",
        "Status": "GA",
    },
    {
        "Name": "Microsoft Sonia Online (Natural) - English (United Kingdom)",
        "ShortName": "en-GB-SoniaNeural",
        "Gender": "Female",
        "Locale": "en-GB",
        "LocaleName": "English (United Kingdom)",
    },
    {
        "Name": "Microsoft Katja Online (Natural) - German (Germany)",
        "ShortName": "de-DE-KatjaNeural",
        "Gender": "Female",
        "Locale": "de-DE",
        "LocaleName": "German (Germany)",
    },
    # Lower-case shape some deployment builds may emit.
    {
        "name": "fr-FR-DeniseNeural",
        "locale": "fr-FR",
        "gender": "female",
    },
    # String-only entry (a bare list of names is still plausible).
    "en-IT-ElsaNeural",
    # Malformed entries: dropped without losing the rest.
    {"Locale": "en-US", "Gender": "Female"},
    42,
    None,
]


class TestHelperbirdNormalisation:
    def test_azure_pascal_case_records(self):
        result = pv.normalize_helperbird_voices(HELPERBIRD_RAW)
        by_name = {v["name"]: v for v in result}
        assert set(by_name) == {
            "de-DE-KatjaNeural",
            "en-GB-SoniaNeural",
            "en-US-AriaNeural",
            "en-IT-ElsaNeural",
            "fr-FR-DeniseNeural",
        }
        aria = by_name["en-US-AriaNeural"]
        assert aria["locale"] == "en-US"
        assert aria["gender"] == "Female"
        # FriendlyName is absent in the relayed payload; LocaleName is the
        # documented fallback.
        assert aria["friendly_name"] == "English (United States)"

    def test_lowercase_and_string_entries_are_accepted(self):
        by_name = {
            v["name"]: v
            for v in pv.normalize_helperbird_voices(HELPERBIRD_RAW)
        }
        assert by_name["fr-FR-DeniseNeural"]["gender"] == "Female"
        assert by_name["en-IT-ElsaNeural"]["locale"] == "en-IT"
        assert by_name["en-IT-ElsaNeural"]["friendly_name"] == "en-IT-ElsaNeural"

    def test_sorted_by_locale_then_name(self):
        result = pv.normalize_helperbird_voices(HELPERBIRD_RAW)
        assert [v["name"] for v in result] == [
            "de-DE-KatjaNeural",
            "en-GB-SoniaNeural",
            "en-IT-ElsaNeural",
            "en-US-AriaNeural",
            "fr-FR-DeniseNeural",
        ]

    @pytest.mark.parametrize(
        "payload",
        [
            {"voices": HELPERBIRD_RAW},
            {"data": HELPERBIRD_RAW},
            {"data": {"voices": HELPERBIRD_RAW}},
            {"items": HELPERBIRD_RAW},
            {"en-US": HELPERBIRD_RAW[:1], "en-GB": HELPERBIRD_RAW[1:2]},
        ],
    )
    def test_plausible_envelopes_are_unwrapped(self, payload):
        names = {v["name"] for v in pv.normalize_helperbird_voices(payload)}
        assert "en-US-AriaNeural" in names

    @pytest.mark.parametrize(
        "payload",
        [
            None,
            {},
            "just a string",
            42,
            {"error": {"code": "unauthorized", "message": "Missing X-API-Key"}},
            {"detail": "Not Found"},
            {"unexpected": "shape", "version": 2},
        ],
    )
    def test_unrecognised_payload_is_empty_not_fatal(self, payload):
        assert pv.normalize_helperbird_voices(payload) == []

    def test_duplicate_names_are_collapsed(self):
        raw = [HELPERBIRD_RAW[0], dict(HELPERBIRD_RAW[0])]
        assert len(pv.normalize_helperbird_voices(raw)) == 1


# ── Google fetching ────────────────────────────────────────────────────────


class TestGoogleFetch:
    @pytest.mark.asyncio
    async def test_uses_key_query_and_base_url(self, clean_keys, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "google-secret-key")
        client = FakeClient(FakeResponse(payload=GOOGLE_RAW))

        result = await pv.fetch_google_voices(client=client)

        url, kwargs = client.calls[0]
        assert url == "https://texttospeech.googleapis.com/v1/voices"
        assert kwargs["params"] == {"key": "google-secret-key"}
        # The key is a query parameter, never a static header.
        assert "X-API-Key" not in kwargs["headers"]
        assert [v["name"] for v in result] == [
            "de-DE-Standard-A",
            "en-GB-Chirp3-HD-Kore",
            "en-US-Chirp3-HD-Aoede",
        ]

    @pytest.mark.asyncio
    async def test_fallback_key_env_and_base_url_override(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("GOOGLE_CLOUD_TTS_API_KEY", "fallback-key")
        monkeypatch.setenv("LUE_GOOGLE_TTS_BASE_URL", "https://tts.example/v1/")
        client = FakeClient(FakeResponse(payload=GOOGLE_RAW))

        await pv.fetch_google_voices(client=client)

        url, kwargs = client.calls[0]
        assert url == "https://tts.example/v1/voices"
        assert kwargs["params"]["key"] == "fallback-key"

    @pytest.mark.asyncio
    async def test_locale_filter_is_forwarded(self, clean_keys, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "k")
        client = FakeClient(FakeResponse(payload=GOOGLE_RAW))

        await pv.fetch_google_voices(client=client, locale="en-GB")

        assert client.calls[0][1]["params"] == {
            "key": "k",
            "languageCode": "en-GB",
        }

    @pytest.mark.asyncio
    async def test_missing_key_names_the_env_var(self, clean_keys):
        with pytest.raises(pv.ProviderVoicesAuthError) as excinfo:
            await pv.fetch_google_voices()

        message = str(excinfo.value)
        assert "LUE_GOOGLE_TTS_API_KEY" in message
        assert "GOOGLE_CLOUD_TTS_API_KEY" in message

    @pytest.mark.asyncio
    async def test_http_error_keeps_detail_and_status(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "google-secret-key")
        client = FakeClient(
            FakeResponse(
                400,
                payload={
                    "error": {
                        "code": 400,
                        "message": "API key not valid. Please pass a valid API key.",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )
        )

        with pytest.raises(pv.ProviderVoicesError) as excinfo:
            await pv.fetch_google_voices(client=client)

        assert excinfo.value.status_code == 400
        assert "400" in str(excinfo.value)
        assert "not valid" in str(excinfo.value)
        assert "google-secret-key" not in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_only_bare_speakers_is_an_empty_catalogue_error(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "k")
        client = FakeClient(
            FakeResponse(payload={"voices": [{"name": "Aoede"}]})
        )

        with pytest.raises(pv.ProviderVoicesError, match="empty"):
            await pv.fetch_google_voices(client=client)

    @pytest.mark.asyncio
    async def test_unrecognised_payload_is_an_error_not_an_empty_list(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "k")
        client = FakeClient(
            FakeResponse(payload={"error": {"message": "backend exploded"}})
        )

        with pytest.raises(pv.ProviderVoicesError, match="unrecognised"):
            await pv.fetch_google_voices(client=client)

    @pytest.mark.asyncio
    async def test_invalid_json_is_reported(self, clean_keys, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "k")
        client = FakeClient(
            FakeResponse(payload=None, json_error=ValueError("bad json"))
        )

        with pytest.raises(pv.ProviderVoicesError, match="invalid JSON"):
            await pv.fetch_google_voices(client=client)

    @pytest.mark.asyncio
    async def test_timeout_is_bounded(self, clean_keys, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "k")

        with pytest.raises(pv.ProviderVoicesError, match="Timed out"):
            await pv.fetch_google_voices(client=HangingClient(), timeout=0.01)


# ── Helperbird fetching ────────────────────────────────────────────────────


class TestHelperbirdFetch:
    @pytest.mark.asyncio
    async def test_uses_x_api_key_header_and_default_relay(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "helperbird-secret")
        client = FakeClient(FakeResponse(payload=HELPERBIRD_RAW))

        result = await pv.fetch_helperbird_voices(client=client)

        url, kwargs = client.calls[0]
        assert url == "https://tts2.harhara.eu/v1/voices"
        assert kwargs["headers"]["X-API-Key"] == "helperbird-secret"
        assert kwargs["params"] is None
        assert result[0]["friendly_name"] == "German (Germany)"

    @pytest.mark.asyncio
    async def test_legacy_tts_base_url_is_unwrapped(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "k")
        monkeypatch.setenv("HELPERBIRD_BASE_URL", "https://relay.test/tts")
        client = FakeClient(FakeResponse(payload=HELPERBIRD_RAW))

        await pv.fetch_helperbird_voices(client=client)

        assert client.calls[0][0] == "https://relay.test/v1/voices"

    @pytest.mark.asyncio
    async def test_header_rejection_is_not_retried_with_query_key(
        self, clean_keys, monkeypatch
    ):
        """The catalogue endpoint authenticates by header only.

        A 401/403 must surface immediately: the relay's `/v1/voices` route
        does not accept `?key=`, and Lue never puts a credential in a URL.
        """
        monkeypatch.setenv("HELPERBIRD_API_KEY", "helperbird-secret")
        client = FakeClient(
            FakeResponse(
                401,
                payload={"error": {"message": "Missing X-API-Key header"}},
            )
        )

        with pytest.raises(pv.ProviderVoicesAuthError) as excinfo:
            await pv.fetch_helperbird_voices(client=client)

        assert len(client.calls) == 1
        url, kwargs = client.calls[0]
        assert "key" not in (kwargs.get("params") or {})
        assert "helperbird-secret" not in url
        assert kwargs["headers"]["X-API-Key"] == "helperbird-secret"
        assert "HELPERBIRD_API_KEY" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_rejected_key_names_env_without_echoing_it(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "helperbird-secret")
        client = FakeClient(
            FakeResponse(403, payload={"error": {"message": "Invalid API key"}})
        )

        with pytest.raises(pv.ProviderVoicesAuthError) as excinfo:
            await pv.fetch_helperbird_voices(client=client)

        message = str(excinfo.value)
        assert "HELPERBIRD_API_KEY" in message
        assert "403" in message
        assert "helperbird-secret" not in message
        assert len(client.calls) == 1

    @pytest.mark.asyncio
    async def test_missing_key_names_the_env_var(self, clean_keys):
        with pytest.raises(pv.ProviderVoicesAuthError) as excinfo:
            await pv.fetch_helperbird_voices()

        assert "HELPERBIRD_API_KEY" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_locale_filter_is_forwarded(self, clean_keys, monkeypatch):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "k")
        client = FakeClient(FakeResponse(payload=HELPERBIRD_RAW))

        await pv.fetch_helperbird_voices(client=client, locale="en-US")

        assert client.calls[0][1]["params"] == {"locale": "en-US"}

    @pytest.mark.asyncio
    async def test_transport_error_redacts_a_leaked_key(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "helperbird-secret")
        client = FakeClient(
            RuntimeError(
                "connect failed for https://relay.test/v1/voices"
                "?key=helperbird-secret"
            )
        )

        with pytest.raises(pv.ProviderVoicesError) as excinfo:
            await pv.fetch_helperbird_voices(client=client)

        message = str(excinfo.value)
        assert "helperbird-secret" not in message
        assert "***" in message

    @pytest.mark.asyncio
    async def test_error_body_that_echoes_the_key_is_redacted(
        self, clean_keys, monkeypatch
    ):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "helperbird-secret")
        client = FakeClient(
            FakeResponse(
                500,
                payload={
                    "error": {"message": "upstream failed for key helperbird-secret"}
                },
            )
        )

        with pytest.raises(pv.ProviderVoicesError) as excinfo:
            await pv.fetch_helperbird_voices(client=client)

        assert "helperbird-secret" not in str(excinfo.value)
        assert excinfo.value.status_code == 500


# ── Dispatcher / identity ──────────────────────────────────────────────────


class TestDispatcher:
    def test_supported_providers_and_aliases(self):
        assert pv.supports_catalogue("googlecloud")
        assert pv.supports_catalogue("google_cloud")
        assert pv.supports_catalogue("google-cloud")
        assert pv.supports_catalogue("HELPERBIRD")
        assert not pv.supports_catalogue("edge")
        assert not pv.supports_catalogue("")
        assert not pv.supports_catalogue(None)

    def test_canonical_key_matches_voices_aliases(self):
        assert pv.canonical_provider_key(" Google_Cloud ") == "googlecloud"
        assert pv.canonical_provider_key("helperbird") == "helperbird"
        # Unknown providers are normalised, never merged by guessing.
        assert pv.canonical_provider_key("google") == "google"

    def test_catalogue_providers(self):
        assert pv.catalogue_providers() == ("googlecloud", "helperbird")

    @pytest.mark.asyncio
    async def test_dispatches_to_google(self, clean_keys, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "k")
        client = FakeClient(FakeResponse(payload=GOOGLE_RAW))

        result = await pv.fetch_catalogue("google_cloud", client=client)

        assert result
        assert client.calls[0][0].endswith("/v1/voices")

    @pytest.mark.asyncio
    async def test_dispatches_to_helperbird(self, clean_keys, monkeypatch):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "k")
        client = FakeClient(FakeResponse(payload=HELPERBIRD_RAW))

        result = await pv.fetch_catalogue("helperbird", client=client)

        assert result
        assert client.calls[0][0].endswith("/v1/voices")

    @pytest.mark.asyncio
    async def test_unknown_provider_raises_unsupported(self):
        with pytest.raises(pv.UnsupportedProviderVoices):
            await pv.fetch_catalogue("kokoro")

    def test_endpoint_helpers_normalise_prefixes(self):
        assert pv.google_voices_url("https://g/v1") == "https://g/v1/voices"
        assert pv.google_voices_url("https://g/") == "https://g/v1/voices"
        assert (
            pv.helperbird_voices_url("https://h/tts")
            == "https://h/v1/voices"
        )
        assert (
            pv.helperbird_voices_url("https://h/v1")
            == "https://h/v1/voices"
        )
        assert (
            pv.helperbird_voices_url("https://h/v1/voices")
            == "https://h/v1/voices"
        )
