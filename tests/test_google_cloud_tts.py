"""Unit tests for the Google Cloud TTS provider.

Covers initialization gating (API key precedence / dependency), the REST
payload and query-string auth, base64 ``audioContent`` decoding, 5000-**byte**
chunking (including multibyte text), and timeout / retry behaviour. No test
touches the network.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import random
import re
import warnings
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from lue import config
from lue.content_parser import is_speakable_for_tts
from lue.tts.google_cloud_tts import GoogleCloudAPIError, GoogleCloudTTS
from lue.tts_cache import TTSCache


# ── Helpers ────────────────────────────────────────────────────────────────

def make_response(
    status: int = 200,
    json_data: dict | None = None,
    headers: dict | None = None,
    content_type: str = "application/json",
):
    """Build a mock httpx-like response."""
    resp = Mock()
    resp.status_code = status
    resp.headers = {"content-type": content_type}
    if headers:
        resp.headers.update(headers)
    resp.content = b""
    resp.text = "" if json_data is None else str(json_data)
    resp.json = Mock(return_value=json_data if json_data is not None else {})
    resp.request = Mock()
    return resp


def synthesis_payload(audio: bytes = b"MP3DATA") -> dict:
    """Build a successful ``v1/text:synthesize`` JSON body."""
    return {"audioContent": base64.b64encode(audio).decode()}


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def tts(mock_console: Mock) -> GoogleCloudTTS:
    """Return an initialised GoogleCloudTTS instance with a mock console/client."""
    instance = GoogleCloudTTS(mock_console)
    instance.initialized = True
    instance._api_key = "test-key"
    instance.client = AsyncMock()
    return instance


# ── Identity / capability ──────────────────────────────────────────────────

class TestIdentity:
    def test_name_matches_provider(self, mock_console):
        assert GoogleCloudTTS(mock_console).name == "googlecloud"

    def test_output_format(self, mock_console):
        assert GoogleCloudTTS(mock_console).output_format == "mp3"

    def test_supports_word_timing_is_false(self, mock_console):
        """Timepoints are not requested, so sentence timing is used."""
        assert GoogleCloudTTS(mock_console).supports_word_timing is False

    def test_default_voice(self, mock_console):
        assert GoogleCloudTTS(mock_console).voice == "en-US-Chirp3-HD-Aoede"

    def test_default_voice_in_config(self):
        assert config.TTS_VOICES["googlecloud"] == "en-US-Chirp3-HD-Aoede"

    def test_explicit_voice_overrides_default(self, mock_console):
        instance = GoogleCloudTTS(mock_console, voice="en-GB-Chirp3-HD-Kore")
        assert instance.voice == "en-GB-Chirp3-HD-Kore"

    def test_language_code_derived_from_voice(self, mock_console):
        assert GoogleCloudTTS(
            mock_console, voice="en-GB-Chirp3-HD-Kore"
        )._language_code == "en-GB"

    def test_default_language_code(self, mock_console):
        assert GoogleCloudTTS(mock_console)._language_code == "en-US"

    def test_lang_locale_overrides_voice(self, mock_console):
        instance = GoogleCloudTTS(
            mock_console, voice="en-US-Chirp3-HD-Aoede", lang="en-AU"
        )
        assert instance._language_code == "en-AU"

    def test_non_locale_lang_is_ignored(self, mock_console):
        instance = GoogleCloudTTS(mock_console, lang="english")
        assert instance._language_code == "en-US"

    def test_language_code_env_override(self, mock_console, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_LANGUAGE_CODE", "en-IN")
        assert GoogleCloudTTS(
            mock_console, voice="en-US-Chirp3-HD-Aoede"
        )._language_code == "en-IN"


# ── _should_retry ──────────────────────────────────────────────────────────

class TestShouldRetry:
    def test_timeouts_retry(self):
        assert GoogleCloudTTS._should_retry(asyncio.TimeoutError()) is True
        assert GoogleCloudTTS._should_retry(TimeoutError()) is True

    def test_transport_errors_retry(self):
        for name in (
            "TimeoutException", "ConnectError", "ConnectTimeout",
            "ReadTimeout", "WriteTimeout", "PoolTimeout",
            "RemoteProtocolError", "NetworkError",
        ):
            exc_class = type(name, (Exception,), {})
            assert GoogleCloudTTS._should_retry(exc_class()) is True, name

    def test_connection_errors_retry(self):
        assert GoogleCloudTTS._should_retry(ConnectionError()) is True
        assert GoogleCloudTTS._should_retry(BrokenPipeError()) is True

    @pytest.mark.parametrize(
        "status,expected",
        [(429, True), (500, True), (502, True), (503, True),
         (400, False), (401, False), (403, False), (404, False), (422, False)],
    )
    def test_status_code_branch(self, status, expected):
        assert GoogleCloudTTS._should_retry(
            GoogleCloudAPIError("x", status_code=status)
        ) is expected

    @pytest.mark.parametrize("status,expected", [(429, True), (503, True), (400, False)])
    def test_http_status_error_branch(self, status, expected):
        HTTPStatusError = type("HTTPStatusError", (Exception,), {})
        exc = HTTPStatusError()
        exc.response = MagicMock()
        exc.response.status_code = status
        assert GoogleCloudTTS._should_retry(exc) is expected

    def test_generic_errors_do_not_retry(self):
        assert GoogleCloudTTS._should_retry(ValueError()) is False
        assert GoogleCloudTTS._should_retry(RuntimeError()) is False


# ── Chunking (bytes, not characters) ───────────────────────────────────────

class TestChunking:
    def test_short_text_single_chunk(self):
        assert GoogleCloudTTS._chunk_text("hello", 5000) == ["hello"]

    def test_empty_text(self):
        assert GoogleCloudTTS._chunk_text("", 5000) == []

    def test_hard_split_respects_byte_limit(self):
        text = "A" * 12000
        chunks = GoogleCloudTTS._chunk_text(text, 5000)
        assert all(len(c.encode("utf-8")) <= 5000 for c in chunks)
        assert "".join(chunks) == text
        assert len(chunks) == 3

    def test_multibyte_text_measured_in_bytes(self):
        """5000 is a *byte* limit: 4000 'é' is 8000 bytes, not 4000."""
        text = "é" * 4000
        chunks = GoogleCloudTTS._chunk_text(text, 5000)
        assert len(chunks) > 1
        assert all(len(c.encode("utf-8")) <= 5000 for c in chunks)
        assert "".join(chunks) == text

    def test_cjk_text_never_exceeds_limit(self):
        text = "字" * 3000  # 9000 bytes
        chunks = GoogleCloudTTS._chunk_text(text, 5000)
        assert all(len(c.encode("utf-8")) <= 5000 for c in chunks)
        assert "".join(chunks) == text

    def test_prefers_sentence_boundaries(self):
        text = "This is sentence number %d and it is long enough to matter. " % 0
        text *= 200
        chunks = GoogleCloudTTS._chunk_text(text, 5000)
        assert all(len(c.encode("utf-8")) <= 5000 for c in chunks)
        assert len(chunks) > 1
        for chunk in chunks[:-1]:
            assert chunk.rstrip().endswith((".", "!", "?"))


# ── generate_audio ─────────────────────────────────────────────────────────

class TestGenerateAudio:
    @pytest.mark.asyncio
    async def test_base64_decoded_and_written(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload(b"ID3AUDIO"))
        )

        await tts.generate_audio("Hello world", out)

        with open(out, "rb") as f:
            assert f.read() == b"ID3AUDIO"

    @pytest.mark.asyncio
    async def test_request_payload_shape(self, tts, tmp_path):
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        _, kwargs = tts.client.post.call_args
        payload = kwargs["json"]
        assert payload["input"] == {"text": "Hello"}
        assert payload["voice"] == {
            "languageCode": "en-US",
            "name": "en-US-Chirp3-HD-Aoede",
        }
        assert payload["audioConfig"] == {"audioEncoding": "MP3"}

    @pytest.mark.asyncio
    async def test_endpoint_url(self, tts, tmp_path):
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        args, _ = tts.client.post.call_args
        assert args[0] == "https://texttospeech.googleapis.com/v1/text:synthesize"

    @pytest.mark.asyncio
    async def test_api_key_sent_as_query_param(self, tts, tmp_path):
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        _, kwargs = tts.client.post.call_args
        assert kwargs["params"] == {"key": "test-key"}
        # The key must not travel in a static header.
        assert "key" not in tts.client.post.call_args[1].get("headers", {})

    @pytest.mark.asyncio
    async def test_base_url_override(self, mock_console, tmp_path, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_BASE_URL", "https://tts.example.com/")
        instance = GoogleCloudTTS(mock_console)
        instance.initialized = True
        instance._api_key = "k"
        instance.client = AsyncMock()
        instance.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        await instance.generate_audio("Hi", str(tmp_path / "out.mp3"))

        args, _ = instance.client.post.call_args
        assert args[0] == "https://tts.example.com/v1/text:synthesize"

    @pytest.mark.asyncio
    async def test_empty_text_rejected(self, tts, tmp_path):
        with pytest.raises(ValueError):
            await tts.generate_audio("   ", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_not_initialized_raises(self, mock_console, tmp_path):
        instance = GoogleCloudTTS(mock_console)
        with pytest.raises(RuntimeError):
            await instance.generate_audio("Hello", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_long_text_chunked_and_concatenated(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload(b"SEG"))
        )

        await tts.generate_audio("A" * 12000, out)

        assert tts.client.post.await_count == 3  # 5000 + 5000 + 2000 bytes
        with open(out, "rb") as f:
            assert f.read() == b"SEG" * 3

    @pytest.mark.asyncio
    async def test_missing_audio_content_raises(self, tts, tmp_path):
        tts.client.post = AsyncMock(return_value=make_response(json_data={}))
        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_undecodable_audio_content_raises(self, tts, tmp_path):
        tts.client.post = AsyncMock(
            return_value=make_response(json_data={"audioContent": "!!!bad!!!"})
        )
        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_invalid_json_raises(self, tts, tmp_path):
        resp = make_response()
        resp.json = Mock(side_effect=ValueError("no json"))
        tts.client.post = AsyncMock(return_value=resp)
        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))


# ── Error handling ─────────────────────────────────────────────────────────

class TestErrorResponse:
    def test_error_message_extracted(self):
        resp = make_response(
            status=400,
            json_data={"error": {
                "code": 400,
                "message": "Invalid text: must not exceed 5000 bytes",
                "status": "INVALID_ARGUMENT",
            }},
        )
        msg = GoogleCloudTTS._error_message(resp)
        assert "400" in msg
        assert "must not exceed 5000 bytes" in msg

    @pytest.mark.parametrize("status", [401, 403, 404, 429])
    def test_error_raises_with_status(self, mock_console, status):
        resp = make_response(
            status=status, json_data={"error": {"message": "nope"}}
        )
        with pytest.raises(GoogleCloudAPIError) as exc:
            GoogleCloudTTS(mock_console)._parse_response(resp, "hi")
        assert exc.value.status_code == status

    def test_retry_after_parsed(self):
        resp = make_response(status=429, json_data={}, headers={"retry-after": "2.5"})
        assert GoogleCloudTTS._retry_after(resp) == 2.5

    def test_retry_after_absent(self):
        assert GoogleCloudTTS._retry_after(make_response(status=429)) is None

    def test_retry_after_garbage(self):
        resp = make_response(status=429, json_data={}, headers={"retry-after": "soon"})
        assert GoogleCloudTTS._retry_after(resp) is None

    @pytest.mark.asyncio
    async def test_raw_timing_data_is_empty(self, tts, tmp_path):
        """No timepoints: the timing calculator estimates from the text."""
        assert await tts.get_raw_timing_data("Hello", str(tmp_path / "x.mp3")) == []


# ── Retry behaviour ────────────────────────────────────────────────────────

class TestRetryBehaviour:
    @pytest.mark.asyncio
    async def test_retry_then_success(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.GOOGLE_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_MAX_RETRIES", 2)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_RETRY_BASE_DELAY", 0.01)
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        calls = {"n": 0}

        async def side_effect(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise GoogleCloudAPIError("quota", status_code=429)
            return make_response(json_data=synthesis_payload(b"OK"))

        tts.client.post = AsyncMock(side_effect=side_effect)

        await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        assert calls["n"] == 3

    @pytest.mark.asyncio
    async def test_retries_exhausted(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.GOOGLE_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_MAX_RETRIES", 2)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_RETRY_BASE_DELAY", 0.01)
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        tts.client.post = AsyncMock(
            side_effect=GoogleCloudAPIError("server error", status_code=503)
        )

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        assert tts.client.post.await_count == 3  # attempts 0, 1, 2

    @pytest.mark.asyncio
    async def test_non_retryable_401_raises_immediately(self, tts, tmp_path):
        tts.client.post = AsyncMock(
            side_effect=GoogleCloudAPIError("API key invalid", status_code=401)
        )

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        assert tts.client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_non_retryable_403_raises_immediately(self, tts, tmp_path):
        tts.client.post = AsyncMock(
            side_effect=GoogleCloudAPIError("billing disabled", status_code=403)
        )

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        assert tts.client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_timeout_wraps_request(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.GOOGLE_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_MAX_RETRIES", 0)

        async def slow_post(*args, **kwargs):
            await asyncio.sleep(10)
            return make_response()

        tts.client.post = AsyncMock(side_effect=slow_post)

        loop = asyncio.get_event_loop()
        start = loop.time()
        with pytest.raises(asyncio.TimeoutError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        elapsed = loop.time() - start
        assert elapsed < 3, f"timeout not enforced (took {elapsed:.1f}s)"

    @pytest.mark.asyncio
    async def test_backoff_schedule(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.GOOGLE_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_MAX_RETRIES", 3)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_RETRY_BASE_DELAY", 0.1)

        tts.client.post = AsyncMock(
            side_effect=GoogleCloudAPIError("server error", status_code=500)
        )

        sleeps: list[float] = []

        async def mock_sleep(duration):
            sleeps.append(duration)

        monkeypatch.setattr(asyncio, "sleep", mock_sleep)
        monkeypatch.setattr(random, "random", Mock(return_value=0.5))  # jitter = 0

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        assert len(sleeps) == 3
        assert sleeps[0] == pytest.approx(0.1, abs=0.001)
        assert sleeps[1] == pytest.approx(0.2, abs=0.001)
        assert sleeps[2] == pytest.approx(0.4, abs=0.001)

    @pytest.mark.asyncio
    async def test_retry_after_extends_backoff(self, tts, tmp_path, monkeypatch):
        """A server Retry-After longer than our schedule wins."""
        monkeypatch.setattr("lue.config.GOOGLE_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_MAX_RETRIES", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_RETRY_BASE_DELAY", 0.1)

        tts.client.post = AsyncMock(
            side_effect=GoogleCloudAPIError(
                "quota exceeded", status_code=429, retry_after=0.75
            )
        )

        sleeps: list[float] = []

        async def mock_sleep(duration):
            sleeps.append(duration)

        monkeypatch.setattr(asyncio, "sleep", mock_sleep)
        monkeypatch.setattr(random, "random", Mock(return_value=0.5))

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        assert sleeps[0] == pytest.approx(0.75, abs=0.001)


# ── Concurrency guard ──────────────────────────────────────────────────────

class TestConcurrency:
    def test_semaphore_uses_config(self, mock_console, monkeypatch):
        monkeypatch.setattr(config, "GOOGLE_TTS_MAX_CONCURRENT", 2)
        assert GoogleCloudTTS(mock_console)._semaphore._value == 2

    @pytest.mark.asyncio
    async def test_concurrency_capped(self, mock_console, tmp_path, monkeypatch):
        """No more than GOOGLE_TTS_MAX_CONCURRENT requests in flight."""
        monkeypatch.setattr(config, "GOOGLE_TTS_MAX_CONCURRENT", 2)

        instance = GoogleCloudTTS(mock_console)
        instance.initialized = True
        instance._api_key = "k"

        in_flight = {"now": 0, "max": 0}

        async def slow_post(*args, **kwargs):
            in_flight["now"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["now"])
            await asyncio.sleep(0.05)
            in_flight["now"] -= 1
            return make_response(json_data=synthesis_payload(b"SEG"))

        instance.client = AsyncMock()
        instance.client.post = AsyncMock(side_effect=slow_post)

        paths = [str(tmp_path / f"seg{i}.mp3") for i in range(5)]
        await asyncio.gather(*[instance.generate_audio("Hello", p) for p in paths])

        assert in_flight["max"] <= 2, "concurrency limit not enforced"
        for p in paths:
            with open(p, "rb") as f:
                assert f.read() == b"SEG"


# ── initialize ─────────────────────────────────────────────────────────────

class TestInitialize:
    @pytest.mark.asyncio
    async def test_missing_api_key(self, mock_console, monkeypatch):
        monkeypatch.delenv("LUE_GOOGLE_TTS_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_CLOUD_TTS_API_KEY", raising=False)

        instance = GoogleCloudTTS(mock_console)
        assert await instance.initialize() is False
        assert instance.initialized is False
        assert instance.client is None

        printed = " ".join(
            str(call.args[0]) for call in mock_console.print.call_args_list
        )
        assert "LUE_GOOGLE_TTS_API_KEY" in printed
        assert "export" in printed

    @pytest.mark.asyncio
    async def test_blank_api_key_treated_as_missing(self, mock_console, monkeypatch):
        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "   ")
        monkeypatch.setenv("GOOGLE_CLOUD_TTS_API_KEY", "   ")
        instance = GoogleCloudTTS(mock_console)
        assert await instance.initialize() is False

    @pytest.mark.asyncio
    async def test_success(self, mock_console, monkeypatch):
        import httpx

        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "key-primary")
        monkeypatch.delenv("GOOGLE_CLOUD_TTS_API_KEY", raising=False)
        instance = GoogleCloudTTS(mock_console)

        mock_client = MagicMock(spec=httpx.AsyncClient)
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: mock_client)

        assert await instance.initialize() is True
        assert instance.initialized is True
        assert instance.client is mock_client
        assert instance._api_key == "key-primary"

    @pytest.mark.asyncio
    async def test_fallback_env_var(self, mock_console, monkeypatch):
        import httpx

        monkeypatch.delenv("LUE_GOOGLE_TTS_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_CLOUD_TTS_API_KEY", "key-fallback")
        instance = GoogleCloudTTS(mock_console)

        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kwargs: MagicMock(spec=httpx.AsyncClient)
        )

        assert await instance.initialize() is True
        assert instance._api_key == "key-fallback"

    @pytest.mark.asyncio
    async def test_primary_env_var_wins(self, mock_console, monkeypatch):
        import httpx

        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "key-primary")
        monkeypatch.setenv("GOOGLE_CLOUD_TTS_API_KEY", "key-fallback")
        instance = GoogleCloudTTS(mock_console)
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kwargs: MagicMock(spec=httpx.AsyncClient)
        )

        assert await instance.initialize() is True
        assert instance._api_key == "key-primary"

    @pytest.mark.asyncio
    async def test_api_key_not_written_to_client_headers(self, mock_console, monkeypatch):
        import httpx

        monkeypatch.setenv("LUE_GOOGLE_TTS_API_KEY", "key-primary")
        instance = GoogleCloudTTS(mock_console)
        captured: dict = {}

        def fake_client(**kwargs):
            captured.update(kwargs)
            return MagicMock(spec=httpx.AsyncClient)

        monkeypatch.setattr(httpx, "AsyncClient", fake_client)
        assert await instance.initialize() is True

        assert captured["headers"]["Content-Type"] == "application/json"
        assert "key-primary" not in str(captured)


# ── warm-up ────────────────────────────────────────────────────────────────

class TestWarmUp:
    @pytest.mark.asyncio
    async def test_warm_up_generates_and_cleans_up(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "AUDIO_DATA_DIR", str(tmp_path))

        tts.generate_audio = AsyncMock()
        await tts.warm_up()

        tts.generate_audio.assert_awaited_once()
        args, _ = tts.generate_audio.call_args
        assert args[0] == "Ready."

        warmup_file = tmp_path / f".warmup_googlecloud.{tts.output_format}"
        warmup_file.write_bytes(b"stub")
        await tts.warm_up()
        assert not warmup_file.exists()


# ── dynamic languageCode ───────────────────────────────────────────────────


class TestVoiceDrivenLanguageCode:
    """The locale follows the voice that is current at synthesis time.

    The reader can change ``model.voice`` from the in-reader picker while the
    same model instance keeps running.  Google rejects a request whose
    ``languageCode`` disagrees with the voice name, so a locale cached at
    construction would make every voice change fail (``en-US`` + a ``de-DE``
    voice).  Explicit ``--lang`` and the environment override still win.
    """

    @pytest.mark.asyncio
    async def test_voice_change_updates_language_code_at_synthesis(
        self, tts, tmp_path
    ):
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        tts.voice = "de-DE-Chirp3-HD-Kore"
        await tts.generate_audio("Hallo", str(tmp_path / "out.mp3"))

        payload = tts.client.post.call_args[1]["json"]
        assert payload["voice"] == {
            "languageCode": "de-DE",
            "name": "de-DE-Chirp3-HD-Kore",
        }
        assert tts._language_code == "de-DE"

    @pytest.mark.asyncio
    async def test_each_voice_change_is_reflected_on_the_next_request(
        self, tts, tmp_path
    ):
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        for index, voice in enumerate(("de-DE-Chirp3-HD-Kore", "fr-FR-Standard-A")):
            tts.voice = voice
            await tts.generate_audio("Hallo", str(tmp_path / f"{index}.mp3"))

        codes = [
            call[1]["json"]["voice"]["languageCode"]
            for call in tts.client.post.call_args_list
        ]
        assert codes == ["de-DE", "fr-FR"]

    @pytest.mark.asyncio
    async def test_explicit_lang_still_wins_after_a_voice_change(
        self, mock_console, tmp_path
    ):
        instance = GoogleCloudTTS(
            mock_console, voice="en-US-Chirp3-HD-Aoede", lang="en-AU"
        )
        instance.initialized = True
        instance._api_key = "k"
        instance.client = AsyncMock()
        instance.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        instance.voice = "de-DE-Chirp3-HD-Kore"
        await instance.generate_audio("Hallo", str(tmp_path / "out.mp3"))

        payload = instance.client.post.call_args[1]["json"]
        assert payload["voice"]["languageCode"] == "en-AU"

    @pytest.mark.asyncio
    async def test_env_override_still_wins_after_a_voice_change(
        self, mock_console, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("LUE_GOOGLE_TTS_LANGUAGE_CODE", "en-IN")
        instance = GoogleCloudTTS(mock_console)
        instance.initialized = True
        instance._api_key = "k"
        instance.client = AsyncMock()
        instance.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        instance.voice = "de-DE-Chirp3-HD-Kore"
        await instance.generate_audio("Hallo", str(tmp_path / "out.mp3"))

        payload = instance.client.post.call_args[1]["json"]
        assert payload["voice"]["languageCode"] == "en-IN"

    @pytest.mark.asyncio
    async def test_voice_without_a_locale_prefix_falls_back_to_default(
        self, tts, tmp_path
    ):
        """A forced bare Gemini name still sends a valid body; the API may
        reject the voice, but the request is well formed."""
        tts.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload())
        )

        tts.voice = "Achernar"
        await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        payload = tts.client.post.call_args[1]["json"]
        assert payload["voice"]["languageCode"] == "en-US"
        assert payload["voice"]["name"] == "Achernar"

    def test_lowercase_region_is_upper_cased(self, mock_console):
        """Google lists ``fil-ph-Neural2-A`` with language code ``fil-PH``."""
        instance = GoogleCloudTTS(mock_console, voice="fil-ph-Neural2-A")
        assert instance._language_code == "fil-PH"


# ── Timepoints: capability gating ──────────────────────────────────────────

def timepoint_payload(
    words: list[str],
    step: float = 0.5,
    audio: bytes = b"SEG",
    names: list[str] | None = None,
    start: float = 0.0,
) -> dict:
    """Build a ``v1beta1`` body with one SSML mark per word."""
    mark_names = names if names is not None else [f"w{i}" for i in range(len(words))]
    return {
        "audioContent": base64.b64encode(audio).decode(),
        "timepoints": [
            {"markName": name, "timeSeconds": start + i * step}
            for i, name in enumerate(mark_names)
        ],
    }


def patch_audio_duration(
    monkeypatch,
    *,
    segments: dict[int, float | None] | float | None = 1.0,
    final: float | None = 1.0,
):
    """Replace ffprobe with deterministic per-segment/final durations.

    Segment probe files are named ``<output>.<pid>-<index>-<uuid>.seg`` so
    concurrent generations for one output path cannot collide; the index is
    therefore read from its own dash-delimited field rather than the last one.
    """

    segment_index_re = re.compile(r"-(\d+)-[0-9a-f]+\.seg$")

    async def fake_duration(path: str):
        if path.endswith(".seg"):
            match = segment_index_re.search(path)
            assert match is not None, f"unexpected segment path: {path}"
            index = int(match.group(1))
            if isinstance(segments, dict):
                return segments.get(index)
            return segments
        return final

    monkeypatch.setattr("lue.audio.get_audio_duration", fake_duration)


@pytest.fixture
def timepoint_tts(tts, monkeypatch) -> GoogleCloudTTS:
    """Initialised instance with timepoints enabled and a mark-capable voice."""
    monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
    tts.voice = "en-US-Wavenet-D"
    return tts


class TestTimepointCapability:
    """The opt-in flag never overrides voice-family safety."""

    def test_default_voice_stays_on_sentence_timing_even_when_opted_in(
        self, mock_console, monkeypatch
    ):
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        instance = GoogleCloudTTS(mock_console)
        assert instance.voice == "en-US-Chirp3-HD-Aoede"
        assert instance.supports_word_timing is False

    @pytest.mark.parametrize(
        "voice",
        [
            "en-US-Standard-C",
            "en-US-Wavenet-D",
            "en-US-Neural2-F",
            "en-US-News-K",
            "fil-ph-Neural2-A",
        ],
    )
    def test_documented_families_support_marks(
        self, mock_console, monkeypatch, voice
    ):
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        assert GoogleCloudTTS(mock_console, voice=voice).supports_word_timing

    @pytest.mark.parametrize(
        "voice",
        [
            "en-US-Chirp3-HD-Aoede",
            "en-US-Chirp-HD-D",
            "en-US-Studio-O",
            "en-US-Polyglot-1",
            "Achernar",
            "en-US-SomethingNew-A",
        ],
    )
    def test_unsupported_families_fail_closed(self, mock_console, monkeypatch, voice):
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        assert GoogleCloudTTS(mock_console, voice=voice).supports_word_timing is False

    def test_flag_off_keeps_even_a_capable_voice_off(
        self, mock_console, monkeypatch
    ):
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
        assert (
            GoogleCloudTTS(mock_console, voice="en-US-Wavenet-D").supports_word_timing
            is False
        )

    def test_capability_follows_a_runtime_voice_change(
        self, mock_console, monkeypatch
    ):
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        instance = GoogleCloudTTS(mock_console)
        assert instance.supports_word_timing is False
        instance.voice = "en-US-Wavenet-D"
        assert instance.supports_word_timing is True
        instance.voice = "en-US-Chirp3-HD-Aoede"
        assert instance.supports_word_timing is False

    def test_capability_follows_a_runtime_flag_change(
        self, mock_console, monkeypatch
    ):
        instance = GoogleCloudTTS(mock_console, voice="en-US-Neural2-F")
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
        assert instance.supports_word_timing is False
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        assert instance.supports_word_timing is True

    @pytest.mark.asyncio
    async def test_default_voice_makes_one_plain_v1_request(
        self, mock_console, tmp_path, monkeypatch
    ):
        """Flag on + Chirp 3 default must not send SSML or hit v1beta1."""
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        patch_audio_duration(monkeypatch, final=1.0)

        instance = GoogleCloudTTS(mock_console)
        instance.initialized = True
        instance._api_key = "k"
        instance.client = AsyncMock()
        instance.client.post = AsyncMock(
            return_value=make_response(json_data=synthesis_payload(b"ID3"))
        )

        timing = await instance.generate_audio_with_timing(
            "Hello", str(tmp_path / "out.mp3")
        )

        assert instance.client.post.await_count == 1
        args, kwargs = instance.client.post.call_args
        assert args[0].endswith("/v1/text:synthesize")
        assert kwargs["json"]["input"] == {"text": "Hello"}
        assert "enableTimePointing" not in kwargs["json"]
        assert isinstance(timing, dict) and timing["word_timings"]

    @pytest.mark.asyncio
    async def test_flag_off_returns_empty_raw_timing_without_a_request(
        self, mock_console, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
        instance = GoogleCloudTTS(mock_console, voice="en-US-Wavenet-D")
        instance.initialized = True
        instance._api_key = "k"
        instance.client = AsyncMock()

        assert await instance.get_raw_timing_data(
            "Hello", str(tmp_path / "x.mp3")
        ) == []
        instance.client.post.assert_not_called()


# ── Timepoints: the single-request path ────────────────────────────────────

class TestTimepointRequest:
    @pytest.mark.asyncio
    async def test_one_beta_request_yields_audio_and_processed_timing(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        out = str(tmp_path / "out.mp3")
        patch_audio_duration(monkeypatch, segments=1.5, final=1.5)
        timepoint_tts.client.post = AsyncMock(
            return_value=make_response(
                json_data=timepoint_payload(["Hello", "world"], audio=b"TP")
            )
        )

        timing = await timepoint_tts.generate_audio_with_timing("Hello world", out)

        # Exactly one billed request: audio *and* marks come from it.
        assert timepoint_tts.client.post.await_count == 1
        args, kwargs = timepoint_tts.client.post.call_args
        assert args[0].endswith("/v1beta1/text:synthesize")
        payload = kwargs["json"]
        assert payload["enableTimePointing"] == ["SSML_MARK"]
        assert payload["voice"] == {
            "languageCode": "en-US",
            "name": "en-US-Wavenet-D",
        }
        ssml = payload["input"]["ssml"]
        assert ssml.startswith("<speak>") and ssml.endswith("</speak>")
        assert ssml.count('<mark name="w') == 2
        assert '<mark name="w0"/> Hello' in ssml
        assert kwargs["params"] == {"key": "test-key"}

        with open(out, "rb") as f:
            assert f.read() == b"TP"

        assert isinstance(timing, dict)
        assert timing["word_timings"] == [
            ("Hello", 0.0, 0.5),
            ("world", 0.5, 1.5),
        ]
        assert timing["timings_source"] == "engine"
        assert timing["duration_source"] == "provided"
        assert timing["total_duration"] == 1.5

    @pytest.mark.asyncio
    async def test_get_raw_timing_data_keeps_the_raw_contract(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        out = str(tmp_path / "out.mp3")
        patch_audio_duration(monkeypatch, segments=1.0, final=1.0)
        timepoint_tts.client.post = AsyncMock(
            return_value=make_response(
                json_data=timepoint_payload(["One", "two"], audio=b"A")
            )
        )

        raw = await timepoint_tts.get_raw_timing_data("One two", out)

        assert raw == [("One", 0.0, 0.5), ("two", 0.5, 1.0)]
        with open(out, "rb") as f:
            assert f.read() == b"A"
        assert timepoint_tts.client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_partial_marks_discard_timings_but_keep_audio(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        """A missing mark must never shift the remaining words left."""
        out = str(tmp_path / "out.mp3")
        patch_audio_duration(monkeypatch, segments=1.2, final=1.2)
        timepoint_tts.client.post = AsyncMock(
            return_value=make_response(
                json_data=timepoint_payload(
                    [],
                    audio=b"AUDIO",
                    names=["w0", "w2"],
                )
            )
        )

        timing = await timepoint_tts.generate_audio_with_timing(
            "One two three", out
        )

        with open(out, "rb") as f:
            assert f.read() == b"AUDIO"
        assert timepoint_tts.client.post.await_count == 1
        # Estimator schedule, not a misaligned subset.
        assert timing["timings_source"] == "estimated"
        assert timing["total_duration"] == 1.2

    @pytest.mark.asyncio
    async def test_no_second_request_when_beta_route_fails(
        self, timepoint_tts, tmp_path
    ):
        timepoint_tts.client.post = AsyncMock(
            side_effect=GoogleCloudAPIError("bad key", status_code=401)
        )

        with pytest.raises(GoogleCloudAPIError):
            await timepoint_tts.generate_audio_with_timing(
                "Hello", str(tmp_path / "out.mp3")
            )
        assert timepoint_tts.client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_generation_leaves_no_temp_artefacts(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        """The UUID-qualified ``.part``/``.seg`` probes are cleaned up."""
        monkeypatch.setattr(config, "GOOGLE_TTS_MAX_BYTES", 80)
        patch_audio_duration(monkeypatch, segments={0: 0.9, 1: 0.6}, final=1.5)
        timepoint_tts.client.post = AsyncMock(
            side_effect=[
                make_response(json_data=timepoint_payload(["Alpha", "beta."])),
                make_response(json_data=timepoint_payload(["Gamma", "delta."])),
            ]
        )

        await timepoint_tts.generate_audio_with_timing(
            "Alpha beta. Gamma delta.", str(tmp_path / "out.mp3")
        )

        assert sorted(p.name for p in tmp_path.iterdir()) == ["out.mp3"]


# ── Timepoints: decoding / validation ──────────────────────────────────────

class TestDecodeTimepoints:
    @staticmethod
    def decode(data, words):
        return GoogleCloudTTS._decode_timepoints(data, words)

    def test_valid_marks(self):
        data = {
            "timepoints": [
                {"markName": "w0", "timeSeconds": 0.0},
                {"markName": "w1", "timeSeconds": 0.4},
            ]
        }
        assert self.decode(data, ["a", "b"]) == [0.0, 0.4]

    def test_snake_case_fields_accepted(self):
        data = {
            "timepoints": [
                {"mark_name": "w0", "time_seconds": 0.1},
                {"mark_name": "w1", "time_seconds": 0.2},
            ]
        }
        assert self.decode(data, ["a", "b"]) == [0.1, 0.2]

    def test_equal_times_fail_closed(self):
        """Two marks at one instant mean no audio between them."""
        data = {
            "timepoints": [
                {"markName": "w0", "timeSeconds": 0.2},
                {"markName": "w1", "timeSeconds": 0.2},
            ]
        }
        assert self.decode(data, ["a", "b"]) is None

    @pytest.mark.parametrize(
        "data",
        [
            {},
            {"timepoints": None},
            {"timepoints": "nope"},
            {"timepoints": [None, 3]},
            None,
            [],
        ],
    )
    def test_missing_or_malformed_container_fails_closed(self, data):
        assert self.decode(data, ["a", "b"]) is None

    def test_partial_marks_fail_closed(self):
        data = {"timepoints": [{"markName": "w0", "timeSeconds": 0.0}]}
        assert self.decode(data, ["a", "b"]) is None

    def test_extra_out_of_range_mark_fails_closed(self):
        data = {
            "timepoints": [
                {"markName": "w0", "timeSeconds": 0.0},
                {"markName": "w1", "timeSeconds": 0.1},
                {"markName": "w2", "timeSeconds": 0.2},
            ]
        }
        assert self.decode(data, ["a", "b"]) is None

    def test_duplicate_mark_fails_closed(self):
        data = {
            "timepoints": [
                {"markName": "w0", "timeSeconds": 0.0},
                {"markName": "w0", "timeSeconds": 0.1},
            ]
        }
        assert self.decode(data, ["a", "b"]) is None

    @pytest.mark.parametrize(
        "bad_value",
        ["nan", float("nan"), float("inf"), -1.0, "soon", None, True],
    )
    def test_non_finite_negative_or_non_numeric_fails_closed(self, bad_value):
        data = {
            "timepoints": [
                {"markName": "w0", "timeSeconds": 0.0},
                {"markName": "w1", "timeSeconds": bad_value},
            ]
        }
        assert self.decode(data, ["a", "b"]) is None

    def test_non_monotonic_fails_closed(self):
        data = {
            "timepoints": [
                {"markName": "w0", "timeSeconds": 0.5},
                {"markName": "w1", "timeSeconds": 0.2},
            ]
        }
        assert self.decode(data, ["a", "b"]) is None

    def test_unknown_mark_names_are_not_counted(self):
        data = {
            "timepoints": [
                {"markName": "intro", "timeSeconds": 0.0},
                {"markName": "w0", "timeSeconds": 0.1},
            ]
        }
        assert self.decode(data, ["a", "b"]) is None

    def test_no_words_is_empty_not_failure(self):
        assert self.decode({"timepoints": []}, []) == []
        assert self.decode(None, []) == []


# ── Timepoints: chunking and offsets ───────────────────────────────────────

class TestTimepointChunking:
    def test_every_built_ssml_chunk_fits_the_byte_limit(self):
        """Marks and their joining spaces count toward Google's limit."""
        text = "word. " * 3000
        chunks = GoogleCloudTTS._chunk_ssml(text, 5000)
        assert len(chunks) > 1
        for chunk_text, words, complete in chunks:
            ssml = GoogleCloudTTS._build_ssml(chunk_text)
            assert len(ssml.encode("utf-8")) <= 5000
            assert complete is True
            assert ssml.count('<mark name="w') == len(words)

    def test_multibyte_text_is_measured_in_bytes(self):
        text = ("字" * 500 + " ") * 10
        for chunk_text, _words, _complete in GoogleCloudTTS._chunk_ssml(text, 5000):
            assert len(GoogleCloudTTS._build_ssml(chunk_text).encode("utf-8")) <= 5000

    def test_ssml_escapes_xml_metacharacters(self):
        ssml = GoogleCloudTTS._build_ssml("Tom & Jerry <3")
        assert "&amp;" in ssml and "&lt;3" in ssml

    def test_oversized_token_is_hard_split_and_marked_incomplete(self):
        chunks = GoogleCloudTTS._chunk_ssml("x" * 200, 60)
        assert any(complete is False for _text, _words, complete in chunks)
        assert all(
            len(GoogleCloudTTS._build_ssml(text).encode("utf-8")) <= 60
            for text, _words, _complete in chunks
        )
        assert "".join(text for text, _words, _complete in chunks) == "x" * 200

    def test_marks_match_the_estimator_word_list(self):
        text = "Hello, brave — new world! Café 字."
        chunks = GoogleCloudTTS._chunk_ssml(text, 5000)
        assert len(chunks) == 1
        chunk_text, words, complete = chunks[0]
        assert complete is True
        assert words == [
            token for token in text.split() if is_speakable_for_tts(token)
        ]
        ssml = GoogleCloudTTS._build_ssml(chunk_text)
        for index, word in enumerate(words):
            assert f'<mark name="w{index}"/>' in ssml
            assert is_speakable_for_tts(word)

    @pytest.mark.asyncio
    async def test_second_chunk_offset_uses_the_measured_first_segment(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(config, "GOOGLE_TTS_MAX_BYTES", 80)
        patch_audio_duration(
            monkeypatch, segments={0: 0.9, 1: 0.6}, final=1.5
        )
        responses = [
            make_response(
                json_data=timepoint_payload(["Alpha", "beta."], step=0.4)
            ),
            make_response(
                json_data=timepoint_payload(["Gamma", "delta."], step=0.3)
            ),
        ]
        timepoint_tts.client.post = AsyncMock(side_effect=responses)

        timing = await timepoint_tts.generate_audio_with_timing(
            "Alpha beta. Gamma delta.", str(tmp_path / "out.mp3")
        )

        assert timepoint_tts.client.post.await_count == 2
        assert timing["word_timings"] == [
            ("Alpha", 0.0, 0.4),
            ("beta.", 0.4, 0.9),
            ("Gamma", 0.9, 1.2),
            ("delta.", 1.2, 1.5),
        ]

    @pytest.mark.asyncio
    async def test_measured_seam_is_raised_to_the_last_mark(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        """ffprobe under-reporting must not make two words overlap."""
        monkeypatch.setattr(config, "GOOGLE_TTS_MAX_BYTES", 80)
        patch_audio_duration(
            monkeypatch, segments={0: 0.7, 1: 0.4}, final=1.4
        )
        responses = [
            make_response(
                json_data=timepoint_payload(["Alpha", "beta."], step=1.0)
            ),
            make_response(
                json_data=timepoint_payload(["Gamma", "delta."], step=0.3)
            ),
        ]
        timepoint_tts.client.post = AsyncMock(side_effect=responses)

        timing = await timepoint_tts.generate_audio_with_timing(
            "Alpha beta. Gamma delta.", str(tmp_path / "out.mp3")
        )

        gamma = next(t for t in timing["word_timings"] if t[0] == "Gamma")
        assert gamma[1] == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_unmeasurable_chunk_without_marks_drops_timings_but_keeps_audio(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        out = str(tmp_path / "out.mp3")
        patch_audio_duration(monkeypatch, segments=None, final=1.0)
        timepoint_tts.client.post = AsyncMock(
            return_value=make_response(
                json_data={"audioContent": base64.b64encode(b"PUNCT").decode()}
            )
        )

        raw = await timepoint_tts.get_raw_timing_data("— —", out)

        assert raw == []
        with open(out, "rb") as f:
            assert f.read() == b"PUNCT"
        assert timepoint_tts.client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_final_file_unmeasurable_falls_back_to_last_word_plus_pad(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        """No probe at all: the derived last-mark bound is the schedule."""
        patch_audio_duration(monkeypatch, segments=None, final=None)
        timepoint_tts.client.post = AsyncMock(
            return_value=make_response(
                json_data=timepoint_payload(["One", "two"], step=0.5)
            )
        )

        timing = await timepoint_tts.generate_audio_with_timing(
            "One two", str(tmp_path / "out.mp3")
        )

        assert timing["timings_source"] == "engine"
        assert timing["duration_source"] == "timings"
        assert timing["total_duration"] == pytest.approx(0.65)


# ── Timepoints: cache compatibility ────────────────────────────────────────

class TestTimepointCacheCompat:
    @pytest.mark.asyncio
    async def test_timing_dict_round_trips_through_the_tts_cache(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        out = str(tmp_path / "out.mp3")
        patch_audio_duration(monkeypatch, segments=1.0, final=1.0)
        timepoint_tts.client.post = AsyncMock(
            return_value=make_response(
                json_data=timepoint_payload(["Hello", "world"], audio=b"TP")
            )
        )

        timing = await timepoint_tts.generate_audio_with_timing("Hello world", out)
        json.dumps(timing)  # sidecar must be serialisable

        cache = TTSCache(
            str(tmp_path / "cache"),
            10 * 1024 * 1024,
            timepoint_tts.name,
            timepoint_tts.voice,
        )
        assert cache.store("Hello world", out, timing) is True

        hit = cache.lookup("Hello world")
        assert hit is not None
        assert hit.timing_info["timings_source"] == "engine"
        assert [list(t) for t in hit.timing_info["word_timings"]] == [
            ["Hello", 0.0, 0.5],
            ["world", 0.5, 1.0],
        ]

        other_voice = TTSCache(
            str(tmp_path / "cache"),
            10 * 1024 * 1024,
            timepoint_tts.name,
            "en-US-Standard-C",
        )
        assert other_voice.lookup("Hello world") is None

    def test_cache_variant_follows_a_live_voice_change(
        self, mock_console, monkeypatch
    ):
        """Voice switches derive a new locale and can flip timepoint support."""
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        provider = GoogleCloudTTS(mock_console, voice="en-US-Wavenet-D")
        assert provider.cache_variant == "lang=en-US;timepoints=1"

        provider.voice = "en-GB-Wavenet-D"
        assert provider.cache_variant == "lang=en-GB;timepoints=1"

        # A capable voice -> a Chirp 3 voice disables the timepoint path.
        provider.voice = "en-GB-Chirp3-HD-Aoede"
        assert provider.cache_variant == "lang=en-GB;timepoints=0"

    def test_cache_variant_tracks_the_live_timepoint_flag(
        self, mock_console, monkeypatch, tmp_path
    ):
        """Toggling timepoints must not reuse audio cached without marks."""
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
        provider = GoogleCloudTTS(mock_console, voice="en-US-Wavenet-D")
        cache = TTSCache(
            str(tmp_path / "cache"),
            10 * 1024 * 1024,
            provider.name,
            provider.voice,
            variant_getter=lambda: provider.cache_variant,
        )
        audio = tmp_path / "clip.mp3"
        audio.write_bytes(b"AUDIO")
        timing = {
            "word_timings": [],
            "total_duration": 0.5,
            "timings_source": "estimated",
            "duration_source": "provided",
        }

        assert cache.store("Hello world", str(audio), timing) is True
        assert cache.lookup("Hello world") is not None

        # Same engine, voice and text; only the request shape changed.
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
        assert cache.lookup("Hello world") is None

        assert cache.store(
            "Hello world",
            str(audio),
            {**timing, "timings_source": "engine"},
        ) is True
        hit = cache.lookup("Hello world")
        assert hit is not None
        assert hit.timing_info["timings_source"] == "engine"

        # Turning the flag back off finds the original entry, not the new one.
        monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
        hit = cache.lookup("Hello world")
        assert hit is not None
        assert hit.timing_info["timings_source"] == "estimated"

    def test_cache_variant_tracks_the_resolved_locale(
        self, mock_console, monkeypatch, tmp_path
    ):
        """A ``--lang``/env locale change invalidates without a voice change."""
        monkeypatch.setenv("LUE_GOOGLE_TTS_LANGUAGE_CODE", "en-US")
        provider = GoogleCloudTTS(mock_console, voice="en-US-Wavenet-D")
        cache = TTSCache(
            str(tmp_path / "cache"),
            10 * 1024 * 1024,
            provider.name,
            provider.voice,
            variant_getter=lambda: provider.cache_variant,
        )
        audio = tmp_path / "clip.mp3"
        audio.write_bytes(b"AUDIO")
        timing = {"word_timings": [], "total_duration": 0.5}

        assert cache.store("Hello", str(audio), timing) is True
        assert cache.lookup("Hello") is not None

        monkeypatch.setenv("LUE_GOOGLE_TTS_LANGUAGE_CODE", "en-AU")
        assert cache.lookup("Hello") is None

    def test_static_variant_still_isolates_entries(self, tmp_path):
        audio = tmp_path / "clip.mp3"
        audio.write_bytes(b"AUDIO")
        timing = {"word_timings": [], "total_duration": 0.5}

        with_marks = TTSCache(
            str(tmp_path / "cache"), 10 * 1024 * 1024, "engine", "voice",
            variant="timepoints=1",
        )
        without_marks = TTSCache(
            str(tmp_path / "cache"), 10 * 1024 * 1024, "engine", "voice",
            variant="timepoints=0",
        )
        assert with_marks.store("Hello", str(audio), timing) is True
        assert with_marks.lookup("Hello") is not None
        assert without_marks.lookup("Hello") is None


# ── Timepoints: retries must not leak coroutines ───────────────────────────

class TestTimepointRetries:
    @pytest.mark.asyncio
    async def test_retry_recreates_the_timepoint_coroutine(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        """A retry must build a fresh coroutine and leave none unawaited."""
        monkeypatch.setattr("lue.config.GOOGLE_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_MAX_RETRIES", 1)
        monkeypatch.setattr("lue.config.GOOGLE_TTS_RETRY_BASE_DELAY", 0.01)
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        patch_audio_duration(monkeypatch, segments=1.0, final=1.0)

        calls = {"n": 0}

        async def side_effect(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise GoogleCloudAPIError("rate limited", status_code=429)
            return make_response(
                json_data=timepoint_payload(["Hello"], audio=b"OK")
            )

        timepoint_tts.client.post = AsyncMock(side_effect=side_effect)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            timing = await timepoint_tts.generate_audio_with_timing(
                "Hello", str(tmp_path / "out.mp3")
            )
            gc.collect()

        assert calls["n"] == 2
        assert timepoint_tts.client.post.await_count == 2
        for call in timepoint_tts.client.post.call_args_list:
            assert call[0][0].endswith("/v1beta1/text:synthesize")
            assert "ssml" in call[1]["json"]["input"]
        assert timing["timings_source"] == "engine"
        assert not any(
            "never awaited" in str(w.message).lower() for w in caught
        ), [str(w.message) for w in caught]

