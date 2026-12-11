"""Unit tests for the Helperbird TTS provider.

Covers initialization gating (API key / dependency), request shape (GET query
string, header auth with query fallback), MP3 validation, text chunking, atomic
file publication, the timeout / retry behaviour, and the opt-in
``timings=true`` path (JSON envelope, REST fallback, chunk offset
accumulation, single-request guarantee).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from lue import config
from lue.tts.helperbird_tts import (
    HelperbirdAPIError,
    HelperbirdTTS,
    _is_truthy,
)


# ── Helpers ────────────────────────────────────────────────────────────────

def make_response(
    status: int = 200,
    content: bytes = b"ID3AUDIO",
    content_type: str = "audio/mpeg",
    json_data: dict | None = None,
    text: str = "",
):
    """Build a mock httpx-like response."""
    resp = Mock()
    resp.status_code = status
    resp.headers = {"content-type": content_type}
    resp.content = content
    resp.text = text if text else ("" if json_data is None else str(json_data))
    resp.json = Mock(return_value=json_data if json_data is not None else {})
    resp.request = Mock()
    return resp


# Audio that passes the ID3 magic check, base64-encoded inside the envelope.
AUDIO_BYTES = b"ID3" + b"\x00" * 61

WORDS = [
    {"word": "Hello", "start_ms": 0, "end_ms": 320},
    {"word": "world", "start_ms": 400, "end_ms": 750},
]


def make_timings_response(
    words=None,
    timings_available=True,
    audio: bytes = AUDIO_BYTES,
    status: int = 200,
    content_type: str = "application/json",
):
    """Build the documented JSON envelope (``audio_base64`` + ``words``)."""
    body = {
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "mime": "audio/mpeg",
        "words": [] if words is None else words,
        "timings_available": timings_available,
    }
    return make_response(
        status=status,
        content=json.dumps(body).encode("utf-8"),
        content_type=content_type,
        json_data=body,
    )


@pytest.fixture
def tts(mock_console: Mock) -> HelperbirdTTS:
    """Return an initialised HelperbirdTTS instance with a mock console."""
    instance = HelperbirdTTS(mock_console)
    instance.initialized = True
    instance.client = AsyncMock()
    instance._api_key = "hb-test-key"
    return instance


# ── Identity / capability ──────────────────────────────────────────────────

class TestIdentity:
    def test_name_matches_filename(self, mock_console):
        assert HelperbirdTTS(mock_console).name == "helperbird"

    def test_output_format(self, mock_console):
        assert HelperbirdTTS(mock_console).output_format == "mp3"

    def test_word_timing_supported(self, mock_console):
        """Word timings are opt-in via ``timings=true``, so they are supported."""
        instance = HelperbirdTTS(mock_console)
        assert instance.supports_word_timing is True

    def test_default_voice(self, mock_console):
        assert HelperbirdTTS(mock_console).voice == "en-US-AriaNeural"
        assert HelperbirdTTS(mock_console).voice == config.HELPERBIRD_TTS_VOICE

    def test_explicit_voice_overrides_default(self, mock_console):
        instance = HelperbirdTTS(mock_console, voice="en-GB-SoniaNeural")
        assert instance.voice == "en-GB-SoniaNeural"

    def test_blank_voice_falls_back_to_default(self, mock_console):
        assert HelperbirdTTS(mock_console, voice="  ").voice == "en-US-AriaNeural"

    def test_default_endpoint(self, mock_console):
        assert HelperbirdTTS(mock_console)._endpoint == "https://tts2.harhara.eu/tts"

    def test_base_url_env_and_trailing_slash(self, mock_console, monkeypatch):
        monkeypatch.setenv("HELPERBIRD_BASE_URL", "https://example.test/api/")
        instance = HelperbirdTTS(mock_console)
        assert instance._endpoint == "https://example.test/api/tts"

    def test_base_url_with_tts_suffix_not_doubled(self, mock_console, monkeypatch):
        monkeypatch.setenv("HELPERBIRD_BASE_URL", "https://example.test/tts")
        instance = HelperbirdTTS(mock_console)
        assert instance._endpoint == "https://example.test/tts"

    def test_post_endpoint_default(self, mock_console):
        assert (
            HelperbirdTTS(mock_console)._post_endpoint
            == "https://tts2.harhara.eu/v1/tts"
        )

    def test_post_endpoint_unwraps_legacy_tts_suffix(self, mock_console, monkeypatch):
        monkeypatch.setenv("HELPERBIRD_BASE_URL", "https://example.test/tts")
        instance = HelperbirdTTS(mock_console)
        assert instance._post_endpoint == "https://example.test/v1/tts"

    def test_post_endpoint_tolerates_v1_suffix(self, mock_console, monkeypatch):
        monkeypatch.setenv("HELPERBIRD_BASE_URL", "https://example.test/v1")
        instance = HelperbirdTTS(mock_console)
        assert instance._post_endpoint == "https://example.test/v1/tts"


# ── MP3 validation ─────────────────────────────────────────────────────────

class TestAudioValidation:
    @pytest.mark.parametrize(
        "payload",
        [
            b"ID3\x03\x00\x00\x00" + b"\x00" * 32,  # ID3-tagged MP3
            b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 16,  # MP4/M4A container
            b"\xff\xfb\x90\x00" + b"\x00" * 16,  # bare MPEG frame sync
        ],
    )
    def test_audio_magics_accepted(self, payload):
        assert HelperbirdTTS._looks_like_audio(payload) is True

    @pytest.mark.parametrize(
        "payload",
        [b"<html><body>401 Unauthorized</body></html>", b'{"error":"bad key"}', b"\x00\x00"],
    )
    def test_non_audio_rejected(self, payload):
        assert HelperbirdTTS._looks_like_audio(payload) is False


# ── generate_audio ─────────────────────────────────────────────────────────

class TestGenerateAudio:
    @pytest.mark.asyncio
    async def test_mp3_written(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_response(content=b"ID3AUDIO"))

        await tts.generate_audio("Hello world", out)

        with open(out, "rb") as f:
            assert f.read() == b"ID3AUDIO"

    @pytest.mark.asyncio
    async def test_ftyp_container_accepted(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        payload = b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 8
        tts.client.get = AsyncMock(return_value=make_response(content=payload))

        await tts.generate_audio("Hello", out)

        with open(out, "rb") as f:
            assert f.read() == payload

    @pytest.mark.asyncio
    async def test_request_shape(self, tts, tmp_path):
        """GET the legacy URL with voice/text/speed in the query string."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_response())

        await tts.generate_audio("Hello", out)

        args, kwargs = tts.client.get.call_args
        assert args[0] == "https://tts2.harhara.eu/tts"
        assert kwargs["params"] == {
            "voice": "en-US-AriaNeural",
            "text": "Hello",
            "speed": 50,
        }
        # The key goes in the header (set on the client), not the query.
        assert "key" not in kwargs["params"]

    @pytest.mark.asyncio
    async def test_custom_voice_and_speed(self, mock_console, tmp_path):
        out = str(tmp_path / "out.mp3")
        instance = HelperbirdTTS(mock_console, voice="en-US-GuyNeural")
        instance.initialized = True
        instance.client = AsyncMock()
        instance.client.get = AsyncMock(return_value=make_response())
        instance._speed = 75

        await instance.generate_audio("Hi", out)

        _, kwargs = instance.client.get.call_args
        assert kwargs["params"]["voice"] == "en-US-GuyNeural"
        assert kwargs["params"]["speed"] == 75

    @pytest.mark.asyncio
    async def test_empty_text_rejected(self, tts, tmp_path):
        with pytest.raises(ValueError):
            await tts.generate_audio("   ", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_not_initialized_raises(self, mock_console, tmp_path):
        instance = HelperbirdTTS(mock_console)
        with pytest.raises(RuntimeError):
            await instance.generate_audio("Hello", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_http_error_raises_with_status(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            return_value=make_response(
                status=404,
                content=b"not found",
                content_type="text/plain",
                text="not found",
            )
        )

        with pytest.raises(HelperbirdAPIError) as excinfo:
            await tts.generate_audio("Hello", out)

        assert excinfo.value.status_code == 404
        assert not (tmp_path / "out.mp3").exists()

    @pytest.mark.asyncio
    async def test_non_audio_200_rejected_and_no_file(self, tts, tmp_path):
        """An HTML error page returned with 200 must not become an .mp3."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            return_value=make_response(
                content=b"<html>Bad Request</html>",
                content_type="text/html",
            )
        )

        with pytest.raises(HelperbirdAPIError):
            await tts.generate_audio("Hello", out)

        assert not (tmp_path / "out.mp3").exists()
        assert not list(tmp_path.glob("*.part"))

    @pytest.mark.asyncio
    async def test_empty_body_rejected(self, tts, tmp_path):
        tts.client.get = AsyncMock(return_value=make_response(content=b""))

        with pytest.raises(HelperbirdAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_failure_leaves_no_part_file(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_response(status=500))

        with pytest.raises(HelperbirdAPIError):
            await tts.generate_audio("Hello", out)

        assert not (tmp_path / "out.mp3").exists()
        assert not list(tmp_path.glob("*.part"))


# ── Auth fallback ──────────────────────────────────────────────────────────

class TestAuthFallback:
    @pytest.mark.asyncio
    async def test_401_falls_back_to_query_key(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            side_effect=[
                make_response(status=401, content=b"", text="unauthorized"),
                make_response(content=b"ID3AUDIO"),
            ]
        )

        await tts.generate_audio("Hello", out)

        assert tts.client.get.await_count == 2
        first_params = tts.client.get.call_args_list[0].kwargs["params"]
        second_params = tts.client.get.call_args_list[1].kwargs["params"]
        assert "key" not in first_params
        assert second_params["key"] == "hb-test-key"
        assert tts._use_query_key is True

        with open(out, "rb") as f:
            assert f.read() == b"ID3AUDIO"

    @pytest.mark.asyncio
    async def test_query_key_remembered_for_later_chunks(self, tts, tmp_path):
        """After the fallback, later requests skip the header attempt."""
        out = str(tmp_path / "out.mp3")
        tts._use_query_key = True
        tts.client.get = AsyncMock(return_value=make_response())

        await tts.generate_audio("Hello", out)

        _, kwargs = tts.client.get.call_args
        assert kwargs["params"]["key"] == "hb-test-key"

    @pytest.mark.asyncio
    async def test_persistent_401_raises(self, tts, tmp_path):
        tts.client.get = AsyncMock(
            side_effect=[
                make_response(status=401, content=b"", text="unauthorized"),
                make_response(status=401, content=b"", text="unauthorized"),
            ]
        )

        with pytest.raises(HelperbirdAPIError) as excinfo:
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        assert excinfo.value.status_code == 401
        assert tts.client.get.await_count == 2

    def test_nested_error_message_extracted(self, tts):
        """The live API returns ``{"error": {"code", "message"}}``."""
        resp = make_response(
            status=401,
            content=b"",
            content_type="application/json",
            json_data={
                "error": {"code": "unauthorized", "message": "Missing API key"}
            },
        )

        message = tts._error_message(resp)

        assert "HTTP 401" in message
        assert "Missing API key" in message


# ── Chunking ───────────────────────────────────────────────────────────────

class TestChunking:
    def test_short_text_single_chunk(self):
        assert HelperbirdTTS._chunk_text("hello", 800) == ["hello"]

    def test_long_hard_split_concatenates(self):
        text = "A" * 2400
        chunks = HelperbirdTTS._chunk_text(text, 800)
        assert all(len(c) <= 800 for c in chunks)
        assert "".join(chunks) == text

    def test_prefers_sentence_boundaries(self):
        text = ("This is sentence number %d and it is long enough to matter. " % 0) * 60
        chunks = HelperbirdTTS._chunk_text(text, 800)
        assert all(len(c) <= 800 for c in chunks)
        assert len(chunks) > 1
        for chunk in chunks[:-1]:
            assert chunk.rstrip().endswith((".", "!", "?"))

    @pytest.mark.asyncio
    async def test_long_text_requests_each_chunk(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_response(content=b"ID3SEG"))

        # 3 x 800-character chunks.
        await tts.generate_audio("A" * 2400, out)

        assert tts.client.get.await_count == 3
        with open(out, "rb") as f:
            assert f.read() == b"ID3SEG" * 3

    @pytest.mark.asyncio
    async def test_chunks_respect_configured_limit(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "HELPERBIRD_TTS_MAX_CHARS", 100)
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_response(content=b"ID3SEG"))

        await tts.generate_audio("A" * 250, out)

        assert tts.client.get.await_count == 3
        for call in tts.client.get.call_args_list:
            assert len(call.kwargs["params"]["text"]) <= 100


# ── Retry behaviour ────────────────────────────────────────────────────────

class TestRetryBehaviour:
    @pytest.mark.asyncio
    async def test_retry_then_success(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_MAX_RETRIES", 2)
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_RETRY_BASE_DELAY", 0.01)
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        calls = {"n": 0}

        async def side_effect(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                return make_response(status=503, content=b"")
            return make_response(content=b"ID3OK")

        tts.client.get = AsyncMock(side_effect=side_effect)

        await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        assert calls["n"] == 3

    @pytest.mark.asyncio
    async def test_retries_exhausted(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_MAX_RETRIES", 2)
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_RETRY_BASE_DELAY", 0.01)
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())

        tts.client.get = AsyncMock(return_value=make_response(status=500, content=b""))

        with pytest.raises(HelperbirdAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        assert tts.client.get.await_count == 3

    @pytest.mark.asyncio
    async def test_non_retryable_400_raises_immediately(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_MAX_RETRIES", 3)

        tts.client.get = AsyncMock(
            return_value=make_response(status=400, content=b"", text="bad voice")
        )

        with pytest.raises(HelperbirdAPIError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        assert tts.client.get.await_count == 1

    @pytest.mark.asyncio
    async def test_timeout_wraps_request(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_TIMEOUT", 1)
        monkeypatch.setattr("lue.config.HELPERBIRD_TTS_MAX_RETRIES", 0)

        async def slow_get(*args, **kwargs):
            await asyncio.sleep(10)
            return make_response()

        tts.client.get = AsyncMock(side_effect=slow_get)

        start = asyncio.get_event_loop().time()
        with pytest.raises(asyncio.TimeoutError):
            await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))
        elapsed = asyncio.get_event_loop().time() - start
        assert elapsed < 3, f"timeout not enforced (took {elapsed:.1f}s)"

    def test_should_retry_statuses(self):
        assert HelperbirdTTS._should_retry(asyncio.TimeoutError()) is True
        assert HelperbirdTTS._should_retry(ConnectionError()) is True
        assert HelperbirdTTS._should_retry(HelperbirdAPIError("x", 429)) is True
        assert HelperbirdTTS._should_retry(HelperbirdAPIError("x", 503)) is True
        assert HelperbirdTTS._should_retry(HelperbirdAPIError("x", 401)) is False
        assert HelperbirdTTS._should_retry(HelperbirdAPIError("x", 400)) is False
        assert HelperbirdTTS._should_retry(ValueError()) is False


# ── initialize ─────────────────────────────────────────────────────────────

class TestInitialize:
    @pytest.mark.asyncio
    async def test_missing_api_key(self, mock_console, monkeypatch):
        monkeypatch.delenv("HELPERBIRD_API_KEY", raising=False)
        instance = HelperbirdTTS(mock_console)

        assert await instance.initialize() is False
        assert instance.initialized is False

    @pytest.mark.asyncio
    async def test_blank_api_key_rejected(self, mock_console, monkeypatch):
        monkeypatch.setenv("HELPERBIRD_API_KEY", "   ")
        instance = HelperbirdTTS(mock_console)

        assert await instance.initialize() is False
        assert instance.initialized is False

    @pytest.mark.asyncio
    async def test_success(self, mock_console, monkeypatch):
        import httpx

        monkeypatch.setenv("HELPERBIRD_API_KEY", "hb-test-key")
        instance = HelperbirdTTS(mock_console)

        mock_client = MagicMock(spec=httpx.AsyncClient)
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: mock_client)

        assert await instance.initialize() is True
        assert instance.initialized is True
        assert instance.client is mock_client

    @pytest.mark.asyncio
    async def test_api_key_sent_as_header(self, mock_console, monkeypatch):
        import httpx

        monkeypatch.setenv("HELPERBIRD_API_KEY", "hb-test-key")
        instance = HelperbirdTTS(mock_console)

        captured: dict = {}

        def fake_client(**kwargs):
            captured.update(kwargs)
            return MagicMock(spec=httpx.AsyncClient)

        monkeypatch.setattr(httpx, "AsyncClient", fake_client)
        assert await instance.initialize() is True
        assert captured["headers"]["X-API-Key"] == "hb-test-key"
        assert captured["timeout"] == config.HELPERBIRD_TTS_TIMEOUT


# ── Opt-in word timings (``&timings=true``) ────────────────────────────────

class TestTimingsFlagParsing:
    """The backend's truthy spellings, mirrored client-side."""

    @pytest.mark.parametrize(
        "value", [True, "true", "TRUE", "True", "1", 1, "yes", "YES", " yes "]
    )
    def test_truthy_spellings(self, value):
        assert _is_truthy(value) is True

    @pytest.mark.parametrize(
        "value", [False, "false", "FALSE", "0", 0, "no", "", None, "off"]
    )
    def test_falsey_spellings(self, value):
        assert _is_truthy(value) is False

    @pytest.mark.asyncio
    async def test_timings_available_accepts_string_true(self, tts, tmp_path):
        """A deployment may serialise the flag as ``"true"`` instead of ``true``."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            return_value=make_timings_response(WORDS, timings_available="true")
        )

        raw = await tts.get_raw_timing_data("Hello world", out)

        assert [w for w, _s, _e in raw] == ["Hello", "world"]


class TestTimingsRequest:
    """Request shape and transport choice for the timing path."""

    @pytest.mark.asyncio
    async def test_query_flag_wins_over_post_body(self, tts, tmp_path):
        """The flag is a query parameter on the primary GET; the JSON body is
        only used by the POST fallback, so the query form always wins."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_timings_response(WORDS))

        await tts.get_raw_timing_data("Hello world", out)

        args, kwargs = tts.client.get.call_args
        assert args[0] == "https://tts2.harhara.eu/tts"
        assert kwargs["params"] == {
            "voice": "en-US-AriaNeural",
            "text": "Hello world",
            "speed": 50,
            "timings": "true",
        }
        tts.client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_legacy_path_omits_timings_flag(self, tts, tmp_path):
        """``generate_audio`` keeps the old raw-audio request, byte for byte."""
        tts.client.get = AsyncMock(return_value=make_response(content=b"ID3AUDIO"))

        await tts.generate_audio("Hello", str(tmp_path / "out.mp3"))

        _, kwargs = tts.client.get.call_args
        assert "timings" not in kwargs["params"]

    @pytest.mark.asyncio
    async def test_post_fallback_when_get_rejects_flag(self, tts, tmp_path):
        """A GET 404/405/422 on the flag retries once against POST /v1/tts."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            return_value=make_response(status=404, content=b"nope", text="nope")
        )
        tts.client.post = AsyncMock(return_value=make_timings_response(WORDS))

        raw = await tts.get_raw_timing_data("Hello world", out)

        assert tts.client.post.await_count == 1
        args, kwargs = tts.client.post.call_args
        assert args[0] == "https://tts2.harhara.eu/v1/tts"
        assert kwargs["json"] == {
            "text": "Hello world",
            "voice": "en-US-AriaNeural",
            "timings": True,
        }
        assert kwargs["params"] is None
        assert [w for w, _s, _e in raw] == ["Hello", "world"]
        with open(out, "rb") as f:
            assert f.read() == AUDIO_BYTES

    @pytest.mark.asyncio
    async def test_post_fallback_when_get_returns_json_error(self, tts, tmp_path):
        """A 200 JSON envelope without ``audio_base64`` also triggers the POST."""
        out = str(tmp_path / "out.mp3")
        body = {"error": {"message": "timings unsupported"}}
        tts.client.get = AsyncMock(
            return_value=make_response(
                content=json.dumps(body).encode(),
                content_type="application/json",
                json_data=body,
            )
        )
        tts.client.post = AsyncMock(return_value=make_timings_response(WORDS))

        raw = await tts.get_raw_timing_data("Hello world", out)

        assert tts.client.post.await_count == 1
        assert len(raw) == 2

    @pytest.mark.asyncio
    async def test_post_fallback_uses_query_key_when_remembered(self, tts, tmp_path):
        tts._use_query_key = True
        tts.client.get = AsyncMock(return_value=make_response(status=405, content=b""))
        tts.client.post = AsyncMock(return_value=make_timings_response(WORDS))

        await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        _, kwargs = tts.client.post.call_args
        assert kwargs["params"] == {"key": "hb-test-key"}

    @pytest.mark.asyncio
    async def test_post_fallback_on_auth_retries_with_query_key(self, tts, tmp_path):
        tts.client.get = AsyncMock(return_value=make_response(status=404, content=b""))
        tts.client.post = AsyncMock(
            side_effect=[
                make_response(status=401, content=b"", text="unauthorized"),
                make_timings_response(WORDS),
            ]
        )

        await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        assert tts.client.post.await_count == 2
        assert tts.client.post.call_args_list[1].kwargs["params"] == {
            "key": "hb-test-key"
        }
        assert tts._use_query_key is True

    @pytest.mark.asyncio
    async def test_get_ignoring_flag_degrades_without_second_request(self, tts, tmp_path):
        """Raw audio from a deployment that ignores ``timings`` is accepted as-is."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_response(content=b"ID3RAW"))

        raw = await tts.get_raw_timing_data("Hello", out)

        assert raw == []
        assert tts.client.get.await_count == 1
        tts.client.post.assert_not_awaited()
        with open(out, "rb") as f:
            assert f.read() == b"ID3RAW"


class TestTimingsResponseParsing:
    """JSON envelope -> audio bytes + ``(word, start_s, end_s)`` tuples."""

    @pytest.mark.asyncio
    async def test_milliseconds_converted_to_seconds(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_timings_response(WORDS))

        raw = await tts.get_raw_timing_data("Hello world", out)

        assert raw == [("Hello", 0.0, 0.32), ("world", 0.4, 0.75)]
        with open(out, "rb") as f:
            assert f.read() == AUDIO_BYTES

    @pytest.mark.asyncio
    async def test_line_wrapped_base64_accepted(self, tts, tmp_path):
        """Some proxies wrap the base64 payload; whitespace must not break it."""
        encoded = base64.b64encode(AUDIO_BYTES).decode("ascii")
        wrapped = "\n".join(
            encoded[i:i + 20] for i in range(0, len(encoded), 20)
        )
        body = {
            "audio_base64": wrapped,
            "mime": "audio/mpeg",
            "words": WORDS,
            "timings_available": True,
        }
        tts.client.get = AsyncMock(
            return_value=make_response(
                content=json.dumps(body).encode(),
                content_type="application/json",
                json_data=body,
            )
        )

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert len(raw) == 2

    @pytest.mark.asyncio
    async def test_negative_seam_shift_preserved(self, tts, tmp_path):
        """A backend seam shift (``-80ms``) shifts the chunk, not the first word.

        Clamping the start to zero would shorten "Hello" from 320 ms to 240 ms
        and move the gap after it; shifting by +80 ms keeps every relative
        offset the server sent.
        """
        words = [
            {"word": "Hello", "start_ms": -80, "end_ms": 240},
            {"word": "world", "start_ms": 400, "end_ms": 750},
        ]
        tts.client.get = AsyncMock(return_value=make_timings_response(words))

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert raw[0] == ("Hello", pytest.approx(0.0), pytest.approx(0.32))
        assert raw[1] == ("world", pytest.approx(0.48), pytest.approx(0.83))

    @pytest.mark.asyncio
    async def test_implausible_negative_start_clamped(self, tts, tmp_path):
        """A negative start beyond the seam budget is broken data, not a seam."""
        words = [{"word": "Hello", "start_ms": -2500, "end_ms": 3000}]
        tts.client.get = AsyncMock(return_value=make_timings_response(words))

        raw = await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        assert raw == [("Hello", 0.0, pytest.approx(3.0))]

    @pytest.mark.asyncio
    async def test_seconds_payload_detected_by_magnitude(self, tts, tmp_path):
        """A deployment that fills ``start_ms`` with seconds must not get 320 s."""
        words = [
            {"word": "Hello", "start_ms": 0.0, "end_ms": 0.32},
            {"word": "world", "start_ms": 0.4, "end_ms": 0.75},
        ]
        tts.client.get = AsyncMock(return_value=make_timings_response(words))

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert raw == [("Hello", 0.0, 0.32), ("world", 0.4, 0.75)]

    @pytest.mark.asyncio
    async def test_unit_suffix_stripped(self, tts, tmp_path):
        """``"320ms"``/``"0.4s"`` strings carry their own unit."""
        words = [
            {"word": "Hello", "start_ms": "0ms", "end_ms": "320ms"},
            {"word": "world", "start_ms": "0.4s", "end_ms": " 0.75 sec "},
        ]
        tts.client.get = AsyncMock(return_value=make_timings_response(words))

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert raw == [("Hello", 0.0, 0.32), ("world", 0.4, 0.75)]

    @pytest.mark.asyncio
    async def test_numeric_strings_accepted(self, tts, tmp_path):
        words = [
            {"word": "Hello", "start_ms": "0", "end_ms": "320"},
            {"word": "world", "start_ms": "400", "end_ms": "750"},
        ]
        tts.client.get = AsyncMock(return_value=make_timings_response(words))

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert raw == [("Hello", 0.0, 0.32), ("world", 0.4, 0.75)]

    @pytest.mark.asyncio
    async def test_malformed_words_skipped(self, tts, tmp_path):
        words = [
            {"word": "Hello", "start_ms": 0, "end_ms": 320},
            {"word": "", "start_ms": 0, "end_ms": 10},
            {"word": "bad", "start_ms": "nope", "end_ms": 10},
            {"start_ms": 0, "end_ms": 10},
            "not-a-dict",
            {"word": "world", "start_ms": 400, "end_ms": 750},
        ]
        tts.client.get = AsyncMock(return_value=make_timings_response(words))

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert [w for w, _s, _e in raw] == ["Hello", "world"]

    @pytest.mark.asyncio
    async def test_timings_available_false_keeps_audio(self, tts, tmp_path):
        """REST fallback: ``timings_available: false`` + ``words: []`` is usable."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )

        raw = await tts.get_raw_timing_data("Hello world", out)

        assert raw == []
        with open(out, "rb") as f:
            assert f.read() == AUDIO_BYTES

    @pytest.mark.asyncio
    async def test_invalid_base64_rejected(self, tts, tmp_path):
        body = {
            "audio_base64": "!!!not-base64!!!",
            "mime": "audio/mpeg",
            "words": [],
            "timings_available": True,
        }
        tts.client.get = AsyncMock(
            return_value=make_response(
                content=json.dumps(body).encode(),
                content_type="application/json",
                json_data=body,
            )
        )

        with pytest.raises(HelperbirdAPIError):
            await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_base64_payload_must_be_audio(self, tts, tmp_path):
        body = {
            "audio_base64": base64.b64encode(b"<html>oops</html>").decode(),
            "mime": "text/html",
            "words": [],
            "timings_available": True,
        }
        tts.client.get = AsyncMock(
            return_value=make_response(
                content=json.dumps(body).encode(),
                content_type="application/json",
                json_data=body,
            )
        )

        with pytest.raises(HelperbirdAPIError):
            await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_missing_audio_base64_rejected(self, tts, tmp_path):
        body = {"words": [], "timings_available": False}
        tts.client.get = AsyncMock(
            return_value=make_response(
                status=200,
                content=json.dumps(body).encode(),
                content_type="application/json",
                json_data=body,
            )
        )
        # The POST fallback is tried for a body without audio, then fails too.
        tts.client.post = AsyncMock(
            return_value=make_response(
                status=200,
                content=json.dumps(body).encode(),
                content_type="application/json",
                json_data=body,
            )
        )

        with pytest.raises(HelperbirdAPIError):
            await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        assert tts.client.post.await_count == 1


class TestGenerateAudioWithTiming:
    """The combined path must bill exactly one request per chunk."""

    @pytest.mark.asyncio
    async def test_single_request_yields_audio_and_timings(self, tts, tmp_path):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(return_value=make_timings_response(WORDS))

        info = await tts.generate_audio_with_timing("Hello world", out)

        # One HTTP call: no separate audio + timing requests.
        assert tts.client.get.await_count == 1
        tts.client.post.assert_not_awaited()

        assert [w for w, _s, _e in info["word_timings"]] == ["Hello", "world"]
        assert info["word_mapping"] == [0, 1]
        # Duration comes from the last word plus the encoder pad (no ffprobe).
        assert info["total_duration"] == pytest.approx(0.9)
        with open(out, "rb") as f:
            assert f.read() == AUDIO_BYTES

    @pytest.mark.asyncio
    async def test_rest_fallback_spreads_words_over_duration(
        self, tts, tmp_path, monkeypatch
    ):
        """``timings_available: false`` falls back to duration-spread timings."""
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=2.0)
        )

        info = await tts.generate_audio_with_timing("one two three four", out)

        assert tts.client.get.await_count == 1
        assert info["total_duration"] == pytest.approx(2.0)
        assert len(info["word_timings"]) == 4
        assert [w for w, _s, _e in info["word_timings"]] == [
            "one", "two", "three", "four",
        ]

    @pytest.mark.asyncio
    async def test_rest_fallback_without_duration_estimates(
        self, tts, tmp_path, monkeypatch
    ):
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=None)
        )

        info = await tts.generate_audio_with_timing("one two three", str(tmp_path / "out.mp3"))

        assert info["total_duration"] == pytest.approx(0.9)  # 3 words * 0.3s

    @pytest.mark.asyncio
    async def test_empty_text_rejected(self, tts, tmp_path):
        with pytest.raises(ValueError):
            await tts.generate_audio_with_timing("   ", str(tmp_path / "out.mp3"))

    @pytest.mark.asyncio
    async def test_not_initialized_raises(self, mock_console, tmp_path):
        instance = HelperbirdTTS(mock_console)
        with pytest.raises(RuntimeError):
            await instance.generate_audio_with_timing("Hello", str(tmp_path / "out.mp3"))


class TestChunkOffsetAccumulation:
    """Later chunks' word timings are shifted by the preceding audio duration."""

    @pytest.mark.asyncio
    async def test_offsets_accumulate_across_chunks(self, tts, tmp_path, monkeypatch):
        out = str(tmp_path / "out.mp3")
        tts.client.get = AsyncMock(
            return_value=make_timings_response(
                [{"word": "A", "start_ms": 0, "end_ms": 500}]
            )
        )
        # Each segment is one second long; the offsets must stack (0, 1, 2).
        monkeypatch.setattr(
            HelperbirdTTS, "_segment_duration", AsyncMock(return_value=1.0)
        )

        raw = await tts.get_raw_timing_data("A" * 2400, out)  # 3 x 800-char chunks

        assert tts.client.get.await_count == 3
        assert [round(s, 3) for _w, s, _e in raw] == [0.0, 1.0, 2.0]
        assert [round(e, 3) for _w, _s, e in raw] == [0.5, 1.5, 2.5]

    @pytest.mark.asyncio
    async def test_single_chunk_has_no_offset(self, tts, tmp_path, monkeypatch):
        probe = AsyncMock(return_value=1.0)
        monkeypatch.setattr(HelperbirdTTS, "_segment_duration", probe)
        tts.client.get = AsyncMock(return_value=make_timings_response(WORDS))

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert raw == [("Hello", 0.0, 0.32), ("world", 0.4, 0.75)]
        probe.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_segment_duration_uses_ffprobe(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=2.5)
        )

        duration = await tts._segment_duration(
            b"ID3SEG", str(tmp_path / "out.mp3"), 0, [("A", 0.0, 0.5)], "A"
        )

        assert duration == pytest.approx(2.5)
        assert not list(tmp_path.glob("*.seg"))

    @pytest.mark.asyncio
    async def test_segment_duration_falls_back_to_last_word(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=None)
        )

        duration = await tts._segment_duration(
            b"ID3SEG", str(tmp_path / "out.mp3"), 0, [("A", 0.0, 0.5)], "A"
        )

        assert duration == pytest.approx(0.65)  # 0.5s word + 0.15s pad
        assert not list(tmp_path.glob("*.seg"))

    @pytest.mark.asyncio
    async def test_segment_duration_estimates_without_words(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=None)
        )

        duration = await tts._segment_duration(
            b"ID3SEG", str(tmp_path / "out.mp3"), 0, [], "one two three four"
        )

        assert duration == pytest.approx(1.2)  # 4 words * 0.3s

    @pytest.mark.asyncio
    async def test_segment_duration_never_ends_before_last_word(
        self, tts, tmp_path, monkeypatch
    ):
        """An under-reported MP3 duration must not overlap the next chunk."""
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=0.4)
        )

        duration = await tts._segment_duration(
            b"ID3SEG", str(tmp_path / "out.mp3"), 0, [("A", 0.0, 0.5)], "A"
        )

        assert duration == pytest.approx(0.5)
        assert not list(tmp_path.glob("*.seg"))


class TestTimingsFallbackLogging:
    """Every empty timing result must be visible in the log, with a reason."""

    @pytest.mark.asyncio
    async def test_ignored_flag_warns(self, tts, tmp_path, caplog):
        caplog.set_level(logging.WARNING)
        tts.client.get = AsyncMock(return_value=make_response(content=b"ID3RAW"))

        await tts.get_raw_timing_data("Hello there", str(tmp_path / "out.mp3"))

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        record = warnings[0]
        assert record.reason == "ignored_flag"
        assert record.content_type == "audio/mpeg"
        assert record.words == 0
        assert record.timings_available is None
        assert record.voice == "en-US-AriaNeural"
        assert "Hello there" in record.text_preview

    @pytest.mark.asyncio
    async def test_timings_available_false_warns(self, tts, tmp_path, caplog):
        caplog.set_level(logging.WARNING)
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )

        await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert warnings[0].reason == "timings_available_false"
        assert warnings[0].timings_available is False
        assert warnings[0].words == 0

    @pytest.mark.asyncio
    async def test_malformed_words_warn(self, tts, tmp_path, caplog):
        caplog.set_level(logging.WARNING)
        words = [{"word": "", "start_ms": 0, "end_ms": 10}, "junk"]
        tts.client.get = AsyncMock(return_value=make_timings_response(words))

        await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert warnings[0].reason == "malformed_words"
        assert warnings[0].words == 2

    @pytest.mark.asyncio
    async def test_no_warning_when_timings_decode(self, tts, tmp_path, caplog):
        caplog.set_level(logging.WARNING)
        tts.client.get = AsyncMock(return_value=make_timings_response(WORDS))

        await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    @pytest.mark.asyncio
    async def test_summary_logs_ffprobe_and_delta(self, tts, tmp_path, caplog, monkeypatch):
        """The summary compares the word-derived duration with ffprobe's."""
        caplog.set_level(logging.INFO)
        tts.client.get = AsyncMock(return_value=make_timings_response(WORDS))
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=1.1)
        )

        info = await tts.generate_audio_with_timing(
            "Hello world", str(tmp_path / "out.mp3")
        )

        # ffprobe wins over last-word-end + pad (0.9).
        assert info["total_duration"] == pytest.approx(1.1)
        summary = [r for r in caplog.records if "timing summary" in r.getMessage()]
        assert len(summary) == 1
        record = summary[0]
        assert record.timings_available is True
        assert record.server_words == 2
        assert record.decoded_words == 2
        assert record.total_duration == pytest.approx(1.1)
        assert record.ffprobe_duration == pytest.approx(1.1)
        assert record.duration_delta == pytest.approx(0.2)

    @pytest.mark.asyncio
    async def test_summary_marks_missing_timings(self, tts, tmp_path, caplog, monkeypatch):
        caplog.set_level(logging.INFO)
        tts.client.get = AsyncMock(return_value=make_response(content=b"ID3RAW"))
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=2.0)
        )

        info = await tts.generate_audio_with_timing(
            "one two three", str(tmp_path / "out.mp3")
        )

        assert info["total_duration"] == pytest.approx(2.0)
        summary = [r for r in caplog.records if "timing summary" in r.getMessage()]
        assert summary and summary[0].timing_reasons == ["ignored_flag"]
        assert summary[0].server_words == 0


def _records_with_reason(caplog, reason: str, level: int) -> list:
    """Return captured records at ``level`` carrying the structured ``reason``."""
    return [
        record
        for record in caplog.records
        if record.levelno == level and getattr(record, "reason", None) == reason
    ]


class TestTimingsAvailableFalseIsPerVoice:
    """``timings_available: false`` warns once per voice, not once per chunk.

    A voice without word boundaries (e.g. the DragonHD base voice, unlike its
    Omni sibling) answers that way for every chunk of every sentence, so a
    per-chunk WARNING turns one capability gap into log spam.
    """

    @pytest.mark.asyncio
    async def test_first_warns_then_downgrades_to_debug(self, tts, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )
        out = str(tmp_path / "out.mp3")

        assert await tts.get_raw_timing_data("Hello there", out) == []
        assert await tts.get_raw_timing_data("Hello again", out) == []

        warnings = _records_with_reason(
            caplog, "timings_available_false", logging.WARNING
        )
        assert len(warnings) == 1
        # The first record keeps voice and text preview for triage.
        assert warnings[0].voice == "en-US-AriaNeural"
        assert "Hello there" in warnings[0].text_preview
        assert warnings[0].timings_available is False

        repeats = _records_with_reason(
            caplog, "timings_available_false", logging.DEBUG
        )
        assert len(repeats) == 1
        assert "Hello again" in repeats[0].text_preview

        assert tts._timings_voices_without_words == {"en-US-AriaNeural"}

    @pytest.mark.asyncio
    async def test_audio_still_written_on_repeat(self, tts, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )
        out = str(tmp_path / "out.mp3")

        await tts.get_raw_timing_data("Hello", out)
        await tts.get_raw_timing_data("Hello", out)

        with open(out, "rb") as f:
            assert f.read() == AUDIO_BYTES

    @pytest.mark.asyncio
    async def test_each_voice_gets_its_own_warning(self, mock_console, tmp_path, caplog):
        """Dedupe is keyed by voice: a second voice is a new capability gap."""
        caplog.set_level(logging.DEBUG)
        instance = HelperbirdTTS(mock_console, voice="en-US-AriaNeural")
        instance.initialized = True
        instance.client = AsyncMock()
        instance.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )

        await instance.get_raw_timing_data("Hello", str(tmp_path / "a.mp3"))
        instance.voice = "en-US-Juno:DragonHDLatestNeural"
        await instance.get_raw_timing_data("Hello", str(tmp_path / "b.mp3"))

        warnings = _records_with_reason(
            caplog, "timings_available_false", logging.WARNING
        )
        assert len(warnings) == 2
        assert {record.voice for record in warnings} == {
            "en-US-AriaNeural",
            "en-US-Juno:DragonHDLatestNeural",
        }

    @pytest.mark.asyncio
    async def test_repeats_still_reach_the_summary_report(
        self, tts, tmp_path, caplog, monkeypatch
    ):
        """Dedupe silences the log, not the per-call report."""
        caplog.set_level(logging.INFO)
        monkeypatch.setattr(config, "HELPERBIRD_TTS_MAX_CHARS", 20)
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=2.0)
        )

        info = await tts.generate_audio_with_timing(
            "one two three. four five six. seven eight.", str(tmp_path / "out.mp3")
        )

        assert tts.client.get.await_count == 3
        assert info["total_duration"] == pytest.approx(2.0)
        summary = [r for r in caplog.records if "timing summary" in r.getMessage()]
        assert summary and summary[0].timing_reasons == ["timings_available_false"] * 3
        warnings = _records_with_reason(
            caplog, "timings_available_false", logging.WARNING
        )
        assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_voice_set_is_added_once(self, tts, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )

        for _ in range(3):
            await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        assert tts._timings_voices_without_words == {"en-US-AriaNeural"}


class TestFlagFalseButWordsPresent:
    """The flag must never discard words that decode.

    ``en-US-Ava:DragonHDOmniLatestNeural`` returns seven boundary words with
    ``timings_available: true`` while the DragonHD base voice returns none.  A
    deployment that fills ``words`` but leaves the flag false is the third
    case: the payload wins, so usable timings are not replaced by
    duration-spread estimates.
    """

    @pytest.mark.asyncio
    async def test_words_used_and_mismatch_logged(self, tts, tmp_path, caplog):
        caplog.set_level(logging.WARNING)
        tts.client.get = AsyncMock(
            return_value=make_timings_response(WORDS, timings_available=False)
        )

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert raw == [("Hello", 0.0, 0.32), ("world", 0.4, 0.75)]
        warnings = _records_with_reason(
            caplog, "flag_false_but_words_present", logging.WARNING
        )
        assert len(warnings) == 1
        record = warnings[0]
        assert record.timings_available is False
        assert record.words == 2
        assert record.voice == "en-US-AriaNeural"
        assert "Hello world" in record.text_preview
        # No ``timings_available_false`` degradation record: nothing was lost.
        assert _records_with_reason(
            caplog, "timings_available_false", logging.WARNING
        ) == []

    @pytest.mark.asyncio
    async def test_string_false_with_words_recovered(self, tts, tmp_path):
        tts.client.get = AsyncMock(
            return_value=make_timings_response(WORDS, timings_available="false")
        )

        raw = await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert [w for w, _s, _e in raw] == ["Hello", "world"]

    @pytest.mark.asyncio
    async def test_single_request_only(self, tts, tmp_path):
        """Recovering the words must not cost a second (billed) request."""
        tts.client.get = AsyncMock(
            return_value=make_timings_response(WORDS, timings_available=False)
        )

        await tts.get_raw_timing_data("Hello world", str(tmp_path / "out.mp3"))

        assert tts.client.get.await_count == 1
        tts.client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_combined_path_keeps_word_timings(
        self, tts, tmp_path, caplog, monkeypatch
    ):
        """The recovered words drive the timeline instead of a duration spread."""
        caplog.set_level(logging.INFO)
        tts.client.get = AsyncMock(
            return_value=make_timings_response(WORDS, timings_available=False)
        )
        monkeypatch.setattr(
            "lue.audio.get_audio_duration", AsyncMock(return_value=None)
        )

        info = await tts.generate_audio_with_timing(
            "Hello world", str(tmp_path / "out.mp3")
        )

        assert [w for w, _s, _e in info["word_timings"]] == ["Hello", "world"]
        # Last word end (0.75) + encoder pad, not a 2-word spread.
        assert info["total_duration"] == pytest.approx(0.9)
        summary = [r for r in caplog.records if "timing summary" in r.getMessage()]
        assert summary and summary[0].timing_reasons == ["flag_false_but_words_present"]
        assert summary[0].decoded_words == 2

    @pytest.mark.asyncio
    async def test_mismatch_warns_once_per_voice(self, tts, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        tts.client.get = AsyncMock(
            return_value=make_timings_response(WORDS, timings_available=False)
        )
        out = str(tmp_path / "out.mp3")

        await tts.get_raw_timing_data("Hello world", out)
        await tts.get_raw_timing_data("Hello world", out)

        warnings = _records_with_reason(
            caplog, "flag_false_but_words_present", logging.WARNING
        )
        repeats = _records_with_reason(
            caplog, "flag_false_but_words_present", logging.DEBUG
        )
        assert len(warnings) == 1
        assert len(repeats) == 1

    @pytest.mark.asyncio
    async def test_undecodable_words_with_false_flag_still_fallback(
        self, tts, tmp_path, caplog
    ):
        """A false flag plus junk words is the REST fallback, not a recovery."""
        caplog.set_level(logging.WARNING)
        words = [{"word": "", "start_ms": 0, "end_ms": 10}]
        tts.client.get = AsyncMock(
            return_value=make_timings_response(words, timings_available=False)
        )

        raw = await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        assert raw == []
        warnings = _records_with_reason(
            caplog, "timings_available_false", logging.WARNING
        )
        assert len(warnings) == 1
        assert _records_with_reason(
            caplog, "flag_false_but_words_present", logging.WARNING
        ) == []


class TestTimingTransportContract:
    """One request per chunk; only a rejected flag earns the POST fallback."""

    def test_unsupported_statuses_unchanged(self):
        from lue.tts.helperbird_tts import _TIMINGS_UNSUPPORTED_STATUSES

        assert _TIMINGS_UNSUPPORTED_STATUSES == frozenset({400, 404, 405, 422})

    @pytest.mark.asyncio
    async def test_200_false_flag_does_not_retry_post(self, tts, tmp_path):
        tts.client.get = AsyncMock(
            return_value=make_timings_response([], timings_available=False)
        )

        await tts.get_raw_timing_data("Hello", str(tmp_path / "out.mp3"))

        assert tts.client.get.await_count == 1
        tts.client.post.assert_not_awaited()

    def test_fallback_envelope_is_not_treated_as_unsupported(self, tts):
        """A usable ``timings_available: false`` envelope must not trigger POST."""
        resp = make_timings_response([], timings_available=False)
        assert tts._timings_unsupported(resp) is False

    @pytest.mark.asyncio
    async def test_many_chunks_still_one_request_each(self, tts, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "HELPERBIRD_TTS_MAX_CHARS", 20)
        tts.client.get = AsyncMock(
            return_value=make_timings_response(WORDS, timings_available=False)
        )

        raw = await tts.get_raw_timing_data(
            "one two three. four five six. seven eight.", str(tmp_path / "out.mp3")
        )

        assert tts.client.get.await_count == 3
        tts.client.post.assert_not_awaited()
        assert len(raw) == 6
