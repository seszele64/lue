"""Long-sentence handling for the Google Cloud TTS provider.

Google rejects a request with HTTP 400 *"This request contains sentences that
are too long. Consider splitting up long sentences with sentence ending
punctuation e.g. periods."* even when the whole body is far below the
documented 5000-**byte** input limit: the exact report that motivated this
module was a single 1058-character (~188-word) sentence, 1066 UTF-8 bytes.
Chunking only by bytes therefore never fixed it.

These tests pin the two layers that do:

* deterministic chunking that bounds each *sentence* independently of bytes,
  for both the plain and the SSML/timepoint path, without rewriting words;
* a bounded, single-pass fallback that splits a chunk the API still calls too
  long and requests the pieces instead -- never the same text twice.

The sample text below is the exact failing input, so it is a regression test,
not an illustration.  No test touches the network: a local fake stands in for
``text:synthesize`` and enforces the sentence limit the same way Google does.
"""

from __future__ import annotations

import base64
import html
import re
from unittest.mock import AsyncMock, Mock

import pytest

from lue import config
from lue.tts.google_cloud_tts import (
    MAX_SENTENCE_CHARS,
    MAX_SENTENCE_SPLIT_DEPTH,
    MIN_SENTENCE_CHARS,
    SENTENCE_CHARS_ENV,
    GoogleCloudAPIError,
    GoogleCloudTTS,
)

#: The exact sentence from the bug report (~1058 characters, 188 words).
SAMPLE = (
    "I was utterly confused by von Neumann's thinking, and shied away from him, "
    "though I must admit—with shame born from the knowledge I now possess about "
    "his real nature and proclivities—that I felt pride while hearing this "
    "“great man” confide in me, and because of that I gave him the benefit of "
    "the doubt, though I myself was convinced that it was a fool's errand to try "
    "to imbue a machine with our unique form of intelligence, or expect intuition "
    "from a computer, when the real path forward was the one that I was treading, "
    "even if the ground beneath my feet was still so novel and transparent that I "
    "could see the undisguised abyss below; not to copy our slow thoughts and "
    "tortured logical processes, but rather to let a mind evolve by itself from "
    "digital life, arising from an evolutionary process regarding which our role "
    "should be subservient, like that of a loving gardener merely tending the "
    "soil and gently nudging growth, pruning back the malformed limbs of the tree "
    "of life and opening up space for roots to delve deep and find their own "
    "nourishment."
)

LONG_SENTENCE_MESSAGE = (
    "This request contains sentences that are too long. Consider splitting up "
    "long sentences with sentence ending punctuation e.g. periods."
)

#: The fake enforces 600 characters per sentence: below the 1058-character
#: sample (so the bug reproduces) and above our own 400-character ceiling (so
#: the chunker alone is enough).
STRICT_SENTENCE_LIMIT = 600


# ── Helpers ────────────────────────────────────────────────────────────────


def make_response(status: int = 200, json_data: dict | None = None):
    """Build a mock httpx-like response."""
    resp = Mock()
    resp.status_code = status
    resp.headers = {}
    resp.json = Mock(return_value=json_data if json_data is not None else {})
    resp.text = ""
    return resp


def longest_sentence(text: str) -> int:
    """Length of the longest run between sentence-ending punctuation."""
    parts = re.split(r"[.!?]+", text)
    return max((len(part) for part in parts), default=0)


def spoken_text(raw: str, kind: str) -> str:
    """Return the words a request will actually speak."""
    if kind == "text":
        return raw
    return html.unescape(re.sub(r"<[^>]+>", " ", raw))


class SentenceLimitedGoogle:
    """Fake ``text:synthesize`` that rejects over-long sentences only.

    Mirrors the reported API behaviour: the body size is irrelevant, and a
    single sentence above ``limit`` characters earns the 400.  Successful SSML
    requests answer with one ``SSML_MARK`` timepoint per mark in the request,
    spaced at a realistic speaking rate, so the provider's mark alignment can
    be checked end to end.
    """

    #: Seconds of speech per word; also the mark spacing.
    SECONDS_PER_WORD = 0.3

    def __init__(self, limit: int = STRICT_SENTENCE_LIMIT):
        self.limit = limit
        self.requests: list[tuple[str, str]] = []
        self.failed: list[tuple[str, str]] = []
        self.served: list[tuple[str, str]] = []

    async def post(self, url, json=None, params=None):
        payload = json or {}
        input_block = payload.get("input", {})
        kind = "text" if "text" in input_block else "ssml"
        raw = input_block.get(kind, "")
        spoken = spoken_text(raw, kind)
        self.requests.append((kind, spoken))

        if longest_sentence(spoken) > self.limit:
            self.failed.append((kind, spoken))
            return make_response(
                400,
                {
                    "error": {
                        "code": 400,
                        "message": LONG_SENTENCE_MESSAGE,
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )

        self.served.append((kind, spoken))
        body = {"audioContent": base64.b64encode(b"SEG:" + spoken[:4].encode()).decode()}
        if kind == "ssml":
            names = re.findall(r'<mark name="(w\d+)"/>', raw)
            body["timepoints"] = [
                {"markName": name, "timeSeconds": index * self.SECONDS_PER_WORD}
                for index, name in enumerate(names)
            ]
        return make_response(200, body)


def segment_span(spoken: str, seconds_per_word: float = 0.3) -> float:
    """Plausible clip length for one segment: one 0.3 s slot per word + tail."""
    return seconds_per_word * (len(spoken.split()) + 1)


def install_durations(monkeypatch, server, seconds_per_word: float = 0.3) -> None:
    """Replace ffprobe with deterministic per-segment/final durations.

    Segments are probed in order, so the probe counter lines the nth ``.seg``
    file up with the nth successful request.  The final probe is the sum, i.e.
    exactly the concatenation of the measured segments.
    """
    probe = {"index": 0}

    async def fake_duration(path: str):
        if path.endswith(".seg"):
            index = probe["index"]
            probe["index"] += 1
            if index < len(server.served):
                return segment_span(server.served[index][1], seconds_per_word)
            return 1.0
        return sum(
            segment_span(spoken, seconds_per_word) for _kind, spoken in server.served
        )

    monkeypatch.setattr("lue.audio.get_audio_duration", fake_duration)


def expected_total(server) -> float:
    """Total duration the fake probes will report for ``server``."""
    return sum(segment_span(spoken) for _kind, spoken in server.served)


@pytest.fixture
def tts(mock_console: Mock) -> GoogleCloudTTS:
    """Initialised provider with a mock client (no network)."""
    instance = GoogleCloudTTS(mock_console)
    instance.initialized = True
    instance._api_key = "test-key"
    instance.client = AsyncMock()
    return instance


@pytest.fixture
def timepoint_tts(tts, monkeypatch) -> GoogleCloudTTS:
    """Initialised provider on the SSML/timepoint path for a mark-capable voice."""
    monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
    tts.voice = "en-US-Wavenet-D"
    return tts


# ── Deterministic chunking ─────────────────────────────────────────────────


class TestSentenceChunking:
    def test_sample_would_fail_a_pure_byte_chunker(self):
        """Establishes why chunking by bytes alone was not enough."""
        assert longest_sentence(SAMPLE) > STRICT_SENTENCE_LIMIT
        assert len(SAMPLE.encode("utf-8")) < config.GOOGLE_TTS_MAX_BYTES

    def test_plain_chunks_bound_every_sentence(self):
        chunks = GoogleCloudTTS._chunk_text(SAMPLE, config.GOOGLE_TTS_MAX_BYTES)

        assert len(chunks) > 1
        assert all(len(chunk.encode("utf-8")) <= 5000 for chunk in chunks)
        for chunk in chunks:
            assert longest_sentence(chunk) <= MAX_SENTENCE_CHARS

    def test_plain_chunking_preserves_every_word_in_order(self):
        chunks = GoogleCloudTTS._chunk_text(SAMPLE, config.GOOGLE_TTS_MAX_BYTES)

        assert [word for chunk in chunks for word in chunk.split()] == SAMPLE.split()

    def test_ssml_chunks_bound_every_sentence_and_fit_the_byte_limit(self):
        chunks = GoogleCloudTTS._chunk_ssml(SAMPLE, config.GOOGLE_TTS_MAX_BYTES)

        assert len(chunks) > 1
        for chunk_text, words, complete in chunks:
            assert complete is True
            assert longest_sentence(chunk_text) <= MAX_SENTENCE_CHARS
            ssml = GoogleCloudTTS._build_ssml(chunk_text)
            assert len(ssml.encode("utf-8")) <= 5000
            assert ssml.count('<mark name="w') == len(words)

    def test_ssml_chunking_preserves_every_word_in_order(self):
        chunks = GoogleCloudTTS._chunk_ssml(SAMPLE, config.GOOGLE_TTS_MAX_BYTES)

        words = [word for _text, chunk_words, _complete in chunks for word in chunk_words]
        assert words == SAMPLE.split()

    def test_short_sentences_stay_in_one_request(self):
        """No extra requests for ordinary prose: the ceiling is a guard only."""
        text = (
            "This is a normal sentence. It is joined by another one. "
            "A third sentence closes the paragraph."
        )
        assert GoogleCloudTTS._chunk_text(text, 5000) == [text]
        assert GoogleCloudTTS._chunk_ssml(text, 5000) == [
            (text, text.split(), True)
        ]

    def test_abbreviation_is_not_a_cut_point(self):
        units = GoogleCloudTTS._unit_spans(
            "Dr. Smith arrived at 9. He waited a long time."
        )
        assert len(units) == 1

    def test_long_sentence_pieces_are_never_remerged(self):
        """A packed chunk must not recreate the over-long sentence."""
        chunks = GoogleCloudTTS._chunk_text(SAMPLE, 5000)
        assert all(longest_sentence(chunk) <= MAX_SENTENCE_CHARS for chunk in chunks)

    def test_em_dash_inside_a_word_is_not_a_cut_point(self):
        text = "We waited " + "and pondered—quietly—the matter, " * 20 + "then left."
        for chunk in GoogleCloudTTS._chunk_text(text, 5000):
            assert "pondered" in chunk or "quietly" in chunk
        assert [
            word for chunk in GoogleCloudTTS._chunk_text(text, 5000)
            for word in chunk.split()
        ] == text.split()

    def test_sentence_ceiling_env_override(self, monkeypatch):
        monkeypatch.setenv(SENTENCE_CHARS_ENV, "250")
        assert GoogleCloudTTS._max_sentence_chars() == 250
        chunks = GoogleCloudTTS._chunk_text(SAMPLE, 5000)
        assert all(longest_sentence(chunk) <= 250 for chunk in chunks)

    @pytest.mark.parametrize("raw", ["", "soon", "0", "-5"])
    def test_invalid_sentence_ceiling_falls_back_to_the_default(
        self, monkeypatch, raw
    ):
        monkeypatch.setenv(SENTENCE_CHARS_ENV, raw)
        assert GoogleCloudTTS._max_sentence_chars() == MAX_SENTENCE_CHARS

    def test_byte_limit_still_applies(self):
        text = "A" * 12000
        chunks = GoogleCloudTTS._chunk_text(text, 5000)
        assert all(len(chunk.encode("utf-8")) <= 5000 for chunk in chunks)
        assert "".join(chunks) == text


# ── One-shot splitter used by the API fallback ─────────────────────────────


class TestSplitTextOnce:
    def test_splits_at_a_clause_boundary(self):
        pieces = GoogleCloudTTS._split_text_once("aaaa bbbb; cccc dddd")
        assert pieces == ["aaaa bbbb;", "cccc dddd"]

    def test_words_are_preserved(self):
        pieces = GoogleCloudTTS._split_text_once(SAMPLE)
        assert pieces is not None
        assert len(pieces) == 2
        assert [word for piece in pieces for word in piece.split()] == SAMPLE.split()

    def test_each_piece_is_shorter(self):
        pieces = GoogleCloudTTS._split_text_once(SAMPLE)
        assert pieces is not None
        assert all(len(piece) < len(SAMPLE) for piece in pieces)

    def test_single_word_cannot_be_split(self):
        assert GoogleCloudTTS._split_text_once("word") is None
        assert GoogleCloudTTS._split_text_once("   ") is None


# ── Error classification ───────────────────────────────────────────────────


class TestLongSentenceError:
    def test_matches_the_documented_message(self):
        exc = GoogleCloudAPIError(LONG_SENTENCE_MESSAGE, status_code=400)
        assert GoogleCloudTTS._is_long_sentence_error(exc) is True

    @pytest.mark.parametrize(
        "message,status,expected",
        [
            (LONG_SENTENCE_MESSAGE, 401, False),
            (LONG_SENTENCE_MESSAGE, 500, False),
            ("Google Cloud TTS request failed: HTTP 400 Invalid voice", 400, False),
            ("This request contains a sentence that is too long.", 400, True),
        ],
    )
    def test_only_the_long_sentence_400_matches(self, message, status, expected):
        exc = GoogleCloudAPIError(message, status_code=status)
        assert GoogleCloudTTS._is_long_sentence_error(exc) is expected


# ── End-to-end regression against a sentence-limited server ────────────────


class TestStrictServerPlainMode:
    @pytest.mark.asyncio
    async def test_sample_is_synthesised_without_a_400(self, tts, tmp_path):
        server = SentenceLimitedGoogle()
        tts.client.post = AsyncMock(side_effect=server.post)
        out = str(tmp_path / "out.mp3")

        await tts.generate_audio(SAMPLE, out)

        assert server.failed == []
        assert len(server.served) > 1
        assert all(kind == "text" for kind, _text in server.requests)
        for _kind, spoken in server.requests:
            assert longest_sentence(spoken) <= STRICT_SENTENCE_LIMIT

        with open(out, "rb") as f:
            assert f.read() == b"".join(
                b"SEG:" + spoken[:4].encode() for _kind, spoken in server.served
            )

    @pytest.mark.asyncio
    async def test_no_text_is_requested_twice(self, tts, tmp_path):
        server = SentenceLimitedGoogle()
        tts.client.post = AsyncMock(side_effect=server.post)

        await tts.generate_audio(SAMPLE, str(tmp_path / "out.mp3"))

        texts = [spoken for _kind, spoken in server.requests]
        assert len(texts) == len(set(texts))


class TestStrictServerTimepointMode:
    @pytest.mark.asyncio
    async def test_sample_keeps_engine_word_timings_and_measured_seams(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        server = SentenceLimitedGoogle()
        install_durations(monkeypatch, server)
        timepoint_tts.client.post = AsyncMock(side_effect=server.post)

        timing = await timepoint_tts.generate_audio_with_timing(
            SAMPLE, str(tmp_path / "out.mp3")
        )

        assert server.failed == []
        assert len(server.served) > 1
        assert all(kind == "ssml" for kind, _text in server.requests)

        assert timing["timings_source"] == "engine"
        assert [word for word, _start, _end in timing["word_timings"]] == SAMPLE.split()

        # Seams are real measurements, not estimates that drift per chunk.
        assert timing["duration_source"] == "provided"
        assert timing["total_duration"] == pytest.approx(expected_total(server))

        previous_end = 0.0
        for _word, start, end in timing["word_timings"]:
            assert start >= previous_end - 1e-6
            assert end > start
            previous_end = end

        assert timing["word_timings"][0][1] == pytest.approx(0.0)
        assert timing["word_timings"][-1][2] == pytest.approx(
            timing["total_duration"], abs=1e-6
        )

    @pytest.mark.asyncio
    async def test_one_request_per_segment_and_no_duplicates(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        server = SentenceLimitedGoogle()
        install_durations(monkeypatch, server)
        timepoint_tts.client.post = AsyncMock(side_effect=server.post)

        await timepoint_tts.generate_audio_with_timing(
            SAMPLE, str(tmp_path / "out.mp3")
        )

        assert len(server.requests) == len(server.served)
        texts = [spoken for _kind, spoken in server.requests]
        assert len(texts) == len(set(texts))


# ── The bounded API fallback ───────────────────────────────────────────────


class TestApiFallback:
    @pytest.mark.asyncio
    async def test_a_tighter_server_limit_is_absorbed_by_splitting(
        self, tts, tmp_path
    ):
        """Our ceiling is a guess; a 400 on a 300-character chunk still heals."""
        server = SentenceLimitedGoogle(limit=150)
        tts.client.post = AsyncMock(side_effect=server.post)
        out = str(tmp_path / "out.mp3")

        await tts.generate_audio(SAMPLE, out)

        assert server.failed, "the fake never rejected anything"
        assert server.served
        assert all(
            longest_sentence(spoken) <= 150 for _kind, spoken in server.served
        )
        # Rejected text is never retried unchanged.
        assert not (
            {text for _kind, text in server.failed}
            & {text for _kind, text in server.served}
        )
        with open(out, "rb") as f:
            assert f.read() == b"".join(
                b"SEG:" + spoken[:4].encode() for _kind, spoken in server.served
            )

    @pytest.mark.asyncio
    async def test_timepoint_fallback_keeps_words_aligned(
        self, timepoint_tts, tmp_path, monkeypatch
    ):
        server = SentenceLimitedGoogle(limit=150)
        install_durations(monkeypatch, server)
        timepoint_tts.client.post = AsyncMock(side_effect=server.post)

        timing = await timepoint_tts.generate_audio_with_timing(
            SAMPLE, str(tmp_path / "out.mp3")
        )

        assert server.failed
        assert timing["timings_source"] == "engine"
        assert [word for word, _start, _end in timing["word_timings"]] == SAMPLE.split()

    @pytest.mark.asyncio
    async def test_repeated_400_stops_at_the_depth_cap(
        self, tts, tmp_path, monkeypatch
    ):
        """A server that rejects every size must fail fast, not loop."""
        monkeypatch.setattr(
            "lue.tts.google_cloud_tts.MAX_SENTENCE_SPLIT_DEPTH", 2
        )
        server = SentenceLimitedGoogle(limit=0)
        tts.client.post = AsyncMock(side_effect=server.post)

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio(SAMPLE, str(tmp_path / "out.mp3"))

        assert 1 < len(server.requests) <= 2 ** 3
        texts = [spoken for _kind, spoken in server.requests]
        assert len(texts) == len(set(texts))

    @pytest.mark.asyncio
    async def test_an_unrelated_400_is_not_split_or_retried(self, tts, tmp_path):
        response = make_response(
            400, {"error": {"message": "Invalid voice name", "status": "INVALID_ARGUMENT"}}
        )
        tts.client.post = AsyncMock(return_value=response)

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio(SAMPLE, str(tmp_path / "out.mp3"))

        assert tts.client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_an_unsplittable_chunk_raises_instead_of_looping(
        self, tts, tmp_path
    ):
        """One word with no boundary left: the API error is surfaced."""
        tts.client.post = AsyncMock(
            return_value=make_response(400, {"error": {"message": LONG_SENTENCE_MESSAGE}})
        )

        with pytest.raises(GoogleCloudAPIError):
            await tts.generate_audio("Supercalifragilisticexpialidocious", str(tmp_path / "x.mp3"))

        assert tts.client.post.await_count == 1

    def test_minimum_piece_size_is_below_the_ceiling(self):
        assert MIN_SENTENCE_CHARS < MAX_SENTENCE_CHARS
        assert MAX_SENTENCE_SPLIT_DEPTH >= 1
