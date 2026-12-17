"""ffmpeg-backed regression tests for decoded-length measurement.

``ffprobe``'s container duration is a header estimate.  For a concatenated
MP3 -- several independently encoded streams written back to back, which is
how the Google Cloud provider assembles chunked synthesis -- it is derived
from the *first* stream's bitrate, so it can report seconds less than the
audio a player actually decodes.  Pacing and word highlighting are derived
from this number, so the shortfall is audible.

These tests build a real concatenated MP3 with ffmpeg and check that
:func:`lue.audio.get_audio_duration` returns the decoded length (matching the
PCM a decoder produces sample-for-sample, within one MP3 frame), not the
header estimate.  The missing-file and memoisation tests need no ffmpeg.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from lue import audio

SR = 24000
# One MP3 frame at 24 kHz; encoder padding gives a couple of frames of slack.
FRAME_S = 1152 / SR

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required",
)


@pytest.fixture(autouse=True)
def _fresh_duration_cache():
    """Keep the process-wide duration memo from leaking between tests."""
    audio.clear_audio_duration_cache()
    yield
    audio.clear_audio_duration_cache()


def _encode(tmp_path, name: str, *, seconds: float, freq: float, bitrate: str):
    path = tmp_path / name
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi",
            "-i", f"sine=frequency={freq}:sample_rate={SR}:duration={seconds}",
            "-codec:a", "libmp3lame",
            "-b:a", bitrate,
            str(path),
        ],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    return path


@pytest.fixture(scope="module")
def concatenated_mp3(tmp_path_factory):
    """Two MP3 streams concatenated byte-for-byte, as the provider does.

    The first chunk is encoded at a higher bitrate than the second, which is
    what makes the container's first-header bitrate estimate come out short:
    ffprobe computes ``file_size * 8 / 128000`` and reports ~3.6 s for ~5.3 s
    of audio.  Without the first chunk being the faster one the estimate can
    accidentally be close, which would not exercise the regression.
    """
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required")  # pragma: no cover

    root = tmp_path_factory.mktemp("duration-mp3")
    first = _encode(root, "first.mp3", seconds=3.0, freq=440.0, bitrate="128k")
    second = _encode(root, "second.mp3", seconds=2.25, freq=660.0, bitrate="32k")

    path = root / "concatenated.mp3"
    path.write_bytes(first.read_bytes() + second.read_bytes())
    return path


def _decoded_seconds(path) -> float:
    """Decode to PCM with ffmpeg and return the exact played length."""
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-map", "0:a:0",
            "-f", "s16le", "-acodec", "pcm_s16le", "-",
        ],
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    # Mono source: two bytes per sample, no interleaving to undo.
    samples = len(proc.stdout) // 2
    return samples / SR


@requires_ffmpeg
class TestConcatenatedMp3:
    @pytest.mark.asyncio
    async def test_container_header_reports_a_short_length(self, concatenated_mp3):
        """Precondition: this file really has the bug the fix targets."""
        info = await audio._probe_container(str(concatenated_mp3))

        assert info["codec_name"] == "mp3"
        decoded = _decoded_seconds(concatenated_mp3)
        assert info["duration"] < decoded - 1.0
        assert not audio.durations_agree(info["duration"], decoded)

    @pytest.mark.asyncio
    async def test_measured_duration_matches_decoded_samples(self, concatenated_mp3):
        measured = await audio.get_audio_duration(str(concatenated_mp3))
        decoded = _decoded_seconds(concatenated_mp3)

        assert measured is not None
        # Sample accurate up to MP3 frame granularity, not merely "close".
        assert measured == pytest.approx(decoded, abs=FRAME_S)
        assert audio.durations_agree(measured, decoded)

    @pytest.mark.asyncio
    async def test_measurement_uses_the_full_file_not_the_first_header(
        self, concatenated_mp3
    ):
        info = await audio._probe_container(str(concatenated_mp3))
        measured = await audio.get_audio_duration(str(concatenated_mp3))

        assert measured is not None
        assert measured > info["duration"] + 1.0
        # Each chunk is 3.0 s + 2.25 s; encoder padding adds a few frames.
        assert measured == pytest.approx(5.25, abs=0.10)

    @pytest.mark.asyncio
    async def test_repeated_measurement_is_memoised(
        self, concatenated_mp3, monkeypatch
    ):
        calls = 0
        original = audio._probe_container

        async def counting_probe(path):
            nonlocal calls
            calls += 1
            return await original(path)

        monkeypatch.setattr(audio, "_probe_container", counting_probe)

        first = await audio.get_audio_duration(str(concatenated_mp3))
        second = await audio.get_audio_duration(str(concatenated_mp3))

        assert first == second
        assert calls == 1

    @pytest.mark.asyncio
    async def test_clearing_the_cache_forces_a_re_probe(
        self, concatenated_mp3, monkeypatch
    ):
        calls = 0
        original = audio._probe_container

        async def counting_probe(path):
            nonlocal calls
            calls += 1
            return await original(path)

        monkeypatch.setattr(audio, "_probe_container", counting_probe)

        await audio.get_audio_duration(str(concatenated_mp3))
        audio.clear_audio_duration_cache()
        await audio.get_audio_duration(str(concatenated_mp3))

        assert calls == 2


class TestMissingFileAndFailuresAreNotCached:
    @pytest.mark.asyncio
    async def test_missing_file_returns_none_and_is_not_memoised(self, tmp_path):
        missing = tmp_path / "does-not-exist.mp3"

        assert await audio.get_audio_duration(str(missing)) is None
        assert audio._DURATION_CACHE == {}

        # A second call must not be answered from a cached failure.
        assert await audio.get_audio_duration(str(missing)) is None
        assert audio._DURATION_CACHE == {}

    @pytest.mark.asyncio
    async def test_unreadable_file_is_probed_again_instead_of_cached(
        self, tmp_path, monkeypatch
    ):
        corrupt = tmp_path / "corrupt.mp3"
        corrupt.write_bytes(b"not an mp3")

        calls = 0

        async def unusable_probe(path):
            nonlocal calls
            calls += 1
            return {}

        monkeypatch.setattr(audio, "_probe_container", unusable_probe)

        assert await audio.get_audio_duration(str(corrupt)) is None
        assert await audio.get_audio_duration(str(corrupt)) is None
        assert calls == 2
        assert audio._DURATION_CACHE == {}
