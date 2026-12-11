"""Tests for :func:`lue.tts_parallel._resolve_duration`.

A queue item's duration and its timing payload must describe the same length.
When a provider (or a cache sidecar) only carries an estimate, the audio file
is probed and the schedule is re-derived against the measurement; provider word
boundaries survive that re-derivation while a synthetic schedule is rebuilt.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lue import tts_parallel
from lue.timing_calculator import process_tts_timing_data
from lue.tts_cache import CacheHit

TEXT = "Alpha beta gamma."


def estimated_payload(text: str = TEXT) -> dict:
    """What the estimator produces with no provider timings or duration."""
    return process_tts_timing_data(text, [], None)


def engine_payload() -> dict:
    """A provider payload with real word boundaries but no clip length."""
    return process_tts_timing_data(
        TEXT,
        [("Alpha", 0.0, 0.4), ("beta", 0.4, 0.7), ("gamma.", 0.7, 1.0)],
        None,
    )


def unmeasured_engine_payload() -> dict:
    """Provider boundaries with *no usable* total duration at all."""
    payload = engine_payload()
    payload["total_duration"] = 0.0
    return payload


@pytest.fixture
def probe(monkeypatch):
    """Install a fake ffprobe; ``None`` means "cannot measure"."""

    state = {"value": None, "calls": 0}

    async def fake_probe(path: str):
        state["calls"] += 1
        return state["value"]

    monkeypatch.setattr(tts_parallel, "_probe_duration", fake_probe)
    return state


class TestMeasuredPayloadsAreTrusted:
    @pytest.mark.asyncio
    async def test_provided_duration_is_not_re_probed(self, probe):
        timing = process_tts_timing_data(TEXT, [], 1.4)
        assert timing["duration_source"] == "provided"
        probe["value"] = 9.0

        duration, resolved = await tts_parallel._resolve_duration(
            timing, TEXT, "unused.mp3"
        )

        assert duration == pytest.approx(1.4)
        assert resolved is timing
        assert probe["calls"] == 0

    @pytest.mark.asyncio
    async def test_legacy_sidecar_without_provenance_is_trusted(self, probe):
        legacy = {"word_timings": [], "total_duration": 2.5}
        probe["value"] = 9.0

        duration, resolved = await tts_parallel._resolve_duration(
            legacy, TEXT, "unused.mp3"
        )

        assert duration == pytest.approx(2.5)
        assert resolved is legacy
        assert probe["calls"] == 0


class TestEstimatedPayloadsAreReDerived:
    @pytest.mark.asyncio
    async def test_estimator_length_is_replaced_by_the_measurement(self, probe):
        timing = estimated_payload()
        probe["value"] = 1.8

        duration, resolved = await tts_parallel._resolve_duration(
            timing, TEXT, "clip.mp3"
        )

        assert duration == pytest.approx(1.8)
        assert resolved["total_duration"] == pytest.approx(1.8)
        assert resolved["duration_source"] == "provided"
        # The 0.3 s/word guess must not survive a real measurement.
        assert resolved["timings_source"] == "estimated"
        assert resolved["word_timings"]
        assert resolved["word_timings"][-1][2] <= 1.8 + 1e-9

    @pytest.mark.asyncio
    async def test_probe_failure_keeps_the_existing_estimate(self, probe):
        timing = estimated_payload()
        probe["value"] = None

        duration, resolved = await tts_parallel._resolve_duration(
            timing, TEXT, "clip.mp3"
        )

        assert duration == pytest.approx(timing["total_duration"])
        assert resolved is timing

    @pytest.mark.asyncio
    async def test_empty_payload_without_a_probe_still_returns_a_schedule(
        self, probe
    ):
        probe["value"] = None

        duration, resolved = await tts_parallel._resolve_duration(
            {}, TEXT, "clip.mp3"
        )

        assert duration > 0
        assert resolved["word_timings"]
        assert resolved["total_duration"] == pytest.approx(duration)


class TestEngineTimingsSurviveTheMeasurement:
    @pytest.mark.asyncio
    async def test_word_boundaries_are_kept_while_length_is_measured(self, probe):
        timing = unmeasured_engine_payload()
        probe["value"] = 1.25

        duration, resolved = await tts_parallel._resolve_duration(
            timing, TEXT, "clip.mp3"
        )

        assert duration == pytest.approx(1.25)
        assert resolved["total_duration"] == pytest.approx(1.25)
        assert resolved["duration_source"] == "provided"
        assert resolved["timings_source"] == "engine"
        assert resolved["word_timings"] == [
            ("Alpha", 0.0, 0.4),
            ("beta", 0.4, 0.7),
            ("gamma.", 0.7, 1.0),
        ]

    @pytest.mark.asyncio
    async def test_zero_probe_is_not_a_measurement(self, probe):
        timing = unmeasured_engine_payload()
        probe["value"] = 0.0

        duration, resolved = await tts_parallel._resolve_duration(
            timing, TEXT, "clip.mp3"
        )

        assert duration == pytest.approx(1.0)
        assert resolved["total_duration"] == pytest.approx(1.0)
        assert resolved["timings_source"] == "engine"


# ---------------------------------------------------------------------------
# Stale cache sidecars: a failed re-probe must never look verified
# ---------------------------------------------------------------------------


class _FakeCache:
    """Cache returning one fixed stale hit and recording every store."""

    def __init__(self, timing_info: dict, audio_path: str, stale: bool = True):
        self.hit = CacheHit(
            audio_path=audio_path,
            timing_info=timing_info,
            duration=timing_info.get("total_duration", 0.0),
            stale_duration=stale,
        )
        self.lookups = 0
        self.stored: list[tuple[str, str, dict]] = []

    def lookup(self, text: str):
        self.lookups += 1
        return self.hit

    def store(self, text: str, audio_path: str, timing_info: dict) -> bool:
        self.stored.append((text, audio_path, timing_info))
        return True


def _stale_sidecar() -> dict:
    """A pre-frame-sum sidecar: claims a measurement that is really a guess."""
    return process_tts_timing_data(TEXT, [], 3.0)


def _generator(cache: _FakeCache) -> tts_parallel.ParallelTTSGen:
    return tts_parallel.ParallelTTSGen(
        reader=SimpleNamespace(),
        tts_model=SimpleNamespace(name="fake", output_format="mp3"),
        max_concurrent=1,
        cache=cache,
    )


class TestFailedRevalidationIsNotStamped:
    @pytest.mark.asyncio
    async def test_failed_probe_leaves_the_sidecar_untouched(self, probe, tmp_path):
        timing = _stale_sidecar()
        cache = _FakeCache(timing, str(tmp_path / "clip.mp3"))
        gen = _generator(cache)
        probe["value"] = None

        result = await gen._generate_one_sequential((0, 0, 0), TEXT)

        assert result.duration == pytest.approx(3.0)
        assert result.timing_info is timing
        # Storing here would stamp the entry as re-measured, which it was not.
        assert cache.stored == []

    @pytest.mark.asyncio
    async def test_zero_probe_leaves_the_sidecar_untouched(self, probe, tmp_path):
        timing = _stale_sidecar()
        cache = _FakeCache(timing, str(tmp_path / "clip.mp3"))
        gen = _generator(cache)
        probe["value"] = 0.0

        result = await gen._generate_one_sequential((0, 0, 0), TEXT)

        assert result.duration == pytest.approx(3.0)
        assert cache.stored == []

    @pytest.mark.asyncio
    async def test_failed_probe_is_retried_on_the_next_hit(self, probe, tmp_path):
        """The entry stays stale, so a later hit may still be corrected."""
        timing = _stale_sidecar()
        cache = _FakeCache(timing, str(tmp_path / "clip.mp3"))
        gen = _generator(cache)
        probe["value"] = None

        await gen._generate_one_sequential((0, 0, 0), TEXT)
        await gen._generate_one_sequential((0, 0, 0), TEXT)

        assert probe["calls"] == 2
        assert cache.stored == []

    @pytest.mark.asyncio
    async def test_parallel_worker_does_not_stamp_a_failed_probe(
        self, probe, tmp_path
    ):
        timing = _stale_sidecar()
        cache = _FakeCache(timing, str(tmp_path / "clip.mp3"))
        gen = _generator(cache)
        probe["value"] = None

        gen.submit((0, 0, 0), TEXT)
        await gen.dispatch()
        result = await gen.drain_next()
        await gen.shutdown()

        assert result is not None
        assert result.duration == pytest.approx(3.0)
        assert result.timing_info is timing
        assert cache.stored == []


class TestSuccessfulRevalidationIsStamped:
    @pytest.mark.asyncio
    async def test_agreeing_probe_stamps_without_rebuilding(self, probe, tmp_path):
        timing = _stale_sidecar()
        cache = _FakeCache(timing, str(tmp_path / "clip.mp3"))
        gen = _generator(cache)
        probe["value"] = 3.10  # inside DURATION_AGREEMENT_TOLERANCE_S

        result = await gen._generate_one_sequential((0, 0, 0), TEXT)

        assert result.duration == pytest.approx(3.0)
        assert result.timing_info is timing
        assert len(cache.stored) == 1
        assert cache.stored[0][2] is timing

    @pytest.mark.asyncio
    async def test_disagreeing_probe_stamps_the_measured_length(
        self, probe, tmp_path
    ):
        timing = _stale_sidecar()
        cache = _FakeCache(timing, str(tmp_path / "clip.mp3"))
        gen = _generator(cache)
        probe["value"] = 5.3

        result = await gen._generate_one_sequential((0, 0, 0), TEXT)

        assert result.duration == pytest.approx(5.3)
        assert result.timing_info["total_duration"] == pytest.approx(5.3)
        assert len(cache.stored) == 1
        assert cache.stored[0][2]["total_duration"] == pytest.approx(5.3)

    @pytest.mark.asyncio
    async def test_parallel_worker_stamps_a_successful_reprobe(
        self, probe, tmp_path
    ):
        timing = _stale_sidecar()
        cache = _FakeCache(timing, str(tmp_path / "clip.mp3"))
        gen = _generator(cache)
        probe["value"] = 5.3

        gen.submit((0, 0, 0), TEXT)
        await gen.dispatch()
        result = await gen.drain_next()
        await gen.shutdown()

        assert result is not None
        assert result.duration == pytest.approx(5.3)
        assert len(cache.stored) == 1


class TestRevalidateCachedDuration:
    @pytest.mark.asyncio
    async def test_reports_unverified_on_probe_failure(self, probe, tmp_path):
        timing = _stale_sidecar()
        probe["value"] = None

        duration, resolved, verified = (
            await tts_parallel._revalidate_cached_duration(
                timing, TEXT, str(tmp_path / "clip.mp3")
            )
        )

        assert duration == pytest.approx(3.0)
        assert resolved is timing
        assert verified is False

    @pytest.mark.asyncio
    async def test_reports_verified_on_probe_success(self, probe, tmp_path):
        timing = _stale_sidecar()
        probe["value"] = 5.3

        duration, resolved, verified = (
            await tts_parallel._revalidate_cached_duration(
                timing, TEXT, str(tmp_path / "clip.mp3")
            )
        )

        assert duration == pytest.approx(5.3)
        assert resolved["total_duration"] == pytest.approx(5.3)
        assert verified is True
