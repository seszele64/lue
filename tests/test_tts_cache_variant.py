"""Tests for the TTS cache variant discriminator and its pipeline wiring.

The cache key is ``engine:voice[:variant]:text``.  The variant exists so a
setting that changes the request without changing the voice (a resolved locale,
the opt-in Google SSML timepoint path) cannot reuse audio generated under the
old settings.  These tests cover the live getter the pipeline installs, the
fallback when a getter fails, and compatibility with sidecars written before
variant support existed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from lue import config
from lue.tts_cache import TTSCache
from lue.tts_pipeline import TTSPipeline


class Model:
    """Minimal stand-in for a provider with a live ``cache_variant``."""

    name = "fakeengine"

    def __init__(self, voice: str = "en-US-A", flag: bool = False) -> None:
        self.voice = voice
        self.flag = flag

    @property
    def cache_variant(self) -> str:
        return f"flag={int(self.flag)};voice={self.voice}"


def make_cache(tmp_path, **kwargs) -> TTSCache:
    return TTSCache(
        str(tmp_path / "cache"),
        10 * 1024 * 1024,
        "fakeengine",
        "en-US-A",
        **kwargs,
    )


def store_clip(cache: TTSCache, tmp_path, text: str = "Hello world") -> bool:
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"AUDIO")
    timing = {"word_timings": [], "total_duration": 0.5}
    return cache.store(text, str(clip), timing)


class TestLiveVariantGetter:
    def test_pipeline_installs_a_live_variant_getter(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)
        monkeypatch.setattr(config, "TTS_CACHE_DIR", str(tmp_path / "cache"))
        model = Model()
        reader = SimpleNamespace(
            chapter_idx=0,
            paragraph_idx=0,
            sentence_idx=0,
            tts_model=model,
        )

        pipeline = TTSPipeline(reader=reader)

        assert pipeline.cache is not None
        assert pipeline.cache.variant == "flag=0;voice=en-US-A"

        model.flag = True
        assert pipeline.cache.variant == "flag=1;voice=en-US-A"

    def test_pipeline_cache_misses_after_a_live_setting_change(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)
        monkeypatch.setattr(config, "TTS_CACHE_DIR", str(tmp_path / "cache"))
        model = Model()
        reader = SimpleNamespace(
            chapter_idx=0,
            paragraph_idx=0,
            sentence_idx=0,
            tts_model=model,
        )
        pipeline = TTSPipeline(reader=reader)
        cache = pipeline.cache

        assert store_clip(cache, tmp_path) is True
        assert cache.lookup("Hello world") is not None

        model.flag = True
        assert cache.lookup("Hello world") is None

        model.flag = False
        assert cache.lookup("Hello world") is not None

    def test_getter_failure_falls_back_to_the_static_variant(self, tmp_path):
        def broken():
            raise RuntimeError("settings unavailable")

        cache = make_cache(tmp_path, variant="static", variant_getter=broken)
        assert cache.variant == "static"
        assert store_clip(cache, tmp_path) is True
        assert cache.lookup("Hello world") is not None

    def test_getter_returning_none_is_treated_as_empty(self, tmp_path):
        cache = make_cache(tmp_path, variant_getter=lambda: None)
        assert cache.variant == ""
        assert store_clip(cache, tmp_path) is True
        assert cache.lookup("Hello world") is not None


class TestLegacySidecarCompatibility:
    def test_sidecar_without_variant_still_matches_the_empty_variant(
        self, tmp_path
    ):
        cache = make_cache(tmp_path)
        assert store_clip(cache, tmp_path) is True

        # Rewrite the sidecar the way a pre-variant release wrote it.
        sidecar = next((tmp_path / "cache" / "fakeengine").glob("*.json"))
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data.pop("variant", None)
        sidecar.write_text(json.dumps(data), encoding="utf-8")

        assert cache.lookup("Hello world") is not None

    def test_sidecar_without_variant_does_not_match_a_nonempty_variant(
        self, tmp_path
    ):
        cache = make_cache(tmp_path, variant="timepoints=1")
        assert store_clip(cache, tmp_path) is True

        sidecar = next((tmp_path / "cache" / "fakeengine").glob("*.json"))
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data.pop("variant", None)
        sidecar.write_text(json.dumps(data), encoding="utf-8")

        assert cache.lookup("Hello world") is None

    def test_empty_variant_keeps_the_legacy_key_format(self, tmp_path):
        import hashlib

        cache = make_cache(tmp_path)
        legacy = hashlib.sha256(
            "fakeengine:en-US-A:Hello world".encode("utf-8")
        ).hexdigest()[:16]
        assert cache._cache_key("Hello world") == legacy
