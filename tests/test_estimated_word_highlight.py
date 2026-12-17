"""Tests for estimated word highlighting for providers without word timings.

Providers without native word timings still get a synthetic schedule from the
fallback producers (``timing_calculator._estimated_timings_payload``).  Word
highlighting (including that estimate) is now the default: a provider or a
single clip without boundaries must not silently drop the highlight to
sentence level.  Native engine boundaries are always kept.

The opt-out is explicit: ``LUE_ESTIMATED_WORD_HIGHLIGHT=0`` forces
sentence-level highlighting for non-timing providers, remembers the user's
mode, and restores it when a timing-capable provider is selected.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lue import config
from lue.reader import Lue
from lue.tts.google_cloud_tts import DEFAULT_VOICE, GoogleCloudTTS


class _FakeTTS:
    """Minimal TTS surface used by ``Lue.initialize_tts``."""

    name = "fake"

    def __init__(self, supports_word_timing: bool, init_ok: bool = True):
        self.supports_word_timing = supports_word_timing
        self._init_ok = init_ok
        self.warmed_up = False

    async def initialize(self) -> bool:
        return self._init_ok

    async def warm_up(self) -> None:
        self.warmed_up = True


class _VoiceDependentTTS(_FakeTTS):
    """Provider whose timing capability follows the selected voice.

    This mirrors Google Cloud (WaveNet marks vs. Chirp none) and Helperbird
    (DragonHD Omni vs. base), the two providers the estimate exists for.
    """

    name = "voice-dependent"

    def __init__(self, voice: str, timing_voices):
        self.voice = voice
        self._timing_voices = set(timing_voices)
        self.warmed_up = False

    @property
    def supports_word_timing(self) -> bool:
        return self.voice in self._timing_voices

    async def initialize(self) -> bool:
        return True


def _make_reader(model) -> Lue:
    reader = object.__new__(Lue)
    reader.tts_model = model
    reader.console = Mock()
    reader.is_paused = False
    reader._saved_word_highlight_mode = None
    return reader


def _printed(reader: Lue) -> str:
    return " ".join(
        " ".join(str(arg) for arg in call.args)
        for call in reader.console.print.call_args_list
    )


def _google_model(mock_console, monkeypatch, *, voice=None):
    """A real Google provider with the network path stubbed out."""
    monkeypatch.setattr(
        GoogleCloudTTS, "initialize", lambda self: _async_true()
    )
    if voice is None:
        model = GoogleCloudTTS(mock_console)
    else:
        model = GoogleCloudTTS(mock_console, voice=voice)
    return model


async def _async_true() -> bool:
    return True


# ── default behaviour: estimate is shown, native is kept ───────────────────


async def test_default_keeps_word_highlight_for_timing_less_provider(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))

    assert await reader.initialize_tts() is True

    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader._saved_word_highlight_mode is None
    assert reader.effective_word_highlight_mode() == 2
    printed = _printed(reader)
    assert "estimate" in printed and "may drift" in printed
    assert "LUE_ESTIMATED_WORD_HIGHLIGHT=0" in printed


async def test_default_keeps_mode_for_timing_capable_provider(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _make_reader(_FakeTTS(supports_word_timing=True))

    assert await reader.initialize_tts() is True

    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader._saved_word_highlight_mode is None
    assert reader.effective_word_highlight_mode() == 2
    assert "estimate" not in _printed(reader)


async def test_default_with_mode_off_says_nothing(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 0)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))

    assert await reader.initialize_tts() is True

    assert config.WORD_HIGHLIGHT_MODE == 0
    assert reader._saved_word_highlight_mode is None
    assert _printed(reader) == ""


async def test_default_restores_a_mode_saved_by_an_earlier_provider(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 0)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))
    reader._saved_word_highlight_mode = 1

    assert await reader.initialize_tts() is True

    assert config.WORD_HIGHLIGHT_MODE == 1
    assert reader._saved_word_highlight_mode is None
    assert "estimate" in _printed(reader)


# ── explicit opt-out still forces sentence-level highlighting ──────────────


async def test_opt_out_disables_word_highlight_and_saves_mode(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))

    assert await reader.initialize_tts() is True

    assert config.WORD_HIGHLIGHT_MODE == 0
    assert reader._saved_word_highlight_mode == 2
    assert "sentence-level highlighting" in _printed(reader)


async def test_opt_out_failed_initialization_leaves_mode_untouched(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    reader = _make_reader(_FakeTTS(supports_word_timing=False, init_ok=False))

    assert await reader.initialize_tts() is False

    assert config.WORD_HIGHLIGHT_MODE == 1
    assert reader._saved_word_highlight_mode is None
    assert reader.tts_model is None
    assert reader.is_paused is True


async def test_switch_back_to_timing_provider_restores_saved_mode(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))

    await reader.initialize_tts()
    assert config.WORD_HIGHLIGHT_MODE == 0
    assert reader._saved_word_highlight_mode == 2

    reader.tts_model = _FakeTTS(supports_word_timing=True)
    await reader.initialize_tts()

    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader._saved_word_highlight_mode is None


# ── dynamic voice changes re-evaluate the policy ───────────────────────────


async def test_voice_change_keeps_estimate_by_default_and_restores_native(
    monkeypatch,
):
    """One provider can expose both timing-capable and timing-less voices."""
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    model = _VoiceDependentTTS("wavenet", {"wavenet", "neural2"})
    reader = _make_reader(model)
    reader.tts_voice = "wavenet"

    assert await reader.initialize_tts() is True
    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader.effective_word_highlight_mode() == 2

    reader._set_voice("chirp")

    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader._saved_word_highlight_mode is None
    assert reader.effective_word_highlight_mode() == 2
    assert "estimate" in _printed(reader)

    reader._set_voice("neural2")

    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader._saved_word_highlight_mode is None
    assert reader.effective_word_highlight_mode() == 2


async def test_voice_change_under_opt_out_reapplies_the_gate(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    model = _VoiceDependentTTS("wavenet", {"wavenet", "neural2"})
    reader = _make_reader(model)
    reader.tts_voice = "wavenet"

    assert await reader.initialize_tts() is True
    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader.effective_word_highlight_mode() == 2

    reader._set_voice("chirp")

    assert config.WORD_HIGHLIGHT_MODE == 0
    assert reader._saved_word_highlight_mode == 2
    assert reader.effective_word_highlight_mode() == 0
    assert "sentence-level highlighting" in _printed(reader)

    reader._set_voice("neural2")

    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader._saved_word_highlight_mode is None
    assert reader.effective_word_highlight_mode() == 2


def test_voice_change_on_a_stand_in_reader_is_safe(monkeypatch):
    """The picker's stub borrows ``_set_voice`` without the gate helpers."""
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    reader = SimpleNamespace(
        tts_model=SimpleNamespace(voice="old"),
        tts_voice="old",
        tts_cache=None,
    )

    Lue._set_voice(reader, "new")

    assert reader.tts_model.voice == "new"
    assert reader.tts_voice == "new"
    assert config.WORD_HIGHLIGHT_MODE == 1


# ── per-segment provenance ─────────────────────────────────────────────────


def _estimated_reader():
    reader = _make_reader(_FakeTTS(supports_word_timing=True))
    reader._sink_seg = SimpleNamespace(
        timings_source="estimated", word_timings=[(0.0, 0.0, 0.3)]
    )
    return reader


def test_estimated_segment_is_shown_by_default(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _estimated_reader()

    assert reader.effective_word_highlight_mode() == 2


def test_estimated_segment_falls_back_to_sentence_level_on_opt_out(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _estimated_reader()

    assert reader.effective_word_highlight_mode() == 0


def test_engine_segment_keeps_the_users_mode(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _estimated_reader()
    reader._sink_seg = SimpleNamespace(
        timings_source="engine", word_timings=[(0.0, 0.0, 0.3)]
    )

    assert reader.effective_word_highlight_mode() == 2


def test_capable_provider_segment_without_timings_is_estimated(monkeypatch):
    """A timing-capable provider can still answer one chunk with no marks."""
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    reader = _estimated_reader()
    reader._sink_seg = SimpleNamespace(timings_source=None, word_timings=[])

    assert reader.effective_word_highlight_mode() == 0

    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    assert reader.effective_word_highlight_mode() == 1


def test_segment_with_real_timings_and_unknown_provenance_is_kept(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    reader = _estimated_reader()
    reader._sink_seg = SimpleNamespace(
        timings_source=None, word_timings=[(0.0, 0.0, 0.3)]
    )

    assert reader.effective_word_highlight_mode() == 1


def test_legacy_path_uses_the_payloads_timings_source(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _make_reader(_FakeTTS(supports_word_timing=True))
    reader._sink_seg = None
    reader.current_sentence_timings_source = "estimated"
    reader.current_word_timings = [(0.0, 0.0, 0.3)]

    assert reader.effective_word_highlight_mode() == 0

    reader.current_sentence_timings_source = "engine"
    assert reader.effective_word_highlight_mode() == 2


def test_legacy_path_with_no_timings_and_unknown_source_is_estimated(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 2)
    reader = _make_reader(_FakeTTS(supports_word_timing=True))
    reader._sink_seg = None
    reader.current_sentence_timings_source = None
    reader.current_word_timings = []

    assert reader.effective_word_highlight_mode() == 0


# ── the ``w`` toggle works by default, opt-out only saves ──────────────────


def test_toggle_is_live_by_default_for_timing_less_provider(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 0)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))

    assert reader._cycle_word_highlight_mode() is True

    assert config.WORD_HIGHLIGHT_MODE == 1
    assert reader._saved_word_highlight_mode is None
    assert reader.effective_word_highlight_mode() == 1


def test_toggle_under_opt_out_saves_the_preference_but_stays_sentence_level(
    monkeypatch,
):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 0)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))

    assert reader._cycle_word_highlight_mode() is False

    assert reader._saved_word_highlight_mode == 1
    assert config.WORD_HIGHLIGHT_MODE == 0
    assert reader.effective_word_highlight_mode() == 0
    assert "LUE_ESTIMATED_WORD_HIGHLIGHT=0" in _printed(reader)


def test_toggle_under_opt_out_can_cycle_the_preference_back_off(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 0)
    reader = _make_reader(_FakeTTS(supports_word_timing=False))
    reader._saved_word_highlight_mode = 1

    assert reader._cycle_word_highlight_mode() is False

    assert reader._saved_word_highlight_mode == 2
    assert config.WORD_HIGHLIGHT_MODE == 0


def test_saved_preference_becomes_live_after_a_capable_voice(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 0)
    model = _VoiceDependentTTS("chirp", {"wavenet"})
    reader = _make_reader(model)
    reader.tts_voice = "chirp"

    reader._cycle_word_highlight_mode()
    assert reader._saved_word_highlight_mode == 1

    reader._set_voice("wavenet")
    assert config.WORD_HIGHLIGHT_MODE == 1
    assert reader._saved_word_highlight_mode is None

    # ``w`` is live again for a timing-capable voice.
    assert reader._cycle_word_highlight_mode() is True
    assert config.WORD_HIGHLIGHT_MODE == 2


# ── Google Cloud: the real default voice and its two flags ─────────────────


def test_google_default_voice_has_no_native_timings(mock_console, monkeypatch):
    """The shipped default is Chirp 3 HD and the timepoint flag is off."""
    monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
    model = GoogleCloudTTS(mock_console)

    assert model.voice == DEFAULT_VOICE == "en-US-Chirp3-HD-Aoede"
    assert model.supports_word_timing is False


def test_estimated_payload_has_words_to_highlight():
    """The default word highlight needs a real schedule, not just a mode."""
    from lue.timing_calculator import process_tts_timing_data

    payload = process_tts_timing_data("Hello brave new world.", [], 2.0)

    assert payload["timings_source"] == "estimated"
    assert [word for word, _start, _end in payload["word_timings"]] == [
        "Hello",
        "brave",
        "new",
        "world",
    ]


async def test_google_default_voice_gets_estimated_word_highlight(
    mock_console, monkeypatch
):
    """User workflow: default Google voice + default config shows words."""
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    model = _google_model(mock_console, monkeypatch)
    reader = _make_reader(model)

    assert await reader.initialize_tts() is True

    assert config.WORD_HIGHLIGHT_MODE == 1
    assert reader._saved_word_highlight_mode is None
    assert reader.effective_word_highlight_mode() == 1
    assert "estimate" in _printed(reader)


async def test_google_default_voice_w_toggle_is_live(mock_console, monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", True)
    monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    model = _google_model(mock_console, monkeypatch)
    reader = _make_reader(model)
    await reader.initialize_tts()

    assert reader._cycle_word_highlight_mode() is True
    assert config.WORD_HIGHLIGHT_MODE == 2
    assert reader.effective_word_highlight_mode() == 2


async def test_google_native_voice_keeps_engine_timings(mock_console, monkeypatch):
    """A mark-capable voice is never downgraded to the estimate."""
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", True)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    model = _google_model(mock_console, monkeypatch, voice="en-US-Wavenet-D")
    reader = _make_reader(model)
    reader._sink_seg = SimpleNamespace(
        timings_source="engine", word_timings=[("Hello", 0.0, 0.3)]
    )

    assert await reader.initialize_tts() is True

    assert model.supports_word_timing is True
    assert config.WORD_HIGHLIGHT_MODE == 1
    assert reader.effective_word_highlight_mode() == 1


async def test_google_opt_out_restores_sentence_level(mock_console, monkeypatch):
    monkeypatch.setattr(config, "ALLOW_ESTIMATED_WORD_HIGHLIGHT", False)
    monkeypatch.setattr(config, "GOOGLE_TTS_WORD_TIMEPOINTS", False)
    monkeypatch.setattr(config, "WORD_HIGHLIGHT_MODE", 1)
    model = _google_model(mock_console, monkeypatch)
    reader = _make_reader(model)

    assert await reader.initialize_tts() is True

    assert config.WORD_HIGHLIGHT_MODE == 0
    assert reader._saved_word_highlight_mode == 1
    assert reader.effective_word_highlight_mode() == 0
    assert "sentence-level highlighting" in _printed(reader)


# ── the environment variable wiring ────────────────────────────────────────


def test_estimated_highlight_is_on_by_default(tmp_path):
    from tests.test_config_env import _probe_config

    values = _probe_config(tmp_path, {"LUE_ESTIMATED_WORD_HIGHLIGHT": ""})
    assert values["allow_estimated_word_highlight"] is True


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on"])
def test_estimated_highlight_accepts_truthy_spellings(tmp_path, raw):
    from tests.test_config_env import _probe_config

    values = _probe_config(tmp_path, {"LUE_ESTIMATED_WORD_HIGHLIGHT": raw})
    assert values["allow_estimated_word_highlight"] is True


@pytest.mark.parametrize("raw", ["0", "false", "no", "off", "banana"])
def test_estimated_highlight_rejects_non_truthy_values(tmp_path, raw):
    from tests.test_config_env import _probe_config

    values = _probe_config(tmp_path, {"LUE_ESTIMATED_WORD_HIGHLIGHT": raw})
    assert values["allow_estimated_word_highlight"] is False
