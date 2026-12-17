"""Reader-side tests for the voice picker, playback hand-off, and input keys.

No real ``Lue`` instance is built (no book, no TTS, no audio processes): the
methods under test are borrowed onto a stub, and the two side effects that
matter for playback -- teardown and resume -- are replaced with recorders.
What is asserted is the contract the user experiences:

  - opening the picker pauses playback and restores it on close/selection;
  - the saved choice is applied to the live provider, its cache facade, and
    the on-disk preference;
  - catalogues are read from cache first, refreshed in the background, and a
    failure keeps the cached list instead of blanking the overlay;
  - concurrent refreshes cannot overwrite a newer result;
  - ``V``, the arrow keys, Enter, and mouse clicks reach the right commands.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from rich.console import Console

from lue import config, input_handler, ui, voices
from lue import reader as reader_module
from lue.reader import Lue
from lue.theme import get_console

EDGE_VOICES = [
    {"name": "en-GB-RyanNeural", "locale": "en-GB", "gender": "Male",
     "friendly_name": "Ryan"},
    {"name": "en-US-JennyNeural", "locale": "en-US", "gender": "Female",
     "friendly_name": "Jenny"},
]


# ── stubs ──────────────────────────────────────────────────────────────────


class FakeTTS:
    name = "edge"
    voice = "en-US-JennyNeural"

    def __init__(self, voice: str | None = "en-US-JennyNeural") -> None:
        self.voice = voice


class FakeCache:
    def __init__(self, voice: str | None) -> None:
        self.voice = voice


class StubReader:
    """Only the state the voice-picker methods touch."""

    _open_voice_menu = Lue._open_voice_menu
    _close_voice_menu = Lue._close_voice_menu
    _apply_voice_selection = Lue._apply_voice_selection
    _resume_after_voice_menu = Lue._resume_after_voice_menu
    _refresh_voice_catalogue = Lue._refresh_voice_catalogue
    _start_voice_fetch = Lue._start_voice_fetch
    _set_voice = Lue._set_voice
    _reset_voice_selection = Lue._reset_voice_selection
    _update_voice_menu_scroll = Lue._update_voice_menu_scroll
    _voice_menu_metrics = Lue._voice_menu_metrics
    _move_voice_selection = Lue._move_voice_selection
    _voice_menu_page_size = Lue._voice_menu_page_size
    _handle_voice_click = Lue._handle_voice_click
    _voice_click_row = Lue._voice_click_row
    # The picker's audio work is serialised through these locks (shared with
    # pause toggles and navigation restarts), so the stub needs real ones --
    # faking them would hide the ordering bug the tests are here to catch.
    _voice_audio_guard = Lue._voice_audio_guard
    _cancel_voice_pending_tasks = Lue._cancel_voice_pending_tasks

    def __init__(self, *, paused: bool = True, provider: str = "edge") -> None:
        self.tts_model = FakeTTS()
        self.tts_provider_name = provider
        self.tts_voice = "en-US-JennyNeural"
        self.tts_cache = FakeCache("en-US-JennyNeural")

        self.is_paused = paused
        self.running = True
        # The picker compares the resume snapshot's sentence with the reader
        # position before restoring it under the lock; the stub's snapshot
        # below points at exactly this position.
        self.chapter_idx, self.paragraph_idx, self.sentence_idx = 1, 2, 3
        self.show_recent_menu = False
        self.show_chapter_index = False
        self.show_voice_menu = False
        self.voice_list = []
        self.voice_menu_selection_idx = 0
        self.voice_menu_scroll_offset = 0
        self.voice_menu_loading = False
        self.voice_menu_error = None
        self.voice_menu_resume = False
        self.voice_fetch_task = None
        self.voice_fetch_provider = None
        self.voice_menu_panel_x = 0
        self.voice_menu_panel_y = 0
        self.voice_menu_panel_width = 0
        self.voice_menu_panel_height = 0
        self.voice_menu_render_state = None
        self.pause_toggle_lock = asyncio.Lock()
        self.audio_restart_lock = asyncio.Lock()
        self.pending_restart_task = None
        self.current_pause_toggle_task = None
        self._resume = None
        self._sink_seg = object()
        self.commands = []
        self.saved_progress = 0

    # collaborators
    def _save_extended_progress(self, *args, **kwargs):
        self.saved_progress += 1

    def _snapshot_resume_position(self):
        return ((1, 2, 3), 4.5)

    def post_command(self, cmd):
        self.commands.append(cmd)


# ── fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def voice_files(tmp_path, monkeypatch):
    cache_file = tmp_path / "voices.json"
    pref_file = tmp_path / "voice_preferences.json"
    monkeypatch.setattr(config, "VOICE_CACHE_FILE", str(cache_file))
    monkeypatch.setattr(config, "VOICE_PREF_FILE", str(pref_file))
    return cache_file, pref_file


@pytest.fixture
def playback(monkeypatch):
    """Replace the audio/UI side effects and record them."""
    stops = []
    plays = []

    async def fake_stop(reader, *, preserve_resume=False):
        stops.append({"reader": reader, "preserve_resume": preserve_resume})

    async def fake_play(reader):
        plays.append(reader)

    async def fake_display(reader):
        return None

    monkeypatch.setattr(reader_module.audio, "stop_and_clear_audio", fake_stop)
    monkeypatch.setattr(reader_module.audio, "play_from_current_position", fake_play)
    monkeypatch.setattr(reader_module.ui, "display_ui", fake_display)
    monkeypatch.setattr(reader_module.ui, "get_terminal_size", lambda: (80, 24))
    return {"stops": stops, "plays": plays}


@pytest.fixture(autouse=True)
def known_shortcuts():
    """Keep input tests independent of whatever file earlier tests loaded."""
    saved = input_handler.KEYBOARD_SHORTCUTS
    input_handler.KEYBOARD_SHORTCUTS = input_handler.DEFAULT_KEYBOARD_SHORTCUTS
    yield
    input_handler.KEYBOARD_SHORTCUTS = saved


def seed_cache(voices_list=EDGE_VOICES, fetched_at=None, provider="edge"):
    voices.save_catalogue(
        provider,
        voices_list,
        fetched_at=time.time() if fetched_at is None else fetched_at,
    )


def paint_voice_overlay(reader, *, width=80, height=24):
    """Record the frame snapshot ``display_ui`` would publish.

    Mirrors the real code path: the window comes from
    :func:`lue.ui.voice_overlay_window` and the panel geometry from the same
    arithmetic ``display_ui`` uses, so a click test exercises the real
    contract instead of hand-picked coordinates.
    """
    start, window = ui.voice_overlay_window(
        reader.voice_list, reader.voice_menu_scroll_offset, height
    )
    reader.voice_menu_render_state = (
        start, [str(v.get("name") or "") for v in window]
    )
    total = len(reader.voice_list)
    panel_height = min(max(total, 1) + 4, height - 4)
    panel_width = min(72, width - 4)
    reader.voice_menu_panel_height = panel_height
    reader.voice_menu_panel_width = panel_width
    reader.voice_menu_panel_y = (height - panel_height) // 2
    reader.voice_menu_panel_x = (width - panel_width) // 2
    return reader


def click_row(reader, row):
    """Return 1-based ``(x, y)`` for visible voice row *row*."""
    x = reader.voice_menu_panel_x + 2
    y = reader.voice_menu_panel_y + 3 + row
    return x, y


# ── opening the picker ─────────────────────────────────────────────────────


class TestOpen:
    @pytest.mark.asyncio
    async def test_fresh_cache_is_shown_without_a_network_call(
        self, voice_files, playback, monkeypatch
    ):
        seed_cache()
        called = False

        async def fail_fetch(provider):
            nonlocal called
            called = True
            raise AssertionError("fresh cache must not refetch")

        monkeypatch.setattr(voices, "fetch_catalogue", fail_fetch)
        reader = StubReader(paused=True)

        await reader._open_voice_menu()

        assert called is False
        assert reader.show_voice_menu is True
        assert [v["name"] for v in reader.voice_list] == [
            "en-GB-RyanNeural",
            "en-US-JennyNeural",
        ]
        assert reader.voice_menu_loading is False
        assert reader.voice_menu_error is None
        # The current provider voice is preselected.
        assert reader.voice_list[reader.voice_menu_selection_idx]["name"] == (
            "en-US-JennyNeural"
        )

    @pytest.mark.asyncio
    async def test_playing_reader_is_paused_with_a_preserved_snapshot(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=False)

        await reader._open_voice_menu()

        assert reader.is_paused is True
        assert reader.voice_menu_resume is True
        assert reader._resume == ((1, 2, 3), 4.5)
        assert len(playback["stops"]) == 1
        assert playback["stops"][0]["preserve_resume"] is True

    @pytest.mark.asyncio
    async def test_already_paused_reader_is_not_touched(self, voice_files, playback):
        seed_cache()
        reader = StubReader(paused=True)

        await reader._open_voice_menu()

        assert reader.voice_menu_resume is False
        assert playback["stops"] == []
        assert reader._resume is None

    @pytest.mark.asyncio
    async def test_stale_cache_is_shown_immediately_then_refreshed(
        self, voice_files, playback, monkeypatch
    ):
        seed_cache(EDGE_VOICES[1:], fetched_at=time.time() - 10**6)
        fresh = [EDGE_VOICES[0]]

        async def fake_fetch(provider):
            return fresh

        monkeypatch.setattr(voices, "fetch_catalogue", fake_fetch)
        reader = StubReader(paused=True)

        await reader._open_voice_menu()

        # Cached list is on screen while the refresh runs.
        assert [v["name"] for v in reader.voice_list] == ["en-US-JennyNeural"]
        assert reader.voice_menu_loading is True

        await reader.voice_fetch_task

        assert [v["name"] for v in reader.voice_list] == ["en-GB-RyanNeural"]
        assert reader.voice_menu_loading is False
        assert reader.voice_menu_error is None
        # The refreshed catalogue is persisted for the next launch.
        cached, _ = voices.load_cached_catalogue("edge")
        assert [v["name"] for v in cached] == ["en-GB-RyanNeural"]

    @pytest.mark.asyncio
    async def test_empty_cache_fetches_and_populates(
        self, voice_files, playback, monkeypatch
    ):
        async def fake_fetch(provider):
            return list(EDGE_VOICES)

        monkeypatch.setattr(voices, "fetch_catalogue", fake_fetch)
        reader = StubReader(paused=True)

        await reader._open_voice_menu()
        assert reader.voice_menu_loading is True
        await reader.voice_fetch_task

        assert len(reader.voice_list) == 2
        assert reader.voice_menu_loading is False

    @pytest.mark.asyncio
    async def test_fetch_failure_keeps_cached_list_and_explains(
        self, voice_files, playback, monkeypatch
    ):
        seed_cache(fetched_at=time.time() - 10**6)

        async def fail_fetch(provider):
            raise voices.VoiceCatalogueError("offline")

        monkeypatch.setattr(voices, "fetch_catalogue", fail_fetch)
        reader = StubReader(paused=True)

        await reader._open_voice_menu()
        await reader.voice_fetch_task

        assert len(reader.voice_list) == 2
        assert reader.voice_menu_loading is False
        assert "offline" in reader.voice_menu_error
        assert "Showing cached voices" in reader.voice_menu_error

    @pytest.mark.asyncio
    async def test_unsupported_provider_explains_and_does_not_fetch(
        self, voice_files, playback, monkeypatch
    ):
        async def fail_fetch(provider):
            raise AssertionError("unsupported provider must not be fetched")

        monkeypatch.setattr(voices, "fetch_catalogue", fail_fetch)
        reader = StubReader(paused=True, provider="kokoro")
        reader.tts_model = FakeTTS("af_heart")
        reader.tts_voice = "af_heart"

        await reader._open_voice_menu()

        assert reader.voice_fetch_task is None
        assert reader.voice_menu_loading is False
        assert "No live voice list is available for 'kokoro'" in (
            reader.voice_menu_error
        )

    @pytest.mark.asyncio
    async def test_disabled_tts_shows_an_explanation(self, voice_files, playback):
        reader = StubReader(paused=True)
        reader.tts_model = None

        await reader._open_voice_menu()

        assert reader.show_voice_menu is True
        assert "TTS is disabled" in reader.voice_menu_error
        assert reader.voice_fetch_task is None


# ── closing and selecting ──────────────────────────────────────────────────


class TestSelection:
    @pytest.mark.asyncio
    async def test_close_resumes_when_open_was_playing(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=False)
        await reader._open_voice_menu()
        playback["plays"].clear()

        await reader._close_voice_menu()

        assert reader.show_voice_menu is False
        assert reader.is_paused is False
        assert playback["plays"] == [reader]
        assert reader.voice_menu_resume is False

    @pytest.mark.asyncio
    async def test_close_keeps_a_previously_paused_reader_paused(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()

        await reader._close_voice_menu()

        assert reader.is_paused is True
        assert playback["plays"] == []

    @pytest.mark.asyncio
    async def test_choosing_a_new_voice_updates_provider_cache_and_pref(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        # Index 0 is en-GB-RyanNeural; the provider still uses Jenny.
        reader.voice_menu_selection_idx = 0

        await reader._apply_voice_selection()

        assert reader.show_voice_menu is False
        assert reader.tts_model.voice == "en-GB-RyanNeural"
        assert reader.tts_voice == "en-GB-RyanNeural"
        assert reader.tts_cache.voice == "en-GB-RyanNeural"
        assert voices.load_selected_voice("edge") == "en-GB-RyanNeural"
        # A changed voice starts the current sentence cleanly: the mid-sentence
        # snapshot is dropped and the pipeline is stopped before switching.
        assert reader._resume is None
        assert len(playback["stops"]) == 1

    @pytest.mark.asyncio
    async def test_choosing_the_same_voice_does_not_restart_audio(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        reader.voice_menu_selection_idx = 1  # Jenny, already active

        await reader._apply_voice_selection()

        assert playback["stops"] == []
        assert voices.load_selected_voice("edge") == "en-US-JennyNeural"

    @pytest.mark.asyncio
    async def test_selection_while_playing_resumes_after_switch(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=False)
        await reader._open_voice_menu()
        reader.voice_menu_selection_idx = 0

        await reader._apply_voice_selection()

        assert reader.is_paused is False
        assert playback["plays"] == [reader]
        # First stop = open, second = switch before applying the new voice.
        assert len(playback["stops"]) == 2

    @pytest.mark.asyncio
    async def test_saved_selection_is_what_startup_resolves(self, voice_files, playback):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        reader.voice_menu_selection_idx = 0
        await reader._apply_voice_selection()

        # A new process resolves the saved choice before constructing the
        # provider (see __main__), then the picker preselects that voice.
        startup_voice = voices.resolve_startup_voice("edge", None)
        assert startup_voice == "en-GB-RyanNeural"

        reader2 = StubReader(paused=True)
        reader2.tts_model = FakeTTS(startup_voice)
        reader2.tts_voice = startup_voice
        reader2.voice_list = []
        await reader2._open_voice_menu()

        assert reader2.voice_list[reader2.voice_menu_selection_idx]["name"] == (
            "en-GB-RyanNeural"
        )

    @pytest.mark.asyncio
    async def test_out_of_range_selection_is_a_noop(self, voice_files, playback):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        reader.voice_menu_selection_idx = 99

        await reader._apply_voice_selection()

        assert reader.show_voice_menu is True
        assert reader.tts_model.voice == "en-US-JennyNeural"

    def test_set_voice_survives_a_cache_without_a_voice_attribute(self):
        reader = StubReader()
        reader.tts_cache = object()
        reader._set_voice("de-DE-KatjaNeural")
        assert reader.tts_model.voice == "de-DE-KatjaNeural"
        assert reader.tts_voice == "de-DE-KatjaNeural"


# ── navigation and clicks ──────────────────────────────────────────────────


class TestNavigation:
    def test_selection_wraps_and_supports_edges(self):
        reader = StubReader()
        reader.voice_list = list(EDGE_VOICES)

        reader.voice_menu_selection_idx = 0
        reader._move_voice_selection(-1)
        assert reader.voice_menu_selection_idx == 1
        reader._move_voice_selection(1)
        assert reader.voice_menu_selection_idx == 0

        reader._move_voice_selection(edge="end")
        assert reader.voice_menu_selection_idx == 1
        reader._move_voice_selection(edge="start")
        assert reader.voice_menu_selection_idx == 0

    def test_empty_list_cannot_move(self):
        reader = StubReader()
        assert reader._move_voice_selection(1) is False

    def test_scroll_window_follows_selection(self, playback):
        reader = StubReader()
        reader.voice_list = [{"name": f"v{i}"} for i in range(50)]
        reader.voice_menu_selection_idx = 45
        reader._update_voice_menu_scroll()
        # 24-row terminal -> 20 visible rows; selection must be inside.
        assert 45 - 20 < reader.voice_menu_scroll_offset <= 45

    @pytest.mark.asyncio
    async def test_click_on_a_row_selects_and_applies(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        paint_voice_overlay(reader)

        # First content row.
        await reader._handle_voice_click(*click_row(reader, 0))

        assert reader.tts_model.voice == "en-GB-RyanNeural"

    @pytest.mark.asyncio
    async def test_click_on_the_second_row_selects_that_voice(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        paint_voice_overlay(reader)

        await reader._handle_voice_click(*click_row(reader, 1))

        assert reader.tts_model.voice == "en-US-JennyNeural"

    @pytest.mark.asyncio
    async def test_click_outside_the_panel_is_ignored(self, voice_files, playback):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        paint_voice_overlay(reader)

        await reader._handle_voice_click(1, 1)

        assert reader.show_voice_menu is True
        assert reader.tts_model.voice == "en-US-JennyNeural"

    @pytest.mark.asyncio
    async def test_click_before_any_frame_was_painted_is_ignored(
        self, voice_files, playback
    ):
        """A click can arrive before the picker's first frame is on screen."""
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        reader.voice_menu_panel_x = 4
        reader.voice_menu_panel_y = 10
        reader.voice_menu_panel_width = 40
        reader.voice_menu_panel_height = 8
        assert reader.voice_menu_render_state is None

        await reader._handle_voice_click(5, 13)

        assert reader.show_voice_menu is True
        assert reader.tts_model.voice == "en-US-JennyNeural"

    @pytest.mark.asyncio
    async def test_click_is_stale_after_the_list_scrolled(
        self, voice_files, playback
    ):
        """The painted window no longer matches the scroll offset."""
        seed_cache()
        reader = StubReader(paused=True)
        reader.voice_list = [
            {"name": f"v{i:02d}", "locale": "en-US", "gender": "Female"}
            for i in range(40)
        ]
        reader.show_voice_menu = True
        paint_voice_overlay(reader)
        # Scroll without a repaint: the rows on screen are unchanged, but the
        # offset now points at a different window.
        reader.voice_menu_scroll_offset += 7

        await reader._handle_voice_click(*click_row(reader, 0))

        assert reader.show_voice_menu is True
        assert reader.tts_model.voice == "en-US-JennyNeural"

    @pytest.mark.asyncio
    async def test_click_is_stale_after_a_refresh_reordered_the_list(
        self, voice_files, playback
    ):
        """Same row, same index, different voice -> must not apply."""
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        paint_voice_overlay(reader)
        # A background refresh replaced the list without a repaint yet.
        reader.voice_list = list(reversed(EDGE_VOICES))

        await reader._handle_voice_click(*click_row(reader, 0))

        assert reader.show_voice_menu is True
        assert reader.tts_model.voice == "en-US-JennyNeural"

    @pytest.mark.asyncio
    async def test_click_below_the_last_painted_row_is_ignored(
        self, voice_files, playback
    ):
        seed_cache()
        reader = StubReader(paused=True)
        await reader._open_voice_menu()
        paint_voice_overlay(reader)

        # Two voices are painted; the third content row is empty padding.
        await reader._handle_voice_click(*click_row(reader, 2))

        assert reader.show_voice_menu is True
        assert reader.tts_model.voice == "en-US-JennyNeural"


# ── catalogue refresh concurrency ──────────────────────────────────────────


class TestRefreshConcurrency:
    @pytest.mark.asyncio
    async def test_same_provider_reuses_the_inflight_task(self, monkeypatch):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_fetch(provider):
            started.set()
            await release.wait()
            return list(EDGE_VOICES)

        monkeypatch.setattr(voices, "fetch_catalogue", slow_fetch)
        reader = StubReader()
        reader._start_voice_fetch("edge")
        task = reader.voice_fetch_task
        await started.wait()

        reader._start_voice_fetch("edge")
        assert reader.voice_fetch_task is task

        release.set()
        await task

    @pytest.mark.asyncio
    async def test_different_provider_cancels_the_old_task(self, monkeypatch):
        started = asyncio.Event()

        async def slow_fetch(provider):
            started.set()
            await asyncio.sleep(60)
            return []

        monkeypatch.setattr(voices, "fetch_catalogue", slow_fetch)
        reader = StubReader()
        reader._start_voice_fetch("edge")
        old_task = reader.voice_fetch_task
        await started.wait()

        reader._start_voice_fetch("helperbird")
        assert reader.voice_fetch_task is not old_task
        assert reader.voice_fetch_provider == "helperbird"

        with pytest.raises(asyncio.CancelledError):
            await old_task
        reader.voice_fetch_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader.voice_fetch_task

    @pytest.mark.asyncio
    async def test_superseded_refresh_cannot_overwrite_a_newer_result(
        self, voice_files, monkeypatch
    ):
        async def fake_fetch(provider):
            return [{"name": "old-result", "locale": "", "gender": "",
                     "friendly_name": "old"}]

        monkeypatch.setattr(voices, "fetch_catalogue", fake_fetch)
        reader = StubReader()
        reader.voice_list = [
            {"name": "new-result", "locale": "", "gender": "", "friendly_name": "new"}
        ]
        reader.voice_menu_loading = True
        # Pretend a newer task owns the state.
        newer = asyncio.create_task(asyncio.sleep(0.05))
        reader.voice_fetch_task = newer

        await reader._refresh_voice_catalogue("edge")

        assert reader.voice_list[0]["name"] == "new-result"
        assert reader.voice_menu_loading is True
        # A superseded result must not be cached either.
        cached, _ = voices.load_cached_catalogue("edge")
        assert cached == []
        await newer


class TestRefreshKeepsTheCursor:
    """A refresh re-sorts the catalogue; the highlighted *name* must survive.

    If it does not, the cursor visibly jumps and the next Enter selects a
    voice the user never highlighted.
    """

    @pytest.mark.asyncio
    async def test_refresh_keeps_the_highlighted_voice(
        self, voice_files, monkeypatch, playback
    ):
        reader = StubReader(paused=True)
        reader.show_voice_menu = True
        reader.voice_list = [
            {"name": "en-US-JennyNeural", "locale": "en-US", "gender": "Female"},
            {"name": "en-GB-RyanNeural", "locale": "en-GB", "gender": "Male"},
        ]
        # The user moved onto Ryan (index 1) while the refresh was in flight.
        reader.voice_menu_selection_idx = 1
        # The refresh sorts Ryan first and adds a new voice.
        fresh = [
            {"name": "de-DE-KatjaNeural", "locale": "de-DE", "gender": "Female"},
            {"name": "en-GB-RyanNeural", "locale": "en-GB", "gender": "Male"},
            {"name": "en-US-JennyNeural", "locale": "en-US", "gender": "Female"},
        ]

        async def fake_fetch(provider):
            return fresh

        monkeypatch.setattr(voices, "fetch_catalogue", fake_fetch)
        reader._start_voice_fetch("edge")
        await reader.voice_fetch_task

        assert [v["name"] for v in reader.voice_list] == [
            "de-DE-KatjaNeural",
            "en-GB-RyanNeural",
            "en-US-JennyNeural",
        ]
        assert reader.voice_list[reader.voice_menu_selection_idx]["name"] == (
            "en-GB-RyanNeural"
        )
        assert reader.voice_menu_loading is False
        assert reader.voice_menu_error is None

    @pytest.mark.asyncio
    async def test_refresh_falls_back_to_the_active_voice(
        self, voice_files, monkeypatch, playback
    ):
        reader = StubReader(paused=True)
        reader.show_voice_menu = True
        reader.voice_list = [
            {"name": "retired-voice", "locale": "en-US", "gender": "Female"},
            {"name": "en-US-JennyNeural", "locale": "en-US", "gender": "Female"},
        ]
        reader.voice_menu_selection_idx = 0  # the one that disappears

        async def fake_fetch(provider):
            return [
                {"name": "en-GB-RyanNeural", "locale": "en-GB", "gender": "Male"},
                {"name": "en-US-JennyNeural", "locale": "en-US", "gender": "Female"},
            ]

        monkeypatch.setattr(voices, "fetch_catalogue", fake_fetch)
        reader._start_voice_fetch("edge")
        await reader.voice_fetch_task

        assert reader.voice_list[reader.voice_menu_selection_idx]["name"] == (
            "en-US-JennyNeural"
        )


class TestAudioGuardLocks:
    """The picker's audio work must serialise with pause and restart tasks.

    The guard takes ``pause_toggle_lock`` then ``audio_restart_lock`` -- the
    same order as ``_handle_pause_toggle`` -- and cancels the two tasks that
    drive the pipeline while holding them.  These tests pin the parts that
    could otherwise regress into a deadlock or a race.
    """

    @pytest.mark.asyncio
    async def test_guard_waits_for_a_pause_toggle_holding_the_lock(self):
        reader = StubReader()
        release = asyncio.Event()
        order = []

        async def pause_like_task():
            async with reader.pause_toggle_lock:
                order.append("pause-in")
                await release.wait()
                order.append("pause-out")

        async def guarded():
            async with reader._voice_audio_guard():
                order.append("guard")

        pause_task = asyncio.create_task(pause_like_task())
        await asyncio.sleep(0)  # let the pause task take the lock
        guard_task = asyncio.create_task(guarded())

        await asyncio.sleep(0.05)
        assert "guard" not in order  # still blocked behind the pause toggle
        release.set()

        await asyncio.wait_for(asyncio.gather(pause_task, guard_task), timeout=5)
        assert order == ["pause-in", "pause-out", "guard"]

    @pytest.mark.asyncio
    async def test_guard_cancels_a_restart_sleeping_in_backoff(self):
        """A backoff restart is not holding the lock, only sleeping."""
        reader = StubReader()
        started = asyncio.Event()

        async def sleeper():
            started.set()
            await asyncio.sleep(60)

        reader.pending_restart_task = asyncio.create_task(sleeper())
        await started.wait()

        async def guarded():
            async with reader._voice_audio_guard():
                return "entered"

        assert await asyncio.wait_for(guarded(), timeout=5) == "entered"
        assert reader.pending_restart_task is None
        assert reader.pause_toggle_lock.locked() is False
        assert reader.audio_restart_lock.locked() is False

    @pytest.mark.asyncio
    async def test_guard_cancels_a_pending_pause_toggle(self):
        reader = StubReader()
        started = asyncio.Event()

        async def pause_like_task():
            started.set()
            await asyncio.sleep(60)

        reader.current_pause_toggle_task = asyncio.create_task(pause_like_task())
        await started.wait()

        async def guarded():
            async with reader._voice_audio_guard():
                return "entered"

        assert await asyncio.wait_for(guarded(), timeout=5) == "entered"
        # Unlike the restart task, the pause handle is not cleared: the task
        # that owns it may still need it, but it must be finished.
        assert reader.current_pause_toggle_task.done()

    @pytest.mark.asyncio
    async def test_guard_gives_up_on_a_task_that_swallows_cancellation(
        self, monkeypatch
    ):
        """Audio teardown can absorb ``CancelledError``; the locks must free."""
        reader = StubReader()
        started = asyncio.Event()
        release = asyncio.Event()

        async def stubborn():
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                # Mimics a teardown helper that catches CancelledError and
                # carries on: the guard must not hold the locks until then.
                await release.wait()

        reader.pending_restart_task = asyncio.create_task(stubborn())
        task = reader.pending_restart_task
        await started.wait()
        monkeypatch.setattr(config, "TASK_CANCEL_TIMEOUT_S", 0.05)

        loop = asyncio.get_running_loop()
        before = loop.time()

        async def guarded():
            async with reader._voice_audio_guard():
                pass

        # A wait_for bound turns a regression into a failure instead of a hang.
        await asyncio.wait_for(guarded(), timeout=3)
        elapsed = loop.time() - before

        assert elapsed < 0.5
        assert reader.pause_toggle_lock.locked() is False
        assert reader.audio_restart_lock.locked() is False
        # The task is still alive, so its handle must stay on the reader:
        # dropping it would leave a task mutating the audio pipeline that a
        # later restart or shutdown can no longer cancel.
        assert reader.pending_restart_task is task
        assert task.done() is False

        # Let the abandoned task finish so it cannot outlive the test.
        release.set()
        await asyncio.wait({task}, timeout=2)
        assert task.done() is True

    @pytest.mark.asyncio
    async def test_open_menu_completes_with_a_restart_queued(
        self, voice_files, playback
    ):
        """A backoff restart must not wedge the picker or outlive the pause."""
        seed_cache()
        reader = StubReader(paused=False)
        started = asyncio.Event()

        async def sleeper():
            started.set()
            await asyncio.sleep(60)

        reader.pending_restart_task = asyncio.create_task(sleeper())
        await started.wait()

        await asyncio.wait_for(reader._open_voice_menu(), timeout=5)

        assert reader.show_voice_menu is True
        assert reader.is_paused is True
        assert reader.pending_restart_task is None
        assert len(playback["stops"]) == 1

    @pytest.mark.asyncio
    async def test_restart_teardown_while_waiting_keeps_the_snapshot(
        self, voice_files, monkeypatch
    ):
        """A restart that finishes during the lock wait must not eat ``_resume``.

        ``stop_and_clear_audio`` drops ``_resume`` unless the caller asks it to
        preserve the snapshot, and a navigation restart calls it with the
        default.  The picker snapshots the audible position *before* waiting
        for the audio locks, so a restart that completes its teardown in that
        window used to erase the snapshot: a cancelling close then restarted
        the current sentence instead of resuming mid-sentence.
        """
        seed_cache()
        reader = StubReader(paused=False)
        restart_in_teardown = asyncio.Event()
        finish_restart = asyncio.Event()
        teardowns = []

        async def fake_stop(reader_, *, preserve_resume=False):
            # Mirrors the real teardown's ``_resume`` ownership.
            teardowns.append(preserve_resume)
            await asyncio.sleep(0)  # teardown yields while the picker waits
            if not preserve_resume:
                reader_._resume = None

        async def fake_play(reader_):
            return None

        async def fake_display(reader_):
            return None

        monkeypatch.setattr(reader_module.audio, "stop_and_clear_audio", fake_stop)
        monkeypatch.setattr(
            reader_module.audio, "play_from_current_position", fake_play
        )
        monkeypatch.setattr(reader_module.ui, "display_ui", fake_display)
        monkeypatch.setattr(reader_module.ui, "get_terminal_size", lambda: (80, 24))

        async def restart():
            async with reader.audio_restart_lock:
                restart_in_teardown.set()
                await finish_restart.wait()
                await reader_module.audio.stop_and_clear_audio(reader)

        reader.pending_restart_task = asyncio.create_task(restart())
        await restart_in_teardown.wait()

        opening = asyncio.create_task(reader._open_voice_menu())
        await asyncio.sleep(0.05)

        # The picker snapshotted the audible position and is now blocked on
        # the lock the restart holds; it must not have published the snapshot
        # yet, or the restart's teardown would erase it again.
        assert reader.is_paused is True
        assert reader._resume is None
        assert reader.audio_restart_lock.locked() is True
        assert teardowns == []

        finish_restart.set()
        await asyncio.wait_for(opening, timeout=5)

        # Both teardowns ran: the restart's (which drops the snapshot) and the
        # picker's stop (which preserves it).
        assert teardowns == [False, True]
        assert reader.is_paused is True
        assert reader.voice_menu_resume is True
        assert reader._resume == ((1, 2, 3), 4.5)

    @pytest.mark.asyncio
    async def test_stale_snapshot_does_not_undo_a_pending_navigation(
        self, voice_files, playback
    ):
        """A navigation that moved the reader wins over the old audio snapshot.

        The restart's teardown can clear ``_resume`` while the picker waits, and
        restoring the pre-navigation snapshot would seek playback back to the
        sentence that was audible *before* the jump when the picker is closed.
        """
        seed_cache()
        reader = StubReader(paused=False)
        # The reader has already moved, but the stub's snapshot still names the
        # previously audible sentence (the old generation's clock is still up).
        reader.paragraph_idx = 4
        started = asyncio.Event()

        async def restart():
            started.set()
            await asyncio.sleep(60)

        reader.pending_restart_task = asyncio.create_task(restart())
        await started.wait()

        await asyncio.wait_for(reader._open_voice_menu(), timeout=5)

        assert reader.is_paused is True
        assert reader.voice_menu_resume is True
        assert len(playback["stops"]) == 1
        # Nothing to seek to: playback resumes at the navigation target.
        assert reader._resume is None


# ── keyboard, escape sequences and mouse ───────────────────────────────────


class TestInput:
    def test_shift_v_opens_the_picker(self):
        reader = StubReader()
        input_handler._process_normal_key(reader, "V")
        assert reader.commands == ["toggle_voice_menu"]

    def test_enter_selects_the_highlighted_voice(self):
        reader = StubReader()
        input_handler._process_normal_key(reader, "\r")
        assert reader.commands == ["select_menu_item"]

    def test_custom_binding_is_honoured(self, monkeypatch):
        shortcuts = json.loads(json.dumps(input_handler.DEFAULT_KEYBOARD_SHORTCUTS))
        shortcuts["tts_controls"]["select_voice"] = "X"
        monkeypatch.setattr(input_handler, "KEYBOARD_SHORTCUTS", shortcuts)
        reader = StubReader()

        input_handler._process_normal_key(reader, "X")
        assert reader.commands == ["toggle_voice_menu"]
        # The default key no longer triggers it under this profile.
        input_handler._process_normal_key(reader, "V")
        assert reader.commands == ["toggle_voice_menu"]

    def test_arrows_scroll_the_picker_without_killing_audio(self, monkeypatch):
        killed = []
        monkeypatch.setattr(
            input_handler, "_kill_audio_immediately", lambda reader: killed.append(reader)
        )
        reader = StubReader()
        reader.show_voice_menu = True

        input_handler._process_escape_sequence(reader, "\x1b[B")
        input_handler._process_escape_sequence(reader, "\x1b[A")

        assert reader.commands == ["scroll_down", "scroll_up"]
        assert killed == []

    def test_arrows_still_kill_audio_during_normal_navigation(self, monkeypatch):
        killed = []
        monkeypatch.setattr(
            input_handler, "_kill_audio_immediately", lambda reader: killed.append(reader)
        )
        reader = StubReader()
        reader.show_voice_menu = False

        input_handler._process_escape_sequence(reader, "\x1b[B")

        assert reader.commands == ["next_paragraph"]
        assert killed == [reader]

    def test_click_inside_the_picker_posts_voice_click(self):
        reader = StubReader()
        reader.show_voice_menu = True

        input_handler._process_mouse_sequence(reader, "\x1b[<0;7;9M")

        assert reader.commands == [("voice_click", (7, 9))]

    def test_wheel_scrolls_the_picker(self):
        reader = StubReader()
        reader.show_voice_menu = True
        reader.auto_scroll_enabled = True

        input_handler._process_mouse_sequence(reader, "\x1b[<65;7;9M")

        assert reader.auto_scroll_enabled is False
        assert reader.commands == ["wheel_scroll_down"]


# ── rendering ──────────────────────────────────────────────────────────────


class TestOverlayRendering:
    @staticmethod
    def _render(reader) -> str:
        panel, _width, _height = ui.render_voice_overlay(reader, 80, 24)
        console = get_console(width=80, height=24, force_terminal=True)
        with console.capture() as capture:
            console.print(panel)
        return capture.get()

    def test_lists_voices_and_marks_the_current_one(self):
        reader = StubReader()
        reader.voice_list = list(EDGE_VOICES)
        reader.tts_voice = "en-US-JennyNeural"

        text = self._render(reader)

        assert "Voices (edge)" in text
        assert "en-GB-RyanNeural" in text
        assert "en-US-JennyNeural" in text
        assert "*" in text

    def test_shows_loading_state(self):
        reader = StubReader()
        reader.voice_list = []
        reader.voice_menu_loading = True

        assert "Fetching voices for edge" in self._render(reader)

    def test_shows_an_error_when_the_list_is_empty(self):
        reader = StubReader()
        reader.voice_list = []
        reader.voice_menu_error = "offline"

        assert "offline" in self._render(reader)

    def test_shows_refresh_subtitle_above_a_cached_list(self):
        reader = StubReader()
        reader.voice_list = list(EDGE_VOICES)
        reader.voice_menu_loading = True

        text = self._render(reader)
        assert "Refreshing voice list" in text
        assert "en-GB-RyanNeural" in text

    def test_scroll_offset_windows_the_list(self):
        reader = StubReader()
        reader.voice_list = [
            {"name": f"voice-{i:02d}", "locale": "en-US", "gender": "Female"}
            for i in range(40)
        ]
        reader.voice_menu_selection_idx = 20
        reader.voice_menu_scroll_offset = 20

        text = self._render(reader)
        assert "voice-20" in text
        assert "voice-00" not in text


class TestDisplayUiSnapshot:
    """``display_ui`` must publish exactly the rows it painted.

    ``_handle_voice_click`` is only safe if the snapshot comes from the real
    render path: hand-maintained state would drift from the panel geometry and
    the scroll window, and clicks would land on the wrong voice.
    """

    def _paintable_reader(self):
        reader = StubReader(paused=True)
        reader.voice_list = [
            {"name": f"voice-{i:02d}", "locale": "en-US", "gender": "Female"}
            for i in range(40)
        ]
        reader.voice_menu_scroll_offset = 5
        reader.show_voice_menu = True
        reader.render_lock = asyncio.Lock()
        reader.last_rendered_state = None
        reader.last_terminal_size = None
        reader._calculate_ui_progress_percentage = lambda: 0.0
        reader.scroll_offset = 0.0
        reader.ui_chapter_idx = 0
        reader.ui_paragraph_idx = 0
        reader.ui_sentence_idx = 0
        reader.ui_word_idx = 0
        reader.selection_active = False
        reader.selection_start = 0
        reader.selection_end = 0
        reader.playback_speed = 1.0
        reader.speed_reading_enabled = False
        reader.show_recent_menu = False
        reader.recent_menu_selection_idx = 0
        reader.show_chapter_index = False
        reader.chapter_index_selection_idx = 0
        reader.auto_scroll_enabled = True
        return reader

    @pytest.mark.asyncio
    async def test_painted_window_is_recorded(self, monkeypatch):
        reader = self._paintable_reader()
        monkeypatch.setattr(ui, "get_visible_content", lambda reader: [])
        monkeypatch.setattr(ui, "get_terminal_size", lambda: (80, 24))
        monkeypatch.setattr(config, "UI_MODE", 0)

        await ui.display_ui(reader)

        start, names = reader.voice_menu_render_state
        expected_start, window = ui.voice_overlay_window(reader.voice_list, 5, 24)
        assert start == expected_start == 5
        assert names == [v["name"] for v in window]
        # Every painted row must be clickable and hit the same voice.
        assert reader._voice_click_row(reader.voice_menu_panel_y + 3) == 0
        assert names[0] == "voice-05"

    @pytest.mark.asyncio
    async def test_closed_picker_clears_the_snapshot(self, monkeypatch):
        reader = self._paintable_reader()
        reader.voice_menu_render_state = (0, ["stale"])
        reader.show_voice_menu = False
        monkeypatch.setattr(ui, "get_visible_content", lambda reader: [])
        monkeypatch.setattr(ui, "get_terminal_size", lambda: (80, 24))
        monkeypatch.setattr(config, "UI_MODE", 0)

        await ui.display_ui(reader)

        assert reader.voice_menu_render_state is None
