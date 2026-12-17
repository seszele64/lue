import os
import sys
import asyncio
import contextlib
import re
import signal
import logging
import subprocess
import time
from rich.console import Console
from rich.text import Text
import platformdirs

from . import config, config_loader, content_parser, progress_manager, audio, ui, input_handler, audio_sink, sleep_timer, theme, voices
from .tts.base import TTSBase
from .timing_calculator import (
    TIMINGS_SOURCE_ESTIMATED,
    estimated_schedule_scale,
    mapping_for_displayed_words,
    owner_word_index,
    select_highlight_word,
    spoken_word_at,
    timing_schedule_end,
)

#: Maximum word-index advance per highlight tick (20 Hz) inside one segment.
#:
#: An estimated schedule is only rescaled once its segment closes, because an
#: open segment's ``out_duration`` is the writer's head rather than the produced
#: end.  Applying that correction in a single step would jump the displayed
#: index forward and skip every word between the lagging identity schedule and
#: the corrected one.  The reader therefore walks at most one word per tick
#: toward the corrected index (and never walks backwards).  At 20 Hz this is
#: still fast enough to absorb the largest realistic trim gap before the
#: segment's audible end while showing every word at least once.
_MAX_WORD_STEPS_PER_UPDATE = 1

class Lue:
    def __init__(self, file_path, tts_model: TTSBase | None, overlap: float | None = None):
        self.console = Console()
        self.loop = None
        self.file_path = file_path
        self.book_title = os.path.splitext(os.path.basename(file_path))[0]
        self.progress_file = progress_manager.get_progress_file_path(self.book_title)
        self.overlap_override = overlap
        
        self._initialize_state()
        self._initialize_tts(tts_model)
        self._load_content()
        self._initialize_progress()
        self._initialize_ui_state()
        
    def _initialize_state(self):
        """Initialize basic application state."""
        self.running = True
        self.command = None
        self.pending_commands = []  # Sequential command list to avoid race conditions
        self.playback_processes = []
        self.producer_task = None
        self.player_task = None
        self.writer_task = None
        self.decoder_tasks = []
        self.ui_update_task = None
        self.command_received_event = asyncio.Event()
        self.playback_finished_event = asyncio.Event()

        # Playback facade owns the generation token and the two queues.  The
        # reader exposes ``audio_generation`` / ``audio_queue`` / ``decode_queue``
        # as delegating properties (spec-v3 §10).
        self.playback = audio.AudioPlaybackController()
        self.active_playback_tasks = []
        self.audio_restart_lock = asyncio.Lock()
        self.pending_restart_task = None
        self.playback_speed = 1.0  # Default speed multiplier

        # Persistent sink state (spec-v3 §10).  ``sink_clock`` is rebuilt per
        # generation by ``play_from_current_position``; this initial empty table
        # satisfies callers that touch it before the first start.
        self.sink = None
        self.sink_clock = None
        self.segment_table = audio_sink.SegmentTable()
        self._current_decoder = None
        self._session_dir = None
        self._sink_eof_intended = False
        self._resume = None
        # Cached segment for the current highlight generation, and the sticky
        # fail-open switch set by ``audio._fail_open_to_legacy``.
        self._sink_seg = None
        self._sink_display_mapping = None
        self.sink_disabled = False

        # TTS pipeline state
        self._pipeline_state = "IDLE"  # pipeline lifecycle state

        # Add pause toggle lock and task tracking
        self.pause_toggle_lock = asyncio.Lock()
        self.current_pause_toggle_task = None

        # Sleep timer (pauses playback at the deadline; polled by the command
        # loop, never a long-lived task).  ``sleep_initial_minutes`` is set by
        # ``--sleep`` through ``config`` before the reader is constructed.
        self.sleep = sleep_timer.SleepTimer(
            presets=config.SLEEP_TIMER_PRESETS_MINUTES,
            step=config.SLEEP_TIMER_STEP_MINUTES,
            min_minutes=config.SLEEP_TIMER_MIN_MINUTES,
            max_minutes=config.SLEEP_TIMER_MAX_MINUTES,
        )
        self.sleep_initial_minutes = config.SLEEP_TIMER_INITIAL_MINUTES
        self.sleep_toast_text = ""
        self.sleep_toast_until = 0.0
        self.sleep_toast_id = 0

        # Recent books menu state
        self.show_recent_menu = False
        self.recent_books_list = []
        self.recent_menu_selection_idx = 0

        # Chapter index overlay state
        self.show_chapter_index = False
        self.chapter_index_selection_idx = 0
        self.chapter_index_scroll_offset = 0
        self.chapter_index_panel_x = 0
        self.chapter_index_panel_y = 0
        self.chapter_index_panel_width = 0
        self.chapter_index_panel_height = 0

        # Voice picker overlay state.  The catalogue and the in-reader
        # selection are persisted by :mod:`lue.voices`; this is only the
        # overlay's transient view of it.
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
        # Rows actually painted by the last frame: ``(start, names)``.  A click
        # is only accepted when it still maps to the same name, which discards
        # clicks queued before a background refresh or a scroll changed the
        # list under the cursor.
        self.voice_menu_render_state = None

    # ── Playback facade delegates (spec-v3 §10) ─────────────────────────────

    @property
    def audio_generation(self):
        return self.playback.generation

    @audio_generation.setter
    def audio_generation(self, value):
        self.playback.generation = value

    @property
    def audio_queue(self):
        return self.playback.audio_queue

    @property
    def decode_queue(self):
        return self.playback.decode_queue

    @property
    def pipeline_state(self) -> str:
        """Current pipeline lifecycle state: IDLE, BUFFERING, PLAYING, PAUSED, FINISHED, ERROR.

        Returns 'UNINITIALIZED' if no pipeline has been created yet.
        """
        return getattr(self, '_pipeline_state', 'UNINITIALIZED')

    @property
    def buffer_depth(self) -> str:
        """Display string for buffer fill level (e.g., '28/30').

        O(1), non-blocking read. Returns '--' when not applicable.
        """
        if not config.SHOW_BUFFER_STATUS:
            return ""

        buf = getattr(self, 'lookahead_buffer', None)
        if buf is None:
            return ""

        try:
            current = buf.qsize
            target = buf._target
            return f"{current}/{target}"
        except Exception:
            return ""

    def _initialize_tts(self, tts_model):
        """Initialize TTS-related state."""
        self.tts_model = tts_model
        self.tts_provider_name = getattr(tts_model, "name", None)
        self.tts_voice = tts_model.voice if tts_model and tts_model.voice else config.TTS_VOICES.get(tts_model.name) if tts_model else None
        self._saved_word_highlight_mode = None  # Stores previous mode before auto-disable

    def _load_content(self, quiet=False):
        """Load and process the document content."""
        if not quiet:
            self.console.print(f"[bold cyan]Loading document: {self.book_title}...[/bold cyan]")
        self.chapters = content_parser.extract_content(self.file_path, self.console)
        
        # Check if any content was extracted
        if not self.chapters or not any(chapter for chapter in self.chapters):
            self.console.print(f"[bold red]Error: No text could be extracted from the file.[/bold red]")
            self.console.print("This might happen with image-based PDFs or unsupported formats.")
            sys.exit(1)
            
        if not quiet:
            self.console.print(f"[green]Document loaded successfully![/green]")
            self.console.print(f"[bold cyan]Loading TTS model...[/bold cyan]")
        
        self.document_lines = []
        self.line_to_position = {}
        self.position_to_line = {}
        self.paragraph_line_ranges = {}
        
        self.total_sentences = sum(
            len(content_parser.split_into_sentences(paragraph)) 
            for chapter in self.chapters 
            for paragraph in chapter
        )
        
        # Update document layout immediately after loading content
        ui.update_document_layout(self)

    async def _switch_book(self, new_path):
        """Switch to a different book."""
        # Save current progress
        self._save_extended_progress()
        
        # Stop audio
        await audio.stop_and_clear_audio(self)
        
        # Update file path and title
        self.file_path = new_path
        self.book_title = os.path.splitext(os.path.basename(new_path))[0]
        self.progress_file = progress_manager.get_progress_file_path(self.book_title)
        
        # Load new content quietly
        self._load_content(quiet=True)
        
        # Initialize progress for new book
        self._initialize_progress()
        
        # Reset some state
        self.first_sentence_jump = False
        self.recent_books_list = []
        self.show_recent_menu = False
        
        # Force UI update
        asyncio.create_task(ui.display_ui(self))

    def _chapter_name(self, idx):
        """Return a human-readable name for a chapter by index."""
        chapter = self.chapters[idx]
        for para in chapter:
            stripped = para.strip()
            if stripped and len(stripped) > 3:
                return stripped[:60]
        return f"Chapter {idx + 1}"

    def _update_chapter_index_scroll(self):
        """Keep the chapter index scroll window aligned with the selection."""
        total = len(self.chapters)
        _, height = ui.get_terminal_size()
        panel_height = min(total + 4, height - 4)
        max_visible = max(1, panel_height - 4)
        offset = self.chapter_index_scroll_offset
        if offset > total - max_visible:
            offset = max(0, total - max_visible)
        if offset < 0:
            offset = 0
        sel = self.chapter_index_selection_idx
        if sel < offset:
            offset = sel
        if sel >= offset + max_visible:
            offset = max(0, sel - max_visible + 1)
        self.chapter_index_scroll_offset = offset

    # ── Voice picker ───────────────────────────────────────────────────────

    def _voice_menu_metrics(self):
        """Return ``(total, max_visible)`` for the voice overlay."""
        total = len(getattr(self, "voice_list", None) or [])
        _, height = ui.get_terminal_size()
        panel_height = min(max(total, 1) + 4, height - 4)
        return total, max(1, panel_height - 4)

    def _update_voice_menu_scroll(self):
        """Keep the voice scroll window aligned with the selection."""
        total, max_visible = self._voice_menu_metrics()
        offset = getattr(self, "voice_menu_scroll_offset", 0)
        if offset > max(0, total - max_visible):
            offset = max(0, total - max_visible)
        if offset < 0:
            offset = 0
        sel = self.voice_menu_selection_idx
        if sel < offset:
            offset = sel
        if sel >= offset + max_visible:
            offset = max(0, sel - max_visible + 1)
        self.voice_menu_scroll_offset = offset

    def _reset_voice_selection(self, prefer_name=None):
        """Point the selection at *prefer_name*, else the active voice.

        A background refresh calls this with the name the user had highlighted
        so the new list cannot silently move the cursor (and a following
        ``Enter``) to a different voice.  The active provider voice is the
        fallback when the highlighted name is no longer offered.
        """
        current = getattr(self.tts_model, "voice", None) or self.tts_voice
        index = 0
        entries = getattr(self, "voice_list", None) or []
        for wanted in (prefer_name, current):
            if not wanted:
                continue
            for i, entry in enumerate(entries):
                if entry.get("name") == wanted:
                    index = i
                    break
            else:
                continue
            break
        self.voice_menu_selection_idx = index
        self.voice_menu_scroll_offset = 0
        self._update_voice_menu_scroll()

    def _move_voice_selection(self, delta=None, edge=None):
        """Move the voice selection; returns False when there is no list."""
        total = len(getattr(self, "voice_list", None) or [])
        if total <= 0:
            return False
        if edge == "start":
            index = 0
        elif edge == "end":
            index = total - 1
        else:
            index = self.voice_menu_selection_idx + int(delta or 0)
            if index < 0:
                index = total - 1
            elif index >= total:
                index = 0
        self.voice_menu_selection_idx = index
        self._update_voice_menu_scroll()
        return True

    def _voice_menu_page_size(self):
        """Rows moved by Page Up/Page Down in the voice overlay."""
        return max(1, ui.get_terminal_size()[1] - 8)

    def _set_voice(self, name):
        """Apply a voice name to the live provider and its cache facade.

        Providers read ``self.voice`` per request, so no re-initialisation is
        needed.  The cache instance keys entries by voice, therefore its
        ``voice`` attribute must follow the provider or a legacy-path lookup
        could serve audio for the previous voice.
        """
        if not name:
            return
        if self.tts_model is not None:
            self.tts_model.voice = name
        self.tts_voice = name
        cache = getattr(self, "tts_cache", None)
        if cache is not None:
            try:
                cache.voice = name
            except Exception:  # noqa: BLE001 - cache must not block the switch
                logging.warning("Could not update TTS cache voice", exc_info=True)
        # ``supports_word_timing`` can be voice-dependent (Google Cloud's
        # Standard/WaveNet/Neural2/News vs. Chirp and Studio), so re-evaluate the
        # estimated-highlight gate instead of leaving the start-up result stale.
        # Resolve it defensively: lightweight reader stand-ins borrow this
        # method without carrying the whole gate state (see test_voice_picker).
        gate = getattr(self, "_apply_word_highlight_gate", None)
        if callable(gate):
            gate()

    async def _cancel_voice_pending_tasks(self):
        """Cancel restart/pause work that would otherwise race the picker.

        Both tasks drive the same audio pipeline as the picker's pause/resume.
        This helper runs from inside :meth:`_voice_audio_guard`, i.e. while
        both ``pause_toggle_lock`` and ``audio_restart_lock`` are held, so a
        task still queued for either lock is cancelled before it can touch the
        pipeline, and a task that already ran its critical section is done.
        That ordering does *not* make a straggler harmless: ``audio`` teardown
        swallows ``CancelledError`` in a few places, so a task can keep running
        (without the lock) after ``cancel()``.

        The wait is therefore bounded and non-cancelling on purpose.  A plain
        ``await task`` could hold both locks (blocking pause, navigation and
        the picker itself) for as long as that teardown takes.  Giving up
        after the bounded grace period keeps the lock hold time predictable,
        and the picker's own pause state already prevents a straggler from
        starting playback.  A task that is still alive at that point keeps its
        ``pending_restart_task`` handle: dropping it would leave an untracked
        task mutating the pipeline where shutdown and the next restart can no
        longer cancel it.  The handle is cleared only once the task has
        actually finished.
        """
        current = asyncio.current_task()
        for attr in ("pending_restart_task", "current_pause_toggle_task"):
            task = getattr(self, attr, None)
            if task is not None and task is not current and not task.done():
                task.cancel()
                done, _pending = await asyncio.wait(
                    {task}, timeout=config.TASK_CANCEL_TIMEOUT_S
                )
                if task in done:
                    # Retrieve the outcome so asyncio does not log a spurious
                    # "Task exception was never retrieved" during teardown.
                    if not task.cancelled():
                        try:
                            task.exception()
                        except BaseException:  # noqa: BLE001 - cleanup only
                            pass
                else:
                    logging.warning(
                        "Voice picker: %s ignored cancellation for %.1fs; "
                        "leaving it tracked",
                        attr,
                        config.TASK_CANCEL_TIMEOUT_S,
                    )
            if attr == "pending_restart_task":
                # Keep the handle while the task is still alive: dropping it
                # would leave an untracked task mutating the pipeline that
                # shutdown and the next restart can no longer cancel.
                if task is None or task.done() or task is current:
                    setattr(self, attr, None)

    @contextlib.asynccontextmanager
    async def _voice_audio_guard(self):
        """Serialize picker audio work with pause/navigation restarts.

        The same locks are taken in the same order as ``_handle_pause_toggle``
        (``pause_toggle_lock`` then ``audio_restart_lock``), so there is no
        lock-order inversion.  The guard is only ever entered from the command
        loop task, never from the tasks it cancels, so awaiting them cannot
        deadlock.
        """
        async with self.pause_toggle_lock:
            async with self.audio_restart_lock:
                await self._cancel_voice_pending_tasks()
                yield

    def _start_voice_fetch(self, provider):
        """Start one background catalogue refresh (never block the UI).

        A refresh already running for the same provider is reused, so holding
        the picker open (or reopening it while the request is still in flight)
        cannot fan out duplicate network calls.  A refresh for a *different*
        provider is cancelled first: its late result belongs to a catalogue the
        overlay no longer shows and must not touch the current list.
        """
        task = getattr(self, "voice_fetch_task", None)
        same_provider = getattr(self, "voice_fetch_provider", None) == provider
        if task is not None and not task.done():
            if same_provider:
                return
            task.cancel()
        self.voice_fetch_provider = provider
        self.voice_fetch_task = asyncio.create_task(
            self._refresh_voice_catalogue(provider)
        )

    async def _refresh_voice_catalogue(self, provider):
        """Fetch *provider*'s voices and update the overlay/cache.

        Cache persistence is attempted even if the overlay was closed while
        the request was in flight, so the next open is instant.  A failed
        fetch keeps a previously cached list visible (offline fallback).
        """
        task = asyncio.current_task()
        fresh = None
        error = None
        try:
            fresh = await voices.fetch_catalogue(provider)
        except voices.UnsupportedVoiceCatalogue as exc:
            error = str(exc)
        except voices.VoiceCatalogueError as exc:
            error = str(exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface, never crash the loop
            error = f"Could not load the voice list: {exc}"

        # A newer refresh (or shutdown) owns the overlay state now; a
        # superseded task must not repaint, overwrite the list, or write a
        # cache entry that may be older than the newer task's result.
        if getattr(self, "voice_fetch_task", None) is not task:
            return

        if fresh:
            try:
                voices.save_catalogue(provider, fresh)
            except OSError as exc:
                logging.warning("Could not save voice catalogue: %s", exc)

        # A provider switch or a book switch may have happened while waiting;
        # never write another provider's list into the open overlay.
        if provider != getattr(self, "tts_provider_name", None):
            self.voice_menu_loading = False
            return

        if fresh:
            # Keep the row the user was looking at.  The refreshed catalogue
            # is re-sorted (and may add/remove names), so index alone is not
            # stable: without this, a refresh would silently move the cursor
            # and the next Enter would pick a different voice.
            previous = getattr(self, "voice_list", None) or []
            highlighted = None
            index = getattr(self, "voice_menu_selection_idx", 0)
            if 0 <= index < len(previous):
                highlighted = str(previous[index].get("name") or "").strip() or None
            self.voice_list = fresh
            self.voice_menu_error = None
            self._reset_voice_selection(prefer_name=highlighted)
        elif error:
            if getattr(self, "voice_list", None):
                self.voice_menu_error = f"{error} Showing cached voices."
            else:
                self.voice_menu_error = error

        self.voice_menu_loading = False
        if getattr(self, "show_voice_menu", False):
            asyncio.create_task(ui.display_ui(self))

    async def _open_voice_menu(self):
        """Open the picker, loading cache immediately and refreshing async."""
        self.show_voice_menu = True
        self.show_recent_menu = False
        self.show_chapter_index = False
        self.voice_menu_resume = False
        self.voice_menu_error = None
        self.voice_menu_loading = False
        self.voice_list = []
        self.voice_menu_render_state = None

        provider = getattr(self, "tts_provider_name", None)
        if not self.tts_model or not provider:
            self.voice_menu_error = (
                "TTS is disabled, so there is no voice to select."
            )
            asyncio.create_task(ui.display_ui(self))
            return

        cached, fetched_at = voices.load_cached_catalogue(provider)
        self.voice_list = cached
        stale = voices.catalogue_is_stale(fetched_at)

        if not voices.supports_catalogue(provider):
            self.voice_menu_loading = False
            self.voice_menu_error = (
                f"No live voice list is available for '{provider}'. "
                "Use --voice to choose a name."
            )
        elif not cached or stale:
            self.voice_menu_loading = True
            self._start_voice_fetch(provider)

        self._reset_voice_selection()

        # Pause like the other overlays, but remember whether playback was
        # active so cancelling or picking a voice can restore it.  The resume
        # snapshot is preserved for a cancel; a changed voice deliberately
        # drops it so the current sentence starts cleanly in the new voice.
        #
        # ``is_paused`` is set *before* the locks so a restart already inside
        # its debounce does not start a new generation behind the overlay.
        # The snapshot itself is taken here, while the clock still has an
        # audible segment, but it is applied *under* the locks: an in-flight
        # restart tears the pipeline down with ``preserve_resume=False`` (its
        # teardown clears ``_resume``) while this task waits for the locks, so
        # writing the snapshot early would lose the pause position and a
        # cancelling close would restart the current sentence instead of
        # resuming mid-sentence.
        if not self.is_paused:
            self.voice_menu_resume = True
            snapshot = self._snapshot_resume_position()
            self.is_paused = True
            self._save_extended_progress()
            async with self._voice_audio_guard():
                # Only restore the snapshot when it still describes the position
                # playback is at.  A pending *navigation* restart moves the
                # reader position before this task reaches the lock while the
                # old generation's clock (and thus the snapshot) still points at
                # the sentence that was audible before the jump; resuming there
                # would undo the navigation, so the reader position wins.  A
                # crash/restart that does not move the position keeps the
                # mid-sentence snapshot.
                restore = snapshot is not None and snapshot[0] == (
                    self.chapter_idx, self.paragraph_idx, self.sentence_idx
                )
                await audio.stop_and_clear_audio(self, preserve_resume=True)
                # Hand the snapshot to resume only after the teardown: a
                # restart that ignored cancellation can still finish its own
                # ``preserve_resume=False`` teardown while we wait for it to
                # die, and this write is the last word on the pause position.
                if restore:
                    self._resume = snapshot

        asyncio.create_task(ui.display_ui(self))

    async def _resume_after_voice_menu(self):
        """Resume playback if the voice menu was opened while playing.

        Callers hold :meth:`_voice_audio_guard`, so this helper never takes the
        locks itself (that would deadlock) and never cancels work behind the
        caller's back.
        """
        should_resume = self.voice_menu_resume
        self.voice_menu_resume = False
        if should_resume and self.tts_model and self.running:
            self.is_paused = False
            self._save_extended_progress()
            await audio.play_from_current_position(self)
        else:
            self._save_extended_progress()

    async def _close_voice_menu(self):
        """Close the picker, restoring playback when it was active before."""
        self.show_voice_menu = False
        self.voice_menu_render_state = None
        async with self._voice_audio_guard():
            await self._resume_after_voice_menu()
        asyncio.create_task(ui.display_ui(self))

    async def _apply_voice_selection(self):
        """Apply the highlighted voice, persist it, and restart playback."""
        if not (0 <= self.voice_menu_selection_idx < len(self.voice_list)):
            return
        entry = self.voice_list[self.voice_menu_selection_idx]
        name = str(entry.get("name") or "").strip()
        if not name:
            return

        provider = getattr(self, "tts_provider_name", None)
        current = getattr(self.tts_model, "voice", None) or self.tts_voice
        same_voice = name == current

        self.show_voice_menu = False
        self.voice_menu_render_state = None
        try:
            voices.save_selected_voice(provider, name)
        except OSError as exc:
            logging.warning("Could not save the selected voice: %s", exc)

        # Stop, switch and resume under one lock: a pause toggle or pending
        # navigation restart must not start the old voice between the stop and
        # the new generation.
        async with self._voice_audio_guard():
            if not same_voice:
                # Stop before switching so no in-flight request can finish with
                # the old voice, and drop the mid-sentence snapshot: the new
                # voice starts at the beginning of the current sentence.
                self._resume = None
                self._sink_seg = None
                await audio.stop_and_clear_audio(self)
                self._set_voice(name)

            await self._resume_after_voice_menu()
        asyncio.create_task(ui.display_ui(self))

    def _voice_click_row(self, y):
        """Return the visible row index for terminal row *y*, or ``None``.

        The snapshot is the last painted ``(start, names)`` window.  A click is
        stale when the scroll offset moved or the catalogue changed since that
        frame, and must be ignored rather than applied to whatever row happens
        to be there now.
        """
        state = getattr(self, "voice_menu_render_state", None)
        if not state:
            return None
        start, names = state
        panel_y = self.voice_menu_panel_y
        row = y - panel_y - 3  # 1-based -> 0-based, minus border + padding
        if not (0 <= row < len(names)):
            return None
        if start != getattr(self, "voice_menu_scroll_offset", 0):
            return None
        return row

    async def _handle_voice_click(self, x, y):
        """Select a voice row from a mouse click (1-based terminal coords)."""
        if not getattr(self, "show_voice_menu", False):
            return
        panel_x = self.voice_menu_panel_x
        panel_y = self.voice_menu_panel_y
        panel_w = self.voice_menu_panel_width
        panel_h = self.voice_menu_panel_height
        if not (panel_x + 1 <= x <= panel_x + panel_w
                and panel_y + 1 <= y <= panel_y + panel_h):
            return
        row = self._voice_click_row(y)
        if row is None:
            return
        start, names = self.voice_menu_render_state
        index = start + row
        if not (0 <= index < len(self.voice_list)):
            return
        # The name painted on that row must still be the name at that index,
        # otherwise the catalogue was refreshed between paint and click.
        if str(self.voice_list[index].get("name") or "") != names[row]:
            return
        self.voice_menu_selection_idx = index
        self._update_voice_menu_scroll()
        await self._apply_voice_selection()

    def _get_first_valid_paragraph_in_chapter(self, chapter_idx):
        """Return the first non-formatting paragraph index in a chapter."""
        for i, para in enumerate(self.chapters[chapter_idx]):
            if para.strip() and len(para.strip()) > 3:
                return i
        return 0

    async def _jump_to_chapter(self, chapter_idx):
        """Jump to a specific chapter by index."""
        if not 0 <= chapter_idx < len(self.chapters):
            return
        self.show_chapter_index = False
        para_idx = self._get_first_valid_paragraph_in_chapter(chapter_idx)
        self.chapter_idx = self.ui_chapter_idx = chapter_idx
        self.paragraph_idx = self.ui_paragraph_idx = para_idx
        self.sentence_idx = self.ui_sentence_idx = 0
        self.first_sentence_jump = False
        self._scroll_to_position_immediate(chapter_idx, para_idx, 0)
        self._save_extended_progress(sync_audio_position=True)
        if not self.is_paused and self.tts_model:
            self.pending_restart_task = asyncio.create_task(self._restart_audio_after_navigation())
        else:
            await audio.stop_and_clear_audio(self)
        asyncio.create_task(ui.display_ui(self))

    def _initialize_progress(self):
        """Initialize reading progress from saved state."""
        progress_data = progress_manager.load_extended_progress(self.progress_file)
        c, p, s = progress_data["c"], progress_data["p"], progress_data["s"]
        
        self.chapter_idx, self.paragraph_idx, self.sentence_idx = (
            progress_manager.validate_and_set_progress(self.chapters, self.progress_file, c, p, s)
        )
        self.ui_chapter_idx = self.chapter_idx
        self.ui_paragraph_idx = self.paragraph_idx
        self.ui_sentence_idx = self.sentence_idx
        self.ui_word_idx = 0  # Current word index for word-level highlighting
        
        self.scroll_offset = progress_data["scroll_offset"]
        self.auto_scroll_enabled = progress_data["auto_scroll_enabled"]
        if getattr(config, "UI_MODE_OVERRIDE", False):
            self.speed_reading_enabled = (config.UI_MODE == 3)
        else:
            self.speed_reading_enabled = progress_data.get("speed_reading_enabled", False)
        if self.speed_reading_enabled:
            config.UI_MODE = 3
        self.is_paused = not progress_data["tts_enabled"]
        self.playback_speed = self._clamp_speed(progress_data["playback_speed"])
        if not self.tts_model:
            self.is_paused = True
            
        # Restore manual scroll position if available
        manual_anchor = progress_data.get("manual_scroll_anchor")
        if manual_anchor:
            anchor_pos = tuple(manual_anchor)
            if anchor_pos in self.position_to_line:
                target_line = self.position_to_line[anchor_pos]
                self.scroll_offset = float(target_line)
                
    def _initialize_ui_state(self):
        """Initialize UI and interaction state."""
        self.ui_update_interval = 0.033
        self.target_scroll_offset = self.scroll_offset
        self.scroll_animation_speed = 0.8
        
        # Scroll state
        self.last_auto_scroll_position = (0, 0, 0)
        self.smooth_scroll_task = None
        self.last_scroll_time = 0
        self.scroll_momentum = 0
        
        # Mouse state
        self.last_mouse_event_time = 0
        self.mouse_sequence_buffer = ''
        self.mouse_sequence_active = False
        self.resize_anchor = None
        
        # Text selection state
        self.selection_active = False
        self.selection_start = None
        self.selection_end = None
        self.selection_start_pos = None
        self.selection_end_pos = None
        self.mouse_pressed = False
        self.mouse_press_pos = None
        
        # Rendering state
        self.last_rendered_state = None
        self._theme_generation = 0
        self.last_terminal_size = None
        self.render_lock = asyncio.Lock()
        self._layout_needs_update = self.speed_reading_enabled
        self.resize_scheduled = False
        self.first_sentence_jump = False
        self._initial_load_complete = True
        self.subtitle_hitboxes = []

    def _provider_supports_word_timing(self) -> bool:
        """Whether the live provider can return native word boundaries.

        Read on every call because ``supports_word_timing`` is dynamic for
        some providers: Google Cloud flips it with the selected voice family
        (Standard/WaveNet/Neural2/News can return SSML marks; Chirp, Studio and
        unknown families cannot).  Providers that do not expose the attribute
        at all are treated as capable so the reader never withholds a
        highlight it has no information about.
        """
        model = self.tts_model
        if model is None or not hasattr(model, "supports_word_timing"):
            return True
        return bool(model.supports_word_timing)

    def _word_highlight_is_gated(self) -> bool:
        """Whether the user's estimated-highlight opt-out forces word off.

        Estimated highlighting is enabled by default, so this is False for the
        common case (including Google Cloud's default Chirp 3 HD voice, which
        has no native SSML marks).  It only reports True when the user
        explicitly set ``LUE_ESTIMATED_WORD_HIGHLIGHT=0`` *and* the live
        provider cannot return native boundaries.

        This is the provider-level half of the gate.  The per-sentence half
        (a timing-capable provider that fell back to an estimate, as
        Helperbird's DragonHD base voices do) lives in
        :meth:`effective_word_highlight_mode`.
        """
        return (
            not config.ALLOW_ESTIMATED_WORD_HIGHLIGHT
            and not self._provider_supports_word_timing()
        )

    def _restore_saved_word_highlight_mode(self) -> None:
        """Return the mode preserved before a timing-less provider forced it off."""
        saved = getattr(self, "_saved_word_highlight_mode", None)
        if saved is not None:
            config.WORD_HIGHLIGHT_MODE = saved
            self._saved_word_highlight_mode = None

    def _apply_word_highlight_gate(self, *, announce: bool = True) -> bool:
        """Reconcile ``WORD_HIGHLIGHT_MODE`` with the live provider.

        Called at start-up and after every voice change, because one provider
        can expose both timing-capable and timing-less voices (Google Cloud
        Chirp vs. WaveNet, Helperbird's DragonHD Omni vs. base).  Keeping the
        decision here rather than inline in ``initialize_tts`` is what makes a
        dynamic voice change refresh the gate instead of leaving a stale mode.

        Estimated highlighting is the default, so the user's mode is kept for
        a timing-less provider and a warning says the highlight is approximate.
        Only when the user opted out with ``LUE_ESTIMATED_WORD_HIGHLIGHT=0`` is
        the mode saved and the live value forced to 0 (sentence-level).
        Returns True when the opt-out gate forced word highlighting off.
        """
        if self.tts_model is None or not hasattr(
            self.tts_model, "supports_word_timing"
        ):
            # Unknown capability: keep the legacy behaviour and touch nothing.
            return False

        if self.tts_model.supports_word_timing:
            self._restore_saved_word_highlight_mode()
            return False

        if config.ALLOW_ESTIMATED_WORD_HIGHLIGHT:
            self._restore_saved_word_highlight_mode()
            if announce and config.WORD_HIGHLIGHT_MODE > 0:
                self.console.print(
                    "[yellow]This provider has no native word timings; word "
                    "highlighting follows an estimate and may drift. Set "
                    "LUE_ESTIMATED_WORD_HIGHLIGHT=0 for sentence-level "
                    "highlighting.[/yellow]"
                )
                logging.info(
                    "Estimated word highlighting active for %s: the provider "
                    "has no native word timings. Set "
                    "LUE_ESTIMATED_WORD_HIGHLIGHT=0 to opt out.",
                    getattr(self.tts_model, "name", "provider"),
                )
            return False

        if getattr(self, "_saved_word_highlight_mode", None) is None:
            self._saved_word_highlight_mode = config.WORD_HIGHLIGHT_MODE
        # Only the transition into the gated state is worth a message: a later
        # timing-less voice changes nothing the user has not already been told.
        changed = config.WORD_HIGHLIGHT_MODE != 0
        config.WORD_HIGHLIGHT_MODE = 0
        if announce and changed:
            self.console.print(
                "[yellow]Word-level timing not supported by this provider. "
                "Using sentence-level highlighting.[/yellow]"
            )
        return True

    def _current_segment_uses_estimated_timings(self) -> bool:
        """Whether the sentence on screen only has a synthetic schedule.

        A provider that advertises native timings can still answer a single
        chunk with none (Helperbird's DragonHD base voices return an empty
        word list; Google discards unusable marks).  Those chunks receive the
        same estimator schedule as a timing-less provider, so the reader can
        label them approximate and still show word highlighting by default.
        """
        seg = getattr(self, "_sink_seg", None)
        if seg is not None:
            if getattr(seg, "timings_source", None) == TIMINGS_SOURCE_ESTIMATED:
                return True
            return not getattr(seg, "word_timings", None)

        # Legacy ``--legacy-audio`` path: ``_new_sentence_started`` records the
        # payload's provenance alongside the word timings it received.
        source = getattr(self, "current_sentence_timings_source", None)
        if source == TIMINGS_SOURCE_ESTIMATED:
            return True
        if source is None and hasattr(self, "current_word_timings"):
            return not getattr(self, "current_word_timings", None)
        return False

    def effective_word_highlight_mode(self) -> int:
        """Word-highlight mode usable for the sentence currently on screen.

        ``config.WORD_HIGHLIGHT_MODE`` is the user's preference.  This applies
        the estimated-schedule policy at the point of use, so it follows a
        voice change without any saved/restore bookkeeping in the renderer:

        * a provider without native timings, or
        * a single segment a timing-capable provider produced from the
          estimator,

        is shown with the estimated schedule by default.  Native boundaries
        are always kept.  Only an explicit ``LUE_ESTIMATED_WORD_HIGHLIGHT=0``
        falls back to sentence-level highlighting (0).
        """
        saved = getattr(self, "_saved_word_highlight_mode", None)
        mode = saved if saved is not None else config.WORD_HIGHLIGHT_MODE
        if mode <= 0 or config.ALLOW_ESTIMATED_WORD_HIGHLIGHT:
            return mode
        if not self._provider_supports_word_timing():
            return 0
        if self._current_segment_uses_estimated_timings():
            return 0
        return mode

    def _cycle_word_highlight_mode(self) -> bool:
        """Cycle the word-highlight preference; returns True for a live change.

        Estimated highlighting is enabled by default, so ``w`` is live for
        every provider, including Google Cloud's default Chirp 3 HD voice.
        Only an explicit ``LUE_ESTIMATED_WORD_HIGHLIGHT=0`` keeps the live mode
        at 0: the preference is still recorded, so ``w`` works as soon as the
        user re-enables the estimate or selects a timing-capable voice, and a
        message explains why the highlight did not change.
        """
        preference = getattr(self, "_saved_word_highlight_mode", None)
        if preference is None:
            preference = config.WORD_HIGHLIGHT_MODE
        new_mode = (preference + 1) % 3

        if self._word_highlight_is_gated():
            self._saved_word_highlight_mode = new_mode
            config.WORD_HIGHLIGHT_MODE = 0
            logging.info(
                "Word-highlight preference set to %d for the next timing-capable "
                "provider; this provider has no native word timings and "
                "LUE_ESTIMATED_WORD_HIGHLIGHT=0 opts out of the estimate, so "
                "sentence-level highlighting stays active.",
                new_mode,
            )
            if new_mode > 0:
                self.console.print(
                    "[yellow]Estimated word highlighting is disabled "
                    "(LUE_ESTIMATED_WORD_HIGHLIGHT=0). Unset it to follow the "
                    "estimated schedule for this voice.[/yellow]"
                )
            return False

        config.WORD_HIGHLIGHT_MODE = new_mode
        return True

    async def initialize_tts(self) -> bool:
        """Initializes the selected TTS model."""
        if not self.tts_model:
            self.console.print("[yellow]No TTS model selected. TTS playback is disabled.[/yellow]")
            return True
        
        initialized = await self.tts_model.initialize()
        if initialized:
            await self.tts_model.warm_up()

            # Auto-adapt highlight mode based on provider capabilities.  The
            # same helper runs after a voice change, so both entry points
            # cannot disagree.
            self._apply_word_highlight_gate()

            return True
        else:
            self.console.print(f"[bold red]Initialization of {self.tts_model.name.upper()} failed. TTS will be disabled.[/bold red]")
            self.tts_model = None
            self.is_paused = True
            return False

    def post_command(self, cmd):
        """Post a command to the reader synchronously and thread-safely."""
        self.pending_commands.append(cmd)
        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.command_received_event.set)

    def _post_command_sync(self, cmd):
        self.post_command(cmd)

    async def _post_command(self, cmd):
        self.post_command(cmd)

    def _is_position_visible(self, chapter_idx, paragraph_idx, sentence_idx):
        position_key = (chapter_idx, paragraph_idx, sentence_idx)
        if position_key not in self.position_to_line: return False
        target_line = self.position_to_line[position_key]
        _, height = ui.get_terminal_size()
        available_height = max(1, height - 4)
        return self.scroll_offset <= target_line < self.scroll_offset + available_height
    
    def _is_position_near_current_reading(self, click_pos, threshold=3):
        """Check if a clicked position is near the current reading position."""
        try:
            current_chapter, current_paragraph, current_sentence = self.chapter_idx, self.paragraph_idx, self.sentence_idx
            click_chapter, click_paragraph, click_sentence = click_pos
            
            # If we're in a different chapter, it's not near
            if click_chapter != current_chapter:
                return False
                
            # If we're in the same paragraph, check if within threshold sentences
            if click_paragraph == current_paragraph:
                return abs(click_sentence - current_sentence) <= threshold
                
            # If we're in adjacent paragraphs, check if near the beginning/end
            if abs(click_paragraph - current_paragraph) == 1:
                if click_paragraph < current_paragraph:  # Previous paragraph
                    # Check if click is near the end of the previous paragraph
                    sentences_in_paragraph = len(self.chapters[click_chapter][click_paragraph].split('. '))
                    return click_sentence >= max(0, sentences_in_paragraph - threshold)
                else:  # Next paragraph
                    # Check if click is near the beginning of the next paragraph
                    return click_sentence <= threshold
                    
            return False
        except (IndexError, AttributeError, TypeError):
            return False
    
    def _is_paragraph_near_current_reading(self, direction):
        """Check if navigating to the next/previous paragraph is near the current reading position."""
        try:
            current_chapter, current_paragraph, current_sentence = self.chapter_idx, self.paragraph_idx, self.sentence_idx
            
            if direction == 'next':
                # If we're not at the beginning of the current paragraph, it's not near
                if current_sentence > 0:
                    return False
                # If we're at the beginning of the current paragraph, next paragraph is near
                return True
            else:  # direction == 'prev'
                # If we're not at the end of the current paragraph, it's not near
                sentences_in_paragraph = len(self.chapters[current_chapter][current_paragraph].split('. '))
                if current_sentence < sentences_in_paragraph - 1:
                    return False
                # If we're at the end of the current paragraph, previous paragraph is near
                return True
        except (IndexError, AttributeError, TypeError):
            return False

    def _scroll_to_position(self, chapter_idx, paragraph_idx, sentence_idx, smooth=True):
        if not smooth and self._is_position_visible(chapter_idx, paragraph_idx, sentence_idx): return
        position_key = (chapter_idx, paragraph_idx, sentence_idx)
        if position_key in self.position_to_line:
            target_line = self.position_to_line[position_key]
            _, height = ui.get_terminal_size()
            available_height = max(1, height - 4)
            if hasattr(self, 'first_sentence_jump') and self.first_sentence_jump:
                new_offset = max(0, target_line) if self._is_position_visible(chapter_idx, paragraph_idx, sentence_idx) else max(0, target_line)
            else:
                new_offset = max(0, target_line - available_height // 2)
            max_scroll = max(0, len(self.document_lines) - available_height)
            new_offset = min(new_offset, max_scroll)
            if smooth: self._smooth_scroll_to(new_offset)
            else: self.scroll_offset = self.target_scroll_offset = new_offset

    def _smooth_scroll_to(self, target_offset, fast=False):
        self.target_scroll_offset = max(0, min(target_offset, len(self.document_lines) - 1))
        if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self.smooth_scroll_task = asyncio.create_task(self._animate_scroll(fast))

    async def _animate_scroll(self, fast=False):
        try:
            if fast:
                self.scroll_offset = self.target_scroll_offset
                return
            start_offset, target_offset = self.scroll_offset, self.target_scroll_offset
            if abs(target_offset - start_offset) < 0.1: return
            animation_speed, frame_delay, convergence_threshold, min_step, steps, max_steps = 0.15, 0.03, 0.5, 2.0, 0, 80
            while abs(self.scroll_offset - self.target_scroll_offset) > convergence_threshold and steps < max_steps:
                diff = self.target_scroll_offset - self.scroll_offset
                step = diff * animation_speed
                distance = abs(diff)
                if distance > 30: step *= 2.5
                elif distance > 15: step *= 1.8
                elif distance > 5: step *= 1.2
                elif distance < 2: step *= 0.7
                if abs(step) < min_step: step = min_step if diff > 0 else -min_step
                if abs(step) > abs(diff): step = diff
                self.scroll_offset += step
                max_scroll = max(0, len(self.document_lines) - (ui.get_terminal_size()[1] - 4))
                self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))
                await asyncio.sleep(frame_delay)
                steps += 1
            self.scroll_offset = self.target_scroll_offset
        except asyncio.CancelledError: pass

    def _find_sentence_at_click(self, click_x, click_y):
        width, height = ui.get_terminal_size()
        available_height = max(1, height - 4)
        content_y, content_x = click_y - 3, click_x - 5
        if not (0 <= content_y < available_height): return None
        clicked_line = int(self.scroll_offset) + content_y
        if clicked_line >= len(self.document_lines): return None
        if clicked_line in self.line_to_position:
            chap_idx, para_idx, _ = self.line_to_position[clicked_line]
            if (chap_idx, para_idx) in self.paragraph_line_ranges:
                para_start, _ = self.paragraph_line_ranges[(chap_idx, para_idx)]
                paragraph = self.chapters[chap_idx][para_idx]
                sentences = content_parser.split_into_sentences(paragraph)
                sentence_positions = []
                current_char = 0
                for sent_idx, sentence in enumerate(sentences):
                    sentence_positions.append((current_char, current_char + len(sentence), sent_idx))
                    current_char += len(sentence) + 1
                wrapped_lines = Text(paragraph, justify="left", no_wrap=False).wrap(self.console, max(20, width - 10))
                line_offset = clicked_line - para_start
                if 0 <= line_offset < len(wrapped_lines):
                    char_pos_in_para = sum(len(line.plain) for line in wrapped_lines[:line_offset]) + min(content_x, len(wrapped_lines[line_offset].plain))
                    for start_char, end_char, sent_idx in sentence_positions:
                        if start_char <= char_pos_in_para <= end_char:
                            return (chap_idx, para_idx, sent_idx)
        return None

    def _find_char_position_at_click(self, click_x, click_y):
        """Find the exact character position at a click location."""
        width, height = ui.get_terminal_size()
        available_height = max(1, height - 4)
        content_y, content_x = click_y - 3, click_x - 5
        if not (0 <= content_y < available_height): 
            return None
        
        clicked_line = int(self.scroll_offset) + content_y
        if clicked_line >= len(self.document_lines): 
            return None
            
        # Clamp content_x to the actual line length
        if clicked_line < len(self.document_lines):
            line_text = self.document_lines[clicked_line].plain
            content_x = min(content_x, len(line_text))
        
        return (clicked_line, content_x)

    def _is_click_on_text(self, click_x, click_y):
        """Check if click is on the text area."""
        width, height = ui.get_terminal_size()
        
        # The text area is within the panel.
        # Based on _find_sentence_at_click, content starts at y=3 and x=5.
        text_area_top = 3
        text_area_bottom = height - 2 # subtitle and border
        
        text_area_left = 5
        text_area_right = width - 5
        
        return (text_area_left <= click_x <= text_area_right and
                text_area_top <= click_y <= text_area_bottom)

    def _title_progress_geometry(self, width, progress_percent):
        """Return ``(bar_start_x, bar_width)`` for the mode 1/2 panel title row.

        Mirrors the title arithmetic in :func:`lue.ui.display_ui` exactly --
        including the sleep-countdown chip that sits between the connecting
        line and the percentage while a timer is armed -- so hit-testing stays
        on top of the glyphs the user actually sees.  Without the chip term a
        click would land ``chip_space`` cells to the left of the bar.
        """
        progress_bar_width = 10
        filled_blocks = int((progress_percent / 100) * progress_bar_width)
        empty_blocks = progress_bar_width - filled_blocks
        progress_bar = (ui.ICONS.PROGRESS_FILLED * filled_blocks
                        + ui.ICONS.PROGRESS_EMPTY * empty_blocks)

        percentage_text = f"{int(progress_percent)}% {progress_bar}"

        # Same measurement the UI uses: ``"{icon} {label}"`` in terminal cells.
        try:
            sleep_label = self._sleep_ui_snapshot()[1]
        except Exception:  # noqa: BLE001 - hit-testing must never raise
            sleep_label = None
        _, sleep_cells = ui._sleep_title_chip(sleep_label)
        chip_space = sleep_cells + 1 if sleep_cells else 0

        available_width = width - len(percentage_text) - 6 - chip_space

        if len(self.book_title) > available_width:
            title_text = f"{self.book_title[:available_width-3]}..."
        else:
            title_text = self.book_title

        used_space = len(title_text) + len(percentage_text) + 2 + chip_space
        remaining_space = width - used_space - 6
        connecting_len = max(0, remaining_space)

        # Format: "{title} {connecting_line} {chip } {percentage}% {bar}"
        # Account for panel border (3 chars from left edge).
        progress_bar_start_x = (3 + len(title_text) + 1 + connecting_len + 1
                                + chip_space + len(f"{int(progress_percent)}% "))
        return progress_bar_start_x, progress_bar_width

    def _is_click_on_progress_bar(self, click_x, click_y):
        """Check if click is on the progress bar area."""
        width, height = ui.get_terminal_size()
        
        # Progress bar is in the title area (y=1, top border of panel)
        if click_y != 1:
            return False
        
        progress_percent = self._calculate_ui_progress_percentage()
        progress_bar_start_x, progress_bar_width = self._title_progress_geometry(
            width, progress_percent
        )
        progress_bar_end_x = progress_bar_start_x + progress_bar_width
        
        return progress_bar_start_x <= click_x < progress_bar_end_x

    def _handle_progress_bar_click(self, click_x, click_y):
        """Handle click on progress bar to jump to position."""
        width, height = ui.get_terminal_size()
        
        progress_percent = self._calculate_ui_progress_percentage()
        progress_bar_start_x, progress_bar_width = self._title_progress_geometry(
            width, progress_percent
        )
        
        # Check if click is within the actual progress bar
        if progress_bar_start_x <= click_x < progress_bar_start_x + progress_bar_width:
            # Calculate clicked position within progress bar (0-based index)
            click_position_in_bar = click_x - progress_bar_start_x
            
            # Each character in the progress bar represents an equal portion of the document
            # Convert to percentage (0-100)
            click_percentage = (click_position_in_bar / (progress_bar_width - 1)) * 100
            click_percentage = max(0, min(100, click_percentage))  # Clamp to 0-100
            
            # Convert percentage to scroll position
            available_height = max(1, height - 4)
            max_scroll = max(0, len(self.document_lines) - available_height)
            target_scroll = (click_percentage / 100) * max_scroll
            
            # Jump to that position
            self.auto_scroll_enabled = False
            self.scroll_offset = self.target_scroll_offset = max(0, min(target_scroll, max_scroll))
            
            if self.smooth_scroll_task and not self.smooth_scroll_task.done():
                self.smooth_scroll_task.cancel()
            
            self._save_extended_progress()
            return True
        
        return False

    def _is_click_on_subtitle(self, click_x, click_y):
        """Return True if the click lands on the subtitle (bottom border) row."""
        if config.UI_MODE != 2:
            return False
        _, height = ui.get_terminal_size()
        # The Rich Panel bottom border row is at y == height (1-based)
        return click_y == height

    def _handle_subtitle_click(self, click_x, click_y):
        """
        Check whether click_x falls within any known subtitle hitbox and, if so,
        dispatch the corresponding command.  Returns True when a button was hit.
        """
        hitboxes = getattr(self, 'subtitle_hitboxes', [])
        for key, start_x, end_x in hitboxes:
            if start_x <= click_x <= end_x:
                self.post_command(key)
                return True
        return False

    def _is_click_in_selection(self, click_pos):
        """Check if a click position is within the current selection."""
        if not self.selection_active or not self.selection_start or not self.selection_end or not click_pos:
            return False
        
        click_line, click_char = click_pos
        start_line, start_char = self.selection_start
        end_line, end_char = self.selection_end
        
        # Ensure start comes before end
        if start_line > end_line or (start_line == end_line and start_char > end_char):
            start_line, start_char, end_line, end_char = end_line, end_char, start_line, start_char
        
        # Check if click is within selection bounds
        if start_line <= click_line <= end_line:
            if start_line == end_line:
                # Single line selection
                return start_char <= click_char <= end_char
            elif click_line == start_line:
                # First line of multi-line selection
                return click_char >= start_char
            elif click_line == end_line:
                # Last line of multi-line selection
                return click_char <= end_char
            else:
                # Middle line of multi-line selection
                return True
        
        return False

    def _clear_selection(self):
        """Clear the current text selection."""
        self.selection_active = False
        self.selection_start = None
        self.selection_end = None
        self.selection_start_pos = None
        self.selection_end_pos = None

    def _get_selected_text(self):
        """Get the currently selected text as a string."""
        if not self.selection_active or not self.selection_start or not self.selection_end:
            return ""
        
        start_line, start_char = self.selection_start
        end_line, end_char = self.selection_end
        
        # Ensure start comes before end
        if start_line > end_line or (start_line == end_line and start_char > end_char):
            start_line, start_char, end_line, end_char = end_line, end_char, start_line, start_char
        
        selected_text = []
        
        for line_idx in range(start_line, end_line + 1):
            if line_idx >= len(self.document_lines):
                break
                
            line_text = self.document_lines[line_idx].plain
            
            if start_line == end_line:
                # Single line selection
                selection_start = max(0, min(start_char, len(line_text)))
                selection_end = max(0, min(end_char, len(line_text)))
                selected_text.append(line_text[selection_start:selection_end])
            elif line_idx == start_line:
                # First line of multi-line selection
                selection_start = max(0, min(start_char, len(line_text)))
                selected_text.append(line_text[selection_start:])
            elif line_idx == end_line:
                # Last line of multi-line selection
                selection_end = max(0, min(end_char, len(line_text)))
                selected_text.append(line_text[:selection_end])
            else:
                # Middle line of multi-line selection
                selected_text.append(line_text)
        
        # Join all lines with spaces instead of newlines
        raw_text = " ".join(selected_text)
        
        # Clean up the text: replace multiple spaces with single spaces
        # This handles cases like "  ", "   ", "    ", etc.
        cleaned_text = re.sub(r' {2,}', ' ', raw_text)
        
        # Remove any remaining newlines (just in case)
        cleaned_text = cleaned_text.replace('\n', ' ')
        
        # Clean up any double spaces that might have been created
        cleaned_text = re.sub(r' {2,}', ' ', cleaned_text)
        
        # Strip leading/trailing whitespace
        return cleaned_text.strip()

    def _copy_to_clipboard(self, text):
        """Copy text to system clipboard using pbcopy on macOS."""
        if not text:
            return False
            
        try:
            # Use pbcopy on macOS to copy to clipboard
            process = subprocess.Popen(['pbcopy'], stdin=subprocess.PIPE, text=True)
            process.communicate(input=text)
            return process.returncode == 0
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def _handle_copy_selection(self):
        """Handle copying selected text to clipboard."""
        if not self.selection_active:
            return False
            
        selected_text = self._get_selected_text()
        if selected_text:
            success = self._copy_to_clipboard(selected_text)
            if success:
                # Clear selection after successful copy
                self._clear_selection()
            return success
        return False

    @staticmethod
    def _speed_levels():
        """Return the shared speed grid ``SPEED_MIN..SPEED_MAX`` step ``SPEED_STEP``."""
        levels = []
        n = int(round((config.SPEED_MAX - config.SPEED_MIN) / config.SPEED_STEP))
        for k in range(n + 1):
            levels.append(round(config.SPEED_MIN + k * config.SPEED_STEP, 1))
        return levels

    @classmethod
    def _clamp_speed(cls, value):
        """Clamp an arbitrary speed onto the valid range (off-grid values allowed)."""
        try:
            value = float(value)
        except (TypeError, ValueError):
            return config.DEFAULT_SPEED
        return max(config.SPEED_MIN, min(config.SPEED_MAX, value))

    def _nearest_speed_index(self, levels):
        """Snap ``playback_speed`` to the nearest grid index (never default to 0)."""
        target = self._clamp_speed(self.playback_speed)
        best_idx, best_dist = 0, None
        for i, level in enumerate(levels):
            dist = abs(level - target)
            if best_dist is None or dist < best_dist:
                best_idx, best_dist = i, dist
        return best_idx

    def _increase_speed(self):
        """Increase playback speed along the shared grid (§6.3)."""
        levels = self._speed_levels()
        current_index = self._nearest_speed_index(levels)
        new_speed = min(levels[current_index + 1] if current_index < len(levels) - 1 else levels[current_index], config.SPEED_MAX)
        new_speed = self._clamp_speed(new_speed)
        if abs(new_speed - self.playback_speed) < 1e-9:
            return False
        self.playback_speed = new_speed
        self._save_extended_progress()
        return True

    def _decrease_speed(self):
        """Decrease playback speed along the shared grid (§6.3)."""
        levels = self._speed_levels()
        current_index = self._nearest_speed_index(levels)
        new_speed = max(levels[current_index - 1] if current_index > 0 else levels[current_index], config.SPEED_MIN)
        new_speed = self._clamp_speed(new_speed)
        if abs(new_speed - self.playback_speed) < 1e-9:
            return False
        self.playback_speed = new_speed
        self._save_extended_progress()
        return True

    def _reload_theme(self):
        """Re-read config and theme; apply only a fully validated candidate.

        Failure leaves the current theme, generation and render cache intact,
        and nothing is ever written back to disk.
        """
        try:
            cfg = config_loader.load_config(console=getattr(self, "console", None))
            selected = theme.resolve_theme_choice(
                getattr(config, "THEME_CLI", None),
                os.environ.get("LUE_THEME"),
                cfg.ui.theme,
            )
            spec, warnings = theme.build_theme(
                selected, strict=bool(getattr(config, "THEME_STRICT", False))
            )
            config_loader.apply_config(cfg)
            theme.apply_theme(spec)
            for warning in warnings:
                logging.warning("Theme warning: %s", warning)
        except Exception as exc:
            logging.warning("Theme reload failed; keeping previous theme: %s", exc)
            return
        config.THEME_NAME = selected
        self._theme_generation = getattr(self, "_theme_generation", 0) + 1
        self.last_rendered_state = None

    def _get_speed_display(self):
        """Get the speed display string for UI using superscript characters with middle dot and fixed decimal places."""
        if abs(self.playback_speed - 1.0) < 0.01:
            return ""  # Don't show anything for normal speed
        
        # Mapping of regular digits to superscript digits
        superscript_map = {
            '0': '⁰',
            '1': '¹',
            '2': '²',
            '3': '³',
            '4': '⁴',
            '5': '⁵',
            '6': '⁶',
            '7': '⁷',
            '8': '⁸',
            '9': '⁹',
            '.': ''  # Decimal point
        }
        
        # Format speed as a string with exactly two decimal places and convert to superscript
        speed_str = f"{self.playback_speed:.2f}"
        superscript_str = ''.join(superscript_map.get(char, char) for char in speed_str)
        
        # Return the speed indicator without leading space
        return f"ˣ{superscript_str}"

    def _advance_position(self, current_pos, mode='sentence', wrap=True):
        c, p, s = current_pos
        if mode == 'paragraph': p, s = p + 1, 0
        elif mode == 'chapter':
            c += 1
            if c < len(self.chapters):
                p = self._get_first_valid_paragraph_in_chapter(c)
                s = 0
            else:
                p, s = 0, 0
        else: s += 1
        while c < len(self.chapters):
            if p < len(self.chapters[c]):
                if s < len(content_parser.split_into_sentences(self.chapters[c][p])):
                    if mode == 'paragraph': s = 0
                    return c, p, s
                p, s = p + 1, 0
            else: c, p, s = c + 1, 0, 0
        # If we've reached the end, either wrap to beginning or return None
        return (0, 0, 0) if wrap else None

    def _rewind_position(self, current_pos, mode='sentence'):
        c, p, s = current_pos
        if mode == 'paragraph':
            p, s = p - 1, 0
        elif mode == 'chapter':
            c -= 1
            if c >= 0:
                p = self._get_first_valid_paragraph_in_chapter(c)
                s = 0
            else:
                p, s = 0, 0
        else:
            s -= 1

        while c >= 0:
            if p >= 0:
                if s >= 0:
                    if mode == 'paragraph':
                        s = 0
                    return c, p, s
                
                p -= 1
                if p >= 0:
                    s = len(content_parser.split_into_sentences(self.chapters[c][p])) - 1
                else:
                    c -= 1
                    if c >= 0:
                        p = len(self.chapters[c]) - 1
                        s = len(content_parser.split_into_sentences(self.chapters[c][p])) - 1
            else:
                c -= 1
                if c >= 0:
                    p = len(self.chapters[c]) - 1
                    s = len(content_parser.split_into_sentences(self.chapters[c][p])) - 1

        # If we've rewound past the beginning, loop to the end
        c = len(self.chapters) - 1
        p = len(self.chapters[c]) - 1
        s = len(content_parser.split_into_sentences(self.chapters[c][p])) - 1
        return c, p, s

    def _get_topmost_visible_sentence(self):
        """Finds and returns the (c, p, s) of the topmost sentence in the viewport."""
        top_visible_line = int(self.scroll_offset)
        bottom_visible_line = top_visible_line + max(1, ui.get_terminal_size()[1] - 4)
        topmost_sentence_pos = None
        earliest_line = float('inf')

        for pos, line_num in self.position_to_line.items():
            if top_visible_line <= line_num < bottom_visible_line:
                if line_num < earliest_line:
                    earliest_line = line_num
                    topmost_sentence_pos = pos
        
        if topmost_sentence_pos:
            return topmost_sentence_pos

        last_pos_before_view = None
        latest_line = -1
        for pos, line_num in self.position_to_line.items():
            if line_num < top_visible_line and line_num > latest_line:
                latest_line = line_num
                last_pos_before_view = pos
        return last_pos_before_view
    
    def _calculate_progress_percentage(self):
        if self.total_sentences == 0: return 100.0
        sentences_read = sum(len(content_parser.split_into_sentences(p)) for i in range(self.chapter_idx) for p in self.chapters[i])
        if self.chapter_idx < len(self.chapters):
            sentences_read += sum(len(content_parser.split_into_sentences(self.chapters[self.chapter_idx][i])) for i in range(self.paragraph_idx))
            sentences_read += self.sentence_idx
        return (sentences_read / self.total_sentences) * 100

    def _calculate_ui_progress_percentage(self):
        """Calculate progress percentage based on current scroll position."""
        if len(self.document_lines) == 0:
            return 100.0
        
        # Calculate scroll percentage based on current scroll position
        _, height = ui.get_terminal_size()
        available_height = max(1, height - 4)
        max_scroll = max(0, len(self.document_lines) - available_height)
        
        if max_scroll == 0:
            return 100.0
        
        scroll_percentage = (self.scroll_offset / max_scroll) * 100
        return min(100.0, max(0.0, scroll_percentage))

    def _save_extended_progress(self, sync_audio_position=False):
        if sync_audio_position:
            self.chapter_idx, self.paragraph_idx, self.sentence_idx = self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx
        
        manual_scroll_anchor = self._get_topmost_visible_sentence()

        progress_manager.save_extended_progress(
            self.progress_file, 
            self.chapter_idx, 
            self.paragraph_idx, 
            self.sentence_idx, 
            self.scroll_offset, 
            not self.is_paused, 
            self.auto_scroll_enabled,
            manual_scroll_anchor=manual_scroll_anchor,
            original_file_path=self.file_path,
            playback_speed=self.playback_speed,
            percentage=self._calculate_ui_progress_percentage(),
            speed_reading_enabled=self.speed_reading_enabled
        )

    def _scroll_to_position_immediate(self, chapter_idx, paragraph_idx, sentence_idx):
        if (chapter_idx, paragraph_idx, sentence_idx) in self.position_to_line:
            target_line = self.position_to_line[(chapter_idx, paragraph_idx, sentence_idx)]
            _, height = ui.get_terminal_size()
            available_height = max(1, height - 4)
            new_offset = min(max(0, target_line - available_height // 2), max(0, len(self.document_lines) - available_height))
            self.scroll_offset = self.target_scroll_offset = new_offset

    def _handle_scroll_up_immediate(self):
        self.auto_scroll_enabled = False
        self.scroll_offset = self.target_scroll_offset = max(0, self.scroll_offset - 1)
        if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self.chapter_idx, self.paragraph_idx, self.sentence_idx = self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx
        progress_manager.save_extended_progress(self.progress_file, self.chapter_idx, self.paragraph_idx, self.sentence_idx, self.scroll_offset, not self.is_paused, self.auto_scroll_enabled, original_file_path=self.file_path, playback_speed=self.playback_speed, percentage=self._calculate_ui_progress_percentage())

    def _handle_scroll_up_smooth(self):
        self.auto_scroll_enabled = False
        target_offset = max(0, self.scroll_offset - 1)
        if config.SMOOTH_SCROLLING_ENABLED:
            self._smooth_scroll_to(target_offset)
        else:
            self.scroll_offset = self.target_scroll_offset = target_offset
            if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self.chapter_idx, self.paragraph_idx, self.sentence_idx = self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx
        progress_manager.save_extended_progress(self.progress_file, self.chapter_idx, self.paragraph_idx, self.sentence_idx, self.scroll_offset, not self.is_paused, self.auto_scroll_enabled, original_file_path=self.file_path, playback_speed=self.playback_speed, percentage=self._calculate_ui_progress_percentage())

    def _handle_scroll_down_immediate(self):
        self.auto_scroll_enabled = False
        max_scroll = max(0, len(self.document_lines) - (ui.get_terminal_size()[1] - 4))
        self.scroll_offset = self.target_scroll_offset = min(max_scroll, self.scroll_offset + 1)
        if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self.chapter_idx, self.paragraph_idx, self.sentence_idx = self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx
        progress_manager.save_extended_progress(self.progress_file, self.chapter_idx, self.paragraph_idx, self.sentence_idx, self.scroll_offset, not self.is_paused, self.auto_scroll_enabled, original_file_path=self.file_path, playback_speed=self.playback_speed, percentage=self._calculate_ui_progress_percentage())

    def _handle_scroll_down_smooth(self):
        self.auto_scroll_enabled = False
        max_scroll = max(0, len(self.document_lines) - (ui.get_terminal_size()[1] - 4))
        target_offset = min(max_scroll, self.scroll_offset + 1)
        if config.SMOOTH_SCROLLING_ENABLED:
            self._smooth_scroll_to(target_offset)
        else:
            self.scroll_offset = self.target_scroll_offset = target_offset
            if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self.chapter_idx, self.paragraph_idx, self.sentence_idx = self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx
        progress_manager.save_extended_progress(self.progress_file, self.chapter_idx, self.paragraph_idx, self.sentence_idx, self.scroll_offset, not self.is_paused, self.auto_scroll_enabled, original_file_path=self.file_path, playback_speed=self.playback_speed, percentage=self._calculate_ui_progress_percentage())

    def _handle_navigation_immediate(self, cmd):
        current_pos = (self.chapter_idx, self.paragraph_idx, self.sentence_idx)
        direction, mode = cmd.split('_')
        new_pos = self._advance_position(current_pos, mode) if direction == 'next' else self._rewind_position(current_pos, mode)
        if new_pos:
            self.first_sentence_jump = False
            self.chapter_idx, self.paragraph_idx, self.sentence_idx = new_pos
            self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx = new_pos
            self._scroll_to_position_immediate(*new_pos)
            self._save_extended_progress(sync_audio_position=True)

    def _handle_navigation_smooth(self, cmd):
        current_pos = (self.chapter_idx, self.paragraph_idx, self.sentence_idx)
        direction, mode = cmd.split('_')
        new_pos = self._advance_position(current_pos, mode) if direction == 'next' else self._rewind_position(current_pos, mode)
        if new_pos:
            self.first_sentence_jump = False
            self.chapter_idx, self.paragraph_idx, self.sentence_idx = new_pos
            self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx = new_pos
            # Use smooth scrolling for navigation
            if new_pos in self.position_to_line:
                target_line = self.position_to_line[new_pos]
                _, height = ui.get_terminal_size()
                available_height = max(1, height - 4)
                new_offset = min(max(0, target_line - available_height // 2), max(0, len(self.document_lines) - available_height))
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._smooth_scroll_to(new_offset)
                else:
                    self.scroll_offset = self.target_scroll_offset = new_offset
            self._save_extended_progress(sync_audio_position=True)

    async def _restart_audio_after_navigation(self):
        """Restart audio after navigation, preventing concurrent executions."""
        async with self.audio_restart_lock:
            # Cancel any pending restart task (unless it is *this* task — e.g. the
            # supervisor scheduled us into pending_restart_task).
            current = asyncio.current_task()
            pending = self.pending_restart_task
            if pending and not pending.done() and pending is not current:
                pending.cancel()
                try:
                    await pending
                except asyncio.CancelledError:
                    pass

            await audio.stop_and_clear_audio(self)

            # Add a small delay to debounce rapid navigation
            await asyncio.sleep(0.1)

            # Check if we're still running and not paused after the delay
            if not self.is_paused and self.running:
                await audio.play_from_current_position(self)

    def _handle_page_scroll_immediate(self, direction):
        self.auto_scroll_enabled = False
        page_size = max(1, ui.get_terminal_size()[1] - 4)
        new_offset = max(0, self.scroll_offset - page_size) if direction < 0 else min(max(0, len(self.document_lines) - page_size), self.scroll_offset + page_size)
        self.scroll_offset = self.target_scroll_offset = new_offset
        if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _handle_page_scroll_smooth(self, direction):
        self.auto_scroll_enabled = False
        page_size = max(1, ui.get_terminal_size()[1] - 4)
        target_offset = max(0, self.scroll_offset - page_size) if direction < 0 else min(max(0, len(self.document_lines) - page_size), self.scroll_offset + page_size)
        if config.SMOOTH_SCROLLING_ENABLED:
            self._smooth_scroll_to(target_offset)
        else:
            self.scroll_offset = self.target_scroll_offset = target_offset
            if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _handle_move_to_top_immediate(self):
        top_visible_line, bottom_visible_line = int(self.scroll_offset), int(self.scroll_offset) + max(1, ui.get_terminal_size()[1] - 4)
        topmost_sentence, topmost_line = None, float('inf')
        for pos, line in self.position_to_line.items():
            if top_visible_line <= line < bottom_visible_line and line < topmost_line:
                topmost_line, topmost_sentence = line, pos
        if topmost_sentence:
            self.chapter_idx, self.paragraph_idx, self.sentence_idx = topmost_sentence
            self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx = topmost_sentence
            self.first_sentence_jump = True
        self.auto_scroll_enabled = True
        if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _handle_move_to_top_smooth(self):
        top_visible_line, bottom_visible_line = int(self.scroll_offset), int(self.scroll_offset) + max(1, ui.get_terminal_size()[1] - 4)
        topmost_sentence, topmost_line = None, float('inf')
        for pos, line in self.position_to_line.items():
            if top_visible_line <= line < bottom_visible_line and line < topmost_line:
                topmost_line, topmost_sentence = line, pos
        if topmost_sentence:
            self.chapter_idx, self.paragraph_idx, self.sentence_idx = topmost_sentence
            self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx = topmost_sentence
            self.first_sentence_jump = True
        self.auto_scroll_enabled = True
        if config.SMOOTH_SCROLLING_ENABLED and topmost_sentence and topmost_sentence in self.position_to_line:
            target_line = self.position_to_line[topmost_sentence]
            _, height = ui.get_terminal_size()
            available_height = max(1, height - 4)
            target_offset = max(0, target_line - available_height // 2)
            max_scroll = max(0, len(self.document_lines) - available_height)
            target_offset = min(target_offset, max_scroll)
            self._smooth_scroll_to(target_offset)
        else:
            if self.smooth_scroll_task and not self.smooth_scroll_task.done(): self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _handle_move_to_beginning_immediate(self):
        self.auto_scroll_enabled = False
        self.scroll_offset = self.target_scroll_offset = 0
        if self.smooth_scroll_task and not self.smooth_scroll_task.done():
            self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _handle_move_to_beginning_smooth(self):
        self.auto_scroll_enabled = False
        target_offset = 0
        if config.SMOOTH_SCROLLING_ENABLED:
            self._smooth_scroll_to(target_offset)
        else:
            self.scroll_offset = self.target_scroll_offset = target_offset
            if self.smooth_scroll_task and not self.smooth_scroll_task.done():
                self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _handle_move_to_end_immediate(self):
        self.auto_scroll_enabled = False
        _, height = ui.get_terminal_size()
        available_height = max(1, height - 4)
        max_scroll = max(0, len(self.document_lines) - available_height)
        self.scroll_offset = self.target_scroll_offset = max_scroll
        if self.smooth_scroll_task and not self.smooth_scroll_task.done():
            self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _handle_move_to_end_smooth(self):
        self.auto_scroll_enabled = False
        _, height = ui.get_terminal_size()
        available_height = max(1, height - 4)
        max_scroll = max(0, len(self.document_lines) - available_height)
        target_offset = max_scroll
        if config.SMOOTH_SCROLLING_ENABLED:
            self._smooth_scroll_to(target_offset)
        else:
            self.scroll_offset = self.target_scroll_offset = target_offset
            if self.smooth_scroll_task and not self.smooth_scroll_task.done():
                self.smooth_scroll_task.cancel()
        self._save_extended_progress()

    def _snapshot_resume_position(self):
        """Snapshot the audible position for a pause/resume (§9.3).

        Returns a ``(pos, resume_src)`` tuple (or ``None`` to resume at the
        current sentence start).  Only applies to the persistent-sink path.
        """
        clock = self.sink_clock
        table = self.segment_table
        if clock is None or table is None:
            return None
        try:
            now = asyncio.get_event_loop().time()
            p_p = clock.position(now)
            seg = table.find(p_p)
        except Exception:  # noqa: BLE001
            return None
        if seg is None:
            return None
        if seg.is_silence or seg.pos is None:
            # Paused inside an underrun/priming pad: there is no audible
            # sentence to seek into.  Resume at the sentence *after* the last
            # real segment instead of dropping the snapshot (which would
            # restart the current sentence and replay the pad).
            #
            # The cached segment is only trusted for the *current* generation:
            # after a restart/book switch it still points at the old book's
            # sentence, and advancing from that position would resume in the
            # wrong place (or raise IndexError on a shorter book).
            sink_seg = getattr(self, "_sink_seg", None)
            base_pos = (
                sink_seg.pos
                if sink_seg is not None
                and getattr(sink_seg, "generation", None) == self.audio_generation
                else None
            )
            if base_pos is None and table is not None:
                for prior in reversed(table.segments):
                    if (not prior.is_silence
                            and prior.pos is not None
                            and prior.generation == self.audio_generation):
                        base_pos = prior.pos
                        break
            if base_pos is None:
                return None
            next_pos = self._advance_position(base_pos, wrap=False)
            return (next_pos, 0.0) if next_pos else None
        local_out = max(0.0, p_p - seg.out_start)
        resume_src = seg.src_offset + local_out * seg.speed
        # ``src_duration`` is the *untrimmed* source length.  A trimmed decode
        # can end earlier, and a paused clock at that produced end would
        # otherwise seek back into the removed tail: the resumed decode trims
        # to nothing, producing an inactive zero-length segment with the same
        # offset, so the next pause snapshots the same point again.  Treat the
        # end of a *closed* segment's produced output as the sentence end too.
        # (An open segment is still being appended, so its ``out_duration`` is
        # the writer's head and not the audible end.)
        produced_end = (
            not table.is_open(seg)
            and seg.out_duration > 0.0
            and resume_src >= seg.src_offset + seg.out_duration * seg.speed - 0.05
        )
        if produced_end or (seg.src_duration and resume_src >= seg.src_duration - 0.05):
            # Too close to the sentence end to be worth seeking: continue with
            # the next sentence rather than replaying the tail (or returning
            # None, which resumes at the *current* sentence start).
            next_pos = self._advance_position(seg.pos, wrap=False)
            return (next_pos, 0.0) if next_pos else None
        if resume_src <= 0.0:
            return None
        return (seg.pos, resume_src)

    # ── Sleep timer ────────────────────────────────────────────────────────
    #
    # Expiry *pauses* playback (never quits or rewinds), so the listener wakes
    # up on the sentence they fell asleep on.  The deadline is polled from the
    # command loop in ``run``: no timer task to leak or cancel on book switch.

    def _monotonic_now(self):
        """Monotonic clock for the sleep timer (event loop when available)."""
        loop = self.loop
        if loop is not None:
            try:
                return loop.time()
            except Exception:  # noqa: BLE001 - closed loop during shutdown
                pass
        return time.monotonic()

    def _set_paused(self, paused):
        """Set the paused flag and drive audio teardown/restart for it."""
        self.is_paused = bool(paused)
        self._save_extended_progress()
        # Track the pause toggle task for proper management
        self.current_pause_toggle_task = asyncio.create_task(
            self._handle_pause_toggle()
        )

    def _sleep_set_toast(self, text):
        """Show a transient sleep-timer toast for ``SLEEP_TIMER_TOAST_SECONDS``."""
        if not text:
            return
        self.sleep_toast_text = text
        self.sleep_toast_until = self._monotonic_now() + max(
            0.0, float(config.SLEEP_TIMER_TOAST_SECONDS)
        )
        self.sleep_toast_id += 1

    def _sleep_announce(self, minutes=None):
        """Toast the current (or given) setting; returns the toast text."""
        if minutes is None:
            minutes = self.sleep.minutes if self.sleep.armed() else 0
        text = f"Sleep timer: {int(minutes)}m" if minutes else "Sleep timer: off"
        logging.info("%s", text)
        self._sleep_set_toast(text)
        return text

    def _sleep_cycle(self):
        """Advance to the next preset (or off) and announce it."""
        return self._sleep_announce(self.sleep.cycle(self._monotonic_now()))

    def _sleep_adjust(self, delta):
        """Grow/shrink the configured duration by *delta* minutes."""
        return self._sleep_announce(
            self.sleep.adjust(delta, self._monotonic_now())
        )

    def _sleep_cancel(self):
        """Switch the sleep timer off."""
        self.sleep.cancel()
        return self._sleep_announce(0)

    def _check_sleep_timer(self):
        """Pause playback once the deadline passes (polled, not a task)."""
        if not self.sleep.armed():
            return False
        now = self._monotonic_now()
        if not self.sleep.expired(now):
            return False

        # Disarm first so a slow pause toggle cannot expire twice.
        self.sleep.cancel()

        # Already paused (e.g. the listener paused by hand just before the
        # deadline): the timer still disarms, but there is nothing to pause and
        # a second pause toggle would just churn audio for no reason.
        was_playing = not self.is_paused
        if was_playing:
            logging.info("Sleep timer elapsed; pausing playback")
            self._sleep_set_toast("Sleep timer elapsed: paused")
            self._set_paused(True)
        else:
            logging.info("Sleep timer elapsed; playback already paused")
            self._sleep_set_toast("Sleep timer elapsed")

        asyncio.create_task(ui.display_ui(self))
        return True

    def _sleep_ui_snapshot(self):
        """Return ``(dirty_key, label, (toast_id, toast_text))`` for the UI.

        ``dirty_key`` changes once per second while armed (the countdown) and
        once per toast, which is what makes the render loop repaint at 1 Hz
        instead of only on sentence changes.
        """
        now = self._monotonic_now()
        seconds, revision = self.sleep.key(now)
        label = sleep_timer.format_seconds(seconds) if self.sleep.armed() else None

        toast_text = self.sleep_toast_text or ""
        if not toast_text or now >= self.sleep_toast_until:
            toast_text = ""
            toast_id = 0
        else:
            toast_id = self.sleep_toast_id

        dirty_key = (revision, seconds, toast_id, toast_text)
        return (dirty_key, label, (toast_id, toast_text))

    async def _handle_pause_toggle(self):
        """Handle pause/resume toggle with proper locking to prevent concurrent audio playback."""
        async with self.pause_toggle_lock:
            async with self.audio_restart_lock:
                # Cancel any existing pause toggle task (unless it is this task).
                current = asyncio.current_task()
                pending = self.current_pause_toggle_task
                if pending and not pending.done() and pending is not current:
                    pending.cancel()
                    try:
                        await pending
                    except asyncio.CancelledError:
                        pass

                # When pausing, snapshot the audible position so resume is exact.
                # On resume the snapshot is deliberately left untouched: the
                # producer of the resumed generation consumes and clears it
                # (``audio._producer_loop_sink``).  Wiping it here would make
                # every resume restart at the sentence start.
                if self.is_paused:
                    # A second pause can land while the resumed generation is
                    # still buffering, where the clock has no segment yet and
                    # the snapshot is legitimately ``None``.  That must not
                    # wipe a valid snapshot from the first pause: it has not
                    # been consumed by a producer yet, so it is still the best
                    # resume point.
                    snapshot = self._snapshot_resume_position()
                    if snapshot is not None:
                        self._resume = snapshot

                # Stop current audio playback.  ``preserve_resume`` keeps the
                # pause snapshot across teardown; navigation/shutdown callers
                # use the default so a stale position never leaks.
                await audio.stop_and_clear_audio(self, preserve_resume=True)

                # Only start playback if we're not paused and still running
                if not self.is_paused and self.running and self.tts_model:
                    await audio.play_from_current_position(self)

    def _handle_resize(self, signum, frame):
        if not self.resize_scheduled:
            # In manual mode, create a simple anchor based on the top visible sentence
            if not self.auto_scroll_enabled:
                top_sentence = self._get_topmost_visible_sentence()
                if top_sentence and top_sentence in self.position_to_line:
                    top_line = self.position_to_line[top_sentence]
                    available_height = max(1, ui.get_terminal_size()[1] - 4)
                    fraction_in_view = (top_line - self.scroll_offset) / available_height
                    # Clamp between 0 and 1
                    fraction_in_view = max(0.0, min(1.0, fraction_in_view))
                    self.resize_anchor = (top_sentence, fraction_in_view)

            self.resize_scheduled = True
            self.loop.call_soon_threadsafe(self._post_command_sync, '_resize')

    async def _ui_update_loop(self):
        last_update_time, last_sentence_pos, last_progress_save_time = 0, None, asyncio.get_event_loop().time()
        progress_save_interval = 5.0
        while self.running:
            try:
                current_time = asyncio.get_event_loop().time()
                needs_update = False
                if not self.is_paused:
                    target_pos = (self.chapter_idx, self.paragraph_idx, self.sentence_idx)
                    if target_pos != (self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx):
                        if self.first_sentence_jump and last_sentence_pos is not None and target_pos != last_sentence_pos:
                            self.first_sentence_jump = False
                        self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx = target_pos
                        needs_update = True
                        if self.auto_scroll_enabled:
                            self.last_auto_scroll_position = target_pos
                            self._scroll_to_position(*target_pos)
                        last_sentence_pos = target_pos
                if (current_time - last_progress_save_time) >= progress_save_interval:
                    self._save_extended_progress()
                    last_progress_save_time = current_time
                
                # Always render on a fixed interval to catch all state changes
                await ui.display_ui(self)
                last_update_time = current_time
                
                await asyncio.sleep(self.ui_update_interval)
            except asyncio.CancelledError: break
            except Exception as e:
                logging.error(f"Error in UI update loop: {e}", exc_info=True)
                await asyncio.sleep(self.ui_update_interval)

    async def _word_update_loop(self):
        """Update the highlight from the authoritative audio clock (20 Hz).

        On the persistent-sink path the visible sentence advances at the
        segment's *audible* onset (``P(t) >= seg.out_start``), computed from
        :class:`~lue.audio_sink.SinkClock` + :class:`~lue.audio_sink.SegmentTable`
        (spec-v3 §4.3/§4.4).  The legacy wall-clock anchor is kept for the
        ``--legacy-audio`` path.
        """
        while self.running:
            try:
                if not self.is_paused:
                    if (self.sink_clock is not None
                            and config.USE_PERSISTENT_SINK
                            and not self.sink_disabled):
                        self._update_highlight_from_sink()
                    else:
                        self._update_highlight_legacy()
                await asyncio.sleep(0.05)  # Update at 20Hz
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.05)

    def _load_segment_words(self, seg):
        """Populate ``current_sentence_words`` from the segment's source sentence.

        Uses :func:`content_parser.sentence_words`, the same predicate the
        renderer and the legacy path use, so the index space cannot drift.

        The old abbreviation-fragment merge that used to live here is gone
        because it was dead: ``split_into_sentences`` protects abbreviation
        periods before splitting, so it can never return a bare ``"Mr."``
        fragment for the merge to join.
        """
        try:
            c, p, s = seg.pos
            sentences = content_parser.split_into_sentences(self.chapters[c][p])
            text = sentences[s]
        except (TypeError, IndexError, AttributeError):
            self.current_sentence_words = []
            return
        self.current_sentence_words = content_parser.sentence_words(text)

    def _word_index_for_segment(self, seg, local_src, local_out, mapping=None,
                                at_end=False, is_open=False):
        """Compute the source-domain word index for ``local_src`` (spec-v3 §4.4).

        Mirrors the legacy algorithm but works in source/TTS seconds, mapped
        back from the output clock via ``local_src``.

        ``mapping`` overrides ``seg.word_mapping`` when the caller has rebuilt
        it for the *displayed* token list (``mapping_for_displayed_words``);
        the segment's own mapping indexes the spoken tokens, which differ
        whenever ``sanitize_text_for_tts`` split a joined token.

        ``at_end`` is set by :meth:`_update_highlight_from_sink` once a closed
        segment's produced output is exhausted.  Holding the final displayed
        word at the audible end keeps the highlight truthful at that boundary.

        ``is_open`` says whether the writer is still appending to the segment.
        It only affects the trimmed-schedule correction: an open segment's
        ``out_duration`` is the writer's head, not the produced end, so
        rescaling against it would pull the highlight backwards as chunks
        arrive.  See :func:`timing_calculator.estimated_schedule_scale`.

        A *synthetic* schedule (``seg.timings_source == "estimated"``) is
        spread over the untrimmed source file, so with trailing-silence
        trimming enabled it is queried at a proportionally later source time;
        otherwise its tail falls past the produced end and the sentence's last
        words are never shown.  Provider boundaries, and payloads of unknown
        provenance, are used unchanged.
        """
        total_words = len(self.current_sentence_words)
        if total_words == 0:
            return None
        if at_end:
            return total_words - 1

        timings = seg.word_timings
        if timings:
            try:
                return Lue._word_index_from_timings(
                    self, seg, local_src, timings, mapping, is_open=is_open
                )
            except (TypeError, ValueError, IndexError):
                # A cache sidecar written by an older version can hold a
                # malformed timing entry.  The 20 Hz loop swallows exceptions,
                # which would freeze the highlight for the whole sentence;
                # fall through to the equal-split schedule instead, which only
                # needs the durations this segment already validated.
                pass

        # No word timings (or none usable): equal split over the source (or
        # output) duration.  Trailing-silence trimming does not rescale this
        # branch: without a schedule there is nothing to map onto the trimmed
        # span, and the closed-segment final hold below still guarantees the
        # last word is shown at the audible end.
        use_src = bool(seg.src_duration and seg.src_duration > 0)
        span = seg.src_duration if use_src else seg.out_duration
        if span and span > 0:
            per = span / total_words
            if per > 0:
                bar = local_src if use_src else local_out
                return min(int(bar / per), total_words - 1)
        return 0

    def _word_index_from_timings(self, seg, local_src, timings, mapping,
                                 is_open=False):
        """Map a source-domain time through a segment's timing schedule.

        Split out from :meth:`_word_index_for_segment` so malformed cached
        entries can be caught in one place without duplicating the fallback.
        ``timings`` has already been confirmed truthy; the caller catches
        ``TypeError``/``ValueError``/``IndexError`` from a bad entry and uses
        the equal-split branch instead.

        ``schedule_duration`` is the schedule's own end (its last usable
        ``end``), so the trim correction anchors the produced clip's end onto
        the moment the schedule stops speaking rather than onto the measured
        file length.  A stale cached sidecar can claim more audio than the file
        has; anchoring on the source would leave that schedule's final words
        unreachable and the closed-segment end hold would jump over them.
        """
        scale = estimated_schedule_scale(
            getattr(seg, "timings_source", None),
            src_duration=seg.src_duration,
            src_offset=seg.src_offset,
            out_duration=seg.out_duration,
            speed=seg.speed,
            trim_enabled=config.TRIM_SILENCE,
            is_open=is_open,
            schedule_duration=timing_schedule_end(timings),
        )
        schedule_src = local_src * scale if scale > 1.0 else local_src
        # ``spoken_word_at`` holds the word that just finished when the clock
        # lands in a pause between two words (the fallback schedule leaves one
        # after clause punctuation), instead of falling back to the first word
        # of the sentence.
        tts_idx = spoken_word_at(timings, schedule_src)
        if tts_idx is None:  # before the first word starts
            tts_idx = 0

        if mapping is None:
            mapping = seg.word_mapping
        if mapping and (
            not isinstance(mapping, (list, tuple))
            or any(
                isinstance(item, bool)
                or not isinstance(item, int)
                or item < 0
                for item in mapping
            )
        ):
            mapping = None
        if mapping:
            mapped = [oi for oi, ti in enumerate(mapping) if ti == tts_idx]
            if mapped:
                if len(mapped) == 1:
                    return min(mapped[0], len(self.current_sentence_words) - 1)
                start = timings[tts_idx][1]
                end = timings[tts_idx][2]
                span = end - start
                if span > 0:
                    per = span / len(mapped)
                    sub = max(0, min(int((schedule_src - start) / per), len(mapped) - 1))
                    return min(mapped[sub], len(self.current_sentence_words) - 1)
                return min(mapped[-1], len(self.current_sentence_words) - 1)
            # No displayed token owns this spoken word on its own:
            # ``sanitize_text_for_tts`` splits hyphen-/dash-joined tokens
            # ("word-another", "past—it") into several spoken words and
            # only the first carries the token's mapping entry.  Indexing
            # the displayed list with the spoken index drifts one word
            # ahead per joined token, so stay on the owning token — the
            # same guard ``select_highlight_word`` applies on the legacy
            # path.
            return min(owner_word_index(mapping, tts_idx),
                       len(self.current_sentence_words) - 1)
        return min(tts_idx, len(self.current_sentence_words) - 1)

    def _update_highlight_from_sink(self):
        """Advance the visible sentence/word from the sink clock (spec-v3 §4.4)."""
        clock = self.sink_clock
        table = self.segment_table
        if clock is None or table is None:
            return
        # While a navigation/speed restart is pending, that path owns the
        # position; don't fight it with the (about to be torn down) clock.
        pending = self.pending_restart_task
        if pending is not None and not pending.done():
            return
        now = asyncio.get_event_loop().time()
        p_pos = clock.position(now)
        seg = table.find(p_pos)
        if seg is None or seg.generation != self.audio_generation:
            return
        if seg.is_silence or seg.pos is None:
            return
        segment_changed = getattr(self, '_sink_seg', None) is not seg
        if segment_changed:
            self.chapter_idx, self.paragraph_idx, self.sentence_idx = seg.pos
            self.ui_word_idx = 0
            self._load_segment_words(seg)
            self._sink_seg = seg
            # seg.word_mapping indexes the sanitized TTS tokens, but the
            # displayed sentence can tokenize differently (sanitize splits
            # hyphen-joined tokens, e.g. "state-of-the-art" -> 4 words).
            # Rebuild it for the displayed tokens exactly like the legacy
            # path does in ``_new_sentence_started``; without this the
            # highlight drifts ahead from the first split token on.
            try:
                self._sink_display_mapping = mapping_for_displayed_words(
                    self.current_sentence_words,
                    {"word_timings": seg.word_timings,
                     "word_mapping": seg.word_mapping},
                )
            except Exception:  # noqa: BLE001
                self._sink_display_mapping = None
        local_out = max(0.0, p_pos - seg.out_start)
        speed = seg.speed or 1.0
        local_src = seg.src_offset + local_out * speed
        at_end = (
            seg.out_duration > 0.0
            and not table.is_open(seg)
            and local_out >= seg.out_duration - 1e-9
        )
        idx = self._word_index_for_segment(seg, local_src, local_out,
                                           mapping=self._sink_display_mapping,
                                           at_end=at_end,
                                           is_open=table.is_open(seg))
        if idx is None:
            return
        if segment_changed:
            # A new row owns the highlight from its own first tick: this is a
            # fresh sentence or a resumed mid-sentence decode, and its mapped
            # index is the word that is actually audible now.
            self.ui_word_idx = idx
        elif at_end:
            # The produced clip is exhausted; holding the final word is a hard
            # requirement (spec-v3 §7.3).  The tick cap below may have been
            # unable to catch up if the segment closed at the very end, so the
            # final hold is allowed to complete the catch-up immediately.
            self.ui_word_idx = idx
        elif idx > self.ui_word_idx:
            # Smooth, monotonic catch-up to the closed-segment correction.
            self.ui_word_idx = min(
                idx, self.ui_word_idx + _MAX_WORD_STEPS_PER_UPDATE
            )
        # ``idx < self.ui_word_idx`` is held: the clock is monotonic, so a
        # backwards step can only come from a mapping change, never from
        # playback, and the highlight must not regress.

    def _update_highlight_legacy(self):
        """Legacy wall-clock highlight (``--legacy-audio`` path only)."""
        if (hasattr(self, 'current_sentence_words') and
            hasattr(self, 'current_sentence_duration') and
            hasattr(self, 'current_word_start_time') and
            self.current_sentence_words and
            self.current_sentence_duration > 0):

            elapsed = asyncio.get_event_loop().time() - self.current_word_start_time
            # Account for playback speed
            adjusted_elapsed = elapsed * self.playback_speed

            # Calculate which word should be highlighted
            total_words = len(self.current_sentence_words)
            if total_words > 0:
                # Selection lives in timing_calculator so it can be
                # tested without a running reader.
                current_word_idx = select_highlight_word(
                    word_timings=getattr(self, 'current_word_timings', None),
                    word_mapping=getattr(self, 'current_word_mapping', None),
                    elapsed=adjusted_elapsed,
                    total_words=total_words,
                    sentence_duration=self.current_sentence_duration,
                )

                # Update word index if it changed
                if current_word_idx != self.ui_word_idx:
                    self.ui_word_idx = current_word_idx

    async def _shutdown(self):
        self.running = False
        signal.signal(signal.SIGWINCH, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        
        # Cancel all tasks including the sink pipeline, pending restart and
        # pause toggle tasks (spec-v3 §5.4).  ``stop_and_clear_audio`` then
        # performs the full 10-step teardown (writer/sink/decoders + session dir).
        tasks_to_cancel = [
            self.smooth_scroll_task, self.ui_update_task, self.word_update_task,
            self.pending_restart_task, self.current_pause_toggle_task,
            self.voice_fetch_task,
        ]
        for task in tasks_to_cancel:
            if task and not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=1.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
        
        await audio.stop_and_clear_audio(self)
        self._save_extended_progress()
        logging.info("--- Application Shutting Down ---")
        # Disable mouse reporting and restore terminal (switch back to main buffer)
        sys.stdout.write('\033[?1049l\033[?1002l\033[?25h')
        sys.stdout.flush()

        if config.SHOW_ERRORS_ON_EXIT:
            try:
                log_dir = platformdirs.user_log_dir(appname="lue", appauthor=False)
                log_file = os.path.join(log_dir, "error.log")
                if os.path.exists(log_file):
                    with open(log_file, 'r') as f:
                        lines = f.readlines()
                    
                    start_indices = [i for i, line in enumerate(lines) if "--- Application Starting ---" in line]
                    last_start_index = start_indices[-1] if start_indices else 0
                    
                    session_lines = lines[last_start_index:]
                    error_lines = [line.strip() for line in session_lines if " - ERROR - " in line]
                    
                    if error_lines:
                        error_console = Console()
                        error_console.print("\n[bold red]Errors recorded during this session:[/bold red]")
                        for error in error_lines:
                            message = ' - '.join(error.split(' - ')[3:])
                            error_console.print(f"- {message}")
                    
                    # Clear the log file after displaying errors
                    os.remove(log_file)
            except FileNotFoundError:
                pass
            except Exception as e:
                pass

    def _handle_exit_signal(self, signum, frame):
        self._save_extended_progress()
        self.running = False
        if self.loop and self.loop.is_running(): self.loop.call_soon_threadsafe(self._post_command_sync, 'quit')



    async def run(self):
        self.loop = asyncio.get_running_loop()
        if self.sleep_initial_minutes:
            # ``--sleep`` armed at startup: paces the deadline from here so the
            # book loading / TTS init time is not part of the countdown.
            self.sleep.arm(self.sleep_initial_minutes, self._monotonic_now())
        self.loop.add_reader(sys.stdin.fileno(), input_handler.process_input, self)
        
        # Enable mouse reporting for drag events (button motion only)
        sys.stdout.write('\033[?1002h')  # Enable button motion events (drag only)
        sys.stdout.flush()
        
        signal.signal(signal.SIGWINCH, self._handle_resize)
        signal.signal(signal.SIGINT, self._handle_exit_signal)
        signal.signal(signal.SIGTERM, self._handle_exit_signal)
        
        if not self.chapters or not self.chapters[0]: return

        # Best-effort cleanup of stale per-generation temp dirs (§9.4).
        try:
            audio_sink.sweep_stale_sessions()
        except Exception:  # noqa: BLE001
            pass
        path = "persistent-sink" if config.USE_PERSISTENT_SINK else "legacy-per-file"
        logging.info("Audio pipeline active: %s", path)
            
        self.ui_update_task = asyncio.create_task(self._ui_update_loop())
        self.word_update_task = asyncio.create_task(self._word_update_loop())
        
        await audio.play_from_current_position(self)
        
        while self.running:
            # Sleep timer is polled here (at least twice a second via the 0.5s
            # command timeout) so expiry cannot be missed while no keys arrive.
            self._check_sleep_timer()

            # Check for spontaneous pipeline death (Bug 2)
            if (self.player_task and self.player_task.done()
                    and not self.playback_finished_event.is_set()):
                logging.warning(
                    "Player task died unexpectedly — forcing UI refresh"
                )
                self.playback_finished_event.set()
                self.command = "_resize"
                self.command_received_event.set()

            # Use short timeout to periodically check for pipeline death
            try:
                await asyncio.wait_for(
                    self.command_received_event.wait(), timeout=0.5
                )
            except asyncio.TimeoutError:
                # No command yet — loop back to re-check player state
                continue
            self.command_received_event.clear()

            if not self.pending_commands:
                continue
            cmd = self.pending_commands.pop(0)
            if self.pending_commands:
                self.command_received_event.set()

            if not cmd: continue

            if cmd == 'reload_theme':
                self._reload_theme()
                asyncio.create_task(ui.display_ui(self))
                continue

            if cmd == 'toggle_recent_menu':
                self.show_recent_menu = not self.show_recent_menu
                if self.show_recent_menu:
                    self.show_chapter_index = False
                    self.show_voice_menu = False
                    self.voice_menu_resume = False
                    self.recent_books_list = progress_manager.get_recent_books()
                    self.recent_menu_selection_idx = 0
                    # Pause TTS when menu opens
                    if not self.is_paused:
                        self.is_paused = True
                        self._save_extended_progress()
                        await audio.stop_and_clear_audio(self)
                # Force UI update
                asyncio.create_task(ui.display_ui(self))
                continue

            if cmd == 'toggle_chapter_index':
                if len(self.chapters) <= 1:
                    continue
                self.show_chapter_index = not self.show_chapter_index
                if self.show_chapter_index:
                    self.show_recent_menu = False
                    self.show_voice_menu = False
                    self.voice_menu_resume = False
                    self.chapter_index_selection_idx = self.chapter_idx
                    self._update_chapter_index_scroll()
                    if not self.is_paused:
                        self.is_paused = True
                        self._save_extended_progress()
                        await audio.stop_and_clear_audio(self)
                asyncio.create_task(ui.display_ui(self))
                continue

            if cmd == 'toggle_voice_menu':
                if self.show_voice_menu:
                    await self._close_voice_menu()
                else:
                    await self._open_voice_menu()
                continue

            if self.show_voice_menu:
                if cmd in ['scroll_page_up', 'scroll_page_down']:
                    step = self._voice_menu_page_size()
                    self._move_voice_selection(-step if cmd == 'scroll_page_up' else step)
                    asyncio.create_task(ui.display_ui(self))
                    continue
                if cmd in ['move_to_beginning']:
                    self._move_voice_selection(edge="start")
                    asyncio.create_task(ui.display_ui(self))
                    continue
                if cmd in ['move_to_end']:
                    self._move_voice_selection(edge="end")
                    asyncio.create_task(ui.display_ui(self))
                    continue
                if cmd in ['prev_sentence', 'prev_paragraph', 'prev_chapter',
                           'scroll_up', 'wheel_scroll_up']:
                    self._move_voice_selection(-1)
                    asyncio.create_task(ui.display_ui(self))
                    continue
                if cmd in ['next_sentence', 'next_paragraph', 'next_chapter',
                           'scroll_down', 'wheel_scroll_down']:
                    self._move_voice_selection(1)
                    asyncio.create_task(ui.display_ui(self))
                    continue
                if cmd == 'select_menu_item':
                    await self._apply_voice_selection()
                    continue
                if cmd == 'quit':
                    pass
                elif cmd == '_resize':
                    pass
                elif isinstance(cmd, tuple):
                    pass
                else:
                    continue

            if self.show_chapter_index:
                if cmd in ['prev_sentence', 'prev_paragraph', 'scroll_up', 'scroll_page_up', 'wheel_scroll_up', 'move_to_beginning']:
                    if self.chapter_index_selection_idx > 0:
                        self.chapter_index_selection_idx -= 1
                    else:
                        self.chapter_index_selection_idx = len(self.chapters) - 1
                    self._update_chapter_index_scroll()
                    asyncio.create_task(ui.display_ui(self))
                    continue
                elif cmd in ['next_sentence', 'next_paragraph', 'scroll_down', 'scroll_page_down', 'wheel_scroll_down', 'move_to_end']:
                    if self.chapter_index_selection_idx < len(self.chapters) - 1:
                        self.chapter_index_selection_idx += 1
                    else:
                        self.chapter_index_selection_idx = 0
                    self._update_chapter_index_scroll()
                    asyncio.create_task(ui.display_ui(self))
                    continue
                elif cmd in ['prev_chapter']:
                    if self.chapter_index_selection_idx > 0:
                        self.chapter_index_selection_idx -= 1
                    self._update_chapter_index_scroll()
                    asyncio.create_task(ui.display_ui(self))
                    continue
                elif cmd in ['next_chapter']:
                    if self.chapter_index_selection_idx < len(self.chapters) - 1:
                        self.chapter_index_selection_idx += 1
                    self._update_chapter_index_scroll()
                    asyncio.create_task(ui.display_ui(self))
                    continue
                elif cmd == 'select_menu_item':
                    if 0 <= self.chapter_index_selection_idx < len(self.chapters):
                        await self._jump_to_chapter(self.chapter_index_selection_idx)
                    continue
                elif cmd == 'toggle_chapter_index':
                    self.show_chapter_index = False
                    asyncio.create_task(ui.display_ui(self))
                    continue
                elif cmd == 'quit':
                    pass
                elif cmd == '_resize':
                    pass
                elif isinstance(cmd, tuple):
                    pass
                else:
                    continue

            if self.show_recent_menu:
                if cmd in ['prev_sentence', 'prev_paragraph', 'prev_chapter', 'scroll_up', 'scroll_page_up', 'wheel_scroll_up', 'move_to_beginning']:
                    if self.recent_books_list:
                        if self.recent_menu_selection_idx == 0:
                            self.recent_menu_selection_idx = len(self.recent_books_list) - 1
                        else:
                            self.recent_menu_selection_idx -= 1
                    asyncio.create_task(ui.display_ui(self))
                    continue
                elif cmd in ['next_sentence', 'next_paragraph', 'next_chapter', 'scroll_down', 'scroll_page_down', 'wheel_scroll_down', 'move_to_end']:
                    if self.recent_books_list:
                        if self.recent_menu_selection_idx == len(self.recent_books_list) - 1:
                            self.recent_menu_selection_idx = 0
                        else:
                            self.recent_menu_selection_idx += 1
                    asyncio.create_task(ui.display_ui(self))
                    continue
                elif cmd == 'select_menu_item':
                    if self.recent_books_list and 0 <= self.recent_menu_selection_idx < len(self.recent_books_list):
                        book_data = self.recent_books_list[self.recent_menu_selection_idx]
                        path = book_data['path']
                        await self._switch_book(path)
                    continue
                elif cmd == 'quit':
                     # Allow quit even if menu is open
                     pass
                elif cmd == '_resize':
                     # Allow resize to fall through to the main resize handler
                     pass
                else:
                    # Ignore other commands while menu is open
                    continue
            
            if isinstance(cmd, tuple):
                command_name, data = cmd
                if command_name == '_update_highlight':
                    if not self.is_paused: self.chapter_idx, self.paragraph_idx, self.sentence_idx = data
                elif command_name == '_new_sentence_started':
                    c, p, s, duration, timing_data = data
                    
                    # Update sentence position
                    self.chapter_idx, self.paragraph_idx, self.sentence_idx = c, p, s
                    
                    # Reset word index for the new sentence
                    self.ui_word_idx = 0
                    
                    # Set up timing information for the word_update_loop
                    if isinstance(timing_data, dict):
                        timing_info = timing_data
                    else: # Handle old format
                        timing_info = {"word_timings": timing_data, "speech_duration": duration, "total_duration": duration}

                    sentences = content_parser.split_into_sentences(self.chapters[c][p])
                    current_text = sentences[s]
                    # One entry per speakable token, from the same helper the
                    # sink path and the renderer use (see
                    # ``content_parser.sentence_words``).
                    self.current_sentence_words = content_parser.sentence_words(current_text)
                    self.current_sentence_duration = timing_info.get("speech_duration") or duration
                    self.current_word_start_time = asyncio.get_event_loop().time()
                    
                    word_timings = timing_info.get("word_timings", [])
                    if word_timings:
                        self.current_word_timings = word_timings
                        # word_mapping in timing_info indexes the *spoken*
                        # token list (sanitize_text_for_tts splits hyphen- and
                        # dash-joined tokens); rebuild it for the tokens this
                        # sentence is displayed with, which is what
                        # current_sentence_words and ui_word_idx count.
                        self.current_word_mapping = mapping_for_displayed_words(
                            self.current_sentence_words, timing_info
                        )
                    else:
                        self.current_word_timings = None
                        self.current_word_mapping = None
                    # Provenance of the schedule, used by
                    # ``effective_word_highlight_mode`` to keep an estimated
                    # fallback at sentence level when the opt-in is unset.
                    self.current_sentence_timings_source = timing_info.get(
                        "timings_source"
                    )
                elif command_name == 'click_jump':
                    if clicked_position := self._find_sentence_at_click(*data):
                        self.first_sentence_jump = False
                        self.chapter_idx, self.paragraph_idx, self.sentence_idx = clicked_position
                        self.ui_chapter_idx, self.ui_paragraph_idx, self.ui_sentence_idx = clicked_position
                        self.auto_scroll_enabled = False
                        self._save_extended_progress(sync_audio_position=True)
                        self.pending_restart_task = asyncio.create_task(self._restart_audio_after_navigation())
                elif command_name == 'voice_click':
                    await self._handle_voice_click(*data)
                elif command_name == 'chapter_click':
                    x, y = data
                    panel_x = self.chapter_index_panel_x
                    panel_y = self.chapter_index_panel_y
                    panel_w = self.chapter_index_panel_width
                    panel_h = self.chapter_index_panel_height
                    # Mouse coords are 1-based, panel_x/panel_y are 0-based
                    if panel_x + 1 <= x <= panel_x + panel_w and panel_y + 1 <= y <= panel_y + panel_h:
                        row = y - panel_y - 3  # 1-based to 0-based, minus border + padding
                        if row >= 0:
                            chapter_idx = self.chapter_index_scroll_offset + row
                            if 0 <= chapter_idx < len(self.chapters):
                                await self._jump_to_chapter(chapter_idx)
                continue
            
            if cmd == 'quit': break

            if cmd == 'finish':
                # The event means *bytes played* (spec-v3 §5.5): the supervisor
                # sets it only after the sink exits.  Bound the wait so a wedged
                # sink can never hang the UI (the writer already enforces
                # SINK_EOF_TIMEOUT_S and kills a stalled sink).
                if self.player_task and not self.player_task.done():
                    try:
                        await asyncio.wait_for(
                            self.playback_finished_event.wait(),
                            timeout=config.SINK_EOF_TIMEOUT_S + 2.0,
                        )
                    except asyncio.TimeoutError:
                        logging.warning("Timed out waiting for the audio sink to finish")
                await self.audio_queue.join()
                break

            elif cmd == '_resize':
                self.resize_scheduled = False
                if self.speed_reading_enabled:
                    self._layout_needs_update = True
                    asyncio.create_task(ui.display_ui(self))
                    continue
                if self.smooth_scroll_task and not self.smooth_scroll_task.done():
                    self.smooth_scroll_task.cancel()
                
                # Store the current scroll offset percentage before resize
                _, height = ui.get_terminal_size()
                available_height = max(1, height - 4)
                max_scroll = max(0, len(self.document_lines) - available_height)
                old_scroll_percentage = self.scroll_offset / max_scroll if max_scroll > 0 else 0
                
                # Update the document layout for the new window size
                ui.update_document_layout(self)
                
                # If we're not in auto-scroll mode and have a resize anchor, use it
                if not self.auto_scroll_enabled and self.resize_anchor:
                    anchor_pos, fraction_in_view = self.resize_anchor
                    if anchor_pos in self.position_to_line:
                        target_line = self.position_to_line[anchor_pos]
                        _, new_height = ui.get_terminal_size()
                        new_available_height = max(1, new_height - 4)
                        new_max_scroll = max(0, len(self.document_lines) - new_available_height)
                        new_scroll = target_line - int(round(fraction_in_view * new_available_height))
                        self.scroll_offset = max(0, target_line - available_height // 2)
                        self.target_scroll_offset = self.scroll_offset
                    else:
                        # Fallback to percentage-based scrolling if anchor is not found
                        _, new_height = ui.get_terminal_size()
                        new_available_height = max(1, new_height - 4)
                        new_max_scroll = max(0, len(self.document_lines) - new_available_height)
                        self.scroll_offset = old_scroll_percentage * new_max_scroll
                        self.target_scroll_offset = self.scroll_offset
                else:
                    # Fallback to percentage-based scrolling
                    _, new_height = ui.get_terminal_size()
                    new_available_height = max(1, new_height - 4)
                    new_max_scroll = max(0, len(self.document_lines) - new_available_height)
                    self.scroll_offset = old_scroll_percentage * new_max_scroll
                    self.target_scroll_offset = self.scroll_offset
                
                # Clear the resize anchor after using it
                self.resize_anchor = None
                
                # Save the new state
                self._save_extended_progress()
            elif cmd == 'pause':
                if not self.tts_model: continue
                self._set_paused(not self.is_paused)
            elif cmd == 'sleep_timer_cycle':
                self._sleep_cycle()
                asyncio.create_task(ui.display_ui(self))
            elif cmd == 'sleep_timer_more':
                self._sleep_adjust(self.sleep.step)
                asyncio.create_task(ui.display_ui(self))
            elif cmd == 'sleep_timer_less':
                self._sleep_adjust(-self.sleep.step)
                asyncio.create_task(ui.display_ui(self))
            elif cmd == 'sleep_timer_cancel':
                self._sleep_cancel()
                asyncio.create_task(ui.display_ui(self))
            elif cmd in ['scroll_page_up', 'scroll_page_down']:
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._handle_page_scroll_smooth(-1 if 'up' in cmd else 1)
                else:
                    self._handle_page_scroll_immediate(-1 if 'up' in cmd else 1)
            elif cmd in ['scroll_up', 'wheel_scroll_up']:
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._handle_scroll_up_smooth()
                else:
                    self._handle_scroll_up_immediate()
            elif cmd in ['scroll_down', 'wheel_scroll_down']:
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._handle_scroll_down_smooth()
                else:
                    self._handle_scroll_down_immediate()
            elif cmd == 'toggle_auto_scroll':
                self.auto_scroll_enabled = not self.auto_scroll_enabled
                if self.auto_scroll_enabled:
                    if self.smooth_scroll_task and not self.smooth_scroll_task.done():
                        self.smooth_scroll_task.cancel()
                    self._scroll_to_position_immediate(self.chapter_idx, self.paragraph_idx, self.sentence_idx)
                self._save_extended_progress()
            elif cmd == 'cycle_ui_complexity':
                # Cycle through UI modes: 0=minimal, 1=medium, 2=full, 3=speed reading
                config.UI_MODE = (config.UI_MODE + 1) % 4
                self.speed_reading_enabled = (config.UI_MODE == 3)
                if not self.speed_reading_enabled:
                    if self._layout_needs_update:
                        self._layout_needs_update = False
                    ui.update_document_layout(self)
                else:
                    self._layout_needs_update = True
                self._save_extended_progress()
                asyncio.create_task(ui.display_ui(self))
            elif cmd == 'move_to_top_visible':
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._handle_move_to_top_smooth()
                else:
                    self._handle_move_to_top_immediate()
                self.pending_restart_task = asyncio.create_task(self._restart_audio_after_navigation())
            elif cmd == 'move_to_beginning':
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._handle_move_to_beginning_smooth()
                else:
                    self._handle_move_to_beginning_immediate()
            elif cmd == 'move_to_end':
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._handle_move_to_end_smooth()
                else:
                    self._handle_move_to_end_immediate()
            elif cmd == 'copy_selection':
                self._handle_copy_selection()
            elif cmd == 'increase_speed':
                if self._increase_speed():
                    # Force immediate UI update to show new speed
                    asyncio.create_task(ui.display_ui(self))
                    # Restart audio with new speed if currently playing
                    if not self.is_paused and self.tts_model:
                        self.pending_restart_task = asyncio.create_task(self._restart_audio_after_navigation())
            elif cmd == 'decrease_speed':
                if self._decrease_speed():
                    # Force immediate UI update to show new speed
                    asyncio.create_task(ui.display_ui(self))
                    # Restart audio with new speed if currently playing
                    if not self.is_paused and self.tts_model:
                        self.pending_restart_task = asyncio.create_task(self._restart_audio_after_navigation())
            elif cmd == 'toggle_sentence_highlight':
                config.SENTENCE_HIGHLIGHTING_ENABLED = not config.SENTENCE_HIGHLIGHTING_ENABLED
                # Force immediate UI update
                asyncio.create_task(ui.display_ui(self))
            elif cmd == 'toggle_word_highlight':
                # Cycle through word highlighting modes: 0=off, 1=normal,
                # 2=standout.  Word highlighting (including the estimated
                # schedule) is live by default; only an explicit
                # LUE_ESTIMATED_WORD_HIGHLIGHT=0 keeps the live mode at 0.
                self._cycle_word_highlight_mode()
                # Force immediate UI update
                asyncio.create_task(ui.display_ui(self))
            elif 'next' in cmd or 'prev' in cmd:
                mode = cmd.split('_')[1] if '_' in cmd else ''
                if mode == 'chapter' and len(self.chapters) <= 1:
                    continue
                if config.SMOOTH_SCROLLING_ENABLED:
                    self._handle_navigation_smooth(cmd)
                else:
                    self._handle_navigation_immediate(cmd)
                self.pending_restart_task = asyncio.create_task(self._restart_audio_after_navigation())
                        
        await self._shutdown()
