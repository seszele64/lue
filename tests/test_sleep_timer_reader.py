"""Reader-side regression tests for the sleep timer.

Two integration seams are covered here without building a real ``Lue`` (no
book file, no TTS, no audio):

  - the progress-bar hitbox in the panel title, which has to stay aligned with
    the countdown chip that ``display_ui`` draws while a timer is armed;
  - the expiry poll, which must not spawn a redundant pause task when the
    listener already paused by hand.
"""

from __future__ import annotations

import asyncio
import re

from rich.panel import Panel
from rich.text import Text

from lue import ui
from lue.reader import Lue
from lue.sleep_timer import SleepTimer
from lue.theme import get_console
from lue.ui import COLORS


# ── helpers ────────────────────────────────────────────────────────────────

class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class StubReader:
    """Minimal surface: only what the two methods under test touch."""

    book_title = "Some Book Title"

    def __init__(self, paused: bool = False, clock: Clock | None = None) -> None:
        self.is_paused = paused
        self.sleep = SleepTimer()
        self.clock = clock or Clock()
        self.toasts: list[str] = []
        self.pause_calls: list[bool] = []

    # bounds of the real methods, borrowed
    _check_sleep_timer = Lue._check_sleep_timer
    _title_progress_geometry = Lue._title_progress_geometry
    _is_click_on_progress_bar = Lue._is_click_on_progress_bar

    progress_percent = 42.0

    def _calculate_ui_progress_percentage(self) -> float:
        return self.progress_percent

    def _monotonic_now(self) -> float:
        return self.clock()

    def _sleep_ui_snapshot(self):
        now = self._monotonic_now()
        seconds, revision = self.sleep.key(now)
        label = None
        if self.sleep.armed():
            from lue.sleep_timer import format_seconds

            label = format_seconds(seconds)
        return ((revision, seconds, 0, ""), label, (0, ""))

    def _sleep_set_toast(self, text: str) -> None:
        self.toasts.append(text)

    def _set_paused(self, value: bool) -> None:
        self.pause_calls.append(bool(value))
        self.is_paused = bool(value)


def _rendered_bar_x(system_width: int, title: str, label: str | None,
                    progress_percent: float = 42.0) -> int:
    """Render the mode-2 title row for real and return the bar's cell column."""
    progress_bar_width = 10
    filled = int((progress_percent / 100) * progress_bar_width)
    bar = (ui.ICONS.PROGRESS_FILLED * filled
           + ui.ICONS.PROGRESS_EMPTY * (progress_bar_width - filled))
    percentage_text = f"{int(progress_percent)}% {bar}"

    sleep_chip, sleep_cells = ui._sleep_title_chip(label)
    chip_space = sleep_cells + 1 if sleep_cells else 0

    available_width = system_width - len(percentage_text) - 6 - chip_space
    if len(title) > available_width:
        title_text = f"{title[:available_width - 3]}..."
    else:
        title_text = title

    used_space = len(title_text) + len(percentage_text) + 2 + chip_space
    remaining_space = system_width - used_space - 6
    connecting_line = ui.ICONS.LINE_SEPARATOR_SHORT * max(0, remaining_space)

    if sleep_chip:
        progress_text = f"{title_text} {connecting_line} {sleep_chip} {percentage_text}"
    else:
        progress_text = f"{title_text} {connecting_line} {percentage_text}"

    console = get_console(width=system_width, height=12, force_terminal=True)
    panel = Panel(
        Text("body"),
        title=f"[{COLORS.PANEL_TITLE}]{progress_text}[/{COLORS.PANEL_TITLE}]",
        subtitle="",
        border_style=COLORS.PANEL_BORDER,
        padding=(1, 4),
        title_align="center",
        width=system_width,
        expand=False,
    )
    with console.capture() as capture:
        console.print(panel, end="", overflow="crop")
    plain = re.sub(r"\x1b\[[0-9;]*m", "", capture.get().split("\n")[0])
    return plain.find(bar)


# ── M1: hitbox follows the sleep chip ──────────────────────────────────────

class TestProgressBarHitbox:
    def test_matches_rendered_bar_when_timer_off(self):
        reader = StubReader()
        start, width = reader._title_progress_geometry(80, 42.0)
        assert start == _rendered_bar_x(80, reader.book_title, None)
        assert width == 10

    def test_matches_rendered_bar_when_timer_armed(self):
        """The countdown chip pushes/reflows the title, not the bar."""
        reader = StubReader()
        reader.sleep.arm(15, reader.clock())
        label = reader._sleep_ui_snapshot()[1]
        assert label is not None

        start, width = reader._title_progress_geometry(80, 42.0)
        assert start == _rendered_bar_x(80, reader.book_title, label)
        assert width == 10

    def test_chip_is_accounted_for_near_the_truncation_limit(self):
        """A title that only just fits without a chip still shifts the bar.

        At this length the un-chipped layout still has a connecting line, but
        the chip eats it entirely and pushes the bar one column right.  Ignoring
        the chip (the pre-fix behaviour) puts the hitbox one cell off the glyph.
        """
        reader = StubReader()
        width = 80
        percentage_text = len("42% ") + 10
        # Title long enough that the un-chipped connecting line is shorter than
        # the chip (8 cells) but still non-empty: 51 chars at width 80.
        reader.book_title = "x" * (width - percentage_text - 15)
        assert len(reader.book_title) == 51

        off_start, _ = reader._title_progress_geometry(width, 42.0)
        assert off_start == _rendered_bar_x(width, reader.book_title, None)

        reader.sleep.arm(15, reader.clock())
        label = reader._sleep_ui_snapshot()[1]
        assert label is not None
        armed_start, _ = reader._title_progress_geometry(width, 42.0)

        # The chipped layout renders the bar one cell further right, and the
        # hitbox has to follow it exactly.
        assert armed_start == _rendered_bar_x(width, reader.book_title, label)
        assert armed_start == off_start + 1

    def test_click_outside_chip_adjusted_bar_does_not_jump(self, monkeypatch):
        reader = StubReader()
        reader.sleep.arm(15, reader.clock())
        monkeypatch.setattr(ui, "get_terminal_size", lambda: (80, 24))
        start, length = reader._title_progress_geometry(80, 42.0)
        # A hit inside the bar's row and right of it must not be a hit.
        assert not reader._is_click_on_progress_bar(start + length + 1, 1)
        assert reader._is_click_on_progress_bar(start, 1)


# ── W2: expiry while already paused ────────────────────────────────────────

class TestCheckSleepTimer:
    def _run(self, monkeypatch, reader):
        """Run the poll inside a loop, with the repaint stubbed out."""
        seen = []

        async def fake_display(_reader):
            seen.append(_reader)

        monkeypatch.setattr(ui, "display_ui", fake_display)

        async def go():
            result = reader._check_sleep_timer()
            await asyncio.sleep(0)
            return result

        return asyncio.run(go()), seen

    def test_pauses_and_toasts_when_playing(self, monkeypatch):
        reader = StubReader(paused=False)
        reader.sleep.arm(5, reader.clock())
        reader.clock.now += 5 * 60 + 1

        result, seen = self._run(monkeypatch, reader)

        assert result is True
        assert reader.pause_calls == [True]
        assert reader.toasts == ["Sleep timer elapsed: paused"]
        assert reader.sleep.armed() is False
        assert seen == [reader]

    def test_does_not_repause_when_already_paused(self, monkeypatch):
        reader = StubReader(paused=True)
        reader.sleep.arm(5, reader.clock())
        reader.clock.now += 5 * 60 + 1

        result, seen = self._run(monkeypatch, reader)

        assert result is True
        # No second pause task, and no "paused" claim in the toast.
        assert reader.pause_calls == []
        assert reader.toasts == ["Sleep timer elapsed"]
        assert reader.is_paused is True
        assert reader.sleep.armed() is False
        # One repaint either way, so the toast is visible.
        assert seen == [reader]

    def test_no_op_while_unarmed_or_not_yet_expired(self, monkeypatch):
        reader = StubReader(paused=False)
        assert self._run(monkeypatch, reader)[0] is False

        reader.sleep.arm(5, reader.clock())
        reader.clock.now += 60
        assert self._run(monkeypatch, reader)[0] is False
        assert reader.pause_calls == []
        assert reader.toasts == []
