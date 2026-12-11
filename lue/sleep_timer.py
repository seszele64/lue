"""Sleep timer state for the Lue reader.

Pure value object with no ``lue`` imports so it can be unit-tested (and read by
:mod:`lue.config` while parsing the environment) without dragging in the reader,
the UI or the TTS stack.

The timer is deliberately passive: it only stores a deadline.  The reader polls
it from its command loop (``Lue._check_sleep_timer``) instead of owning a
long-lived asyncio task, so a timer can never outlive the run loop and the
countdown stays in step with the rest of the UI state.

Semantics: "expired" means *pause playback*, never "quit" or "rewind".  The
listener wakes up on the sentence they fell asleep on instead of chapters
later.
"""

from __future__ import annotations

import math
import re

#: Presets offered by the cycle hotkey, in minutes.
DEFAULT_PRESETS = (15, 30, 45, 60, 90)

#: Granularity of the ``[`` / ``]`` adjustments, in minutes.
DEFAULT_STEP = 5

#: Bounds for a manually adjusted timer, in minutes.
MIN = 5
MAX = 480

#: ``45``, ``45m``, ``1h``, ``1h30m`` -- hours first, then minutes.
_MINUTES_RE = re.compile(r"^(?:(?P<hours>\d+)h)?(?:(?P<minutes>\d+)m?)?$")


def parse_minutes(value):
    """Parse a human duration into whole minutes.

    Accepts ``"45"``, ``"45m"``, ``"1h"``, ``"1h30m"`` and ``"0"`` (off), or an
    int/float number of minutes.  Returns ``None`` for anything invalid
    (including ``"abc"``, ``"-5"``, ``""`` and booleans).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        minutes = int(value)
        return minutes if minutes >= 0 else None
    if not isinstance(value, str):
        return None

    text = value.strip().lower().replace(" ", "")
    if not text:
        return None
    match = _MINUTES_RE.match(text)
    if match is None:
        return None
    hours_part = match.group("hours")
    minutes_part = match.group("minutes")
    if hours_part is None and minutes_part is None:
        return None
    try:
        # ``int()`` raises on very long digit strings (Python 3.11+ limits
        # int<->str conversion to 4300 digits), so a 5000-digit ``--sleep``
        # value must read as "invalid", not as a traceback.
        return int(hours_part or 0) * 60 + int(minutes_part or 0)
    except (TypeError, ValueError, OverflowError):
        return None


def parse_preset_list(value):
    """Parse ``"10,20,30"`` (or an iterable of values) into sorted minutes.

    Returns ``None`` when nothing usable was supplied, so callers can fall back
    to the built-in presets instead of arming a zero/negative timer.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        raw_items = [item for item in re.split(r"[,\s]+", value.strip()) if item]
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_items = list(value)
    else:
        return None
    if not raw_items:
        return None

    presets = []
    for item in raw_items:
        minutes = parse_minutes(item)
        if minutes is None or minutes <= 0:
            return None
        presets.append(minutes)
    return sorted(set(presets))


def format_seconds(total_seconds):
    """Format a duration as ``M:SS``, or ``H:MM:SS`` past the first hour."""
    if total_seconds is None or isinstance(total_seconds, bool):
        total = 0
    else:
        try:
            total = int(total_seconds)
        except (TypeError, ValueError):
            total = 0
    if total < 0:
        total = 0

    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


class SleepTimer:
    """Deadline-based sleep timer.

    ``revision`` is bumped by every state *mutation* (arm/cancel) so the UI can
    tell "the timer changed" from "the clock ticked"; ``key`` folds both into a
    hashable pair for the render dirty-check.
    """

    def __init__(self, presets=None, step=DEFAULT_STEP, min_minutes=MIN,
                 max_minutes=MAX):
        parsed_presets = parse_preset_list(presets) if presets is not None else None
        self.presets = parsed_presets or list(DEFAULT_PRESETS)
        self.step = max(1, int(step))
        self.min = max(1, int(min_minutes))
        self.max = max(self.min, int(max_minutes))
        self.deadline = None
        self.minutes = 0
        self.revision = 0

    # ── queries ────────────────────────────────────────────────────────────

    def armed(self):
        """True while a deadline is set."""
        return self.deadline is not None

    def remaining(self, now):
        """Seconds left before the deadline (``0.0`` when unarmed)."""
        if self.deadline is None:
            return 0.0
        return max(0.0, float(self.deadline) - float(now))

    def expired(self, now):
        """True once the deadline has passed."""
        return self.deadline is not None and float(now) >= self.deadline

    def key(self, now, ticking=True):
        """Return a cheap ``(seconds, revision)`` pair for UI dirty-checks.

        ``ticking=False`` pins the seconds component to zero so callers that
        only care about armed/off transitions do not force a repaint every
        second.
        """
        if self.deadline is None:
            return (0, self.revision)
        seconds = int(math.ceil(self.remaining(now))) if ticking else 0
        return (max(0, seconds), self.revision)

    # ── mutations ──────────────────────────────────────────────────────────

    def arm(self, minutes, now):
        """Arm the timer for *minutes*; ``0`` or less cancels it.

        Valid values are clamped into ``1..max``.  Returns the armed minutes
        (``0`` when the timer ended up off).
        """
        if minutes is None or isinstance(minutes, bool):
            return self.cancel()
        try:
            minutes = int(minutes)
        except (TypeError, ValueError):
            return self.cancel()
        if minutes <= 0:
            return self.cancel()

        minutes = min(max(minutes, 1), self.max)
        self.minutes = minutes
        self.deadline = float(now) + minutes * 60
        self.revision += 1
        return minutes

    def cancel(self):
        """Clear the deadline (no-op when already off).  Always returns ``0``."""
        if self.deadline is None and not self.minutes:
            return 0
        self.deadline = None
        self.minutes = 0
        self.revision += 1
        return 0

    def adjust(self, delta, now):
        """Shift the configured duration by *delta* minutes.

        Adjusting below ``min`` switches the timer off (rather than arm a
        too-short timer the user cannot react to).  Returns the new duration in
        minutes, ``0`` when off.
        """
        base = self.minutes if self.deadline is not None else 0
        target = base + int(delta)
        if target < self.min:
            return self.cancel()
        return self.arm(target, now)

    def cycle(self, now):
        """Advance to the next preset above the time left, else switch off.

        Remaining time is rounded *up* to whole minutes so an armed 15-minute
        preset cycles to 30 instead of re-arming 15 for the first minute.
        """
        if self.deadline is None:
            current = 0
        else:
            current = int(math.ceil(self.remaining(now) / 60.0))
        for preset in self.presets:
            if preset > current:
                return self.arm(preset, now)
        return self.cancel()
