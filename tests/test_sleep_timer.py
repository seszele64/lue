"""Unit tests for the sleep-timer value object (:mod:`lue.sleep_timer`).

Pure unit tests: no reader instance, no config, no TTS.  ``SleepTimer`` takes
``now`` as an explicit argument on every call, so the "clock" here is a plain
float we control -- there is nothing to monkeypatch and no real sleeping.

The contract worth guarding, in order of how badly it hurts when broken:

  - ``parse_minutes`` must not turn junk into a live timer (``"abc"`` ->
    ``None``, not ``0``; booleans are *not* integers).
  - ``arm(0)`` means "off" -- the reader calls it from the cycle hotkey and
    from ``--sleep 0``, so it must cancel rather than arm a zero deadline that
    expires on the next poll.
  - ``key()`` must stay constant inside a one-second bucket, otherwise the
    renderer repaints the countdown on every frame of the command loop.
"""

from __future__ import annotations

import math

import pytest

from lue.sleep_timer import (
    DEFAULT_PRESETS,
    MAX,
    MIN,
    SleepTimer,
    format_seconds,
    parse_minutes,
    parse_preset_list,
)


# ── helpers ────────────────────────────────────────────────────────────────

class FakeClock:
    """A monotonic clock we advance by hand (seconds, floats allowed)."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def timer() -> SleepTimer:
    """A default timer over the caller's fake clock (5-minute step, 15..90)."""
    return SleepTimer()


# ── parse_minutes ──────────────────────────────────────────────────────────

class TestParseMinutes:
    @pytest.mark.parametrize("value,expected", [
        ("45", 45),
        ("45m", 45),
        ("1h", 60),
        ("1h30m", 90),
        ("0", 0),
        ("0m", 0),
        ("90", 90),
        ("2h", 120),
        # Integers and floats are minutes; floats truncate toward zero.
        (45, 45),
        (0, 0),
        (90, 90),
        (1.9, 1),
        (45.0, 45),
        # Whitespace and case are tolerated.
        (" 45 ", 45),
        (" 1H30M ", 90),
        ("1h 30m", 90),
    ])
    def test_accepts_documented_forms(self, value, expected):
        assert parse_minutes(value) == expected

    @pytest.mark.parametrize("value", [
        "",
        "   ",
        "abc",
        "-5",
        "-5m",
        "m",
        "h",
        "45x",
        "1.5h",
        "1h30m15",
        True,
        False,
        None,
        -5,
        math.inf,
        math.nan,
        object(),
        [],
    ])
    def test_rejects_junk(self, value):
        """Junk must be ``None``, never ``0``: 0 would mean "timer off"."""
        assert parse_minutes(value) is None

    @pytest.mark.parametrize("value", [-0.5, -0.9, 0.5, 0.9])
    def test_small_fractions_truncate_toward_zero(self, value):
        """``int()`` runs before the sign check, so -0.5 becomes off, not error."""
        assert parse_minutes(value) == 0

    def test_hours_without_minutes_suffix_is_accepted_leniently(self):
        """Documented deviation: ``"1h30"`` parses as 90, not an error.

        ``_MINUTES_RE`` makes the ``m`` optional, so a bare number after an
        ``h`` is read as minutes.  The implementation is deliberately lenient
        here (``1h30`` is unambiguous); tighten the regex if strict unit
        syntax becomes a requirement.
        """
        assert parse_minutes("1h30") == 90

    @pytest.mark.parametrize("value", [
        "9" * 5000 + "h",
        "9" * 5000,
        "9" * 5000 + "m",
        "1h" + "9" * 5000 + "m",
    ])
    def test_absurdly_long_digit_strings_are_rejected_not_raised(self, value):
        """``--sleep``/``LUE_SLEEP_PRESETS`` are user input: never a traceback.

        CPython 3.11+ caps ``int()`` at 4300 digits, so these used to raise
        ``ValueError`` out of the config/CLI parsing path.
        """
        assert parse_minutes(value) is None

    def test_huge_preset_item_is_rejected(self):
        """A presets list with one absurd entry falls back to defaults."""
        assert parse_preset_list("15," + "9" * 5000) is None


# ── format_seconds ─────────────────────────────────────────────────────────

class TestFormatSeconds:
    @pytest.mark.parametrize("seconds,expected", [
        (0, "0:00"),
        (1, "0:01"),
        (9, "0:09"),
        (59, "0:59"),
        (60, "1:00"),
        (61, "1:01"),
        (754, "12:34"),
        (3599, "59:59"),
        (3600, "1:00:00"),
        (3601, "1:00:01"),
        (3661, "1:01:01"),
        (7199, "1:59:59"),
        (36000, "10:00:00"),
    ])
    def test_formats_minutes_or_hours(self, seconds, expected):
        assert format_seconds(seconds) == expected

    @pytest.mark.parametrize("value", [-1, -3600, None, True, False, "abc", ""])
    def test_degrades_to_zero_rather_than_crashing(self, value):
        """Display code calls this every poll; it must never raise."""
        assert format_seconds(value) == "0:00"

    def test_truncates_fractional_seconds(self):
        assert format_seconds(59.9) == "0:59"
        assert format_seconds(60.9) == "1:00"


# ── parse_preset_list ──────────────────────────────────────────────────────

class TestParsePresetList:
    def test_comma_separated_string(self):
        assert parse_preset_list("10,20,30") == [10, 20, 30]

    @pytest.mark.parametrize("value,expected", [
        ("10 20 30", [10, 20, 30]),
        ("10, 20, 30", [10, 20, 30]),
        ("30,10,20", [10, 20, 30]),          # sorted
        ("10,10,20", [10, 20]),              # de-duplicated
        ("15m,1h", [15, 60]),
        ([30, 10, 10], [10, 30]),
        ((20,), [20]),
        ("45", [45]),
    ])
    def test_normalises_order_and_duplicates(self, value, expected):
        assert parse_preset_list(value) == expected

    @pytest.mark.parametrize("value", [
        None,
        True,
        False,
        "",
        "   ",
        "abc",
        "10,abc,30",
        "10,-5",
        "0,10",          # a zero preset would arm an already-expired timer
        "10,0",
        object(),
        45,
    ])
    def test_invalid_returns_none(self, value):
        """``None`` means "fall back to DEFAULT_PRESETS", never "no presets"."""
        assert parse_preset_list(value) is None

    def test_duration_forms_are_accepted(self):
        """Presets go through ``parse_minutes``, so ``1h30`` is 90 (lenient)."""
        assert parse_preset_list("15m,1h,1h30") == [15, 60, 90]


# ── construction ───────────────────────────────────────────────────────────

class TestConstruction:
    def test_defaults(self):
        timer = SleepTimer()
        assert timer.presets == list(DEFAULT_PRESETS)
        assert timer.step == 5
        assert timer.min == MIN
        assert timer.max == MAX
        assert timer.armed() is False
        assert timer.minutes == 0
        assert timer.deadline is None
        assert timer.revision == 0

    def test_uses_custom_presets(self):
        assert SleepTimer(presets="10,20").presets == [10, 20]

    @pytest.mark.parametrize("presets", [None, "", "bad", "0,10"])
    def test_falls_back_to_default_presets(self, presets):
        assert SleepTimer(presets=presets).presets == list(DEFAULT_PRESETS)

    def test_clamps_step_and_bounds(self):
        assert SleepTimer(step=0).step == 1
        assert SleepTimer(step=-5).step == 1
        assert SleepTimer(min_minutes=0).min == 1
        assert SleepTimer(min_minutes=-3).min == 1
        # max below min collapses to min instead of making an empty range.
        timer = SleepTimer(min_minutes=30, max_minutes=10)
        assert (timer.min, timer.max) == (30, 30)


# ── arm / cancel ───────────────────────────────────────────────────────────

class TestArmAndCancel:
    def test_arm_sets_deadline_and_minutes(self, timer, clock):
        assert timer.arm(15, clock.now) == 15
        assert timer.armed() is True
        assert timer.minutes == 15
        assert timer.deadline == clock.now + 15 * 60
        assert timer.remaining(clock.now) == 15 * 60

    def test_arm_zero_cancels(self, timer, clock):
        timer.arm(15, clock.now)
        assert timer.arm(0, clock.now) == 0
        assert timer.armed() is False
        assert timer.deadline is None
        assert timer.minutes == 0

    @pytest.mark.parametrize("minutes", [-1, -60, 0, "0"])
    def test_arm_non_positive_cancels(self, timer, clock, minutes):
        timer.arm(15, clock.now)
        assert timer.arm(minutes, clock.now) == 0
        assert timer.armed() is False

    def test_arm_clamps_to_max(self, timer, clock):
        assert timer.arm(9999, clock.now) == timer.max
        assert timer.minutes == timer.max
        assert timer.deadline == clock.now + timer.max * 60

    @pytest.mark.parametrize("value", [None, True, False, "abc", object()])
    def test_arm_invalid_cancels(self, timer, clock, value):
        timer.arm(30, clock.now)
        assert timer.arm(value, clock.now) == 0
        assert timer.armed() is False

    def test_arm_bumps_revision(self, timer, clock):
        before = timer.revision
        timer.arm(15, clock.now)
        assert timer.revision == before + 1

    def test_rearm_extends_from_now_not_from_old_deadline(self, timer, clock):
        timer.arm(15, clock.now)
        clock.advance(600)
        timer.arm(30, clock.now)
        assert timer.deadline == clock.now + 30 * 60

    def test_cancel_clears_and_bumps(self, timer, clock):
        timer.arm(15, clock.now)
        revision = timer.revision
        assert timer.cancel() == 0
        assert timer.armed() is False
        assert timer.deadline is None
        assert timer.revision == revision + 1

    def test_cancel_when_already_off_is_a_no_op(self, timer):
        revision = timer.revision
        assert timer.cancel() == 0
        assert timer.revision == revision
        # Idempotent: a second cancel still does not bump.
        timer.cancel()
        assert timer.revision == revision

    def test_cancel_after_expiry_is_still_a_mutation(self, timer, clock):
        timer.arm(5, clock.now)
        clock.advance(5 * 60 + 1)
        assert timer.expired(clock.now) is True
        timer.cancel()
        assert timer.armed() is False


# ── queries: remaining / expired ───────────────────────────────────────────

class TestExpiry:
    def test_unarmed_is_never_expired(self, timer, clock):
        assert timer.expired(clock.now) is False
        assert timer.remaining(clock.now) == 0.0

    def test_expires_exactly_at_deadline(self, timer, clock):
        timer.arm(5, clock.now)
        deadline = timer.deadline
        assert timer.expired(deadline - 0.001) is False
        assert timer.expired(deadline) is True
        assert timer.expired(deadline + 60) is True

    def test_remaining_counts_down_and_floors_at_zero(self, timer, clock):
        timer.arm(1, clock.now)
        assert timer.remaining(clock.now) == 60.0
        assert timer.remaining(clock.now + 30) == 30.0
        assert timer.remaining(clock.now + 60) == 0.0
        assert timer.remaining(clock.now + 600) == 0.0

    def test_expired_but_still_armed(self, timer, clock):
        """Expiry is a query, not a mutation: the reader decides to cancel."""
        timer.arm(5, clock.now)
        clock.advance(301)
        assert timer.expired(clock.now) is True
        assert timer.armed() is True
        assert timer.minutes == 5


# ── adjust ─────────────────────────────────────────────────────────────────

class TestAdjust:
    def test_adjusts_up_from_armed_state(self, timer, clock):
        timer.arm(30, clock.now)
        assert timer.adjust(5, clock.now) == 35
        assert timer.minutes == 35
        assert timer.deadline == clock.now + 35 * 60

    def test_adjusts_down_from_armed_state(self, timer, clock):
        timer.arm(30, clock.now)
        assert timer.adjust(-5, clock.now) == 25

    def test_adjust_below_floor_cancels(self, timer, clock):
        timer.arm(5, clock.now)
        assert timer.min == 5
        assert timer.adjust(-5, clock.now) == 0
        assert timer.armed() is False
        assert timer.minutes == 0

    def test_adjust_unarmed_starts_from_zero(self, timer, clock):
        assert timer.adjust(5, clock.now) == 5
        assert timer.armed() is True
        assert timer.minutes == 5

    def test_adjust_unarmed_below_min_stays_off(self, timer, clock):
        revision = timer.revision
        assert timer.adjust(-5, clock.now) == 0
        assert timer.armed() is False
        assert timer.revision == revision  # no-op cancel, no repaint

    def test_adjust_clamps_to_max(self, timer, clock):
        timer.arm(timer.max - 5, clock.now)
        assert timer.adjust(5, clock.now) == timer.max
        assert timer.minutes == timer.max

    def test_adjust_lands_exactly_on_min(self, timer, clock):
        timer.arm(10, clock.now)
        assert timer.adjust(-5, clock.now) == timer.min


# ── cycle ──────────────────────────────────────────────────────────────────

class TestCycle:
    def test_walks_presets_then_off_then_restarts(self, timer, clock):
        seen = [timer.cycle(clock.now) for _ in range(7)]
        assert seen == [15, 30, 45, 60, 90, 0, 15]
        assert timer.armed() is True
        assert timer.minutes == 15

    def test_first_cycle_from_off_arms_first_preset(self, timer, clock):
        assert timer.armed() is False
        assert timer.cycle(clock.now) == DEFAULT_PRESETS[0]

    def test_rounds_remaining_up_so_the_current_preset_is_not_re_armed(self, timer, clock):
        timer.arm(15, clock.now)
        clock.advance(0.5)          # 14:59.5 left -> ceil to 15 -> next preset
        assert timer.cycle(clock.now) == 30

    def test_almost_used_up_preset_falls_back_to_the_smallest(self, timer, clock):
        """30 seconds left rounds up to 1 minute, which no preset undercuts."""
        timer.arm(15, clock.now)
        clock.advance(14 * 60 + 30)
        assert timer.cycle(clock.now) == 15

    def test_cycling_past_the_last_preset_switches_off(self, timer, clock):
        timer.arm(90, clock.now)
        assert timer.cycle(clock.now) == 0
        assert timer.armed() is False

    def test_honours_custom_presets(self, clock):
        timer = SleepTimer(presets="10,20")
        assert [timer.cycle(clock.now) for _ in range(4)] == [10, 20, 0, 10]

    def test_rearms_from_now_not_from_deadline(self, timer, clock):
        timer.arm(45, clock.now)
        clock.advance(600)          # 35 minutes left -> next preset is 45
        assert timer.cycle(clock.now) == 45
        assert timer.deadline == clock.now + 45 * 60
        assert timer.deadline != clock.now + 35 * 60


# ── key ────────────────────────────────────────────────────────────────────

class TestKey:
    def test_unarmed_key_is_zero_and_revision(self, timer, clock):
        assert timer.key(clock.now) == (0, timer.revision)
        assert timer.key(clock.now, ticking=False) == (0, timer.revision)

    def test_stable_within_one_second(self, timer, clock):
        timer.arm(15, clock.now)
        base = clock.now
        assert timer.key(base) == timer.key(base + 0.001)
        assert timer.key(base) == timer.key(base + 0.999)

    def test_changes_at_the_second_boundary(self, timer, clock):
        timer.arm(15, clock.now)
        base = clock.now
        first = timer.key(base)
        assert timer.key(base + 1.0) != first
        assert timer.key(base + 1.01) == timer.key(base + 1.0)

    def test_seconds_component_counts_down(self, timer, clock):
        timer.arm(1, clock.now)
        assert timer.key(clock.now)[0] == 60
        assert timer.key(clock.now + 1)[0] == 59
        assert timer.key(clock.now + 60)[0] == 0
        assert timer.key(clock.now + 120)[0] == 0  # clamped at 0

    def test_bumps_on_mutation(self, timer, clock):
        first = timer.key(clock.now)
        timer.arm(15, clock.now)
        armed = timer.key(clock.now)
        assert armed != first
        assert armed[1] > first[1]

        timer.cancel()
        assert timer.key(clock.now) != armed

    def test_ticking_false_pins_seconds_but_keeps_revision(self, timer, clock):
        timer.arm(15, clock.now)
        base = clock.now
        assert timer.key(base, ticking=False) == (0, timer.revision)
        assert timer.key(base + 800, ticking=False) == (0, timer.revision)

        timer.cancel()
        off = timer.key(base, ticking=False)
        assert off[0] == 0
        assert off[1] == timer.revision  # revision still moves on transitions

    def test_ticking_false_ignores_expiry(self, timer, clock):
        """The non-ticking key must not suddenly jump to 0 seconds and back."""
        timer.arm(5, clock.now)
        clock.advance(5 * 60 + 10)
        assert timer.key(clock.now, ticking=False) == (0, timer.revision)
        assert timer.key(clock.now)[0] == 0
