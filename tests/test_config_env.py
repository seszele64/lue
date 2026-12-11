"""Tests for environment-variable parsing in ``lue.config``.

``lue.config`` is imported before the reader can report anything, so a typo in
an environment override must never raise: every bad value falls back to the
documented default.  ``float()`` also accepts ``nan``/``inf``, which pass a
naive ``> 0`` check but poison comparisons and clamps, so those are treated as
invalid too.

The helper tests cover the contract directly; the subprocess tests cover the
wiring (which variable feeds which constant, including the 5 s floor on the
catalogue timeout) without reloading and mutating the shared module.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lue import config

REPO_ROOT = Path(__file__).resolve().parents[1]


# ── integer overrides ──────────────────────────────────────────────────────


class TestEnvInt:
    def test_valid_value_is_used(self, monkeypatch):
        monkeypatch.setenv("LUE_TEST_INT", "12")
        assert config._env_int("LUE_TEST_INT", 3) == 12

    def test_surrounding_whitespace_is_tolerated(self, monkeypatch):
        monkeypatch.setenv("LUE_TEST_INT", "  7  ")
        assert config._env_int("LUE_TEST_INT", 3) == 7

    def test_negative_values_are_returned_for_the_caller_to_clamp(
        self, monkeypatch
    ):
        monkeypatch.setenv("LUE_TEST_INT", "-5")
        assert config._env_int("LUE_TEST_INT", 3) == -5

    @pytest.mark.parametrize("raw", ["", "   ", "abc", "1.5", "12x"])
    def test_bad_values_fall_back_to_the_default(self, monkeypatch, raw):
        monkeypatch.setenv("LUE_TEST_INT", raw)
        assert config._env_int("LUE_TEST_INT", 3) == 3

    def test_unset_variable_uses_the_default(self, monkeypatch):
        monkeypatch.delenv("LUE_TEST_INT", raising=False)
        assert config._env_int("LUE_TEST_INT", 3) == 3


# ── float overrides ────────────────────────────────────────────────────────


class TestEnvFloat:
    def test_valid_value_is_used(self, monkeypatch):
        monkeypatch.setenv("LUE_TEST_FLOAT", "2.5")
        assert config._env_float("LUE_TEST_FLOAT", 1.0) == 2.5

    @pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "-inf", "Infinity"])
    def test_non_finite_values_are_rejected(self, monkeypatch, raw):
        monkeypatch.setenv("LUE_TEST_FLOAT", raw)
        assert config._env_float("LUE_TEST_FLOAT", 1.0) == 1.0

    @pytest.mark.parametrize("raw", ["", "   ", "abc", "1.0s"])
    def test_bad_values_fall_back_to_the_default(self, monkeypatch, raw):
        monkeypatch.setenv("LUE_TEST_FLOAT", raw)
        assert config._env_float("LUE_TEST_FLOAT", 1.0) == 1.0

    def test_unset_variable_uses_the_default(self, monkeypatch):
        monkeypatch.delenv("LUE_TEST_FLOAT", raising=False)
        assert config._env_float("LUE_TEST_FLOAT", 1.0) == 1.0


# ── wiring of the voice-catalogue variables ────────────────────────────────

_PROBE = """
import json
from lue import config
print(json.dumps({
    "ttl": config.VOICE_CACHE_TTL_SECONDS,
    "timeout": config.VOICE_CATALOGUE_TIMEOUT,
    "allow_estimated_word_highlight": config.ALLOW_ESTIMATED_WORD_HIGHLIGHT,
}))
"""


def _probe_config(tmp_path, env):
    """Import ``lue.config`` in a clean interpreter and read two constants."""
    child_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(
            ("LUE_VOICE_", "LUE_TEST_", "LUE_ESTIMATED_WORD_HIGHLIGHT")
        )
    }
    child_env.update(
        {
            "PYTHONPATH": str(REPO_ROOT),
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
        }
    )
    child_env.update(env)
    completed = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


ONE_DAY = 24 * 60 * 60


def test_voice_defaults_are_used_without_overrides(tmp_path):
    values = _probe_config(tmp_path, {})
    assert values["ttl"] == float(ONE_DAY)
    assert values["timeout"] == 20.0


def test_valid_voice_overrides_are_applied(tmp_path):
    values = _probe_config(
        tmp_path,
        {"LUE_VOICE_CACHE_TTL": "120", "LUE_VOICE_CATALOGUE_TIMEOUT": "30"},
    )
    assert values["ttl"] == 120.0
    assert values["timeout"] == 30.0


def test_catalogue_timeout_has_a_floor(tmp_path):
    values = _probe_config(tmp_path, {"LUE_VOICE_CATALOGUE_TIMEOUT": "1"})
    assert values["timeout"] == 5.0


def test_invalid_voice_overrides_fall_back_to_defaults(tmp_path):
    values = _probe_config(
        tmp_path,
        {"LUE_VOICE_CACHE_TTL": "soon", "LUE_VOICE_CATALOGUE_TIMEOUT": "nan"},
    )
    assert values["ttl"] == float(ONE_DAY)
    assert values["timeout"] == 20.0
