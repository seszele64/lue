"""Source-blind tests for in-place theme reload (R) and default-key preservation.

Deferred imports keep each failure distinct on the pre-implementation base.
The custom-TOML scenario uses the schema named by the coordinator
(``[colors] text_normal = "red"``); docs/themes.md does not exist on this base,
so that schema is an explicitly reported contract supplement, not verified docs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.theme_test_support import (
    SCRUB_SNIPPET,
    restore_theme_globals,  # noqa: F401 - autouse fixture for this module
    scrub_editable_lue_finders,
)

REPO = Path(__file__).resolve().parents[1]
LAYOUTS = ("keys_default.json", "keys_vim.json")
_SENTINEL = object()


# Keep this checkout authoritative.
scrub_editable_lue_finders()


def _lue_class():
    """Find Lue without assuming an import path the contract does not name."""
    from lue import reader

    candidate = getattr(reader, "Lue", None)
    if candidate is None:
        raise AssertionError("Lue was not found on the documented reader surface")
    return candidate


def _new_lue(generation: int = 0, cache=_SENTINEL):
    """Build a Lue instance without its heavyweight constructor.

    The contract names only ``_theme_generation`` and ``last_rendered_state``
    as reload-visible state, so those are the only attributes seeded.
    """
    obj = _lue_class().__new__(_lue_class())
    obj._theme_generation = generation
    obj.last_rendered_state = cache
    return obj


def _snapshot_colors() -> dict:
    from lue import ui

    colors = ui.COLORS
    if isinstance(colors, dict):
        return dict(colors)
    return {name: getattr(colors, name) for name in dir(colors) if name.isupper()}


def _default_bindings(layout: str) -> dict[str, str]:
    """key -> command for either built-in layout, shape-agnostically.

    The shipped JSON nests sections of ``command -> key`` (a key may be a list)
    and the contract does not pin the schema, so handle both directions.
    """
    data = json.loads((REPO / "lue" / layout).read_text(encoding="utf-8"))
    out: dict[str, str] = {}

    def walk(node) -> None:
        if isinstance(node, dict):
            if not node:
                return
            command_keys = sum(("_" in str(k)) or (" " in str(k)) for k in node)
            values = list(node.values())
            key_values = sum(
                (isinstance(v, str) and len(v) <= 4)
                or (
                    isinstance(v, list)
                    and all(isinstance(x, str) and len(x) <= 4 for x in v)
                )
                for v in values
            )
            # Only invert a leaf mapping; section dicts must be recursed into.
            leaf = all(isinstance(v, (str, list)) for v in values)
            if leaf and command_keys and command_keys * 2 >= key_values:
                for command, keys in node.items():
                    if isinstance(keys, str):
                        keys = [keys]
                    if isinstance(keys, list):
                        for key in keys:
                            out[str(key)] = str(command)
                return
            if all(isinstance(v, str) for v in values):
                out.update({str(k): str(v) for k, v in node.items()})
                return
            for value in values:
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    return out


def _is_key(stored: str, wanted: str) -> bool:
    """Case-sensitive match; 'shift+R' counts, lowercase 'r' does not."""
    return stored == wanted or stored.endswith("+" + wanted)


# ── subprocess harness for config-driven reload + no-write checks ─────────


def _run_config_reload(tmp_path: Path, *, red_ref: str, invalid: bool) -> dict:
    """Reload in a fresh process with a redirected user config dir.

    Bytes of both config files are captured before/after to prove reload never
    writes. A second, valid reload after a failed one is the positive control
    that stops a no-op ``_reload_theme`` from satisfying preservation checks.
    """
    config_dir = tmp_path / "configdir"
    config_dir.mkdir(exist_ok=True)
    themes_dir = config_dir / "themes"
    themes_dir.mkdir(exist_ok=True)
    custom_theme = themes_dir / "red.toml"
    custom_theme.write_text('[colors]\ntext_normal = "red"\n', encoding="utf-8")
    selected = themes_dir / ("broken.toml" if invalid else "red.toml")
    if invalid:
        selected.write_text('[colors\ntext_normal = "red"\n', encoding="utf-8")
    config_file = config_dir / "config.toml"
    config_file.write_text('[ui]\ntheme = "{}"\n'.format(str(selected)), encoding="utf-8")

    seed_good = ""
    second_reload = ""
    if invalid:
        seed_good = (
            "from lue import theme\n"
            "spec, _w = theme.build_theme('white', environ={}, strict=False)\n"
            "theme.apply_theme(spec)\n"
            "config.THEME_NAME = 'white'\n"
        )
        second_reload = (
            "open(CFGFILE, 'w').write('[ui]\\ntheme = \"' + REDREF + '\"\\n')\n"
            "obj._reload_theme()\n"
        )

    code = SCRUB_SNIPPET + """
import json, sys
import platformdirs
platformdirs.user_config_dir = lambda *a, **k: CFGDIR
from lue import config
from lue.reader import Lue
SEED_GOOD
obj = Lue.__new__(Lue)
obj._theme_generation = 3
obj.last_rendered_state = "CACHE-SENTINEL"
config.THEME_CLI = None
config.THEME_STRICT = False
before_cfg = open(CFGFILE, "rb").read()
before_theme = open(THEMEFILE, "rb").read()
state = "unchanged"
try:
    obj._reload_theme()
    state = "ok"
except Exception as exc:
    state = "raised:" + type(exc).__name__
gen_first = getattr(obj, "_theme_generation", "<missing>")
cache_first = repr(getattr(obj, "last_rendered_state", "<missing>"))
after_cfg = open(CFGFILE, "rb").read()
after_theme = open(THEMEFILE, "rb").read()
from lue import ui
colors = ui.COLORS
def color(name):
    return colors[name] if isinstance(colors, dict) else getattr(colors, name, "<missing>")
text_normal = color("TEXT_NORMAL")
text_highlight = color("TEXT_HIGHLIGHT")
theme_name = getattr(config, "THEME_NAME", "<missing>")
SECOND_RELOAD
print("RESULT=" + json.dumps({
    "state": state,
    "generation": gen_first,
    "generation_after_second": getattr(obj, "_theme_generation", "<missing>"),
    "cache": cache_first,
    "theme_name": theme_name,
    "text_normal": text_normal,
    "text_highlight": text_highlight,
    "cfg_unchanged": before_cfg == after_cfg,
    "theme_unchanged": before_theme == after_theme,
}))
"""
    # Insert generated blocks first: they contain their own placeholders.
    code = code.replace("SEED_GOOD", seed_good)
    code = code.replace("SECOND_RELOAD", second_reload)
    code = code.replace("CFGDIR", repr(str(config_dir)))
    code = code.replace("CFGFILE", repr(str(config_file)))
    code = code.replace("THEMEFILE", repr(str(custom_theme)))
    code = code.replace("REDREF", repr(red_ref))

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(REPO),
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(config_dir),
            "LUE_TTS_PARALLEL_ENABLED": "False",
        }
    )
    env.pop("LUE_THEME", None)
    for key in list(env):
        if key.startswith("LUE_COLOR_") or key.startswith("LUE_ICON_"):
            env.pop(key, None)

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT="):
            return json.loads(line.split("=", 1)[1])
    return {"stdout": proc.stdout, "stderr": proc.stderr, "returncode": proc.returncode}


# ── Behaviour 6: successful reload ────────────────────────────────────────


@pytest.mark.integration
def test_reload_increments_generation_and_clears_render_cache(monkeypatch):
    """R increments _theme_generation and clears last_rendered_state."""
    from lue import config

    monkeypatch.setattr(config, "THEME_CLI", None, raising=False)
    monkeypatch.setattr(config, "THEME_STRICT", False, raising=False)
    monkeypatch.setenv("LUE_THEME", "white")
    obj = _new_lue(generation=4, cache=_SENTINEL)

    obj._reload_theme()

    assert obj._theme_generation == 5
    assert obj.last_rendered_state is None


@pytest.mark.integration
def test_reload_applies_resolved_theme_with_cli_over_env(monkeypatch):
    """R re-applies the resolved theme; CLI still beats LUE_THEME on reload."""
    from lue import config

    monkeypatch.setattr(config, "THEME_CLI", "black", raising=False)
    monkeypatch.setattr(config, "THEME_STRICT", False, raising=False)
    monkeypatch.setenv("LUE_THEME", "white")
    obj = _new_lue()

    obj._reload_theme()

    assert config.THEME_NAME == "black"
    assert _snapshot_colors()["TEXT_HIGHLIGHT"] == "grey78"


@pytest.mark.integration
def test_reload_from_custom_toml_applies_red_and_never_writes_files(tmp_path):
    """[ui] theme -> custom TOML with [colors] text_normal='red' is applied."""
    red_ref = str(tmp_path / "configdir" / "themes" / "red.toml")
    result = _run_config_reload(tmp_path, red_ref=red_ref, invalid=False)

    assert result.get("state") == "ok", result
    assert result.get("text_normal") == "red", result
    # Byte-level no-write check on both the config and the preset file.
    assert result.get("cfg_unchanged") is True, result
    assert result.get("theme_unchanged") is True, result
    # Positive control: generation 3 -> 4 proves this was a real reload.
    assert result.get("generation") == 4, result
    assert result.get("cache") == "None", result


# ── Behaviour 7: CLI layer survives ───────────────────────────────────────


@pytest.mark.integration
def test_reload_preserves_cli_layer_globals(monkeypatch):
    """THEME_CLI / THEME_STRICT survive R; reload never re-reads argv."""
    from lue import config

    monkeypatch.setattr(config, "THEME_CLI", "white", raising=False)
    monkeypatch.setattr(config, "THEME_STRICT", True, raising=False)
    monkeypatch.setattr(config, "THEME_NAME", "before-reload", raising=False)
    monkeypatch.setenv("LUE_THEME", "black")
    obj = _new_lue()

    obj._reload_theme()

    assert config.THEME_CLI == "white"
    assert config.THEME_STRICT is True
    # Positive control: a no-op implementation must not pass a preservation
    # test. CLI still wins over LUE_THEME, so the re-applied name is 'white'.
    assert config.THEME_NAME == "white"


# ── Behaviour 8: failed reload is a no-op ─────────────────────────────────


@pytest.mark.integration
def test_reload_failure_keeps_theme_generation_and_cache(monkeypatch):
    """A strict unknown token makes reload fail: theme/generation/cache intact."""
    from lue import config

    monkeypatch.setattr(config, "THEME_CLI", None, raising=False)
    monkeypatch.setattr(config, "THEME_STRICT", True, raising=False)
    monkeypatch.setattr(config, "THEME_NAME", "default", raising=False)
    monkeypatch.setenv("LUE_COLOR_NOT_A_TOKEN", "blue")
    obj = _new_lue(generation=9, cache=_SENTINEL)
    before = _snapshot_colors()

    obj._reload_theme()

    assert obj._theme_generation == 9
    assert obj.last_rendered_state is _SENTINEL
    assert config.THEME_NAME == "default"
    assert _snapshot_colors() == before

    # Positive control: with the failure removed the same object must change.
    monkeypatch.delenv("LUE_COLOR_NOT_A_TOKEN")
    monkeypatch.setattr(config, "THEME_STRICT", False, raising=False)
    obj._reload_theme()
    assert obj._theme_generation == 10


@pytest.mark.integration
def test_reload_invalid_theme_keeps_previous_good_state(tmp_path):
    """After a good white theme, a broken preset keeps theme/generation/cache."""
    red_ref = str(tmp_path / "configdir" / "themes" / "red.toml")
    result = _run_config_reload(tmp_path, red_ref=red_ref, invalid=True)

    assert result.get("text_highlight") == "grey46", result
    assert result.get("theme_name") == "white", result
    assert result.get("generation") == 3, result
    assert result.get("cache") == repr("CACHE-SENTINEL"), result
    assert result.get("cfg_unchanged") is True, result
    assert result.get("theme_unchanged") is True, result
    # Positive control: after the bad preset is replaced, reload must work.
    assert result.get("generation_after_second") == 4, result


# ── Behaviour 9: key preservation / no new highlight-cycle binding ────────


@pytest.mark.unit
@pytest.mark.parametrize("layout", LAYOUTS)
def test_default_key_r_is_bound_to_reload_theme(layout):
    """The new R command is 'reload_theme' in both built-in layouts."""
    bindings = _default_bindings(layout)
    assert any(
        _is_key(key, "R") and command == "reload_theme"
        for key, command in bindings.items()
    ), (layout, bindings)


@pytest.mark.unit
@pytest.mark.parametrize("layout", LAYOUTS)
def test_default_preservation_core_keys(layout):
    """s / w / r plus the new R stay in both layouts; S is checked separately."""
    bindings = _default_bindings(layout)
    for wanted in ("R", "s", "w", "r"):
        assert any(_is_key(key, wanted) for key in bindings), (layout, wanted, bindings)


@pytest.mark.unit
@pytest.mark.parametrize("layout", LAYOUTS)
def test_default_preservation_s_sleep_key(layout):
    """S is a preservation check only where a sleep-cycle feature exists."""
    bindings = _default_bindings(layout)
    commands = [str(value).lower() for value in bindings.values()]
    if not any(any(word in command for word in ("sleep", "nap", "timer")) for command in commands):
        pytest.skip("no sleep-cycle binding in this layout; S not required")
    assert any(_is_key(key, "S") for key in bindings), (layout, bindings)


@pytest.mark.unit
@pytest.mark.parametrize("layout", LAYOUTS)
def test_no_new_default_highlight_cycle_binding(layout):
    """Guard: neither layout may bind a new default highlight-cycle command."""
    bindings = _default_bindings(layout)
    cycle_keys = {
        key
        for key, command in bindings.items()
        if "highlight" in str(command).lower()
        and ("cycle" in str(command).lower() or "next" in str(command).lower())
    }
    assert cycle_keys <= {"w"}, (layout, cycle_keys)


# ── Hardening: R must reach reload through the real key-input dispatch ────


@pytest.mark.integration
def test_key_r_dispatches_reload_theme_command(monkeypatch):
    """Pressing R through the key-input handler dispatches 'reload_theme'.

    CONTRACT.md names the boundary as "key R -> cmd 'reload_theme'". This test
    drives the real key-input handler (lue.input_handler), not the private
    _reload_theme method, and observes what command the reader dispatches.
    It kills a wrong implementation that leaves R unbound or bound to a
    different command even though the layout JSON looks correct.
    """
    from lue import config, input_handler

    monkeypatch.setattr(config, "THEME_CLI", None, raising=False)
    monkeypatch.setattr(config, "THEME_STRICT", False, raising=False)
    obj = _new_lue()
    dispatched: list[str] = []
    monkeypatch.setattr(obj, "post_command", lambda cmd: dispatched.append(cmd), raising=False)

    input_handler._process_normal_key(obj, "R")

    assert dispatched == ["reload_theme"], dispatched


def _run_key_r_observable_reload(tmp_path: Path) -> dict:
    """Drive R -> 'reload_theme' -> reload in a fresh process (no global leak).

    NOTE ON SCOPE: the production command loop that normally consumes
    ``post_command`` commands is NOT driven here. A test-side stand-in observes
    the dispatched command at ``post_command`` and then calls the product's
    real ``_reload_theme`` handler directly. This test therefore covers the
    contract's "key R -> cmd 'reload_theme'" mapping plus an observable reload
    by that handler; it is NOT end-to-end command-queue coverage.
    """
    config_dir = tmp_path / "configdir"
    config_dir.mkdir(exist_ok=True)

    code = SCRUB_SNIPPET + """
import json, sys
import platformdirs
platformdirs.user_config_dir = lambda *a, **k: CFGDIR
from lue import config, ui, theme, input_handler
from lue.reader import Lue
config.THEME_CLI = 'black'
config.THEME_STRICT = False
spec, _w = theme.build_theme('white', environ={}, strict=False)
theme.apply_theme(spec)
config.THEME_NAME = 'white'
colors = ui.COLORS
def highlight():
    return colors['TEXT_HIGHLIGHT'] if isinstance(colors, dict) \\
        else getattr(colors, 'TEXT_HIGHLIGHT', '<missing>')
before = highlight()
obj = Lue.__new__(Lue)
obj._theme_generation = 4
obj.last_rendered_state = 'CACHE-SENTINEL'
dispatched = []
def dispatch_and_run(cmd):
    dispatched.append(cmd)
    getattr(obj, '_' + cmd)()  # test-side stand-in for the command loop
obj.post_command = dispatch_and_run
input_handler._process_normal_key(obj, 'R')
print('RESULT=' + json.dumps({
    'dispatched': dispatched,
    'before_highlight': before,
    'generation': getattr(obj, '_theme_generation', '<missing>'),
    'cache': repr(getattr(obj, 'last_rendered_state', '<missing>')),
    'theme_name': getattr(config, 'THEME_NAME', '<missing>'),
    'text_highlight': highlight(),
}))
""".replace("CFGDIR", repr(str(config_dir)))

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(REPO),
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(config_dir),
            "LUE_THEME": "white",
            "LUE_TTS_PARALLEL_ENABLED": "False",
        }
    )
    for key in list(env):
        if key.startswith("LUE_COLOR_") or key.startswith("LUE_ICON_"):
            env.pop(key, None)

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT="):
            return json.loads(line.split("=", 1)[1])
    return {"stdout": proc.stdout, "stderr": proc.stderr, "returncode": proc.returncode}


@pytest.mark.integration
def test_key_r_dispatch_standin_executes_observable_reload(tmp_path):
    """R dispatches 'reload_theme' and the product handler visibly reloads state.

    Test-side stand-in coverage (see _run_key_r_observable_reload): the R ->
    command mapping is exercised by the real key-input handler; the command ->
    reload step uses a stand-in, not the production command loop.
    """
    result = _run_key_r_observable_reload(tmp_path)
    assert result.get("dispatched") == ["reload_theme"], result
    assert result.get("before_highlight") == "grey46", result  # pre-condition
    assert result.get("generation") == 5, result
    assert result.get("cache") == "None", result
    assert result.get("theme_name") == "black", result
    assert result.get("text_highlight") == "grey78", result


# ── Hardening: failure paths must not raise out of _reload_theme ───────────


@pytest.mark.integration
def test_reload_invalid_theme_does_not_raise(tmp_path):
    """A malformed configured theme must not raise out of _reload_theme.

    The existing subprocess helper records the outcome in a "state" field;
    the preservation-only test ignores it, so a raising implementation would
    still pass. This test asserts the swallowed state explicitly.
    """
    red_ref = str(tmp_path / "configdir" / "themes" / "red.toml")
    result = _run_config_reload(tmp_path, red_ref=red_ref, invalid=True)
    assert result.get("state") == "ok", result


def _run_config_error_reload(tmp_path: Path) -> dict:
    """Reload with an unreadable config.toml so load_config raises ConfigError.

    A good white theme is seeded first, then _reload_theme is called with the
    config file chmod'ed unreadable. The outcome is captured in a RESULT line.
    """
    config_dir = tmp_path / "configdir"
    config_dir.mkdir(exist_ok=True)
    config_file = config_dir / "config.toml"
    config_file.write_text('[ui]\ntheme = "black"\n', encoding="utf-8")

    code = SCRUB_SNIPPET + """
import json, sys
import platformdirs
platformdirs.user_config_dir = lambda *a, **k: CFGDIR
from lue import config, ui, theme
from lue.reader import Lue
spec, _w = theme.build_theme('white', environ={}, strict=False)
theme.apply_theme(spec)
config.THEME_NAME = 'white'
config.THEME_CLI = None
config.THEME_STRICT = False
obj = Lue.__new__(Lue)
obj._theme_generation = 3
obj.last_rendered_state = 'CACHE-SENTINEL'
state = 'unchanged'
try:
    obj._reload_theme()
    state = 'ok'
except Exception as exc:
    state = 'raised:' + type(exc).__name__
colors = ui.COLORS
def color(n):
    return colors[n] if isinstance(colors, dict) else getattr(colors, n, '<missing>')
print('RESULT=' + json.dumps({
    'state': state,
    'generation': getattr(obj, '_theme_generation', '<missing>'),
    'cache': repr(getattr(obj, 'last_rendered_state', '<missing>')),
    'theme_name': getattr(config, 'THEME_NAME', '<missing>'),
    'text_highlight': color('TEXT_HIGHLIGHT'),
}))
""".replace("CFGDIR", repr(str(config_dir)))

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(REPO),
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(config_dir),
            "LUE_TTS_PARALLEL_ENABLED": "False",
        }
    )
    env.pop("LUE_THEME", None)
    for key in list(env):
        if key.startswith("LUE_COLOR_") or key.startswith("LUE_ICON_"):
            env.pop(key, None)

    config_file.chmod(0o000)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(tmp_path),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        config_file.chmod(0o644)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT="):
            return json.loads(line.split("=", 1)[1])
    return {"stdout": proc.stdout, "stderr": proc.stderr, "returncode": proc.returncode}


@pytest.mark.integration
def test_reload_config_error_does_not_raise_or_mutate(tmp_path):
    """load_config raising ConfigError keeps generation, cache and colours."""
    result = _run_config_error_reload(tmp_path)
    assert result.get("state") == "ok", result
    assert result.get("generation") == 3, result
    assert result.get("cache") == repr("CACHE-SENTINEL"), result
    assert result.get("theme_name") == "white", result
    assert result.get("text_highlight") == "grey46", result
