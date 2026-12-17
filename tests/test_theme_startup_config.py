"""Source-blind tests for theme startup precedence, env overlay and config loading.

``lue.theme`` / ``lue.config_loader`` are imported inside each test: on the
pre-implementation base they do not exist, and a module-level import would
collapse every failure into one collection error. Expected values come from
CONTRACT.md (preset names, tokens, warning descriptions), never from code.

The resolver boundary is three *candidate strings or None* -- the CLI caller
is responsible for extracting LUE_THEME and cfg.ui.theme. Startup tests drive
a real short-lived CLI (temp book, --tts none, EOF stdin) and pre-seed
THEME_NAME with a sentinel so a harness that never reaches startup cannot pass.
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
    raises_error_named,
    restore_theme_globals,  # noqa: F401 - autouse fixture for this module
    scrub_editable_lue_finders,
)

REPO = Path(__file__).resolve().parents[1]
SENTINEL = "SENTINEL-BEFORE-STARTUP"

# Keep this checkout authoritative: an editable finder otherwise maps the
# theme modules into a different working tree.
scrub_editable_lue_finders()


# ── deferred imports (missing scaffolding on the clean base) ───────────────


def _theme():
    from lue import theme

    return theme


def _config_loader():
    from lue import config_loader

    return config_loader


def _color(name: str):
    """Read a colour from the contract-named ui.COLORS surface."""
    from lue import ui

    colors = ui.COLORS
    if isinstance(colors, dict):
        return colors[name]
    return getattr(colors, name)


# ── startup harness (worktree-local, no external services) ────────────────


def _run_startup(
    tmp_path: Path,
    *,
    config_theme: str | None = None,
    env_theme: str | None = None,
    cli_theme: str | None = None,
    theme_strict: bool = False,
    env_extras: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a real, short CLI startup against a temp config dir and temp book.

    Executed evidence on this base: a temp .txt book with ``--tts none`` and
    DEVNULL stdin loads the document and exits cleanly (returncode 0), so no
    reader loop or network service is needed. ``platformdirs.user_config_dir``
    is redirected *before* importing lue -- a filesystem boundary only.
    """
    book_dir = tmp_path / "bookdir"
    book_dir.mkdir(exist_ok=True)
    book = book_dir / "book.txt"
    book.write_text("Hello there. This is a short sentence.\n", encoding="utf-8")

    config_dir = tmp_path / "configdir"
    config_dir.mkdir(exist_ok=True)
    if config_theme is not None:
        (config_dir / "config.toml").write_text(
            '[ui]\ntheme = "{}"\n'.format(config_theme), encoding="utf-8"
        )

    argv = ["lue", "--tts", "none"]
    if cli_theme is not None:
        argv += ["--theme", cli_theme]
    if theme_strict:
        argv.append("--theme-strict")
    argv.append(str(book))

    code = SCRUB_SNIPPET + """
import json, sys
import platformdirs
platformdirs.user_config_dir = lambda *a, **k: {config_dir!r}
from lue import config
from lue.__main__ import cli
config.THEME_NAME = {sentinel!r}
sys.argv = {argv!r}
try:
    cli()
except SystemExit as exc:
    sys.stderr.write("SYSTEM_EXIT:" + str(exc.code) + "\\n")
sys.stdout.write("GLOBALS=" + json.dumps({{n: getattr(config, n, "<missing>")
    for n in ("THEME_NAME", "THEME_CLI", "THEME_STRICT")}}) + "\\n")
from lue import ui as _ui
_c = _ui.COLORS
sys.stdout.write("COLORS=" + json.dumps({{n: (_c[n] if isinstance(_c, dict)
    else getattr(_c, n, "<missing>")) for n in ("TEXT_HIGHLIGHT", "TEXT_NORMAL")}}) + "\\n")
""".format(config_dir=str(config_dir), sentinel=SENTINEL, argv=argv)

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(REPO),
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(config_dir),
            "LUE_TTS_PARALLEL_ENABLED": "False",
            "OPENAI_API_KEY": "",
            "NANOGPT_API_KEY": "",
            "SPEECHIFY_API_KEY": "",
        }
    )
    env.pop("LUE_THEME", None)
    env.pop("LUE_COLOR_TEXT_NORMAL", None)
    if env_theme is not None:
        env["LUE_THEME"] = env_theme
    for key in list(env):
        if key.startswith("LUE_COLOR_") or key.startswith("LUE_ICON_"):
            env.pop(key, None)
    if env_extras:
        env.update(env_extras)

    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _startup_globals(proc: subprocess.CompletedProcess[str]) -> dict:
    # The reader emits terminal escape sequences without a trailing newline,
    # so GLOBALS= may be prefixed by ANSI codes on the same line.
    marker = "GLOBALS="
    position = proc.stdout.find(marker)
    if position == -1:
        return {}
    return json.loads(proc.stdout[position + len(marker) :].splitlines()[0])


def _startup_colors(proc: subprocess.CompletedProcess[str]) -> dict:
    """Parse the applied ui.COLORS snapshot emitted by the startup harness."""
    marker = "COLORS="
    position = proc.stdout.find(marker)
    if position == -1:
        return {}
    return json.loads(proc.stdout[position + len(marker) :].splitlines()[0])


# ── Behaviour 1: Stage A precedence at the resolver boundary ──────────────


@pytest.mark.unit
@pytest.mark.parametrize(
    "cli, env_theme, cfg_theme, expected",
    [
        ("black", "white", "white", "black"),  # contract example row 1
        (None, "white", "black", "white"),  # env beats config
        (None, None, "black", "black"),  # contract example row 2
        ("default", None, "black", "default"),  # --theme default beats config
        (None, None, None, "default"),  # nothing set
    ],
)
def test_resolve_theme_choice_precedence(cli, env_theme, cfg_theme, expected):
    """Three candidate strings/None; CLI > LUE_THEME > [ui] theme > default."""
    theme = _theme()
    assert theme.resolve_theme_choice(cli, env_theme, cfg_theme) == expected


@pytest.mark.integration
def test_startup_config_theme_alone_sets_theme_name(tmp_path):
    """No CLI/env + [ui] theme='black' -> config.THEME_NAME == 'black'."""
    proc = _run_startup(tmp_path, config_theme="black")
    globals_seen = _startup_globals(proc)
    assert globals_seen.get("THEME_NAME") != SENTINEL, (
        "startup path was not exercised",
        globals_seen,
        proc.stderr,
    )
    assert globals_seen.get("THEME_NAME") == "black", (globals_seen, proc.stderr)


@pytest.mark.integration
def test_startup_env_theme_overrides_config(tmp_path):
    """LUE_THEME=white beats [ui] theme='black' at startup."""
    proc = _run_startup(tmp_path, config_theme="black", env_theme="white")
    globals_seen = _startup_globals(proc)
    assert globals_seen.get("THEME_NAME") != SENTINEL, (
        "startup path was not exercised",
        globals_seen,
        proc.stderr,
    )
    assert globals_seen.get("THEME_NAME") == "white", (globals_seen, proc.stderr)


@pytest.mark.integration
def test_startup_cli_theme_overrides_env_and_config(tmp_path):
    """--theme default beats LUE_THEME=white and [ui] theme='black'."""
    proc = _run_startup(
        tmp_path, config_theme="black", env_theme="white", cli_theme="default"
    )
    globals_seen = _startup_globals(proc)
    assert globals_seen.get("THEME_NAME") != SENTINEL, (
        "startup path was not exercised",
        globals_seen,
        proc.stderr,
    )
    assert globals_seen.get("THEME_NAME") == "default", (globals_seen, proc.stderr)


@pytest.mark.integration
def test_startup_cli_flags_recorded_in_runtime_globals(tmp_path):
    """--theme/--theme-strict reach config.THEME_CLI / THEME_STRICT."""
    proc = _run_startup(tmp_path, config_theme="black", cli_theme="black", theme_strict=True)
    globals_seen = _startup_globals(proc)
    assert globals_seen.get("THEME_NAME") != SENTINEL, (
        "startup path was not exercised",
        globals_seen,
        proc.stderr,
    )
    assert globals_seen.get("THEME_CLI") == "black", (globals_seen, proc.stderr)
    assert globals_seen.get("THEME_STRICT") is True, (globals_seen, proc.stderr)


# ── Behaviour 2: conservative defaults ────────────────────────────────────


@pytest.mark.unit
def test_no_theme_settings_leave_stock_highlight_defaults_unchanged():
    """Nothing set => stock ui defaults unchanged (CONTRACT behaviour 2)."""
    from lue import config

    theme = _theme()
    before = (config.SENTENCE_HIGHLIGHT_STYLE, config.WORD_HIGHLIGHT_STYLES)
    spec, warnings = theme.build_theme("default", environ={}, strict=False)
    assert warnings == []
    theme.apply_theme(spec)
    after = (config.SENTENCE_HIGHLIGHT_STYLE, config.WORD_HIGHLIGHT_STYLES)
    assert after == before


@pytest.mark.integration
def test_missing_config_toml_does_not_mutate_runtime(tmp_path, mock_console):
    """A missing config.toml must not change runtime state (behaviour 2)."""
    from lue import config

    loader = _config_loader()
    before = (config.THEME_NAME, config.SENTENCE_HIGHLIGHT_STYLE, config.WORD_HIGHLIGHT_STYLES)
    cfg = loader.load_config(str(tmp_path / "absent.toml"), console=mock_console)
    loader.apply_config(cfg)
    after = (config.THEME_NAME, config.SENTENCE_HIGHLIGHT_STYLE, config.WORD_HIGHLIGHT_STYLES)
    assert after == before


# ── Behaviour 3: Stage B env overlay ──────────────────────────────────────


@pytest.mark.unit
def test_env_color_override_reaches_ui_colors():
    """LUE_COLOR_TEXT_NORMAL=red on default -> TEXT_NORMAL red (example row 3)."""
    theme = _theme()
    spec, warnings = theme.build_theme(
        "default", environ={"LUE_COLOR_TEXT_NORMAL": "red"}, strict=False
    )
    theme.apply_theme(spec)
    assert _color("TEXT_NORMAL") == "red"


@pytest.mark.unit
@pytest.mark.parametrize("var", ["LUE_COLOR_NOT_A_TOKEN", "LUE_ICON_NOT_A_TOKEN"])
def test_unknown_env_token_warns_and_is_skipped(var):
    """Unknown token warns (contract: names the token) and is skipped."""
    theme = _theme()
    spec, warnings = theme.build_theme("default", environ={var: "blue"}, strict=False)
    assert any("not_a_token" in str(w).lower() for w in warnings), warnings
    theme.apply_theme(spec)  # skipped token must not make application fail


@pytest.mark.unit
def test_unknown_env_token_strict_raises_theme_error():
    """Under --theme-strict an unknown token is a ThemeError (Errors)."""
    theme = _theme()
    with raises_error_named("ThemeError"):
        theme.build_theme(
            "default", environ={"LUE_COLOR_NOT_A_TOKEN": "blue"}, strict=True
        )


# ── Behaviour 4: startup hard error ───────────────────────────────────────


@pytest.mark.integration
def test_cli_bad_theme_path_falls_back_to_default_without_blocking(tmp_path):
    """A bad --theme path warns, applies default, never blocks reading."""
    proc = _run_startup(tmp_path, cli_theme="/definitely/no/theme.toml")
    globals_seen = _startup_globals(proc)
    assert globals_seen.get("THEME_NAME") != SENTINEL, (
        "startup path was not exercised",
        globals_seen,
        proc.stderr,
    )
    assert globals_seen.get("THEME_NAME") == "default", (globals_seen, proc.stderr)


# ── Behaviour 5: invalid config values ────────────────────────────────────


@pytest.mark.integration
def test_unknown_config_theme_value_is_warned_and_ignored(tmp_path, mock_console):
    """Invalid [ui] theme warns and is ignored; resolution falls to default."""
    config_file = tmp_path / "config.toml"
    config_file.write_text('[ui]\ntheme = "no-such-theme"\n', encoding="utf-8")
    loader = _config_loader()
    loader.load_config(str(config_file), console=mock_console)
    assert mock_console.print.called
    theme = _theme()
    assert theme.resolve_theme_choice(None, None, "no-such-theme") == "default"


@pytest.mark.integration
def test_malformed_config_warns_and_returns_defaults(tmp_path, mock_console):
    """Malformed config.toml -> console warning + defaults returned (Errors)."""
    config_file = tmp_path / "bad.toml"
    config_file.write_text("[ui\nthis is not valid toml", encoding="utf-8")
    loader = _config_loader()
    cfg = loader.load_config(str(config_file), console=mock_console)
    assert cfg is not None
    assert mock_console.print.called


@pytest.mark.integration
def test_unreadable_config_raises_config_error(tmp_path, mock_console):
    """An unreadable config file raises a ConfigError (Errors)."""
    config_file = tmp_path / "config.toml"
    config_file.write_text("[ui]\n", encoding="utf-8")
    config_file.chmod(0o000)
    loader = _config_loader()
    try:
        with raises_error_named("ConfigError"):
            loader.load_config(str(config_file), console=mock_console)
    finally:
        config_file.chmod(0o644)


# ── Interface errors and preset values ────────────────────────────────────


@pytest.mark.unit
def test_load_theme_missing_file_raises_file_not_found(tmp_path):
    """Missing theme file -> FileNotFoundError (Errors)."""
    theme = _theme()
    with pytest.raises(FileNotFoundError):
        theme.load_theme(str(tmp_path / "absent.toml"))


@pytest.mark.unit
def test_load_theme_dotdot_path_raises_theme_error():
    """A '..' theme path -> ThemeError (Errors)."""
    theme = _theme()
    with raises_error_named("ThemeError"):
        theme.load_theme("../escape.toml")


@pytest.mark.unit
def test_list_themes_has_exactly_three_builtin_presets():
    """No new presets: exactly default/black/white (behaviour 10)."""
    assert set(_theme().list_themes()) == {"default", "black", "white"}


@pytest.mark.unit
def test_white_theme_keeps_grey46_text_highlight():
    """grey46 is an explicit contract value, never derived from the code."""
    theme = _theme()
    spec, _warnings = theme.build_theme("white", environ={}, strict=False)
    theme.apply_theme(spec)
    assert _color("TEXT_HIGHLIGHT") == "grey46"


@pytest.mark.unit
def test_white_theme_keeps_contract_underline_style():
    """white's underline style is the contract literal 'underline grey39'."""
    from lue import config

    theme = _theme()
    spec, _warnings = theme.build_theme("white", environ={}, strict=False)
    theme.apply_theme(spec)
    assert config.SENTENCE_HIGHLIGHT_STYLE == "underline grey39"


@pytest.mark.unit
def test_black_theme_keeps_grey78_text_highlight():
    """black preserves the explicit contract value grey78."""
    theme = _theme()
    spec, _warnings = theme.build_theme("black", environ={}, strict=False)
    theme.apply_theme(spec)
    assert _color("TEXT_HIGHLIGHT") == "grey78"


# ── Hardening: startup must APPLY the resolved theme, not just name it ────


@pytest.mark.integration
def test_startup_config_black_applies_grey78_colours(tmp_path):
    """config-alone [ui] theme='black' applies black preset colours at startup.

    Guards the wrong implementation that sets config.THEME_NAME to the config
    value but never applies the preset to ui.COLORS. grey78 is a contract
    literal (behaviour 10), not derived from the code under test.
    """
    proc = _run_startup(tmp_path, config_theme="black")
    globals_seen = _startup_globals(proc)
    colors_seen = _startup_colors(proc)
    assert globals_seen.get("THEME_NAME") != SENTINEL, (
        "startup path was not exercised",
        globals_seen,
        proc.stderr,
    )
    assert globals_seen.get("THEME_NAME") == "black", (globals_seen, proc.stderr)
    assert colors_seen.get("TEXT_HIGHLIGHT") == "grey78", (colors_seen, proc.stderr)


@pytest.mark.integration
def test_startup_strict_unknown_env_token_warns_and_applies_default(tmp_path):
    """--theme-strict + unknown env token + non-default preset -> warning + default.

    The selected preset is 'black' (non-default); the hard Stage-B error must
    warn (naming the unknown token) and actually apply the *default* theme and
    colours, not merely set THEME_NAME. Expected values are the contract's
    fallback-to-default rule and the explicit grey78/grey46 literals that the
    fallback must NOT match (behaviours 3, 4, 10).
    """
    proc = _run_startup(
        tmp_path,
        cli_theme="black",
        theme_strict=True,
        env_extras={"LUE_COLOR_NOT_A_TOKEN": "blue"},
    )
    combined = proc.stdout + proc.stderr
    assert "not_a_token" in combined.lower(), combined[-2000:]

    globals_seen = _startup_globals(proc)
    colors_seen = _startup_colors(proc)
    assert globals_seen.get("THEME_NAME") != SENTINEL, (
        "startup path was not exercised",
        globals_seen,
        proc.stderr,
    )
    assert globals_seen.get("THEME_NAME") == "default", (globals_seen, proc.stderr)
    highlight = colors_seen.get("TEXT_HIGHLIGHT")
    assert highlight is not None, (colors_seen, proc.stderr)
    # Default must be applied for real: not the selected black preset (grey78)
    # and not the other preset (grey46).
    assert highlight not in ("grey78", "grey46"), (colors_seen, proc.stderr)
