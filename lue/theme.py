"""Theme system for the Lue reader (Phase 1).

A *theme* is a small declarative document (TOML, with a JSON fallback) that
overrides a subset of the UI tokens defined in :mod:`lue.ui`.  Tokens are
grouped into three categories:

``colors``
    Rich style strings applied to :class:`lue.ui.UIColors` attributes
    (e.g. ``text_normal = "white"``).
``icons``
    Single glyph / short string tokens applied to :class:`lue.ui.UIIcons`
    attributes (e.g. ``playing = "▶"``).
``layout``
    A deliberately small set of coarse layout knobs (named mode, panel
    chrome flags) applied to :class:`lue.ui.UILayout` -- not a layout engine.

The public surface is intentionally small:

* :data:`TOKEN_REGISTRY` -- the authoritative list of known tokens.
* :func:`load_theme` -- resolve a preset name or file path into a flat spec.
* :func:`validate` -- check styles parse and icons are sane.
* :func:`apply_theme` -- mutate the global ``ui.COLORS`` / ``ui.ICONS``
  singletons in place.
* :func:`list_themes` -- names of the bundled presets.

No theme applied means the classes keep their own defaults, so output stays
byte-for-byte identical to the pre-theme build.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from rich.console import Console
from rich.errors import StyleSyntaxError
from rich.style import Style
from rich.text import Text
from rich.theme import Theme

from . import config, ui

try:  # Python 3.11+
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 path
    try:
        import tomli as _toml  # type: ignore[no-redef]
    except ModuleNotFoundError:  # pragma: no cover
        _toml = None


SCHEMA = "lue.theme.v1"

#: Directory that holds the bundled preset theme files.
THEMES_DIR = Path(__file__).resolve().parent / "themes"

#: Categories understood by the theme document.
CATEGORIES = ("colors", "icons", "layout")

#: Theme used when no CLI flag, environment variable or config entry selects one.
DEFAULT_THEME = "default"


class ThemeError(Exception):
    """Raised when a theme document is malformed or uses an unknown token."""


# ── Console / config-dir factories (Phase 2) ───────────────────────────────

#: Process-wide default console (lazily created).
_DEFAULT_CONSOLE: Console | None = None


def get_console(*args, fresh: bool = False, **kwargs) -> Console:
    """Return a ``rich`` console, caching the implicit default one.

    No arguments -> a process-wide singleton console, so the CLI entry point
    and :class:`lue.reader.Lue` share the same instance.  Any argument (or
    ``fresh=True``) returns a brand new console instead, for the width/height
    constrained render console.
    """
    global _DEFAULT_CONSOLE
    if fresh or args or kwargs:
        return Console(*args, **kwargs)
    if _DEFAULT_CONSOLE is None:
        _DEFAULT_CONSOLE = Console()
    return _DEFAULT_CONSOLE


def rich_theme(spec: dict | None = None, name: str = "lue") -> Theme:
    """Derive a Rich :class:`~rich.theme.Theme` from a resolved spec.

    Opt-in: nothing wires this into the default console yet.  Token names are
    exposed as dotted style names (``panel_border`` -> ``lue.panel.border``) so
    future call sites can write ``console.print(..., style="lue.panel.border")``.
    """
    if spec is None:
        spec = default_spec()
    styles: dict[str, str] = {}
    for token, (category, _attr, default, _doc) in TOKEN_REGISTRY.items():
        if category != "colors":
            continue
        value = (spec.get("colors") or {}).get(token, default)
        styles[f"{name}.{token.replace('_', '.')}"] = value
    return Theme(styles, inherit=True)


def get_config_dir(appname: str = "lue") -> Path:
    """Return the per-user config directory, creating it ``0o700`` on demand.

    Resolves to ``~/.config/lue`` on Linux, ``~/Library/Application
    Support/lue`` on macOS and ``%APPDATA%/lue`` on Windows via
    ``platformdirs``.
    """
    from platformdirs import user_config_dir

    directory = Path(user_config_dir(appname))
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(directory, 0o700)
        except OSError:  # pragma: no cover - non-POSIX / restricted FS
            pass
    return directory


def _looks_like_path(value: str) -> bool:
    return (
        os.sep in value
        or (os.altsep is not None and os.altsep in value)
        or value.endswith((".toml", ".json"))
    )


def _reject_traversal(value: str) -> None:
    """Reject ``..`` path components in user-supplied theme paths."""
    parts = Path(value).parts
    if any(part == ".." for part in parts):
        raise ThemeError(f"Refusing theme path with '..' component: '{value}'")


# ── Token registry ─────────────────────────────────────────────────────────
# token_name -> (category, ui_attribute, default_value, documentation)
#
# The ``default_value`` duplicates the class attribute in ``lue/ui.py`` so the
# registry stays correct even if a theme (black/white) has already been applied
# before this module was first imported.  ``ui_attr`` is the attribute on
# ``ui.COLORS`` (colors) or ``ui.ICONS`` (icons) that the token drives.
TOKEN_REGISTRY: dict[str, tuple[str, str, str, str]] = {
    # ── colors ────────────────────────────────────────────────────────────
    "playing_status": ("colors", "PLAYING_STATUS", "green", "Status text colour while playing"),
    "paused_status": ("colors", "PAUSED_STATUS", "yellow", "Status text colour while paused"),
    "auto_scroll_enabled": ("colors", "AUTO_SCROLL_ENABLED", "magenta", "Auto-scroll indicator colour when enabled"),
    "auto_scroll_disabled": ("colors", "AUTO_SCROLL_DISABLED", "blue", "Auto-scroll indicator colour when disabled"),
    "control_keys": ("colors", "CONTROL_KEYS", "white", "Keyboard shortcut character colour"),
    "control_icons": ("colors", "CONTROL_ICONS", "green", "Navigation icon glyph colour"),
    "arrow_icons": ("colors", "ARROW_ICONS", "blue", "Row/page arrow icon colour"),
    "quit_icon": ("colors", "QUIT_ICON", "red", "Quit icon colour"),
    "separators": ("colors", "SEPARATORS", "bright_blue", "Separator line/glyph colour"),
    "panel_border": ("colors", "PANEL_BORDER", "bright_blue", "Reader panel border colour"),
    "panel_title": ("colors", "PANEL_TITLE", "bold blue", "Reader panel title style"),
    "text_normal": ("colors", "TEXT_NORMAL", "white", "Normal reading text style"),
    "text_highlight": ("colors", "TEXT_HIGHLIGHT", "bold magenta", "Sentence highlight (legacy bold)"),
    "text_highlight_underline": ("colors", "TEXT_HIGHLIGHT_UNDERLINE", "underline magenta", "Sentence underline style"),
    "text_highlight_reverse": ("colors", "TEXT_HIGHLIGHT_REVERSE", "reverse", "Sentence reverse-video style"),
    "text_highlight_background": ("colors", "TEXT_HIGHLIGHT_BACKGROUND", "bright_white on magenta", "Sentence background style"),
    "text_highlight_outline": ("colors", "TEXT_HIGHLIGHT_OUTLINE", "bold reverse", "Sentence outline style (emulated)"),
    "word_highlight": ("colors", "WORD_HIGHLIGHT", "bold yellow", "Current word highlight (legacy bold)"),
    "word_highlight_standout": ("colors", "WORD_HIGHLIGHT_STANDOUT", "black on bright_yellow", "Background-mode word highlight"),
    "word_highlight_underline": ("colors", "WORD_HIGHLIGHT_UNDERLINE", "underline", "Word underline style"),
    "word_highlight_reverse": ("colors", "WORD_HIGHLIGHT_REVERSE", "reverse", "Word reverse-video style"),
    "word_highlight_outline": ("colors", "WORD_HIGHLIGHT_OUTLINE", "bold reverse", "Word outline style (emulated)"),
    "speed_reading_text": ("colors", "SPEED_READING_TEXT", "bold white", "Centred speed-reading word style"),
    "selection_highlight": ("colors", "SELECTION_HIGHLIGHT", "reverse", "Text selection highlight style"),
    "progress_bar": ("colors", "PROGRESS_BAR", "bold blue", "Progress bar style"),
    "overlay_border": ("colors", "OVERLAY_BORDER", "cyan", "Overlay panel border colour"),
    "overlay_title": ("colors", "OVERLAY_TITLE", "bold cyan", "Overlay panel title style"),
    "overlay_selection": ("colors", "OVERLAY_SELECTION", "reverse bold cyan", "Selected overlay row style"),
    "sleep_timer": ("colors", "SLEEP_TIMER", "bright_cyan", "Sleep-timer countdown/toast colour"),
    # ── icons ─────────────────────────────────────────────────────────────
    "playing": ("icons", "PLAYING", "▶", "Playing status icon"),
    "paused": ("icons", "PAUSED", "⏸", "Paused status icon"),
    "auto_scroll": ("icons", "AUTO_SCROLL", "▼", "Auto-scroll enabled icon"),
    "manual_mode": ("icons", "MANUAL_MODE", "⏹", "Manual mode icon"),
    "highlight_up": ("icons", "HIGHLIGHT_UP", "⇈", "Highlight-up navigation icon"),
    "highlight_down": ("icons", "HIGHLIGHT_DOWN", "⇊", "Highlight-down navigation icon"),
    "row_navigation": ("icons", "ROW_NAVIGATION", "↑↓", "Row navigation hint"),
    "page_navigation": ("icons", "PAGE_NAVIGATION", "↑↓", "Page navigation hint"),
    "quit": ("icons", "QUIT", "⏻", "Quit icon"),
    "sleep": ("icons", "SLEEP", "⏱", "Sleep-timer icon"),
    "separator": ("icons", "SEPARATOR", "⸱", "Keyboard shortcut separator"),
    "selection_prefix": ("icons", "SELECTION_PREFIX", ">", "Selected overlay row prefix"),
    "progress_filled": ("icons", "PROGRESS_FILLED", "▓", "Filled progress bar cell"),
    "progress_empty": ("icons", "PROGRESS_EMPTY", "░", "Empty progress bar cell"),
    "line_separator_long": ("icons", "LINE_SEPARATOR_LONG", "───", "Long line separator"),
    "line_separator_medium": ("icons", "LINE_SEPARATOR_MEDIUM", "──", "Medium line separator"),
    "line_separator_short": ("icons", "LINE_SEPARATOR_SHORT", "─", "Short line separator"),
    # ── layout ────────────────────────────────────────────────────────────
    # A deliberately small, additive layout surface (no layout engine).
    "mode": ("layout", "MODE", "full", "Named layout mode (minimal|medium|full|speed)"),
    "progress_bar_width": ("layout", "PROGRESS_BAR_WIDTH", 10, "Progress bar cell width in the panel title"),
    "panel_padding": ("layout", "PANEL_PADDING", 4, "Reader panel horizontal padding"),
    "show_title": ("layout", "SHOW_TITLE", True, "Show the book title in the panel title"),
    "show_subtitle": ("layout", "SHOW_SUBTITLE", True, "Show the bottom controls subtitle in full mode"),
    "show_progress": ("layout", "SHOW_PROGRESS", True, "Show the progress bar in the panel title"),
}

#: Maximum cell width for an icon token before a warning is emitted.
MAX_ICON_CELLS = 4


def default_spec() -> dict:
    """Return a spec populated with every registry default.

    Applying this spec restores the stock ``lue.ui`` defaults.
    """
    spec: dict = {"schema": SCHEMA, "meta": {}, "extends": None}
    for category in CATEGORIES:
        spec[category] = {}
    for token, (category, _attr, default, _doc) in TOKEN_REGISTRY.items():
        spec[category][token] = default
    return spec


# ── Loading ────────────────────────────────────────────────────────────────

def _read_document(path: Path) -> dict:
    """Parse a TOML (preferred) or JSON theme document."""
    suffix = path.suffix.lower()
    if suffix == ".json" or _toml is None:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except ValueError as exc:  # malformed JSON
            raise ThemeError(f"Invalid JSON in theme file '{path}': {exc}") from exc
    else:
        try:
            with open(path, "rb") as handle:
                data = _toml.load(handle)
        except OSError:
            raise
        except Exception as exc:  # TOMLDecodeError (varies by version)
            raise ThemeError(f"Invalid TOML in theme file '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ThemeError(f"Theme file '{path}' must contain a table/object")
    return data


def _locate(name_or_path: str) -> Path:
    """Resolve a preset name or a file path to an existing theme file."""
    if not name_or_path:
        raise ThemeError("Theme name/path must not be empty")

    # A bare preset name (no separators / extension) can never traverse.
    if _looks_like_path(name_or_path):
        _reject_traversal(name_or_path)

    candidate = Path(name_or_path).expanduser()
    if candidate.is_file():
        return candidate

    # Preset name (with or without extension).
    stem = name_or_path
    if stem.endswith((".toml", ".json")):
        stem = os.path.splitext(stem)[0]
    for suffix in (".toml", ".json"):
        preset = THEMES_DIR / f"{stem}{suffix}"
        if preset.is_file():
            return preset

    raise FileNotFoundError(f"Theme '{name_or_path}' not found")


def _resolve_extends(value: str, base_dir: Path, seen: list[str]) -> dict:
    """Resolve an ``extends`` reference (preset name or relative path)."""
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve()
    if not candidate.is_file():
        # Fall back to a bundled preset name.
        try:
            candidate = _locate(value)
        except FileNotFoundError:
            raise ThemeError(f"Theme '{value}' referenced by 'extends' not found")

    key = str(candidate)
    if key in seen:
        raise ThemeError(f"Circular theme 'extends' chain: {' -> '.join(seen + [key])}")
    return _load_path(candidate, seen + [key])


def _load_path(path: Path, seen: list[str]) -> dict:
    data = _read_document(path)

    schema = data.get("schema")
    if schema is not None and schema != SCHEMA:
        raise ThemeError(
            f"Theme '{path}' declares unsupported schema '{schema}' "
            f"(expected '{SCHEMA}')"
        )

    merged: dict = {"schema": SCHEMA, "meta": dict(data.get("meta") or {}), "extends": data.get("extends")}
    for category in CATEGORIES:
        merged[category] = {}

    extends = data.get("extends")
    if extends is not None:
        if not isinstance(extends, str):
            raise ThemeError(f"Theme '{path}': 'extends' must be a string")
        base = _resolve_extends(extends, path.parent, seen)
        for category in CATEGORIES:
            merged[category].update(base.get(category, {}))

    for category in CATEGORIES:
        section = data.get(category)
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ThemeError(f"Theme '{path}': [{category}] must be a table/object")
        merged[category].update(section)

    return merged


def load_theme(name_or_path: str) -> dict:
    """Load and resolve a theme by preset name or file path.

    ``extends`` chains are resolved recursively so the returned spec contains
    the fully-merged ``colors`` / ``icons`` / ``layout`` maps.
    """
    path = _locate(name_or_path)
    return _load_path(path, [str(path)])


def list_themes() -> list[str]:
    """Return the sorted names of the bundled preset themes."""
    if not THEMES_DIR.is_dir():
        return []
    names = sorted(p.stem for p in THEMES_DIR.glob("*.toml") if p.is_file())
    return names


# ── Selection ladder / environment overrides (Phase 2) ─────────────────────

def theme_exists(name_or_path: str) -> bool:
    """True when *name_or_path* names a bundled preset or an existing file."""
    if not name_or_path:
        return False
    try:
        _locate(name_or_path)
    except (ThemeError, FileNotFoundError, OSError):
        return False
    return True


def resolve_theme_choice(
    cli_theme: str | None,
    env_theme: str | None,
    config_theme: str | None,
) -> str:
    """Resolve the Stage A selection ladder.

    Precedence: ``--theme`` (CLI) > ``LUE_THEME`` (environment) >
    ``config.toml [ui] theme`` > built-in default.  Unknown candidates are
    warned about and skipped so a typo falls back to a usable theme.
    """
    for label, value in (
        ("--theme", cli_theme),
        ("LUE_THEME", env_theme),
        ("[ui] theme", config_theme),
    ):
        if not value:
            continue
        if theme_exists(value):
            return value
        logging.getLogger(__name__).warning("Ignoring invalid theme from %s: '%s'", label, value)
    return DEFAULT_THEME


def apply_env_overrides(spec: dict, environ=None) -> list[str]:
    """Apply ``LUE_COLOR_<TOKEN>`` / ``LUE_ICON_<TOKEN>`` on top of *spec*.

    This is the highest-precedence (Stage B) layer.  Unknown tokens are
    reported as warnings and skipped.  Mutates and returns the same spec.
    """
    if environ is None:
        environ = os.environ
    warnings: list[str] = []
    if not isinstance(spec, dict):
        return warnings

    for category, prefix in (("colors", "LUE_COLOR_"), ("icons", "LUE_ICON_")):
        for key in sorted(environ):
            if not key.startswith(prefix):
                continue
            token = key[len(prefix):].lower()
            entry = TOKEN_REGISTRY.get(token)
            if entry is None or entry[0] != category:
                warnings.append(
                    f"unknown token '{token}' from environment {key}"
                )
                continue
            spec.setdefault(category, {})[token] = environ[key]
    return warnings


def build_theme(
    selected: str | None = None,
    *,
    environ=None,
    strict: bool = False,
) -> tuple[dict, list[str]]:
    """Load *selected* (or the built-in default) and layer env overrides.

    Returns ``(spec, warnings)``.  Hard validation errors raise
    :class:`ThemeError`; ``strict`` promotes unknown tokens to hard errors.
    """
    spec = load_theme(selected or DEFAULT_THEME)
    overlay_warnings = apply_env_overrides(spec, environ)
    if strict and overlay_warnings:
        raise ThemeError(overlay_warnings[0])
    warnings = overlay_warnings
    warnings.extend(validate(spec, strict=strict))
    return spec, warnings


# ── Validation ─────────────────────────────────────────────────────────────

def _validate_icon(token: str, value: object) -> list[str]:
    """Validate an icon token; returns warnings, raises on hard errors."""
    if not isinstance(value, str):
        raise ThemeError(f"Icon '{token}' must be a string, got {type(value).__name__}")
    if value == "":
        raise ThemeError(f"Icon '{token}' must not be empty")
    if "\x1b" in value:
        raise ThemeError(f"Icon '{token}' must not contain an ESC (\\x1b) character")
    for char in value:
        if ord(char) < 32:
            raise ThemeError(
                f"Icon '{token}' must not contain control characters "
                f"(found U+{ord(char):04X})"
            )
    warnings = []
    cells = Text(value).cell_len
    if cells > MAX_ICON_CELLS:
        warnings.append(
            f"icon '{token}' is {cells} cells wide (> {MAX_ICON_CELLS}); "
            "this may break layout"
        )
    return warnings


def _validate_color(token: str, value: object) -> None:
    if not isinstance(value, str):
        raise ThemeError(f"Color '{token}' must be a string, got {type(value).__name__}")
    try:
        Style.parse(value)
    except StyleSyntaxError as exc:
        raise ThemeError(f"Color '{token}' has an invalid Rich style '{value}': {exc}") from exc


def _validate_layout(token: str, value: object) -> None:
    """Validate a ``[layout]`` token (hard errors only)."""
    if token == "mode":
        if config.ui_mode_value(value) is None:
            raise ThemeError(
                f"Layout mode '{value}' must be one of "
                + ", ".join(config.UI_MODE_NAMES)
                + " or an integer 0..3"
            )
    elif token in ("progress_bar_width", "panel_padding"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ThemeError(
                f"Layout '{token}' must be an integer, got {type(value).__name__}"
            )
        if value < 0:
            raise ThemeError(f"Layout '{token}' must be >= 0, got {value}")
    else:  # show_* flags
        if not isinstance(value, bool):
            raise ThemeError(
                f"Layout '{token}' must be a boolean, got {type(value).__name__}"
            )


def validate(spec: dict, strict: bool = False) -> list[str]:
    """Validate a resolved theme spec.

    Hard errors (invalid styles, empty/control-character icons) raise
    :class:`ThemeError`.  Soft problems (unknown tokens, oversized icons) are
    returned as a list of warning strings; with ``strict=True`` unknown tokens
    are promoted to hard errors instead.
    """
    warnings: list[str] = []

    if not isinstance(spec, dict):
        raise ThemeError("Theme spec must be a dict")

    for category in CATEGORIES:
        section = spec.get(category) or {}
        if not isinstance(section, dict):
            raise ThemeError(f"[{category}] must be a table/object")
        for token, value in section.items():
            entry = TOKEN_REGISTRY.get(token)
            if entry is None or entry[0] != category:
                message = f"unknown token '{token}' in [{category}]"
                if strict:
                    raise ThemeError(message)
                warnings.append(message)
                continue
            if category == "colors":
                _validate_color(token, value)
            elif category == "icons":
                warnings.extend(_validate_icon(token, value))
            else:  # layout
                _validate_layout(token, value)

    return warnings


# ── Application ────────────────────────────────────────────────────────────

def apply_theme(spec: dict) -> None:
    """Apply a resolved theme spec to the global ``ui`` singletons in place.

    Unknown tokens are ignored (they are reported by :func:`validate`).
    """
    for token, value in (spec.get("colors") or {}).items():
        entry = TOKEN_REGISTRY.get(token)
        if entry and entry[0] == "colors":
            setattr(ui.COLORS, entry[1], value)

    underline = (spec.get("colors") or {}).get("text_highlight_underline")
    if isinstance(underline, str):
        config.SENTENCE_HIGHLIGHT_STYLE = underline

    for token, value in (spec.get("icons") or {}).items():
        entry = TOKEN_REGISTRY.get(token)
        if entry and entry[0] == "icons":
            setattr(ui.ICONS, entry[1], value)

    for token, value in (spec.get("layout") or {}).items():
        entry = TOKEN_REGISTRY.get(token)
        if entry and entry[0] == "layout":
            setattr(ui.LAYOUT, entry[1], value)
