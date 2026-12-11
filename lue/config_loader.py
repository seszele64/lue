"""User configuration (``config.toml``) loader for Lue (Phase 2).

The configuration file lives at the root of the per-user config directory
(see :func:`lue.theme.get_config_dir`)::

    [ui]
    theme = "black"                 # preset name or path to a theme file
    mode = 2                        # 0..3, same as ``--mode``
    sentence_highlighting = true
    word_highlight_mode = 1         # 0..5 legacy mode index
    word_highlight_style = "bold"   # overrides word_highlight_mode when set
    sentence_highlight_style = "bold"
    smooth_scrolling = true

    [keyboard]
    layout = "default"              # preset name or path (same as ``--keys``)

Loading is intentionally forgiving:

* a missing file is not an error -- defaults are returned and the runtime is
  left untouched (identical to the pre-phase build);
* a malformed TOML file is reported to the console and the ``error.log``
  logger, then defaults are returned;
* unknown keys / out-of-range values produce warnings, never crashes.

CLI flags always win over config values; see :func:`lue.__main__.main`.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import config, theme

try:  # Python 3.11+
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 path
    try:
        import tomli as _toml  # type: ignore[no-redef]
    except ModuleNotFoundError:  # pragma: no cover
        _toml = None


CONFIG_FILENAME = "config.toml"

#: Valid sentence-highlight style tokens (mirrors reader.py's cycle).
SENTENCE_HIGHLIGHT_STYLES = (
    "off",
    "bold",
    "underline",
    "reverse",
    "background",
    "outline",
)

_LOGGER = logging.getLogger("lue.config")


class ConfigError(Exception):
    """Raised when config.toml cannot be read or written safely."""


@dataclass
class UIConfig:
    theme: str | None = None
    mode: int | None = None
    sentence_highlighting: bool | None = None
    word_highlight_mode: int | None = None
    word_highlight_style: str | None = None
    sentence_highlight_style: str | None = None
    smooth_scrolling: bool | None = None


@dataclass
class KeyboardConfig:
    layout: str | None = None


@dataclass
class LueConfig:
    ui: UIConfig = field(default_factory=UIConfig)
    keyboard: KeyboardConfig = field(default_factory=KeyboardConfig)
    source_path: Path | None = None
    parse_error: str | None = None
    warnings: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return self.ui == UIConfig() and self.keyboard == KeyboardConfig()


# ── Locations ──────────────────────────────────────────────────────────────

def config_path() -> Path:
    """Return the canonical ``config.toml`` path (dir created on demand)."""
    return theme.get_config_dir("lue") / CONFIG_FILENAME


# ── Reporting ──────────────────────────────────────────────────────────────

def _report(message: str, *, level: int = logging.ERROR, console=None) -> None:
    """Send *message* to the logger (and console when available)."""
    _LOGGER.log(level, "%s", message)
    try:
        target = console if console is not None else theme.get_console()
        style = "yellow" if level < logging.ERROR else "red"
        target.print(f"[{style}]{message}[/{style}]")
    except Exception:  # pragma: no cover - best-effort reporting only
        pass


# ── Reading ────────────────────────────────────────────────────────────────

def _read_toml(path: Path) -> dict:
    if _toml is None:  # pragma: no cover - no parser installed
        raise ConfigError("No TOML parser available (install tomli)")
    with open(path, "rb") as handle:
        return _toml.load(handle)


def _as_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


_UI_KEYS = {
    "theme",
    "mode",
    "sentence_highlighting",
    "word_highlight_mode",
    "word_highlight_style",
    "sentence_highlight_style",
    "smooth_scrolling",
}
_KEYBOARD_KEYS = {"layout"}


def _populate(cfg: LueConfig, data: dict) -> None:
    warnings = cfg.warnings

    for section_name in data:
        if section_name not in ("ui", "keyboard"):
            warnings.append(f"unknown config section [{section_name}]")

    ui_section = data.get("ui") or {}
    if not isinstance(ui_section, dict):
        warnings.append("[ui] must be a table")
        ui_section = {}

    for key in ui_section:
        if key not in _UI_KEYS:
            warnings.append(f"unknown key '{key}' in [ui]")

    if "mode" in ui_section:
        resolved_mode = config.ui_mode_value(ui_section.get("mode"))
        if resolved_mode is None:
            warnings.append(
                "[ui] mode must be one of "
                + ", ".join(config.UI_MODE_NAMES)
                + " or an integer 0..3"
            )
        else:
            cfg.ui.mode = resolved_mode

    theme_name = _as_str(ui_section.get("theme"))
    if "theme" in ui_section:
        if theme_name is None:
            warnings.append("[ui] theme must be a string")
        elif theme_name in theme.list_themes() or Path(theme_name).expanduser().is_file():
            cfg.ui.theme = theme_name
        else:
            warnings.append(f"[ui] theme '{theme_name}' is not a known preset or file")

    for key in ("sentence_highlighting", "smooth_scrolling"):
        if key in ui_section:
            value = _as_bool(ui_section.get(key))
            if value is None:
                warnings.append(f"[ui] {key} must be a boolean")
            else:
                setattr(cfg.ui, key, value)

    word_mode = _as_int(ui_section.get("word_highlight_mode"))
    if "word_highlight_mode" in ui_section:
        if word_mode is None or not (0 <= word_mode < len(config.WORD_HIGHLIGHT_STYLES)):
            warnings.append(
                "[ui] word_highlight_mode must be an integer 0..%d"
                % (len(config.WORD_HIGHLIGHT_STYLES) - 1)
            )
        else:
            cfg.ui.word_highlight_mode = word_mode

    word_style = _as_str(ui_section.get("word_highlight_style"))
    if "word_highlight_style" in ui_section:
        if word_style not in config.WORD_HIGHLIGHT_STYLES:
            warnings.append(
                "[ui] word_highlight_style must be one of "
                + ", ".join(config.WORD_HIGHLIGHT_STYLES)
            )
        else:
            cfg.ui.word_highlight_style = word_style

    sent_style = _as_str(ui_section.get("sentence_highlight_style"))
    if "sentence_highlight_style" in ui_section:
        if sent_style not in SENTENCE_HIGHLIGHT_STYLES:
            warnings.append(
                "[ui] sentence_highlight_style must be one of "
                + ", ".join(SENTENCE_HIGHLIGHT_STYLES)
            )
        else:
            cfg.ui.sentence_highlight_style = sent_style

    kb_section = data.get("keyboard") or {}
    if not isinstance(kb_section, dict):
        warnings.append("[keyboard] must be a table")
        kb_section = {}
    for key in kb_section:
        if key not in _KEYBOARD_KEYS:
            warnings.append(f"unknown key '{key}' in [keyboard]")
    layout = _as_str(kb_section.get("layout"))
    if "layout" in kb_section:
        if layout is None:
            warnings.append("[keyboard] layout must be a string")
        else:
            cfg.keyboard.layout = layout


def load_config(path: Path | str | None = None, console=None) -> LueConfig:
    """Load and validate ``config.toml``.

    A missing file yields an all-defaults :class:`LueConfig`.  A malformed
    file is reported (console + ``error.log``) and also yields defaults.
    """
    cfg = LueConfig(source_path=Path(path) if path else config_path())
    if not cfg.source_path.is_file():
        return cfg

    try:
        data = _read_toml(cfg.source_path)
    except OSError as exc:
        cfg.parse_error = str(exc)
        raise ConfigError(f"Could not read config '{cfg.source_path}': {exc}") from exc
    except Exception as exc:  # TOMLDecodeError (type varies by version)
        cfg.parse_error = str(exc)
        _report(
            f"Invalid TOML in config '{cfg.source_path}': {exc}. "
            "Falling back to defaults.",
            console=console,
        )
        return cfg

    if not isinstance(data, dict):
        cfg.parse_error = "config.toml must contain a table"
        _report(f"Invalid config '{cfg.source_path}': not a table", console=console)
        return cfg

    _populate(cfg, data)
    for warning in cfg.warnings:
        _report(f"Config warning: {warning}", level=logging.WARNING, console=console)
    return cfg


# ── Applying to runtime ────────────────────────────────────────────────────

def apply_config(cfg: LueConfig, *, allow_mode_override: bool = True) -> None:
    """Seed the global :mod:`lue.config` module from *cfg*.

    Only values explicitly present in the file are applied, so a missing
    config file leaves the runtime byte-for-byte identical to Phase 1.
    """
    ui = cfg.ui

    if ui.mode is not None:
        config.set_ui_mode(ui.mode)
        if allow_mode_override:
            config.UI_MODE_OVERRIDE = True

    if ui.sentence_highlighting is not None:
        config.SENTENCE_HIGHLIGHTING_ENABLED = ui.sentence_highlighting

    if ui.sentence_highlight_style is not None:
        config.SENTENCE_HIGHLIGHT_STYLE = ui.sentence_highlight_style
        if ui.sentence_highlight_style == "off":
            config.SENTENCE_HIGHLIGHTING_ENABLED = False

    if ui.word_highlight_style is not None:
        config.WORD_HIGHLIGHT_MODE = config.WORD_HIGHLIGHT_STYLES.index(
            ui.word_highlight_style
        )
    elif ui.word_highlight_mode is not None:
        config.WORD_HIGHLIGHT_MODE = ui.word_highlight_mode

    if ui.smooth_scrolling is not None:
        config.SMOOTH_SCROLLING_ENABLED = ui.smooth_scrolling

    if cfg.keyboard.layout:
        config.CUSTOM_KEYBOARD_SHORTCUTS = cfg.keyboard.layout


def resolve_theme(console=None, *, environ=None) -> tuple[str, dict, list[str]]:
    """Resolve and build the theme from config + environment (Stage A/B).

    Returns ``(name, spec, warnings)``.  CLI ``--theme`` is handled by the
    caller and takes precedence over everything here.
    """
    cfg = load_config(console=console)
    env = os.environ if environ is None else environ
    name = theme.resolve_theme_choice(None, env.get("LUE_THEME"), cfg.ui.theme)
    spec, warnings = theme.build_theme(
        name, environ=env, strict=False
    )
    return name, spec, warnings


# ── Writing ────────────────────────────────────────────────────────────────

def _toml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_scalar(v) for v in value) + "]"
    if value is None:
        raise ConfigError("cannot serialise None to TOML")
    raise ConfigError(f"cannot serialise {type(value).__name__} to TOML")


def _dumps(data: dict) -> str:
    """Minimal TOML writer for the flat config schema.

    Scalars that appear before any table are emitted at the top; known
    sections ([ui], [keyboard]) follow, preserving the input order.
    """
    lines: list[str] = []
    scalars = [(k, v) for k, v in data.items() if not isinstance(v, dict)]
    for key, value in scalars:
        lines.append(f"{key} = {_toml_scalar(value)}")
    if scalars and any(isinstance(v, dict) for v in data.values()):
        lines.append("")

    for section, body in data.items():
        if not isinstance(body, dict):
            continue
        if lines and lines[-1] != "":
            lines.append("")
        lines.append(f"[{section}]")
        for key, value in body.items():
            lines.append(f"{key} = {_toml_scalar(value)}")
    return "\n".join(lines).rstrip("\n") + "\n"


def _deep_merge(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def save_config(updates: dict, path: Path | str | None = None) -> Path:
    """Atomically merge *updates* into ``config.toml``.

    Refuses to write when the destination is a symlink.  The new document is
    written to a sibling temp file, fsync'd, then moved into place with
    :func:`os.replace` so a crash can never truncate the config.
    """
    target = Path(path) if path else config_path()
    if target.is_symlink():
        raise ConfigError(f"Refusing to write through symlink: {target}")

    existing: dict = {}
    if target.is_file():
        try:
            existing = _read_toml(target)
        except Exception as exc:
            raise ConfigError(
                f"Refusing to overwrite unparseable config '{target}': {exc}"
            ) from exc
        if not isinstance(existing, dict):
            existing = {}

    merged = _deep_merge(existing, updates)
    document = _dumps(merged)

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(document)
            handle.flush()
            os.fsync(handle.fileno())
        # mkstemp creates 0o600; keep config private.
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def persist_ui_choices(
    path: Path | str | None = None,
    *,
    theme_name: str | None = None,
    keyboard_layout: str | None = None,
    ui_state: dict | None = None,
) -> Path:
    """Persist the current in-app UI choices to ``config.toml``.

    ``ui_state`` defaults to the live :mod:`lue.config` values (mode,
    highlighting, smooth scrolling).  Only the values passed in are written;
    everything else already present in the file is preserved by the merge.
    """
    ui_values = dict(ui_state) if ui_state is not None else {
        "mode": config.UI_MODE,
        "sentence_highlighting": config.SENTENCE_HIGHLIGHTING_ENABLED,
        "word_highlight_mode": config.WORD_HIGHLIGHT_MODE,
        "sentence_highlight_style": config.SENTENCE_HIGHLIGHT_STYLE,
        "smooth_scrolling": config.SMOOTH_SCROLLING_ENABLED,
    }
    if theme_name is not None:
        ui_values["theme"] = theme_name

    updates: dict = {"ui": ui_values}
    if keyboard_layout:
        updates["keyboard"] = {"layout": keyboard_layout}
    return save_config(updates, path=path)
