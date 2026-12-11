# Contract: Theme startup, reload, and packaged presets

## Promise
A reader can choose a bundled or file theme from the CLI, LUE_THEME or config.toml,
have it applied at startup and refreshed in place with R, and get the same three
bundled presets from an installed wheel — with all conservative defaults unchanged.

## Interface
Tests may touch only these boundaries:
- runtime globals: config.THEME_CLI, config.THEME_STRICT, config.THEME_NAME,
  config.SENTENCE_HIGHLIGHT_STYLE, config.WORD_HIGHLIGHT_STYLES
- theme.resolve_theme_choice(cli, env, config) -> str
- theme.load_theme(name_or_path) -> dict; theme.list_themes() -> list[str]
- theme.build_theme(selected, *, environ=None, strict=False) -> (spec, warnings)
- theme.validate(spec, strict=False) -> list[str]; theme.apply_theme(spec) -> None
- config_loader.load_config(path=None, console=None) -> LueConfig
- config_loader.apply_config(cfg, *, allow_mode_override=True) -> None
- Lue._reload_theme() -> None; key R -> cmd 'reload_theme'
- lue --theme NAME_OR_PATH | --list-themes | --theme-strict
- LUE_THEME, LUE_COLOR_<TOKEN>, LUE_ICON_<TOKEN>; [ui] theme in config.toml
- wheel/sdist asset: lue/themes/{default,black,white}.toml

## Behaviours
1. Stage A at startup: --theme > LUE_THEME > [ui] theme > default; result in config.THEME_NAME.
2. Nothing set => stock ui defaults unchanged; missing config.toml => no runtime mutation.
3. Stage B env overrides layer on the resolved spec; unknown tokens warn/skip, or raise
   under --theme-strict and fall back to default.
4. A hard theme error at startup warns, applies default, and never blocks reading.
5. Invalid/unknown config values warn and are ignored; CLI flags still win over config.
6. R reloads config + theme, re-applies it, increments _theme_generation, and clears
   last_rendered_state so the next frame repaints.
7. CLI layer (THEME_CLI/THEME_STRICT) survives reload; reload never writes config.
8. Reload failure keeps the current theme, generation and render cache untouched.
9. Default keys stay: R reload, S sleep cycle, s sentence-highlight toggle, w word-highlight
   cycle, r recent menu; no new default highlight-cycling key is introduced.
10. white keeps text_highlight = "grey46" (underline = "underline grey39"); black keeps
    "grey78"; no new presets.
11. Wheel and sdist contain all three preset TOMLs, so list_themes() works from an
    isolated install.

## Examples (input -> expected)
| input | expected |
|---|---|
| --theme black + LUE_THEME=white + config theme=white | black |
| no CLI/env + config [ui] theme="black" | black; add --theme default -> default |
| LUE_COLOR_TEXT_NORMAL=red on default | ui.COLORS.TEXT_NORMAL == "red" |
| LUE_COLOR_NOT_A_TOKEN=blue | warning naming not_a_token; --theme-strict -> fallback to default |
| LUE_THEME=<bad path> | warning + default theme applied |
| R after editing config theme to a file with text_normal="red" | red applied, generation+1, cache None |
| R while load_config raises ConfigError | generation unchanged, colors unchanged |
| installed wheel -> lue --list-themes | default/black/white listed, not "No built-in themes found" |

## Errors
- Bad schema, invalid Rich style, empty/control/ESC icon, invalid [layout] -> ThemeError;
  startup warns and uses default.
- Unknown token -> warning; ThemeError under strict. '..' theme path -> ThemeError;
  missing theme -> FileNotFoundError.
- Malformed config.toml -> warning to console + error.log, defaults returned;
  unreadable config -> ConfigError.
- Reload failure keeps the last good theme; it never crashes the reader.

## Out of scope
- --ui-save and all other new CLI flags/controls/presets; any auto-persist on reload.
- Remapping S; adding a default highlight-cycling key; changing white/black colour values
  (especially grey46); extends-chain or schema-v2 changes.
- Applying stashes wholesale; touching benchmark stashes 85ece6e/9369782, product
  branches, or .opencode content in commits.
- Network access, fetch, push, or stash application in this pass.
