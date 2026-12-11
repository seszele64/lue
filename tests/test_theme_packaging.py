"""Contract test: the three preset TOMLs ship in both wheel and sdist.

The build runs from a temporary copy of the checkout so the isolated branch
stays clean, and the built wheel is unpacked outside the checkout to prove the
presets are usable from an isolated install (CONTRACT behaviour 11).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from tests.theme_test_support import SCRUB_SNIPPET, scrub_editable_lue_finders

REPO = Path(__file__).resolve().parents[1]
PRESETS = ("default", "black", "white")

# The editable lue-reader finder would otherwise resolve theme modules from a
# different tree during the isolated-wheel subprocess check.
scrub_editable_lue_finders()


@pytest.mark.integration
def test_wheel_and_sdist_ship_presets_usable_from_isolated_install(tmp_path):
    """Wheel+sdist contain all three TOMLs; list_themes works off a wheel."""
    source = tmp_path / "src"
    shutil.copytree(
        REPO,
        source,
        ignore=shutil.ignore_patterns(".git", "*.egg-info", "__pycache__", ".pytest_cache"),
    )
    dist = tmp_path / "dist"
    dist.mkdir()

    build = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--sdist",
            "--no-isolation",
            "--outdir",
            str(dist),
        ],
        cwd=source,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    wheel = next(dist.glob("*.whl"))
    sdist = next(dist.glob("*.tar.gz"))
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()
    with tarfile.open(sdist) as archive:
        sdist_names = archive.getnames()

    for preset in PRESETS:
        relative = f"lue/themes/{preset}.toml"
        assert any(name.endswith(relative) for name in wheel_names), (
            relative,
            [name for name in wheel_names if "theme" in name.lower()],
        )
        assert any(name.endswith(relative) for name in sdist_names), (
            relative,
            [name for name in sdist_names if "theme" in name.lower()],
        )

    isolated = tmp_path / "isolated"
    isolated.mkdir()
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(isolated)

    code = SCRUB_SNIPPET + (
        "import json; from lue import theme; "
        "print(json.dumps(theme.list_themes()))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(isolated)
    listed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert listed.returncode == 0, listed.stdout + listed.stderr
    names = set(json.loads(listed.stdout.strip().splitlines()[-1]))
    assert set(PRESETS) <= names, (names, listed.stderr)
    assert "No built-in themes found" not in (listed.stdout + listed.stderr)


@pytest.mark.integration
def test_installed_cli_list_themes_and_real_preset_content(tmp_path):
    """Installed `lue --list-themes` lists presets; preset files carry real content.

    The existing test only checks list_themes() via the Python API. This drives
    the actual CLI --list-themes entry point from an isolated wheel extraction
    and then loads/applies a preset from that same artifact, checking the
    contract's grey78 literal. It kills a wheel that contains empty/placeholder
    theme files or a packaging that omits the CLI listing path.
    """
    source = tmp_path / "src"
    shutil.copytree(
        REPO,
        source,
        ignore=shutil.ignore_patterns(".git", "*.egg-info", "__pycache__", ".pytest_cache"),
    )
    dist = tmp_path / "dist"
    dist.mkdir()
    build = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(dist),
        ],
        cwd=source,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    wheel = next(dist.glob("*.whl"))
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(isolated)

    code = SCRUB_SNIPPET + """
import json, sys
from lue.__main__ import cli
try:
    sys.argv = ['lue', '--list-themes']
    cli()
except SystemExit:
    pass
from lue import theme, ui
spec, _w = theme.build_theme('black', environ={}, strict=False)
theme.apply_theme(spec)
colors = ui.COLORS
black = theme.load_theme('black')
sys.stdout.write('RESULT=' + json.dumps({
    'listed': theme.list_themes(),
    'black_name': black.get('meta', {}).get('name'),
    'black_text_highlight': black.get('colors', {}).get('text_highlight'),
    'applied_text_highlight': colors['text_highlight'] if isinstance(colors, dict)
        else getattr(colors, 'TEXT_HIGHLIGHT', '<missing>'),
}) + '\\n')
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(isolated)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "No built-in themes found" not in combined, combined
    for preset in PRESETS:
        assert preset in combined, (preset, combined[-2000:])

    payload_line = next(
        (line for line in result.stdout.splitlines() if line.startswith("RESULT=")), None
    )
    assert payload_line is not None, combined
    payload = json.loads(payload_line.split("=", 1)[1])
    assert set(PRESETS) <= set(payload["listed"]), payload
    assert payload["black_name"] == "black", payload
    assert payload["black_text_highlight"] == "grey78", payload
    assert payload["applied_text_highlight"] == "grey78", payload
