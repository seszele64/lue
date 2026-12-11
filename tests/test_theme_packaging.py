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
