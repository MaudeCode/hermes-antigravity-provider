"""Release version metadata must agree across files and never lag a shipped tag.

Class: hand-synced release metadata drifted repeatedly — a6d29f8 re-aligned
v0.9.0 release metadata, 2cb8915 shipped while plugin.yaml and the catalog
draft still declared 0.9.0 although the release line had reached v0.9.2, and
091c3ad re-synced 0.9.3 -> 0.9.4 by hand. plugin.yaml is the canonical
declaration the installer reads; every current-release pin elsewhere must
match it, and no declaration may sit below the highest release tag already
cut (a code change must not keep claiming an older version — same failure
shape the content-derived mux bundle version killed for the mux).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_MANIFEST = ROOT / "hermes-plugin" / "antigravity-acp" / "plugin.yaml"
CATALOG_DRAFT = ROOT / "docs" / "plugin-catalog-entry.draft.yaml"
README = ROOT / "README.md"

SEMVER = r"\d+\.\d+\.\d+"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _manifest_version(text: str, label: str) -> str:
    match = re.search(rf"(?m)^version:\s*[\"']?({SEMVER})[\"']?\s*$", text)
    assert match, f"{label} must declare a top-level `version: <semver>`"
    return match.group(1)


def _plugin_version() -> str:
    return _manifest_version(_read(PLUGIN_MANIFEST), "plugin.yaml")


def _readme_pin(pattern: str, label: str, *, required: bool = True) -> str | None:
    matches = re.findall(pattern, _read(README))
    if not matches and not required:
        return None
    assert matches, f"README has no {label} pin matching {pattern!r}"
    assert len(set(matches)) == 1, f"README {label} pins disagree: {sorted(set(matches))}"
    return matches[0]


def test_catalog_draft_matches_plugin_manifest():
    declared = _plugin_version()
    draft = _manifest_version(_read(CATALOG_DRAFT), "plugin-catalog-entry.draft.yaml")
    assert draft == declared, (
        "docs/plugin-catalog-entry.draft.yaml must carry the same version as "
        f"hermes-plugin/antigravity-acp/plugin.yaml ({declared})"
    )


def test_readme_current_release_pins_match_plugin_manifest():
    declared = _plugin_version()
    standalone = _readme_pin(
        rf"\|\s*Standalone\s*\|\s*\[v({SEMVER})\]\([^)]+/releases(?:/tag/v{SEMVER})?\)",
        "standalone status",
    )
    disclosure = _readme_pin(rf"result for v({SEMVER})", "current-release disclosure")
    standalone_note = _readme_pin(rf"standalone ({SEMVER}) pins", "standalone install note")
    clone = _readme_pin(rf"git clone --branch v({SEMVER})", "clone --branch", required=False)
    tag_link = _readme_pin(rf"releases/tag/v({SEMVER})", "release tag link", required=False)
    for label, value in (
        ("standalone status", standalone),
        ("disclosure", disclosure),
        ("standalone install note", standalone_note),
        ("clone --branch", clone),
        ("release tag link", tag_link),
    ):
        if value is None:
            continue
        assert value == declared, (
            f"README {label} pin v{value} does not match the canonical "
            f"hermes-plugin/antigravity-acp/plugin.yaml version {declared}; "
            "bump every current-release pin in the same commit"
        )


def _highest_release_tag() -> tuple[int, ...] | None:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "tag", "--list", "v[0-9]*"],
        capture_output=True, text=True, check=True,
    )
    versions = [
        tuple(int(part) for part in tag[1:].split("."))
        for tag in result.stdout.split()
        if re.fullmatch(rf"v{SEMVER}", tag)
    ]
    return max(versions) if versions else None


def test_declared_version_never_lags_highest_release_tag():
    highest = _highest_release_tag()
    if highest is None:
        pytest.skip("no release tags available in this checkout")
    declared = tuple(int(part) for part in _plugin_version().split("."))
    assert declared >= highest, (
        f"hermes-plugin/antigravity-acp/plugin.yaml declares {'.'.join(map(str, declared))} "
        f"but release v{'.'.join(map(str, highest))} is already tagged; "
        "sync the version metadata in the release commit"
    )
