"""HAP-9: native ``agy acp`` 1.5.26+ ignores ``_meta.antigravity.disabledTools`` and loads ``~/.gemini``.

The parked client launches it with an isolated ``--gemini-dir`` whose ``hermes-parked`` agent disables every
native tool; this file proves that profile's contents, permissions and reuse.
"""

from __future__ import annotations

import os
import stat

import pytest

from antigravity_acp_mcp.client import ensure_native_agy_parked_profile
from antigravity_acp_mcp.session import NATIVE_TOOLS


def _frontmatter(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "---"
    return lines[1:lines.index("---", 1)]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_parked_profile_disables_every_native_tool_privately_and_is_reused(tmp_path):
    profile = ensure_native_agy_parked_profile(tmp_path)

    assert profile == tmp_path / "cache" / "agy-parked-profile"
    agent = profile / "agents" / "hermes-parked.md"
    head = _frontmatter(agent)
    assert {"name: hermes-parked", "tools: []", "disabledTools:"} <= set(head)
    assert [line[4:] for line in head if line.startswith("  - ")] == NATIVE_TOOLS
    assert {"read_file", "write_file", "edit_file", "run_command", "update_steps"} <= set(NATIVE_TOOLS)
    for directory in (profile, profile / "agents"):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(agent.stat().st_mode) == 0o600

    written = agent.stat()
    assert ensure_native_agy_parked_profile(tmp_path) == profile
    assert (agent.stat().st_ino, agent.stat().st_mtime_ns) == (written.st_ino, written.st_mtime_ns)

    agent.write_text("---\nname: hermes-parked\n---\n", encoding="utf-8")
    ensure_native_agy_parked_profile(tmp_path)
    assert [line[4:] for line in _frontmatter(agent) if line.startswith("  - ")] == NATIVE_TOOLS
    assert sorted(p.name for p in agent.parent.iterdir()) == ["hermes-parked.md"]  # no temp file left behind


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
@pytest.mark.parametrize("logged_in", [False, True])
def test_parked_profile_upgrades_an_empty_login_store_but_keeps_one_with_a_token(tmp_path, logged_in):
    """HAP-14: pre-fix installs left an empty ``antigravity-cli`` dir that agy read instead of the login."""
    home = tmp_path / "home"
    link = ensure_native_agy_parked_profile(tmp_path, app_data_home=home) / "antigravity-cli"
    link.unlink()
    link.mkdir()  # what agy leaves when it runs without the link
    if logged_in:
        (link / "antigravity-oauth-token").write_text("token", encoding="utf-8")

    ensure_native_agy_parked_profile(tmp_path, app_data_home=home)

    assert link.is_symlink() != logged_in
    if logged_in:
        assert (link / "antigravity-oauth-token").read_text(encoding="utf-8") == "token"
    else:
        assert link.resolve() == (home / ".gemini" / "antigravity-cli").resolve()


def test_parked_profile_still_launches_when_symlinks_are_refused(tmp_path, monkeypatch, caplog):
    def refuse(*_args, **_kwargs):
        raise OSError("symbolic link privilege not held")

    monkeypatch.setattr(os, "symlink", refuse)

    profile = ensure_native_agy_parked_profile(tmp_path, app_data_home=tmp_path / "home")

    assert (profile / "agents" / "hermes-parked.md").is_file()
    assert not (profile / "antigravity-cli").exists()
    assert "symbolic link privilege not held" in caplog.text
