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
