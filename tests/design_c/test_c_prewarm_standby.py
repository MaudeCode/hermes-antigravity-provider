"""HAP-4: a pre-warmed standby agy child lets a brand-new conversation skip the cold spawn + initialize."""

from __future__ import annotations

import os
import threading

import pytest

import antigravity_acp_mcp.client as facade

MAX_IDLE_WARM_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_IDLE_WARM"
PREWARM_STANDBY_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_PREWARM_STANDBY_COUNT"


class FakeConn:
    def __init__(self, cwd: str) -> None:
        self.cwd = cwd
        self.exited = False
        self.closed = False

    def close(self) -> None:
        self.closed = self.exited = True


@pytest.fixture
def spawns(monkeypatch):
    """Every child the registry spawns, as (spawned on the pre-warm thread, conn)."""
    made: list[tuple[bool, FakeConn]] = []

    def factory(*_args, **_kwargs):
        def spawn(key, cwd, model=None):
            conn = FakeConn(cwd)
            made.append((threading.current_thread().name == "acp-parked-prewarm", conn))
            return conn
        return spawn

    monkeypatch.setattr(facade, "_spawn_factory", factory)
    return made


def _registry(tmp_path, command="acp-server", env=None):
    return facade._registry(command, [str(tmp_path)], owner_home=str(tmp_path), isolated_home="",
                            source_env=dict(env or {}))


def _drain(reg) -> None:
    """Join the registry's pre-warm worker until no warm-up is pending."""
    while (thread := getattr(reg, "_prewarm_thread", None)) is not None:
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "standby pre-warm did not finish"


def test_new_conversation_adopts_the_prewarmed_standby_without_a_cold_spawn(spawns, tmp_path):
    reg = _registry(tmp_path)
    _drain(reg)
    conv = reg.get("brand-new-chat")
    own_cwd = conv.cwd
    conn = conv._connection()
    assert [c for background, c in spawns if not background] == []  # nothing spawned on the turn's thread
    assert conn is spawns[0][1] and conv.cwd == conn.cwd and not os.path.exists(own_cwd)
    _drain(reg)
    assert [background for background, _ in spawns] == [True, True]  # replenished in the background
    assert reg._standby[0].conn is spawns[1][1]


@pytest.mark.parametrize("staleness", ["exited", "expired"])
def test_stale_standby_is_discarded_and_the_turn_spawns_cold(spawns, tmp_path, staleness):
    reg = _registry(tmp_path)
    _drain(reg)
    stale = reg._standby[0]
    if staleness == "exited":
        stale.conn.exited = True
    else:
        stale.created_at -= reg._limits()[0]  # aged exactly one idle TTL
    conn = reg.get("brand-new-chat")._connection()
    assert stale.conn.closed and not os.path.exists(stale.cwd)
    assert [background for background, c in spawns if c is conn] == [False]


@pytest.mark.parametrize(
    ("command", "env"),
    [
        ("acp-mux", {}),  # mux lanes bind ACP_MUX_AFFINITY / ACP_MUX_MODEL at spawn time
        ("acp-server", {PREWARM_STANDBY_ENV: "0"}),
        ("acp-server", {MAX_IDLE_WARM_ENV: "0"}),
    ],
    ids=["mux", "standby-count-0", "max-idle-warm-0"],
)
def test_no_standby_is_spawned_when_prewarm_does_not_apply(spawns, tmp_path, command, env):
    reg = _registry(tmp_path, command, env)
    conv = reg.get("chat")
    conv._connection()
    reg.note_idle(conv)
    _drain(reg)
    assert [background for background, _ in spawns] == [False]


def test_standby_counts_toward_max_idle_warm(spawns, tmp_path):
    reg = _registry(tmp_path, env={MAX_IDLE_WARM_ENV: "2"})
    _drain(reg)
    older = reg.get("a")
    older._connection()  # claims the first standby
    _drain(reg)
    newer = reg.get("b")
    newer._connection()  # claims the second; its replacement pushes the idle total past the cap
    _drain(reg)
    assert older.closed and not newer.closed and len(reg._standby) == 1


def test_close_all_closes_standby_children_and_removes_their_cwds(spawns, tmp_path):
    reg = _registry(tmp_path)
    _drain(reg)
    standby = spawns[0][1]
    reg.close_all()
    assert standby.closed and not os.path.exists(standby.cwd)
    conv = reg.get("after-shutdown")
    reg.note_idle(conv)
    _drain(reg)
    assert len(spawns) == 1  # a closed registry never pre-warms again


def test_idle_reaper_drains_an_idle_registry_to_zero_children_until_traffic_returns(spawns, tmp_path):
    reg = _registry(tmp_path)
    try:
        _drain(reg)
        conv = reg.get("chat")
        conv._connection()  # adopts the standby; a replacement warms in the background
        reg.note_idle(conv)
        _drain(reg)
        ttl = reg._limits()[0]
        conv.last_used -= ttl  # both the idle chat and its standby are now one idle TTL old
        reg._standby[0].created_at -= ttl
        spawned = len(spawns)
        assert reg._reap_from_timer() is None  # nothing left to expire, so the timer does not re-arm
        _drain(reg)
        assert len(spawns) == spawned  # no replacement standby for a registry nobody is using
        assert not reg._standby and not reg._conversations
        assert conv.closed and all(c.closed for _, c in spawns)
        reg.get("next-chat")._connection()  # the next turn spawns cold and resumes pre-warming
        _drain(reg)
        assert [background for background, _ in spawns[spawned:]] == [False, True]
    finally:
        reg.close_all()
