"""HAP-4: a pre-warmed standby agy child lets a brand-new conversation skip the cold spawn + initialize."""

from __future__ import annotations

import importlib
import json
import os
import shlex
import sys
import threading
import types

import pytest

import antigravity_acp_mcp.client as facade

from ._support import FAKE_AGY

IDLE_TTL_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_IDLE_TTL_SECONDS"
MAX_IDLE_WARM_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_IDLE_WARM"
PREWARM_STANDBY_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_PREWARM_STANDBY_COUNT"
MODELS = [{"modelId": "fake-model-a"}]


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


@pytest.fixture
def entry(monkeypatch):
    """HAP-13: the parked profile module over an empty registry table; returns (module, registered profiles)."""
    registered: list = []

    class StubProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    providers = types.ModuleType("providers")
    providers.register_provider = registered.append
    base = types.ModuleType("providers.base")
    base.ProviderProfile = StubProfile
    monkeypatch.setitem(sys.modules, "providers", providers)
    monkeypatch.setitem(sys.modules, "providers.base", base)
    monkeypatch.delitem(sys.modules, "antigravity_acp_mcp._plugin_entry", raising=False)
    monkeypatch.setattr(facade, "_registries", {})
    monkeypatch.setattr(facade, "_registry_env_states", {})
    for var in ("HERMES_ANTIGRAVITY_ACP_MCP_COMMAND", "HERMES_ANTIGRAVITY_ACP_COMMAND", "HERMES_ANTIGRAVITY_ACP_ARGS"):
        monkeypatch.delenv(var, raising=False)
    return importlib.import_module("antigravity_acp_mcp._plugin_entry"), registered


def _profile(entry, command=sys.executable, args=None):
    module, _ = entry
    if args is None:
        args = [FAKE_AGY, json.dumps({"available_models": MODELS})]
    return module.AntigravityAcpMcpProfile(name="antigravity-acp", base_url="acp://antigravity",
                                           process_command=command, process_args=tuple(args))


class _Opened(Exception):
    pass


def _first_turn_registry(monkeypatch, client):
    """The registry the client's first turn opens; the turn stops right there."""
    opened = []
    real = facade._registry

    def capture(*args, **kwargs):
        opened.append(real(*args, **kwargs))
        raise _Opened

    monkeypatch.setattr(facade, "_registry", capture)
    with pytest.raises(_Opened):
        client._create_chat_completion(model="fake-model-a", messages=[{"role": "user", "content": "hi"}])
    return opened[0]


def test_create_client_prewarms_the_standby_the_first_turn_adopts(spawns, entry, monkeypatch):
    client = _profile(entry).create_client()
    assert len(facade._registries) == 1, "no standby is warming before the first turn"
    (reg,) = facade._registries.values()
    _drain(reg)
    assert _first_turn_registry(monkeypatch, client) is reg  # the very key _create_chat_completion opens
    conn = reg.get("first-chat")._connection()
    assert conn is spawns[0][1] and all(background for background, _ in spawns)  # zero cold spawn


@pytest.mark.parametrize(
    ("command", "env"),
    [
        (None, {PREWARM_STANDBY_ENV: "0"}),
        (None, {IDLE_TTL_ENV: "0"}),
        (None, {MAX_IDLE_WARM_ENV: "0"}),
        ("antigravity-acp-mux", {}),  # installed, but mux lanes bind their affinity at spawn time
        ("missing-agy", {}),
    ],
    ids=["standby-count-0", "idle-ttl-0", "max-idle-warm-0", "mux", "missing-binary"],
)
def test_entry_points_warm_nothing_when_prewarm_cannot_apply(spawns, entry, monkeypatch, tmp_path, command, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if command is not None:
        launcher = tmp_path / command
        if command != "missing-agy":
            launcher.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            launcher.chmod(0o755)
        command = str(launcher)
    profile = _profile(entry, command or sys.executable)
    assert isinstance(profile.create_client(), facade.AntigravityAcpMcpClient)
    if command is None:
        assert profile.discover_models() == [{"id": "fake-model-a"}]
    assert facade._registries == {} and spawns == []


def test_a_failing_launch_resolution_never_breaks_the_entry_points(spawns, entry, monkeypatch):
    profile = _profile(entry)

    def broken(*_args, **_kwargs):
        raise RuntimeError("broken profile policy")

    monkeypatch.setattr(facade._plugin_config, "resolve_launch", broken)
    assert isinstance(profile.create_client(), facade.AntigravityAcpMcpClient)
    assert profile.discover_models() is None  # discovery already fails closed on its own
    assert facade._registries == {} and spawns == []


def test_import_registration_and_direct_client_construction_warm_nothing(spawns, entry):
    module, registered = entry
    module.register_parked_profiles(stored_process_command=sys.executable, stored_process_args=(FAKE_AGY, "{}"))
    facade.AntigravityAcpMcpClient(acp_command=sys.executable, acp_args=[FAKE_AGY, "{}"])
    assert len(registered) == 1 and facade._registries == {} and spawns == []


MAX_SESSIONS_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_SESSIONS_PER_CONN"


def _launch(tmp_path, native: bool, **behaviour):
    """``(command, args)`` serving the fake agy: native ``agy acp`` (a POSIX ``agy`` script) or a non-native launch."""
    log = tmp_path / "agy.log"
    spec = json.dumps({"available_models": MODELS, "log": str(log), "log_init": True, "session_close": True,
                       **behaviour})
    if not native:
        return sys.executable, [FAKE_AGY, spec], log
    agy = tmp_path / "bin" / "agy"
    agy.parent.mkdir(exist_ok=True)
    agy.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(FAKE_AGY)} {shlex.quote(spec)}\n",
                   encoding="utf-8")
    agy.chmod(0o755)
    return str(agy), ["acp"], log


def _log_events(log) -> list[str]:
    return [json.loads(line)["ev"] for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


posix_only = pytest.mark.skipif(os.name == "nt", reason="a POSIX shell script stands in for the native agy binary")


@posix_only
@pytest.mark.parametrize(("native", "expected"), [(True, ["init", "new", "close_session"]), (False, ["init"])],
                         ids=["native-agy", "non-native"])
def test_native_standby_boots_the_backend_with_a_closed_probe_session(tmp_path, native, expected):
    """HAP-15: native agy boots its backend on the first session/new, so its standby opens and closes one."""
    command, args, log = _launch(tmp_path, native)
    reg = facade._registry(command, args, owner_home=str(tmp_path), isolated_home="", source_env={})
    try:
        _drain(reg)
        assert len(reg._standby) == 1
        assert _log_events(log) == expected
    finally:
        reg.close_all()


@pytest.fixture
def started_children(monkeypatch):
    """Count temporary and registry-owned launches of the fake ACP server."""
    spawned = []
    start = facade.AcpConnection.start

    def record(conn):
        start(conn)
        spawned.append(conn)

    monkeypatch.setattr(facade.AcpConnection, "start", record)
    return spawned


@posix_only
def test_a_failed_probe_session_closes_the_child_and_leaves_standby_empty(tmp_path, started_children):
    command, args, log = _launch(tmp_path, True, new_error={"code": -32000, "message": "Authentication required"})
    reg = facade._registry(command, args, owner_home=str(tmp_path), isolated_home="", source_env={})
    try:
        _drain(reg)
        assert _log_events(log) == ["init", "new"]
        assert not reg._standby
        (conn,) = started_children
        assert conn.exited and not os.path.exists(conn.cwd)
    finally:
        reg.close_all()


@pytest.mark.parametrize("native", [pytest.param(True, marks=posix_only), False], ids=["native-agy", "non-native"])
def test_cold_discovery_hands_its_only_child_to_the_first_turn(entry, tmp_path, started_children, native):
    command, args, log = _launch(tmp_path, native, script=[[{"text": "hello"}]])
    profile = _profile(entry, command, args)
    assert profile.discover_models() == [{"id": "fake-model-a"}]
    (reg,) = facade._registries.values()
    _drain(reg)
    assert len(started_children) == 1
    child = started_children[0]
    assert reg._standby[0].conn is child and not child.exited
    assert _log_events(log) == ["init", "new", "close_session"]
    if native:
        assert "--gemini-dir" in child._argv and "--agent" in child._argv
    client = profile.create_client()
    reply = client.chat.completions.create(model="fake-model-a", messages=[{"role": "user", "content": "hi"}])
    assert reply.choices[0].message.content == "hello"
    (conv,) = reg._conversations.values()
    assert conv.conn is child and conv.cwd == child.cwd
    client.close()


@pytest.mark.parametrize("limit", [1, 2])
def test_non_native_discovery_probe_counts_toward_recycling(entry, tmp_path, monkeypatch, limit):
    monkeypatch.setenv(MAX_SESSIONS_ENV, str(limit))
    command, args, log = _launch(tmp_path, False, script=[[{"text": "hello"}]])
    profile = _profile(entry, command, args)
    assert profile.discover_models() == [{"id": "fake-model-a"}]
    (reg,) = facade._registries.values()
    child = reg._standby[0].conn
    client = profile.create_client()
    client.chat.completions.create(model="fake-model-a", messages=[{"role": "user", "content": "hi"}])
    (conv,) = reg._conversations.values()
    _drain(reg)
    assert _log_events(log).count("new") == 2
    if limit == 1:
        assert conv.conn is not child
    else:
        assert conv.conn is child
        assert conv._connection("fake-model-a") is not child
    assert child.exited and not os.path.exists(child.cwd)
    client.close()


@posix_only
def test_uncached_discovery_probes_a_full_standby_without_another_launch(entry, tmp_path, monkeypatch, started_children):
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_DISCOVERY_TTL_SECONDS", "0")
    command, args, log = _launch(tmp_path, True)
    profile = _profile(entry, command, args)
    client = profile.create_client()
    (reg,) = facade._registries.values()
    _drain(reg)
    assert profile.discover_models() == [{"id": "fake-model-a"}]
    _drain(reg)
    assert _log_events(log).count("new") == 2
    assert started_children == [reg._standby[0].conn]
    client.close()


@pytest.mark.parametrize("outcome", ["disabled", "failed", "empty"])
def test_discovery_discards_unusable_standby(entry, tmp_path, monkeypatch, started_children, outcome):
    if outcome == "disabled":
        monkeypatch.setenv(PREWARM_STANDBY_ENV, "0")
    error = {"code": -32000, "message": "Authentication required"} if outcome == "failed" else None
    command, args, log = _launch(tmp_path, False, new_error=error, available_models=[] if outcome == "empty" else MODELS)
    profile = _profile(entry, command, args)
    assert profile.discover_models() == ([{"id": "fake-model-a"}] if outcome == "disabled" else None)
    for reg in facade._registries.values():
        _drain(reg)
        assert not reg._standby
    assert "new" in _log_events(log)
    (child,) = started_children
    assert child.exited and not os.path.exists(child.cwd)


@posix_only
@pytest.mark.parametrize("warmed_by", ["native-standby", "turn"])
def test_discover_models_reuses_rows_a_warm_up_or_turn_already_fetched(entry, monkeypatch, tmp_path, warmed_by):
    """HAP-15: the standby probe and live session/new fill the cache discover_models() reads: no second child."""
    if warmed_by == "native-standby":
        command, args, log = _launch(tmp_path, True)
        profile = _profile(entry, command, args)
        client = profile.create_client()
        (reg,) = facade._registries.values()
        _drain(reg)
    else:
        monkeypatch.setenv(PREWARM_STANDBY_ENV, "0")
        command, args, log = _launch(tmp_path, False, script=[[{"text": "hi"}]])
        profile = _profile(entry, command, args)
        client = profile.create_client()
        client.chat.completions.create(model="fake-model-a", messages=[{"role": "user", "content": "hi"}])
    assert _log_events(log).count("init") == 1
    assert profile.discover_models() == [{"id": "fake-model-a"}]
    assert _log_events(log).count("init") == 1  # answered from the shared cache, no throwaway child
    client.close()


@pytest.mark.parametrize(
    ("command", "env", "config", "limit"),
    [
        ("agy", {}, None, 32),  # native agy acp: no per-session child to bound
        ("agy", {MAX_SESSIONS_ENV: "5"}, None, 5),
        ("agy", {}, 4, 4),
        ("acp-server", {}, None, 3),  # agy_acp_server 1.5.2 leaks a child per session/new
    ],
    ids=["native-default", "native-env-override", "native-config-override", "non-native"],
)
def test_native_agy_recycles_its_warm_child_after_32_sessions_unless_overridden(
    spawns, tmp_path, monkeypatch, command, env, config, limit
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    real_setting = facade._plugin_config.get_setting
    monkeypatch.setattr(facade._plugin_config, "get_setting",
                        lambda key, *a, **k: config if key == "max_sessions_per_conn" else real_setting(key, *a, **k))
    args = ["acp"] if command == "agy" else [str(tmp_path)]
    reg = facade._registry(command, args, owner_home=str(tmp_path), isolated_home="",
                           source_env={PREWARM_STANDBY_ENV: "0"})
    conv = reg.get("chat")
    first = conv._connection()
    conv._conn_sessions = limit - 1
    assert conv._connection() is first
    conv._conn_sessions = limit
    assert conv._connection() is not first and first.closed
