"""Contract tests for Settings > Plugins UI config resolution across both engines.

Verifies the precedence contract on every schema-declared setting:
    explicit argument > HERMES_ANTIGRAVITY_ACP_* env > config.yaml > code default

Also verifies the pure-stdlib YAML fallback parser (used in minimal CI
environments without PyYAML), candidate plugin-id resolution, invalid type and
bounds rejection, and immediate live reflection when config.yaml updates.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
import uuid
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "hermes-plugin" / "antigravity-acp"
PARKED_DIR = PLUGIN_DIR / "parked"


def _load_pkg(monkeypatch, hermes_home: Path | None = None, *, pkg_name: str | None = None):
    if hermes_home is not None:
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    class FakeProviderProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    providers = types.ModuleType("providers")
    providers.register_provider = lambda *a, **k: None
    providers_base = types.ModuleType("providers.base")
    providers_base.ProviderProfile = FakeProviderProfile
    monkeypatch.setitem(sys.modules, "providers", providers)
    monkeypatch.setitem(sys.modules, "providers.base", providers_base)

    mod_name = pkg_name or f"agy_plugin_cfg_{uuid.uuid4().hex}"
    for name in list(sys.modules):
        if name == mod_name or name.startswith(mod_name + "."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    spec = importlib.util.spec_from_file_location(
        mod_name,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, module)
    spec.loader.exec_module(module)
    return mod_name, module


def _load_standalone_parked(monkeypatch, hermes_home: Path | None = None):
    if hermes_home is not None:
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    pkg_name = "antigravity_acp_mcp"
    for name in list(sys.modules):
        if name == pkg_name or name.startswith(pkg_name + "."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    pkg = types.ModuleType(pkg_name)
    pkg.__file__ = str(PARKED_DIR / "__init__.py")
    pkg.__path__ = [str(PARKED_DIR)]
    pkg.__package__ = pkg_name
    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    pc = importlib.import_module(f"{pkg_name}.plugin_config")
    pc.reset_cache()
    return pkg_name, pc


def _write_config(hermes_home: Path, text: str) -> Path:
    hermes_home.mkdir(parents=True, exist_ok=True)
    path = hermes_home / "config.yaml"
    path.write_text(text, encoding="utf-8")
    stat = path.stat()
    # Bump mtime explicitly so rapid same-second writes in tests always change the stat key.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    return path


def _bump_write(path: Path, text: str) -> None:
    prev = path.stat() if path.exists() else None
    path.write_text(text, encoding="utf-8")
    if prev is not None:
        now = path.stat()
        new_ns = max(now.st_mtime_ns, prev.st_mtime_ns + 1_000_000)
        os.utime(path, ns=(now.st_atime_ns, new_ns))


def _clear_acp_env(monkeypatch) -> None:
    for key in list(os.environ):
        if key.startswith("HERMES_ANTIGRAVITY_ACP_"):
            monkeypatch.delenv(key, raising=False)


def test_stdlib_yaml_parser_handles_real_config_shapes(monkeypatch, tmp_path) -> None:
    home = tmp_path / "hermes"
    _load_standalone_parked(monkeypatch, home)
    pc = sys.modules["antigravity_acp_mcp.plugin_config"]
    monkeypatch.setattr(pc, "yaml", None)

    _write_config(
        home,
        "# Top comment\n"
        "model:\n"
        "  default: some-model\n"
        "tools:\n"
        "  enabled:\n"
        "    - terminal\n"
        "    - web_search\n"
        "notes: |\n"
        "  multiline block text\n"
        "  with: colons\n"
        "plugins:\n"
        "  disabled: []\n"
        "  entries:\n"
        "    \"model-providers/antigravity-acp\":\n"
        "      enabled: true\n"
        "      settings:\n"
        "        max_idle_warm: 7\n"
        "        idle_ttl_seconds: 120.5  # inline comment\n"
        "        trace: true\n"
        "        thinking_level: \"high\"\n"
        "trailing:\n"
        "- zero_indent_list_item\n",
    )
    assert pc.get_setting("max_idle_warm") == 7
    assert pc.get_setting("idle_ttl_seconds") == 120.5
    assert pc.get_setting("trace") is True
    assert pc.get_setting("thinking_level") == "high"


def test_malformed_and_nondict_yaml_fail_safe_to_empty(monkeypatch, tmp_path) -> None:
    home = tmp_path / "hermes"
    _load_standalone_parked(monkeypatch, home)
    pc = sys.modules["antigravity_acp_mcp.plugin_config"]
    cfg = _write_config(home, "plugins:\n\tbad_tab: 1\n")
    for parser_mode in (pc.yaml, None):
        monkeypatch.setattr(pc, "yaml", parser_mode)
        _bump_write(cfg, "plugins:\n\tbad_tab: 1\n")
        assert pc.get_setting("max_idle_warm") is None

        _bump_write(cfg, "- top_level_list_not_mapping\n")
        assert pc.get_setting("max_idle_warm") is None

        _bump_write(cfg, "plugins: [unclosed\n")
        assert pc.get_setting("max_idle_warm") is None

        _bump_write(cfg, "plugins:\n  entries: not-a-mapping\n")
        assert pc.get_setting("max_idle_warm") is None


def test_candidate_plugin_ids_and_live_reload(monkeypatch, tmp_path) -> None:
    home = tmp_path / "hermes"
    _clear_acp_env(monkeypatch)
    mod_name, _ = _load_pkg(monkeypatch, home)
    pc = sys.modules[f"{mod_name}.parked.plugin_config"]
    pc.reset_cache()

    cfg = _write_config(
        home,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        max_idle_warm: 2\n"
        "    \"model-providers/antigravity-acp\":\n"
        "      settings:\n"
        "        max_idle_warm: 9\n"
        "        idle_ttl_seconds: 90.0\n",
    )
    # Catalog id comes first when not running from inside a standalone plugins path.
    assert pc.get_setting("max_idle_warm") == 2
    # Missing key in first entry still merges from secondary canonical id.
    assert pc.get_setting("idle_ttl_seconds") == 90.0

    # Updating config.yaml takes effect immediately on the next call.
    _bump_write(
        cfg,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp:\n"
        "      settings:\n"
        "        max_idle_warm: 5\n",
    )
    assert pc.get_setting("max_idle_warm") == 5


def test_all_settings_type_range_and_precedence_guards(monkeypatch, tmp_path) -> None:
    home = tmp_path / "hermes"
    _clear_acp_env(monkeypatch)
    mod_name, plugin = _load_pkg(monkeypatch, home)
    pc = sys.modules[f"{mod_name}.parked.plugin_config"]
    pc.reset_cache()

    client_mod = importlib.import_module(f"{mod_name}.client")
    conv_state_mod = importlib.import_module(f"{mod_name}.conversation_state")
    limit_state_mod = importlib.import_module(f"{mod_name}.native_limit_state")
    trace_mod = importlib.import_module(f"{mod_name}.request_trace")
    parked_entry = importlib.import_module(f"{mod_name}.parked._plugin_entry")
    parked_client = importlib.import_module(f"{mod_name}.parked.client")
    parked_conv = importlib.import_module(f"{mod_name}.parked.conversation")

    cfg = _write_config(
        home,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        thinking_level: \"xhigh\"\n"
        "        max_idle_warm: 2\n"
        "        prewarm_standby_count: 3\n"
        "        idle_ttl_seconds: 45.5\n"
        "        max_sessions_per_conn: 5\n"
        "        step_deadline_seconds: 42.5\n"
        "        collect_window_seconds: 0.2\n"
        "        initialize_timeout_seconds: 12.5\n"
        "        discovery_ttl_seconds: 123.0\n"
        "        max_failovers: 2\n"
        "        warm_max_total: 4\n"
        "        warm_max_per_key: 1\n"
        "        warm_ttl_seconds: 18.5\n"
        "        rate_limit_retries: 5\n"
        "        probe_timeout_seconds: 25.0\n"
        "        discovery_timeout_seconds: 35.0\n"
        "        state_ttl_seconds: 3600\n"
        "        state_max_entries: 64\n"
        "        limit_ttl_seconds: 7200\n"
        "        trace: true\n"
        "        trace_silence_seconds: 15.0\n",
    )

    # 1. Config values take effect when env is unset.
    assert parked_client.thinking_level("low") == "xhigh"
    assert client_mod._desired_thinking_level("low") == ("high", "config")
    assert parked_conv.Registry(lambda k, c: None)._limits() == (45.5, 2)
    assert parked_conv.Registry(lambda k, c: None)._prewarm_standby_count() == 3
    conv = parked_conv.Conversation("k1", lambda k, c: None, cwd=str(tmp_path))
    assert conv._max_sessions_per_conn() == 5
    assert conv.step_deadline == 42.5
    assert conv.collect_window == 0.2
    assert conv.max_failovers == 2
    assert parked_client.max_failovers() == 2
    assert parked_entry._discovery_ttl() == 123.0
    assert client_mod._effective_warm_max_total() == 4
    assert client_mod._effective_warm_max_per_key() == 1
    assert client_mod._effective_warm_idle_ttl() == 18.5
    assert plugin._rate_limit_retries() == 5
    assert client_mod.AntigravityACPClient(acp_cwd=str(tmp_path))._rate_limit_retries == 5
    assert conv_state_mod.ConversationStateRegistry._ttl_seconds() == 3600
    assert conv_state_mod.ConversationStateRegistry._max_entries() == 64
    assert limit_state_mod.NativeLimitRegistry._ttl_seconds() == 7200
    assert trace_mod.trace_enabled() is True
    assert trace_mod.silence_seconds() == 15.0

    # Check Replay profile probe & discovery timeouts honor config.yaml, and explicit wins.
    budgets = {}

    class BudgetClient:
        def list_models(self, *, timeout_seconds):
            budgets["probe"] = timeout_seconds
            return ["fake-model-a"]

        def session_model_surface(self, *, timeout_seconds):
            budgets["discovery"] = timeout_seconds
            return ([{"value": "fake-model-a", "name": "Fake Model A"}], [])

        def close(self):
            pass

    monkeypatch.setattr(plugin.antigravity_acp_replay, "create_client", lambda **kw: BudgetClient())
    plugin.antigravity_acp_replay._login_probe_cache = None
    plugin.antigravity_acp_replay._models_cache = None
    assert plugin.antigravity_acp_replay._probe_login_state() is True
    assert budgets["probe"] == 25.0
    assert plugin.antigravity_acp_replay.discover_models() is not None
    assert budgets["discovery"] == 35.0
    plugin.antigravity_acp_replay._login_probe_cache = None
    assert plugin.antigravity_acp_replay._probe_login_state(timeout_seconds=9.5) is True
    assert budgets["probe"] == 9.5

    # 2. Explicit args override config.yaml.
    explicit_conv = parked_conv.Conversation(
        "k-exp", lambda k, c: None, step_deadline=11.0, max_failovers=0, max_sessions_per_conn=8,
        collect_window=0.0, cwd=str(tmp_path),
    )
    assert explicit_conv.step_deadline == 11.0
    assert explicit_conv.collect_window == 0.0
    assert explicit_conv.max_failovers == 0
    assert explicit_conv._max_sessions_per_conn() == 8
    explicit_reg = parked_conv.Registry(lambda k, c: None, idle_ttl=5.0, max_idle_warm=1, max_failovers=0)
    assert explicit_reg._limits() == (5.0, 1)
    assert explicit_reg.get("k2").max_failovers == 0
    assert client_mod.AntigravityACPClient(acp_cwd=str(tmp_path), rate_limit_retries=0)._rate_limit_retries == 0

    # 3. Environment variables override config.yaml.
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_THINKING_LEVEL", "medium")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_THINKING_LEVEL", "low")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_MAX_IDLE_WARM", "9")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_PREWARM_STANDBY_COUNT", "0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_IDLE_TTL_SECONDS", "99.0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_MAX_SESSIONS_PER_CONN", "7")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_STEP_DEADLINE_SECONDS", "88.0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_COLLECT_WINDOW_SECONDS", "0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_DISCOVERY_TTL_SECONDS", "12.0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_MAX_FAILOVERS", "0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_WARM_MAX_TOTAL", "10")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_WARM_MAX_PER_KEY", "4")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_WARM_TTL_SECONDS", "77.0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_RATE_LIMIT_RETRIES", "1")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_STATE_TTL_SECONDS", "1200")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_STATE_MAX_ENTRIES", "32")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_LIMIT_TTL_SECONDS", "2400")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_TRACE", "0")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_TRACE_SILENCE_SECONDS", "5.0")

    assert parked_client.thinking_level("low") == "medium"
    assert client_mod._desired_thinking_level("high") == ("low", "env")
    assert parked_conv.Registry(lambda k, c: None)._limits() == (99.0, 9)
    assert parked_conv.Registry(lambda k, c: None)._prewarm_standby_count() == 0
    assert conv._max_sessions_per_conn() == 7
    assert conv.step_deadline == 88.0
    assert conv.collect_window == 0.0
    explicit_env_conv = parked_conv.Conversation("k-exp-env", lambda k, c: None, collect_window=0.4, cwd=str(tmp_path))
    assert explicit_env_conv.collect_window == 0.4
    assert conv.max_failovers == 0
    assert parked_entry._discovery_ttl() == 12.0
    assert client_mod._effective_warm_max_total() == 10
    assert client_mod._effective_warm_max_per_key() == 4
    assert client_mod._effective_warm_idle_ttl() == 77.0
    assert plugin._rate_limit_retries() == 1
    assert conv_state_mod.ConversationStateRegistry._ttl_seconds() == 1200
    assert conv_state_mod.ConversationStateRegistry._max_entries() == 32
    assert limit_state_mod.NativeLimitRegistry._ttl_seconds() == 2400
    assert trace_mod.trace_enabled() is False
    assert trace_mod.silence_seconds() == 5.0

    # 4. Invalid config types, non-finite floats, and out-of-range values fall back safely.
    _clear_acp_env(monkeypatch)
    _bump_write(
        cfg,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        thinking_level: \"bogus\"\n"
        "        max_idle_warm: true\n"
        "        prewarm_standby_count: -1\n"
        "        idle_ttl_seconds: .nan\n"
        "        max_sessions_per_conn: 1.5\n"
        "        step_deadline_seconds: 0.5\n"
        "        collect_window_seconds: -0.1\n"
        "        initialize_timeout_seconds: false\n"
        "        discovery_ttl_seconds: 9999999\n"
        "        max_failovers: 99\n"
        "        warm_max_total: -2\n"
        "        warm_max_per_key: \"bad\"\n"
        "        warm_ttl_seconds: .inf\n"
        "        rate_limit_retries: true\n"
        "        probe_timeout_seconds: 0\n"
        "        discovery_timeout_seconds: -10\n"
        "        state_ttl_seconds: 0\n"
        "        state_max_entries: 2.5\n"
        "        limit_ttl_seconds: false\n"
        "        trace: \"yes\"\n"
        "        trace_silence_seconds: 0\n",
    )
    assert parked_client.thinking_level("medium") == "medium"
    assert client_mod._desired_thinking_level("medium") == ("medium", "reasoning_effort")
    assert parked_conv.Registry(lambda k, c: None)._limits() == (1800.0, 4)
    assert parked_conv.Registry(lambda k, c: None)._prewarm_standby_count() == 1
    assert conv._max_sessions_per_conn() == 3
    assert conv.step_deadline == 300.0
    assert conv.collect_window == 0.05
    assert parked_entry._discovery_ttl() == 86400.0
    assert conv.max_failovers == 2
    assert client_mod._effective_warm_max_total() == 6
    assert client_mod._effective_warm_max_per_key() == 2
    assert client_mod._effective_warm_idle_ttl() == 30.0
    assert plugin._rate_limit_retries() == 2
    assert conv_state_mod.ConversationStateRegistry._ttl_seconds() == 86400
    assert conv_state_mod.ConversationStateRegistry._max_entries() == 512
    assert limit_state_mod.NativeLimitRegistry._ttl_seconds() == 604800
    assert trace_mod.trace_enabled() is False
    assert trace_mod.silence_seconds() == 60.0

    # 5. "auto" thinking_level leaves request reasoning_effort in charge.
    _bump_write(
        cfg,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        thinking_level: \"auto\"\n",
    )
    assert parked_client.thinking_level("low") == "low"
    assert parked_client.thinking_level(None) is None
    assert client_mod._desired_thinking_level("low") == ("low", "reasoning_effort")
    assert client_mod._desired_thinking_level(None) == (None, "")


def test_parked_spawn_initialize_timeout_and_mux_affinity_env_from_config(monkeypatch, tmp_path) -> None:
    home = tmp_path / "hermes"
    _clear_acp_env(monkeypatch)
    mod_name, _ = _load_pkg(monkeypatch, home)
    pc = sys.modules[f"{mod_name}.parked.plugin_config"]
    pc.reset_cache()
    parked_client = importlib.import_module(f"{mod_name}.parked.client")
    client_mod = importlib.import_module(f"{mod_name}.client")

    _write_config(
        home,
        "plugins:\n"
        "  entries:\n"
        "    \"model-providers/antigravity-acp\":\n"
        "      settings:\n"
        "        initialize_timeout_seconds: 17.5\n"
        "        state_ttl_seconds: 4321\n"
        "        state_max_entries: 99\n",
    )

    seen_timeouts: list[float | None] = []

    class FakeConn:
        def __init__(self, command, args, cwd, mux_env=None):
            pass

        def start(self):
            pass

        def initialize(self, timeout=None):
            seen_timeouts.append(timeout)

        def close(self):
            pass

    monkeypatch.setattr(parked_client, "AcpConnection", FakeConn)
    parked_client._spawn_factory("fake-cmd", [])("k1", str(tmp_path))
    assert seen_timeouts == [17.5]

    captured_env: dict[str, str] = {}

    import io

    class FakeProc:
        pid = 99999
        stdin = io.StringIO()
        stdout = io.StringIO()
        stderr = io.StringIO()

        def poll(self):
            return None

        def kill(self):
            pass

    def fake_popen(cmd, **kwargs):
        captured_env.update(kwargs.get("env") or {})
        return FakeProc()

    monkeypatch.setattr(client_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(client_mod.cgroup_containment.Containment, "begin", classmethod(lambda cls: None))
    c = client_mod.AntigravityACPClient(acp_command="fake-cmd", acp_cwd=str(tmp_path))
    proc = c._spawn(affinity_key="conv-1")
    assert proc.pid == 99999
    assert captured_env.get("ACP_MUX_AFFINITY_TTL_SECONDS") == "4321"
    assert captured_env.get("ACP_MUX_AFFINITY_MAX_ENTRIES") == "99"


def test_stdlib_yaml_parser_handles_apostrophes_skipped_lists_and_tabbed_blocks(
    monkeypatch, tmp_path
) -> None:
    home = tmp_path / "hermes"
    _load_standalone_parked(monkeypatch, home)
    pc = sys.modules["antigravity_acp_mcp.plugin_config"]
    monkeypatch.setattr(pc, "yaml", None)

    _write_config(
        home,
        "user:\n"
        "  prompt: Don't panic when apostrophes appear # trailing comment\n"
        '  quote_mid: say "hello without closing\n'
        "  single_escaped: 'Don''t strip # inside quotes' # trailing comment\n"
        "  flow_mixed: [Don't, 'a''b#c', \"x#y\"] # trailing comment\n"
        "  prompts:\n"
        "    - Don't break skipped list items\n"
        '    - "multiline skipped\n'
        '      continues cleanly"\n'
        "notes: |\n"
        "  \tindented line starting with a tab inside literal block\n"
        "summary: >\n"
        "  \tindented line starting with a tab inside folded block\n"
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        max_idle_warm: 6\n"
        "        thinking_level: 'high'\n",
    )
    assert pc.get_setting("max_idle_warm") == 6
    assert pc.get_setting("thinking_level") == "high"


def test_collapse_effort_models_default_opt_out_and_env(monkeypatch, tmp_path) -> None:
    home = tmp_path / "hermes"
    _clear_acp_env(monkeypatch)
    _, pc = _load_standalone_parked(monkeypatch, home)
    # Issue #185: collapsing is the default; nothing configured keeps it on.
    assert pc.collapse_effort_models() is True

    # An explicit config opt-out survives the default flip...
    cfg = _write_config(
        home,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        collapse_effort_models: false\n",
    )
    assert pc.collapse_effort_models() is False

    # ...and an explicit config true is honored as before.
    _bump_write(
        cfg,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        collapse_effort_models: true\n",
    )
    assert pc.collapse_effort_models() is True

    # Env wins over config: only "1" enables; 0/false/off opt out (shared bool-flag convention).
    env = "HERMES_ANTIGRAVITY_ACP_MCP_COLLAPSE_EFFORT_MODELS"
    monkeypatch.setenv(env, "0")
    assert pc.collapse_effort_models() is False
    monkeypatch.setenv(env, "false")
    assert pc.collapse_effort_models() is False
    monkeypatch.setenv(env, "off")
    assert pc.collapse_effort_models() is False
    monkeypatch.setenv(env, "1")
    assert pc.collapse_effort_models() is True


def test_resolve_int_accepts_whole_number_float_and_rejects_fractional(
    monkeypatch, tmp_path
) -> None:
    home = tmp_path / "hermes"
    _clear_acp_env(monkeypatch)
    _load_standalone_parked(monkeypatch, home)
    pc = sys.modules["antigravity_acp_mcp.plugin_config"]

    cfg = _write_config(
        home,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        max_idle_warm: 4.0\n"
        "        max_sessions_per_conn: 1.5\n"
        "        state_max_entries: .nan\n",
    )
    assert pc.resolve_int("max_idle_warm", "HERMES_ANTIGRAVITY_ACP_MCP_MAX_IDLE_WARM", 2, minimum=0) == 4
    assert (
        pc.resolve_int(
            "max_sessions_per_conn", "HERMES_ANTIGRAVITY_ACP_MCP_MAX_SESSIONS_PER_CONN", 3, minimum=1
        )
        == 3
    )
    assert (
        pc.resolve_int("state_max_entries", "HERMES_ANTIGRAVITY_ACP_STATE_MAX_ENTRIES", 512, minimum=1)
        == 512
    )

    _bump_write(
        cfg,
        "plugins:\n"
        "  entries:\n"
        "    antigravity-acp-provider:\n"
        "      settings:\n"
        "        max_idle_warm: -1.0\n",
    )
    assert pc.resolve_int("max_idle_warm", "HERMES_ANTIGRAVITY_ACP_MCP_MAX_IDLE_WARM", 2, minimum=0) == 2


def _fake_executable(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


@pytest.mark.parametrize(
    ("official_installed", "prefer", "expected"),
    [
        (True, None, "official"),  # default keeps the pinned launcher
        (True, "1", "agy"),  # the env opt-in wins over an installed launcher
        (True, "config", "agy"),  # so does the config.yaml opt-in
        (False, None, "agy"),  # no launcher: fall back to native agy instead of failing
    ],
)
def test_default_launch_prefers_native_agy_only_when_asked_or_launcher_missing(
    monkeypatch, tmp_path, official_installed, prefer, expected
) -> None:
    home = tmp_path / "hermes"
    _clear_acp_env(monkeypatch)
    mod_name, _ = _load_pkg(monkeypatch, home)
    pc = sys.modules[f"{mod_name}.parked.plugin_config"]
    pc.reset_cache()
    user_home = tmp_path / "user"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user_home))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    local_bin = user_home / ".local" / "bin"
    agy = _fake_executable(local_bin / ("agy.exe" if os.name == "nt" else "agy"))
    official = str(local_bin / "antigravity-acp-official")
    if official_installed:
        _fake_executable(Path(official))
    if prefer == "1":
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_PREFER_NATIVE_AGY_CLI", "1")
    elif prefer == "config":
        _write_config(
            home,
            "plugins:\n  entries:\n    antigravity-acp-provider:\n      settings:\n"
            "        prefer_native_agy_cli: true\n",
        )
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ARGS", "--disable-telemetry")

    want = (agy, ["acp", "--disable-telemetry"]) if expected == "agy" else (official, ["--disable-telemetry"])
    replay_client = importlib.import_module(f"{mod_name}.client").AntigravityACPClient
    replay = replay_client(command=official)
    assert (replay._acp_command, replay._acp_args) == want
    parked = importlib.import_module(f"{mod_name}.parked.client")
    assert parked._default_command() == want
    # An explicit non-default launcher is never swapped for agy.
    explicit = replay_client(acp_command="/opt/mux/agy-mux", acp_args=["--x"])
    assert (explicit._acp_command, explicit._acp_args) == ("/opt/mux/agy-mux", ["--x"])


def test_configured_launch_command_and_args_from_env_and_config(monkeypatch, tmp_path) -> None:
    home = tmp_path / "hermes"
    _clear_acp_env(monkeypatch)
    _load_standalone_parked(monkeypatch, home)
    parked = importlib.import_module("antigravity_acp_mcp.client")

    cfg = _write_config(
        home,
        "plugins:\n  entries:\n    antigravity-acp-provider:\n      settings:\n"
        "        acp_command: /cfg/agy\n"
        "        acp_args: '[\"acp\", \"--cfg\"]'\n",
    )
    assert parked._default_command() == ("/cfg/agy", ["acp", "--cfg"])

    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", "agy")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_ARGS", '["acp"]')
    assert parked._default_command() == ("agy", ["acp"])
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_ARGS", "acp --disable-telemetry")
    assert parked._default_command() == ("agy", ["acp", "--disable-telemetry"])

    for malformed in ('["acp", 1]', '["acp"', "acp 'unclosed"):
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_ARGS", malformed)
        with pytest.raises(ValueError):
            parked._default_command()
    monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_MCP_ARGS")
    _bump_write(
        cfg,
        "plugins:\n  entries:\n    antigravity-acp-provider:\n      settings:\n"
        "        acp_args: 7\n",
    )
    with pytest.raises(ValueError):
        parked._default_command()


class _Launched(Exception):
    pass


_NATIVE_AGY_WRAPPER = "#!/bin/sh\n# managed by hermes-antigravity-acp\nexec '{target}' 'acp' \"$@\"\n"
_PAR_WRAPPER = "#!/bin/sh\n# managed by hermes-antigravity-acp\nexec '{target}' \"$@\"\n"


_ISOLATE = "--include-default-customizations=false"
_PROFILE = ["--gemini-dir", "<profile>"]
_AGENT = ["--agent", "hermes-parked"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher scripts")
@pytest.mark.parametrize(
    ("launch", "args", "added"),
    [
        ("agy", ["acp"], [_ISOLATE, *_PROFILE, *_AGENT]),
        ("agy", ["acp", "--gemini-dir=/op/gemini"], [_ISOLATE, *_AGENT]),  # operator flags win, never doubled
        ("agy", ["acp", "--agent", "mine", "-include-default-customizations=true", "--gemini-dir", "/op"], []),
        ("wrapper:agy", [], [_ISOLATE, *_PROFILE, *_AGENT]),  # managed launcher pointed at `agy acp`
        ("wrapper:par", [], []),  # pinned 1.5.2 server keeps _meta.antigravity.disabledTools only
        ("fake", ["fake_acp.py"], []),
        ("antigravity-acp-mux", [], []),
    ],
)
def test_parked_turn_isolates_native_agy_acp_with_the_parked_profile(
    monkeypatch, tmp_path, launch, args, added
) -> None:
    home = (tmp_path / "hermes").resolve()
    _clear_acp_env(monkeypatch)
    _load_standalone_parked(monkeypatch, home)
    parked = importlib.import_module("antigravity_acp_mcp.client")
    user_home = tmp_path / "user"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user_home))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    local_bin = user_home / ".local" / "bin"
    if launch.startswith("wrapper:"):
        target = local_bin / ("agy" if launch == "wrapper:agy" else "agy_acp_server.par")
        command = _fake_executable(local_bin / "antigravity-acp-official")
        template = _NATIVE_AGY_WRAPPER if launch == "wrapper:agy" else _PAR_WRAPPER
        Path(command).write_text(template.format(target=target), encoding="utf-8")
    elif launch == "fake":
        command = sys.executable
    else:
        command = _fake_executable(local_bin / launch)

    launched: list[tuple[str, list[str]]] = []

    def capture(command, args, **_kwargs):
        launched.append((command, list(args)))
        raise _Launched

    monkeypatch.setattr(parked, "_registry", capture)
    client = parked.AntigravityAcpMcpClient(acp_command=command, acp_args=args)
    with pytest.raises(_Launched):
        client._create_chat_completion(model="m", messages=[{"role": "user", "content": "hi"}])

    (launched_command, launched_args), = launched
    profile = Path(launched_args[launched_args.index("--gemini-dir") + 1]) if "<profile>" in added else None
    want = [str(profile) if arg == "<profile>" else arg for arg in added]
    assert (launched_command, launched_args) == (command, [*args, *want])  # the registry key sees these args
    if profile is not None:  # one profile per turn home (HAP-14), all under the Hermes home's cache
        assert profile.parent == home / "cache" / "agy-parked-profile"
        assert (profile / "agents" / "hermes-parked.md").is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_parked_turn_points_the_profile_login_store_at_the_turn_home(monkeypatch, tmp_path) -> None:
    """HAP-14: agy resolves its relative ``antigravity-cli`` app-data dir under ``--gemini-dir``."""
    home = (tmp_path / "hermes").resolve()
    _clear_acp_env(monkeypatch)
    _load_standalone_parked(monkeypatch, home)
    parked = importlib.import_module("antigravity_acp_mcp.client")
    user_home = (tmp_path / "user").resolve()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user_home))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    isolated_home = (tmp_path / "isolated").resolve()
    isolated_home.mkdir()

    def launch() -> Path:
        launched: list[list[str]] = []

        def capture(_command, args, **_kwargs):
            launched.append(list(args))
            raise _Launched

        monkeypatch.setattr(parked, "_registry", capture)
        client = parked.AntigravityAcpMcpClient(acp_command=command, acp_args=["acp"])
        with pytest.raises(_Launched):
            client._create_chat_completion(model="m", messages=[{"role": "user", "content": "hi"}])
        (args,) = launched
        return Path(args[args.index("--gemini-dir") + 1]) / "antigravity-cli"

    command = _fake_executable(user_home / ".local" / "bin" / "agy")
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME", "0")
    host_link = launch()
    assert host_link.is_symlink() and host_link.resolve() == user_home / ".gemini" / "antigravity-cli"

    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME", str(isolated_home))
    isolated_link = launch()
    assert isolated_link.is_symlink() and isolated_link.resolve() == isolated_home / ".gemini" / "antigravity-cli"
    # A registry still running for the first home keeps its own login: homes never share one --gemini-dir.
    assert host_link.resolve() == user_home / ".gemini" / "antigravity-cli"
