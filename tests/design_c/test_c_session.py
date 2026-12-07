import logging
import threading

import pytest

from antigravity_acp_mcp.acp_connection import AcpError
from antigravity_acp_mcp.permission import PermissionGate
from antigravity_acp_mcp.session import NATIVE_TOOLS, new_session, switch_model

from ._support import dump

SERVER = {
    "type": "http",
    "name": "hermes-deadbeef",
    "url": "http://127.0.0.1:1/mcp/p",
    "headers": [{"name": "Authorization", "value": "Bea" + "rer BEARER-SENTINEL"}],
}


def gate(**kw):
    return PermissionGate("hermes-deadbeef", {"terminal"}, **kw)


def requests_of(conn, method):
    return [m["params"] for m in dump(conn)["log"] if m.get("method") == method]


def test_session_new_declares_server_and_disables_native_tools(connect, caplog):
    conn = connect({"early_update": True})
    with caplog.at_level(logging.DEBUG):
        session = new_session(conn, mcp_server=SERVER, gate=gate())
    (params,) = requests_of(conn, "session/new")
    assert params["mcpServers"] == [SERVER] and params["cwd"] == conn.cwd
    assert params["_meta"] == {"antigravity": {"disabledTools": NATIVE_TOOLS, "eagerMcpServers": ["hermes-deadbeef"],
                                               "mcpMaxOutputBytes": 256 * 1024}}
    assert {"run_command", "view_file", "list_resources", "read_resource"} <= set(NATIVE_TOOLS)
    assert session.updates.get(timeout=5)["content"]["text"] == "early"  # buffered early update
    assert "BEARER-SENTINEL" not in caplog.text  # L1


@pytest.mark.parametrize(
    ("config_options", "method", "key"),
    [
        ([{"id": "model", "category": "model", "options": [{"value": "m1"}, {"value": "m2"}]}],
         "session/set_config_option", "configId"),
        ([{"id": "model", "category": "model", "options": [{"value": "other"}]}], "session/set_model", "modelId"),
        ([], "session/set_model", "modelId"),
    ],
)
def test_model_selection_method(connect, config_options, method, key):
    conn = connect({"config_options": config_options})
    session = new_session(conn, mcp_server=SERVER, gate=gate(), model="m2")
    (params,) = requests_of(conn, method)
    assert params["sessionId"] == session.session_id and "m2" in params.values() and key in params


def test_switch_model_reselects_on_a_live_session_against_the_cached_surface(connect):
    # Issue #180: a mid-session re-selection resolves against the surface session/new authored
    # and routes through the same methods as at creation (#158 composite precedence applies).
    conn = connect({"legacy_models": ["fake-model-a-medium", "fake-model-a-high", "fake-model-b-high"],
                    "config_options": [{"id": "thinking_level", "category": "thought_level",
                                        "options": [{"value": "low"}, {"value": "medium"}, {"value": "high"}]}]})
    session = new_session(conn, mcp_server=SERVER, gate=gate())
    assert session.surface["models"]["availableModels"][0]["modelId"] == "fake-model-a-medium"
    picked = switch_model(conn, session, "fake-model-a-high", "medium")
    assert picked == "fake-model-a-high"
    methods = [m["method"] for m in dump(conn)["log"]
               if m.get("method") in ("session/set_model", "session/set_config_option")]
    assert methods == ["session/set_model"]  # the offered composite carries its own level


def test_switch_model_propagates_server_refusal(connect):
    # The conversation layer degrades to replay on any RPC failure; the session layer must
    # surface the refusal instead of pretending the switch happened.
    conn = connect({"legacy_models": ["fake-model-a-high"],
                    "switch_rpc_error": {"code": -32602, "message": "not available"}})
    session = new_session(conn, mcp_server=SERVER, gate=gate())
    with pytest.raises(AcpError):
        switch_model(conn, session, "fake-model-a-high", None)


@pytest.mark.parametrize(
    ("stop", "finish"),
    [("end_turn", "stop"), ("max_tokens", "length"), ("max_turn_requests", "length"),
     ("refusal", "content_filter"), ("cancelled", "cancelled")],
)
def test_stop_reason_mapping(connect, stop, finish):
    session = new_session(connect({"stop_reason": stop}), mcp_server=SERVER, gate=gate())
    result = session.prompt("hi", timeout=10)
    assert (result.stop_reason, result.finish_reason) == (stop, finish)


def test_unknown_stop_reason_is_an_error(connect):
    session = new_session(connect({"stop_reason": "mystery"}), mcp_server=SERVER, gate=gate())
    with pytest.raises(AcpError):
        session.prompt("hi", timeout=10)


def test_prompt_updates_arrive_and_gate_answers_permissions(connect):
    ours = {"is_mcp_tool_call": True, "mcp": {"server": "hermes-deadbeef", "tool": "terminal"}}
    conn = connect({
        "update_on_prompt": [{"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "a"}}],
        "permission": {"toolCall": {"toolCallId": "t1", "_meta": ours},
                       "options": [{"optionId": "ao", "kind": "allow_once"}, {"optionId": "aa", "kind": "allow_always"}]},
    })
    session = new_session(conn, mcp_server=SERVER, gate=gate())
    result = session.prompt("hi", timeout=10)
    assert result.result["_meta"]["permissionResponse"]["result"] == {"outcome": {"outcome": "selected", "optionId": "ao"}}
    assert session.updates.get(timeout=5)["content"]["text"] == "a"


def test_tripwire_runs_on_session_updates(connect):
    seen = []
    conn = connect({"update_on_prompt": [{"sessionUpdate": "tool_call", "toolCallId": "n1", "status": "in_progress",
                                                    "title": "view_file"}]})
    session = new_session(conn, mcp_server=SERVER, gate=gate(on_foreign_tool_call=seen.append))
    session.prompt("hi", timeout=10)
    assert [u["toolCallId"] for u in seen] == ["n1"]


def test_cancel_ends_prompt_cancelled(connect):
    conn = connect({"wait_cancel": True, "update_on_prompt": [{"sessionUpdate": "agent_thought_chunk"}]})
    session = new_session(conn, mcp_server=SERVER, gate=gate())
    out = []
    t = threading.Thread(target=lambda: out.append(session.prompt("hi", timeout=10)))
    t.start()
    session.updates.get(timeout=5)  # the prompt is running and the fake now waits for cancel
    session.cancel()
    t.join(10)
    assert out[0].stop_reason == "cancelled"
    assert requests_of(conn, "session/cancel") == [{"sessionId": session.session_id}]
