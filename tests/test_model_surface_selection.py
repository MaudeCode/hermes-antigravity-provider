"""Both model surfaces must be offered *and* selectable.

Contract source: the live-probed official 1.4.4 session surface (2026-11-11).
The server authors two model axes with different contents:

  * a ``configOptions`` group with ``category == "model"`` carrying base model
    values (live: ``gemini-3.8-flash``), set with ``session/set_config_option``,
  * legacy ``models.availableModels`` rows carrying composite ids with their own
    ``currentModelId`` (live: ``gemini-3.8-flash-high/medium/low``), set with
    ``session/set_model`` -- probed ACCEPTED for all three composite ids.

The defect this file pins: routing every id through the config group made the
legacy rows unselectable no-ops while the picker still displayed them, so three
of four visible rows changed nothing.  The invariant is that every id the
adapter lists must resolve to a real request, and that a server offering more
models (a second family, or a second config group) widens the picker without an
adapter change.

Fake subprocess only: no credentials, no Google binary, no inference.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "hermes-plugin" / "antigravity-acp"


def _load_client(monkeypatch, *, args: list[str], cwd: str):
    monkeypatch.setenv(
        "HERMES_ANTIGRAVITY_ACP_STATE_FILE", str(Path(cwd) / "acp-state.json")
    )
    monkeypatch.setenv(
        "HERMES_ANTIGRAVITY_ACP_LIMIT_STATE_FILE", str(Path(cwd) / "acp-limits.json")
    )
    registered: list = []

    class FakeProviderProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    providers = types.ModuleType("providers")
    providers.register_provider = registered.append
    providers_base = types.ModuleType("providers.base")
    providers_base.ProviderProfile = FakeProviderProfile
    monkeypatch.setitem(sys.modules, "providers", providers)
    monkeypatch.setitem(sys.modules, "providers.base", providers_base)
    file_safety = types.ModuleType("agent.file_safety")
    file_safety.get_nt_namespace_error = lambda path, verb=None: None
    file_safety.get_read_block_error = lambda path: None
    monkeypatch.setitem(sys.modules, "agent.file_safety", file_safety)
    redact = types.ModuleType("agent.redact")
    redact.redact_sensitive_text = lambda text, force=True: text
    monkeypatch.setitem(sys.modules, "agent.redact", redact)

    module_name = "antigravity_acp_surface"
    for name in list(sys.modules):
        if name == module_name or name.startswith(module_name + "."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    spec = importlib.util.spec_from_file_location(
        module_name, PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module, module.antigravity_acp_replay.create_client(
        command=sys.executable, args=args, acp_cwd=cwd
    )


FAKE = r'''
import json
import sys

MODE = MODE
REC = REC

def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()

def record(obj):
    if REC:
        with open(REC, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj) + "\n")

def text_update(text):
    emit({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
        "sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": text}}}})

LEGACY = [
    {"modelId": "fake-model-b-high", "name": "Fake Model B (High)"},
    {"modelId": "fake-model-b-medium", "name": "Fake Model B (Medium)"},
    {"modelId": "fake-model-b-low", "name": "Fake Model B (Low)"},
]

MODEL_GROUP = {
    "id": "model", "category": "model", "type": "select",
    "currentValue": "fake-model-b",
    "options": [{"value": "fake-model-b", "name": "Gemini 3.8 Flash"}],
}
ARGON_GROUP = {
    "id": "model_family_b", "category": "model", "type": "select",
    "currentValue": "fake-model-c",
    "options": [{"value": "fake-model-c", "name": "Fake Model C"}],
}
THINKING_GROUP = {
    "id": "thinking_level", "category": "thought_level", "type": "select",
    "currentValue": "high",
    "options": [{"value": "low"}, {"value": "medium"}, {"value": "high"}],
}
MODE_GROUP = {
    "id": "mode", "category": "mode", "type": "select", "currentValue": "default",
    "options": [{"value": "default"}, {"value": "auto_edit"}, {"value": "yolo"}],
}

if MODE == "split":
    # A second model family authored as its own configOptions group.
    CONFIG_OPTIONS = [MODEL_GROUP, ARGON_GROUP, THINKING_GROUP, MODE_GROUP]
elif MODE == "single":
    # A server with no legacy surface at all.
    CONFIG_OPTIONS = [MODEL_GROUP, THINKING_GROUP, MODE_GROUP]
else:
    CONFIG_OPTIONS = [MODEL_GROUP, THINKING_GROUP, MODE_GROUP]

for line in sys.stdin:
    msg = json.loads(line)
    method, rid = msg.get("method"), msg.get("id")
    if method == "initialize":
        emit({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentInfo": {"name": "antigravity-acp", "title": "Google Antigravity",
                          "version": "1.4.4"},
            "agentCapabilities": {"loadSession": True,
                                  "sessionCapabilities": {"list": {}, "resume": {}},
                                  "promptCapabilities": {}, "mcpCapabilities": {},
                                  "auth": {"logout": {}}},
            "authMethods": []}})
    elif method == "session/new":
        result = {"sessionId": "s-surface", "configOptions": CONFIG_OPTIONS}
        if MODE != "single":
            result["models"] = {"currentModelId": "fake-model-b-high",
                                "availableModels": LEGACY}
        emit({"jsonrpc": "2.0", "id": rid, "result": result})
    elif method in ("session/set_model", "session/set_config_option"):
        record({"method": method, "params": msg.get("params")})
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif method == "session/prompt":
        text_update("ok-surface")
        emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
'''


def _fake_server(tmp_path: Path, *, mode: str, record_path: Path | None) -> list[str]:
    script = tmp_path / f"fake_acp_surface_{mode}.py"
    script.write_text(
        f"MODE = {mode!r}\nREC = {str(record_path) if record_path is not None else ''!r}\n"
        + FAKE,
        encoding="utf-8",
    )
    return [str(script)]


def _selections(record_path: Path) -> list[dict]:
    if not record_path.exists():
        return []
    return [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()]


def test_legacy_composite_id_reaches_set_model(monkeypatch, tmp_path) -> None:
    # The dead-row regression: with a configOptions model group present, a
    # legacy composite id must still send a real session/set_model.
    record = tmp_path / "selections.jsonl"
    _, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="dual", record_path=record),
        cwd=str(tmp_path),
    )
    reply = client.chat.completions.create(
        model="fake-model-b-low",
        messages=[{"role": "user", "content": "hi"}], timeout=10,
    )
    assert reply.choices[0].message.content == "ok-surface"
    rows = _selections(record)
    assert any(
        row["method"] == "session/set_model"
        and row["params"].get("modelId") == "fake-model-b-low"
        for row in rows
    ), f"legacy composite id never reached session/set_model: {rows}"


def test_replay_offered_composite_id_keeps_suffix_over_reasoning_effort(monkeypatch, tmp_path) -> None:
    # Consistency contract (issue #148): Replay must honor an offered
    # effort-qualified model id even when Hermes passes a different global
    # reasoning_effort; Parked-MCP must match this precedence.
    record = tmp_path / "selections.jsonl"
    _, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="dual", record_path=record),
        cwd=str(tmp_path),
    )
    reply = client.chat.completions.create(
        model="fake-model-b-low",
        reasoning_effort="high",
        messages=[{"role": "user", "content": "hi"}],
        timeout=10,
    )
    assert reply.choices[0].message.content == "ok-surface"
    assert reply.model == "fake-model-b-low"
    rows = _selections(record)
    set_models = [row["params"].get("modelId") for row in rows if row["method"] == "session/set_model"]
    assert set_models == ["fake-model-b-low"], rows


def test_base_model_selects_through_its_config_group(monkeypatch, tmp_path) -> None:
    record = tmp_path / "selections.jsonl"
    _, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="dual", record_path=record),
        cwd=str(tmp_path),
    )
    client.chat.completions.create(
        model="fake-model-b",
        messages=[{"role": "user", "content": "hi"}], timeout=10,
    )
    rows = _selections(record)
    assert any(
        row["method"] == "session/set_config_option"
        and row["params"].get("configId") == "model"
        and row["params"].get("value") == "fake-model-b"
        for row in rows
    ), f"base model never reached its config group: {rows}"


def test_every_listed_model_resolves_to_a_request(monkeypatch, tmp_path) -> None:
    # The picker can only be trusted when every id it was handed is selectable.
    module, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="dual", record_path=None),
        cwd=str(tmp_path),
    )
    listed = client.list_models(timeout_seconds=10)
    assert listed
    assert "fake-model-b" in listed
    assert "fake-model-b-low" in listed
    client_mod = importlib.import_module(module.__name__ + ".client")
    with client._session(timeout_seconds=30.0, allow_file_requests=False) as (session, _, _):
        dead = [
            model_id
            for model_id in listed
            if client_mod._model_selection_request(session, model_id) is None
        ]
    assert not dead, f"listed models with no selection request: {dead}"


def test_models_split_across_two_config_groups_are_offered_and_selectable(
    monkeypatch, tmp_path
) -> None:
    # Dynamic expansion: a second model family in its own configOptions group
    # must appear and select through *that* group, with no adapter change.
    record = tmp_path / "selections.jsonl"
    module, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="split", record_path=record),
        cwd=str(tmp_path),
    )
    listed = client.list_models(timeout_seconds=10)
    assert "fake-model-c" in listed, f"second config group was not offered: {listed}"
    client.chat.completions.create(
        model="fake-model-c",
        messages=[{"role": "user", "content": "hi"}], timeout=10,
    )
    rows = _selections(record)
    assert any(
        row["method"] == "session/set_config_option"
        and row["params"].get("configId") == "model_family_b"
        and row["params"].get("value") == "fake-model-c"
        for row in rows
    ), f"second family did not select through its own group: {rows}"


def test_unauthored_model_sends_no_selection(monkeypatch, tmp_path) -> None:
    # Fail closed: an id neither surface authored must not be force-sent.
    record = tmp_path / "selections.jsonl"
    _, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="dual", record_path=record),
        cwd=str(tmp_path),
    )
    client.chat.completions.create(
        model="gemini-nonexistent",
        messages=[{"role": "user", "content": "hi"}], timeout=10,
    )
    rows = _selections(record)
    assert not any(
        row["params"].get("modelId") == "gemini-nonexistent"
        or row["params"].get("value") == "gemini-nonexistent"
        for row in rows
    ), f"unauthored model was force-sent: {rows}"


def test_single_surface_server_still_selects(monkeypatch, tmp_path) -> None:
    # A server that authors only a configOptions group keeps working.
    record = tmp_path / "selections.jsonl"
    _, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="single", record_path=record),
        cwd=str(tmp_path),
    )
    listed = client.list_models(timeout_seconds=10)
    assert listed == ["fake-model-b"], listed
    client.chat.completions.create(
        model="fake-model-b",
        messages=[{"role": "user", "content": "hi"}], timeout=10,
    )
    rows = _selections(record)
    assert any(row["method"] == "session/set_config_option" for row in rows), rows


# --- Resumed sessions keep the requested model -------------------------------
# Live (official server, 2026-11-19, fake-model-a-xhigh): the server does not
# persist a set_model choice with the session. A session/resume served by a new
# server process reports and runs the server default (fake-model-b-high)
# until the client selects again; re-selecting after resume is accepted and the
# trajectory is kept. Tool-call continuations always resume in a fresh process
# (parked warm processes never serve resumes), so without re-selection every
# multi-step turn on a non-default model continued on the default.
RESUME_FAKE = r'''
import json, sys
def emit(p):
    sys.stdout.write(json.dumps(p) + "\n"); sys.stdout.flush()
def record(o):
    with open(REC, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(o) + "\n")
LEGACY = [{"modelId": m, "name": m} for m in
          ("fake-model-b-high", "fake-model-a-xhigh", "fake-model-a-high")]
CFG = [{"id": "model", "category": "model", "type": "select",
        "currentValue": "" if UNREPORTED else "fake-model-b",
        "options": [{"value": "fake-model-b"}, {"value": "fake-model-a"}]}]
# server default; never persisted across processes. UNREPORTED simulates a
# resume response reporting NO current model at all (P3-1).
current = "" if UNREPORTED else "fake-model-b-high"
for line in sys.stdin:
    msg = json.loads(line); method, rid = msg.get("method"), msg.get("id")
    if method == "initialize":
        emit({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1,
              "agentInfo": {"name": "antigravity-acp", "version": "1.4.4"},
              "agentCapabilities": {"loadSession": True,
                                    "sessionCapabilities": {"list": {}, "resume": {}},
                                    "promptCapabilities": {}, "mcpCapabilities": {}},
              "authMethods": []}})
    elif method in ("session/new", "session/resume"):
        record({"method": method})
        sid = (msg.get("params") or {}).get("sessionId") or "s-resume"
        emit({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": sid, "configOptions": CFG,
              "models": {"currentModelId": current, "availableModels": LEGACY}}})
    elif method == "session/set_model":
        model = msg["params"]["modelId"]
        record({"method": method, "modelId": model})
        if model == REFUSED_MODEL:
            emit({"jsonrpc": "2.0", "id": rid,
                  "error": {"code": -32603, "message": "model unavailable"}})
        else:
            current = model
            emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif method == "session/set_config_option":
        params = msg["params"]
        record({"method": method, "params": params})
        if params["configId"] == CFG[0]["id"] and params["value"] in {
            option["value"] for option in CFG[0]["options"]
        }:
            current = params["value"]
            emit({"jsonrpc": "2.0", "id": rid, "result": {}})
        else:
            emit({"jsonrpc": "2.0", "id": rid,
                  "error": {"code": -32602, "message": "invalid model option"}})
    elif method == "session/prompt":
        record({"method": method, "served_by": current})
        emit({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
              "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "ok"}}}})
        emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
'''


def _resume_client(monkeypatch, tmp_path, *, refused_model=None, unreported=False):
    rec = tmp_path / "rec.jsonl"
    script = tmp_path / "fake_acp_resume.py"
    script.write_text(
        f"REC = {str(rec)!r}\nREFUSED_MODEL = {refused_model!r}\n"
        f"UNREPORTED = {unreported!r}\n" + RESUME_FAKE,
        encoding="utf-8",
    )
    module, client = _load_client(monkeypatch, args=[str(script)], cwd=str(tmp_path))
    return module, client, rec


def _resume_rows(rec: Path) -> list[dict]:
    return [json.loads(x) for x in rec.read_text(encoding="utf-8").splitlines()]


def test_resumed_session_reselects_requested_model(monkeypatch, tmp_path) -> None:
    _, client, rec = _resume_client(monkeypatch, tmp_path)
    client._run_prompt_once(
        "continue", timeout_seconds=20, model="fake-model-a-xhigh",
        affinity_key="conv-1", resume_session_id="s-resume",
    )
    rows = _resume_rows(rec)
    assert rows[0] == {"method": "session/resume"}
    assert {"method": "session/set_model", "modelId": "fake-model-a-xhigh"} in rows, rows
    prompt = [r for r in rows if r["method"] == "session/prompt"]
    assert prompt and prompt[-1]["served_by"] == "fake-model-a-xhigh", rows


def test_resumed_session_already_on_requested_model_sends_no_selection(monkeypatch, tmp_path) -> None:
    _, client, rec = _resume_client(monkeypatch, tmp_path)
    client._run_prompt_once(
        "continue", timeout_seconds=20, model="fake-model-b-high",
        affinity_key="conv-2", resume_session_id="s-resume",
    )
    assert not [r for r in _resume_rows(rec) if r["method"].startswith("session/set_")]


def test_resumed_session_reselects_through_config_option_axis(monkeypatch, tmp_path) -> None:
    # fake-model-a is offered only via configOptions, not via the legacy list.
    _, client, rec = _resume_client(monkeypatch, tmp_path)
    client._run_prompt_once(
        "continue", timeout_seconds=20, model="fake-model-a",
        affinity_key="conv-cfg", resume_session_id="s-resume",
    )
    assert _resume_rows(rec) == [
        {"method": "session/resume"},
        {"method": "session/set_config_option", "params": {
            "sessionId": "s-resume", "configId": "model", "value": "fake-model-a",
        }},
        {"method": "session/prompt", "served_by": "fake-model-a"},
    ]


def test_resumed_reselection_refusal_falls_back_to_reported_default(
    monkeypatch, tmp_path, caplog,
) -> None:
    requested = "fake-model-a-xhigh"
    default = "fake-model-b-high"
    _, client, rec = _resume_client(monkeypatch, tmp_path, refused_model=requested)
    with caplog.at_level("INFO", logger=type(client).__module__.partition(".")[0]):
        client._run_prompt_once(
            "continue", timeout_seconds=20, model=requested,
            affinity_key="conv-fail", resume_session_id="s-resume",
        )
    assert _resume_rows(rec) == [
        {"method": "session/resume"},
        {"method": "session/set_model", "modelId": requested},
        {"method": "session/prompt", "served_by": default},
    ]
    assert any(
        record.levelname == "WARNING"
        and f"reselection of {requested!r} failed; continuing with {default!r}" in record.message
        for record in caplog.records
    ), caplog.text
    assert f"effective_model={default} outcome=resumed_reselect_failed_session_default" in caplog.text


def test_resumed_session_without_reported_model_still_reselects(
    monkeypatch, tmp_path,
) -> None:
    # P3-1: a resume response reporting NEITHER models.currentModelId NOR the
    # model config currentValue used to skip re-selection entirely, silently
    # running (and attributing) on an unknown server default. The offered
    # surface still authorizes the requested model, so selection must be
    # attempted.
    requested = "fake-model-a-xhigh"
    _, client, rec = _resume_client(monkeypatch, tmp_path, unreported=True)
    client._run_prompt_once(
        "continue", timeout_seconds=20, model=requested,
        affinity_key="conv-unrep", resume_session_id="s-resume",
    )
    assert _resume_rows(rec) == [
        {"method": "session/resume"},
        {"method": "session/set_model", "modelId": requested},
        {"method": "session/prompt", "served_by": requested},
    ]


def test_resumed_unreported_reselection_refusal_stays_fail_closed(
    monkeypatch, tmp_path,
) -> None:
    # When the re-selection attempt is refused and no current/persisted model
    # exists, the integrity guard's refusal still applies: the prompt must NOT
    # run on an unknown model claiming the requested one.
    requested = "fake-model-a-xhigh"
    _, client, rec = _resume_client(
        monkeypatch, tmp_path, refused_model=requested, unreported=True,
    )
    with pytest.raises(RuntimeError, match="refusing to claim a model"):
        client._run_prompt_once(
            "continue", timeout_seconds=20, model=requested,
            affinity_key="conv-unrep-fail", resume_session_id="s-resume",
        )
    assert [row["method"] for row in _resume_rows(rec)] == [
        "session/resume", "session/set_model",
    ]


def test_model_surface_client_reexports_and_monkeypatch_seam(monkeypatch, tmp_path) -> None:
    record = tmp_path / "selections.jsonl"
    module, client = _load_client(
        monkeypatch, args=_fake_server(tmp_path, mode="dual", record_path=record),
        cwd=str(tmp_path),
    )
    client_mod = importlib.import_module(module.__name__ + ".client")
    surface_mod = importlib.import_module(module.__name__ + ".replay.model_surface")
    for name in (
        "_desired_thinking_level",
        "_thinking_level_selection",
        "_thinking_level_config_option",
        "_model_config_options",
        "_model_config_option",
        "_legacy_session_model_ids",
        "_session_model_ids",
        "_model_selection_request",
        "_session_current_model",
        "_mux_model_env_value",
    ):
        assert getattr(client_mod, name) is getattr(surface_mod, name)

    monkeypatch.setattr(client_mod, "_desired_thinking_level", lambda _effort: ("low", "monkeypatch"))
    client.chat.completions.create(
        model="fake-model-b",
        messages=[{"role": "user", "content": "hi"}],
        timeout=10,
    )
    rows = _selections(record)
    assert any(
        row["method"] == "session/set_config_option"
        and row["params"].get("configId") == "thinking_level"
        and row["params"].get("value") == "low"
        for row in rows
    ), f"monkeypatching client._desired_thinking_level had no effect: {rows}"
