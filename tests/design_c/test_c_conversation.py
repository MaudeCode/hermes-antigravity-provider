"""PlanC S3/S4: conversation turns against a fake agy that really calls the parked MCP endpoint."""

import contextlib
import contextvars
import json
import logging
import os
import shutil
import sys
import threading
import subprocess
import time
import types
from pathlib import Path

import pytest

from antigravity_acp_mcp.acp_connection import AcpConnection, AcpProcessExit
from antigravity_acp_mcp.client import AntigravityAcpMcpClient, _spawn_factory
from antigravity_acp_mcp.conversation import (
    GUARD_TEXT,
    CancelledByUser,
    Conversation,
    ConversationClosed,
    ProviderError,
    RateLimited,
    Registry,
    StepTimeout,
)

from ._support import FAKE_AGY as FAKE, SYS, TOOLS, asst, events, make_conv, tool_rows, tree_helpers

U1 = {"role": "user", "content": "check a and b"}
SAMPLE_429 = ("E1123 02:31:21.478230     119 errorreport.go:273] Error 429, Message: Resource has been exhausted "
              "(e.g. check quota)., Status: RESOURCE_EXHAUSTED, Details: []")


def test_two_hop_turn_is_one_prompt_then_continue_sends_only_the_delta(tmp_path):
    conv, log = make_conv(tmp_path, [
        [{"call": {"name": "fetch", "arguments": {"k": "a"}}},
         {"call": {"name": "fetch", "arguments": {"k": "b"}}}, {"text": "both fine"}],
        [{"text": "c fine"}],
    ])
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r1["tool_calls"]] == [{"k": "a"}]
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A"])]
        r2 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r2["tool_calls"]] == [{"k": "b"}]
        msgs += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["B"])]
        r3 = conv.run(msgs, TOOLS, "m")
        assert r3["tool_calls"] == [] and r3["text"] == "both fine"
        ev = events(log)
        assert [e["n"] for e in ev if e["ev"] == "prompt"] == [0]  # one ACP prompt for the whole turn
        assert [e["text"] for e in ev if e["ev"] == "answer"] == ["A", "B"]
        assert "SYS-MARK" in next(e for e in ev if e["ev"] == "prompt")["text"]  # system band in the prompt, no append
        meta = next(e for e in ev if e["ev"] == "new")["meta"]["antigravity"]
        assert set(meta) == {"disabledTools", "eagerMcpServers", "mcpMaxOutputBytes"}  # no systemPrompt append
        assert meta["eagerMcpServers"][0].startswith("hermes-")
        msgs += [{"role": "assistant", "content": "both fine (as stored by Hermes)"},
                 {"role": "user", "content": "now c"}]
        r4 = conv.run(msgs, TOOLS, "m")
        assert r4["text"] == "c fine"
        prompts = [e for e in events(log) if e["ev"] == "prompt"]
        assert prompts[1]["sid"] == prompts[0]["sid"] and prompts[1]["text"] == "now c"
    finally:
        conv.close()


def test_deadline_retires_and_replay_guard_blocks_reissue(tmp_path):
    conv, log = make_conv(tmp_path, [
        [{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"text": "never"}],
        [{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"echo_last": True}],
    ], call_deadline=0.5)
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        time.sleep(1.5)  # Hermes approval takes longer than the call deadline
        assert any(e["ev"] == "cancel" for e in events(log))
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A-late"])]
        r2 = conv.run(msgs, TOOLS, "m")
        assert r2["tool_calls"] == []  # the re-issued call was not handed to Hermes again
        assert GUARD_TEXT in r2["text"]
        ev = events(log)
        prompts = [e for e in ev if e["ev"] == "prompt"]
        assert prompts[1]["sid"] != prompts[0]["sid"]  # fresh session after the cancel
        assert "A-late" in prompts[1]["text"] and "already executed" in prompts[1]["text"]
    finally:
        conv.close()


def test_new_user_row_while_parked_supersedes(tmp_path):
    conv, log = make_conv(tmp_path, [[{"call": {"name": "fetch", "arguments": {"k": "a"}}}], [{"text": "redo"}]])
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A"]),
                 {"role": "user", "content": "also c"}]
        r2 = conv.run(msgs, TOOLS, "m")
        assert r2["text"] == "redo"
        ev = events(log)
        assert any(e["ev"] == "cancel" for e in ev)
        assert len({e["sid"] for e in ev if e["ev"] == "prompt"}) == 2
    finally:
        conv.close()


def test_cancel_while_in_flight_returns_fast(tmp_path):
    conv, log = make_conv(tmp_path, [[{"silent": 20}]])
    try:
        err = {}
        token = threading.Event()

        def go():
            try:
                conv.run([SYS, U1], TOOLS, "m", token)
            except Exception as exc:  # noqa: BLE001
                err["e"] = exc

        th = threading.Thread(target=go)
        th.start()
        time.sleep(1.0)
        t = time.monotonic()
        conv.cancel(token)
        th.join(5)
        assert not th.is_alive() and time.monotonic() - t < 5
        assert isinstance(err.get("e"), CancelledByUser)
        assert any(e["ev"] == "cancel" for e in events(log))
    finally:
        conv.close()


def test_cancel_reaps_the_warm_child_in_the_interrupt_path(tmp_path):
    # User stop is terminal: the interrupt path itself must signal the tree
    # (a daemon retiree could die with a request-slot worker before reaping).
    conv, log = make_conv(tmp_path, [[{"silent": 20}]])
    try:
        err = {}
        token = threading.Event()

        def go():
            try:
                conv.run([SYS, U1], TOOLS, "m", token)
            except Exception as exc:  # noqa: BLE001
                err["e"] = exc

        th = threading.Thread(target=go)
        th.start()
        time.sleep(1.0)
        conn = conv.conn
        assert conn is not None and conn._proc is not None
        pid = conn._proc.pid
        conv.cancel(token)
        th.join(5)
        assert isinstance(err.get("e"), CancelledByUser)
        assert conn._proc.poll() is not None  # reaped synchronously, not left warm
        with pytest.raises(OSError):
            os.kill(pid, 0)
        assert conv.closed and conv.conn is None
    finally:
        conv.close()  # idempotent after a terminal cancel


def test_registry_replaces_a_cancelled_conversation(tmp_path):
    from antigravity_acp_mcp.conversation import Registry
    behaviour = json.dumps({"script": [[{"text": "hi"}]], "log": str(tmp_path / "r.log"), "new_delay": 0})
    conns = []

    def spawn(key: str, cwd: str):
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        conns.append(conn)
        return conn

    reg = Registry(spawn)
    first = reg.get("k1")
    assert reg.get("k1") is first  # warm reuse while the conversation is alive
    first.run([SYS, U1], [], "m")
    first.cancel()  # user stop with no in-flight turn: still terminal
    assert first.closed and conns[0]._proc.poll() is not None
    second = reg.get("k1")
    assert second is not first and not second.closed
    assert second.fence == first.fence  # render state carries over
    reg.close_all()


def test_silent_model_step_times_out(tmp_path):
    conv, _ = make_conv(tmp_path, [[{"silent": 10}]], step_deadline=0.8)
    try:
        t = time.monotonic()
        with pytest.raises(StepTimeout):
            conv.run([SYS, U1], TOOLS, "m")
        assert time.monotonic() - t < 5
    finally:
        conv.close()


def test_silence_after_resume_also_times_out(tmp_path):
    conv, _ = make_conv(tmp_path, [[{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"silent": 10}]],
                        step_deadline=0.8)
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        time.sleep(1.5)  # waiting on Hermes does not count as model inactivity
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A"])]
        with pytest.raises(StepTimeout):
            conv.run(msgs, TOOLS, "m")
    finally:
        conv.close()


def test_real_429_line_raises_rate_limited_fast(tmp_path):
    # max_failovers=0 pins the surfacing contract (issue #116); the bounded
    # in-turn failover path is pinned in test_c_issue116_quota_failover.py.
    conv, _ = make_conv(tmp_path, [[{"stderr": SAMPLE_429}, {"silent": 10}]], max_failovers=0)
    try:
        t = time.monotonic()
        with pytest.raises(RateLimited) as info:
            conv.run([SYS, U1], TOOLS, "m")
        assert time.monotonic() - t < 5
        assert "Resource has been exhausted" not in str(info.value) or "429" in str(info.value)
    finally:
        conv.close()


# Issue #127: the official server's glog INFO plan dump contains "higher rate
# limits"; it is diagnostics and must never kill a healthy in-flight turn.
INFO_PLAN_LINE = (
    "I1130 09:15:32.114512     1 onboard.py:417] loadCodeAssist response: "
    "{'paidTier': {'id': 'g1-pro-tier', 'name': 'Google AI Pro', "
    "'upgradeSubscriptionText': 'You can upgrade to a Google AI Ultra plan to "
    "receive higher rate limits.'}}"
)


def test_startup_info_plan_line_does_not_kill_a_normal_turn(tmp_path):
    conv, log = make_conv(tmp_path, [[{"text": "OK"}]],
                          behaviour_extra={"startup_stderr": [INFO_PLAN_LINE]})
    try:
        r = conv.run([SYS, U1], TOOLS, "m")  # no RateLimited kill (issue #127)
        assert r["text"] == "OK"
        ev = events(log)
        assert [e["n"] for e in ev if e["ev"] == "prompt"] == [0]
        assert not any(e["ev"] == "cancel" for e in ev)  # healthy turn: no fake-429 session kill
    finally:
        conv.close()


def test_startup_info_line_does_not_mask_a_real_429(tmp_path):
    conv, _ = make_conv(tmp_path, [[{"stderr": SAMPLE_429}, {"silent": 10}]], max_failovers=0,
                        behaviour_extra={"startup_stderr": [INFO_PLAN_LINE]})
    try:
        t = time.monotonic()
        with pytest.raises(RateLimited):
            conv.run([SYS, U1], TOOLS, "m")
        assert time.monotonic() - t < 5
    finally:
        conv.close()


# The plan dump can exceed the connection's per-readline bound; its tail
# chunk carries no severity header and must not classify either (issue #127).
INFO_LONG_LINE = (
    "I1130 09:15:32.114512     1 onboard.py:417] loadCodeAssist response: "
    + "x" * 4200
    + " {'upgradeSubscriptionText': 'You can upgrade to a Google AI Ultra "
    "plan to receive higher rate limits.'}"
)


def test_startup_info_line_beyond_the_readline_bound_does_not_kill_a_turn(tmp_path):
    assert len(INFO_LONG_LINE) > 4096  # the phrase must land in a tail chunk
    conv, log = make_conv(tmp_path, [[{"text": "OK"}]],
                          behaviour_extra={"startup_stderr": [INFO_LONG_LINE]})
    try:
        r = conv.run([SYS, U1], TOOLS, "m")
        assert r["text"] == "OK"
        assert not any(e["ev"] == "cancel" for e in events(log))
    finally:
        conv.close()


# The INFO suppression must follow PHYSICAL LINE ownership, not per-chunk
# header looks: a long ERROR record whose middle chunk happens to begin with
# INFO-header-shaped text is still one ERROR record — its signature-bearing
# tail chunk must keep classifying (pre-gate behavior preserved).
_E_HEAD = "E1130 02:31:21.478230     119 errorreport.go:273] "
_INFOISH = "I1130 09:15:32.114512     1 echo.py:1] plan echo: "
ERROR_LONG_MID_INFO = (
    _E_HEAD + "x" * (4096 - len(_E_HEAD))          # chunk 1 ends at byte 4096
    + _INFOISH + "y" * 4100                         # chunk 2 starts INFO-shaped, no signature
    + "Error 429, Message: Resource has been exhausted (check quota)."  # chunk 3
)


def test_error_record_with_info_shaped_middle_chunk_still_fast_fails(tmp_path):
    assert ERROR_LONG_MID_INFO[4096:].startswith(_INFOISH)  # boundary lands as designed
    assert ERROR_LONG_MID_INFO.index("Error 429") >= 2 * 4096  # signature in chunk 3
    conv, _ = make_conv(tmp_path, [[{"stderr": ERROR_LONG_MID_INFO},
                                    {"silent": 3}, {"text": "LATE"}]], max_failovers=0)
    try:
        t = time.monotonic()
        with pytest.raises(RateLimited):
            conv.run([SYS, U1], TOOLS, "m")
        assert time.monotonic() - t < 5
    finally:
        conv.close()


# Same ownership rule, harder placement: the signature lives INSIDE the
# INFO-shaped continuation chunk itself.  The reader's physical-line state
# machine already decided this line is not INFO, so the classifier must not
# re-gate the chunk on its header-shaped bytes — pre-gate code classified
# this input as rate-limit, and the severity gate must not lose it.
ERROR_LONG_SIG_IN_CHUNK2 = (
    _E_HEAD + "x" * (4096 - len(_E_HEAD))          # chunk 1 ends at byte 4096
    + _INFOISH + "z" * 100                         # chunk 2 starts INFO-shaped
    + "Error 429, Message: Resource has been exhausted (check quota)."
    + "w" * 50                                     # signature inside chunk 2
)


def test_error_record_with_info_shaped_chunk2_carrying_its_own_signature_fast_fails(tmp_path):
    idx = ERROR_LONG_SIG_IN_CHUNK2.index("Error 429")
    assert 4096 <= idx < 2 * 4096                  # signature inside chunk 2
    assert ERROR_LONG_SIG_IN_CHUNK2[4096:].startswith(_INFOISH)
    conv, _ = make_conv(tmp_path, [[{"stderr": ERROR_LONG_SIG_IN_CHUNK2},
                                    {"silent": 3}, {"text": "LATE"}]], max_failovers=0)
    try:
        t = time.monotonic()
        with pytest.raises(RateLimited):
            conv.run([SYS, U1], TOOLS, "m")
        assert time.monotonic() - t < 5
    finally:
        conv.close()


def test_facade_tool_calls_stream_and_cancel(tmp_path, monkeypatch):
    log = tmp_path / "agy.log"
    behaviour = json.dumps({"script": [[{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"text": "done"}]],
                            "log": str(log)})
    client = AntigravityAcpMcpClient(acp_command=sys.executable, acp_args=[FAKE, behaviour])
    msgs = [SYS, {"role": "user", "content": "facade turn " + tmp_path.name}]
    c1 = client.chat.completions.create(model="m", messages=msgs, tools=TOOLS)
    tc = c1.choices[0].message.tool_calls
    assert c1.choices[0].finish_reason == "tool_calls" and json.loads(tc[0].function.arguments) == {"k": "a"}
    msgs += [{"role": "assistant", "content": "", "tool_calls": [
        {"id": tc[0].id, "type": "function", "function": {"name": "fetch", "arguments": tc[0].function.arguments}}]},
        {"role": "tool", "tool_call_id": tc[0].id, "content": "A"}]
    chunks = client.chat.completions.create(model="m", messages=msgs, tools=TOOLS, stream=True)
    assert chunks[0].choices[0].delta.content == "done"
    assert [e["n"] for e in events(log) if e["ev"] == "prompt"] == [0]
    client.cancel()  # nothing in flight: no-op
    client.close()



@pytest.mark.skipif(os.name == "nt", reason="POSIX shell stands in for the native agy binary")
@pytest.mark.parametrize("args_env", ['["acp"]', "acp --disable-telemetry"])
def test_facade_launches_configured_agy_command_with_configured_args(tmp_path, monkeypatch, args_env):
    import shlex

    import antigravity_acp_mcp.client as facade

    argv_log = tmp_path / "argv.log"
    behaviour = json.dumps({"script": [[{"text": "native"}]], "log": str(tmp_path / "agy.log")})
    agy = tmp_path / "bin" / "agy"
    agy.parent.mkdir()
    agy.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(argv_log))}\n"
        f"exec {shlex.quote(sys.executable)} {shlex.quote(FAKE)} {shlex.quote(behaviour)}\n",
        encoding="utf-8",
    )
    agy.chmod(0o755)
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_COMMAND", str(agy))
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_ARGS", args_env)
    mux_checks: list[tuple[str, list[str]]] = []
    real_mux_check = facade._acp_launch_is_mux
    monkeypatch.setattr(
        facade, "_acp_launch_is_mux",
        lambda command, args: mux_checks.append((command, list(args))) or real_mux_check(command, args),
    )

    client = AntigravityAcpMcpClient()
    msgs = [SYS, {"role": "user", "content": "native agy turn " + tmp_path.name}]
    assert client.chat.completions.create(model="m", messages=msgs, tools=TOOLS).choices[0].message.content == "native"

    configured = ["acp"] if args_env.startswith("[") else ["acp", "--disable-telemetry"]
    argv = argv_log.read_text(encoding="utf-8").splitlines()
    profile = Path(argv[argv.index("--gemini-dir") + 1])  # HAP-9 isolation flags follow
    assert profile.parent == tmp_path / "hermes-home" / "cache" / "agy-parked-profile"  # per turn home (HAP-14)
    expected = [*configured, "--include-default-customizations=false", "--gemini-dir", str(profile),
                "--agent", "hermes-parked"]
    assert argv == expected
    assert (str(agy), configured) in mux_checks
    assert any(key[2:] == (str(agy), tuple(expected)) for key in facade._registries)
    client.close()

def test_cancel_before_run_starts(tmp_path):
    conv, log = make_conv(tmp_path, [[{"text": "never"}]])
    try:
        token = threading.Event()
        token.set()
        with pytest.raises(CancelledByUser):
            conv.run([SYS, U1], TOOLS, "m", token)
        assert not [e for e in events(log) if e["ev"] == "prompt"]
    finally:
        conv.close()


def test_rate_limit_is_not_sticky_next_request_uses_a_fresh_child(tmp_path):
    # max_failovers=0 isolates the drop-and-reattach contract (issue #116):
    # the rate-limited child is retired and the NEXT request spawns a fresh
    # one.  The in-turn failover that consumes this behaviour is pinned in
    # test_c_issue116_quota_failover.py.
    conv, _ = make_conv(tmp_path, [[{"stderr": SAMPLE_429}, {"silent": 10}],
                                   [{"text": "back"}]], max_failovers=0)
    try:
        with pytest.raises(RateLimited):
            conv.run([SYS, U1], TOOLS, "m")
        r = conv.run([SYS, U1, {"role": "user", "content": "again"}], TOOLS, "m")
        assert r["text"] == "back"
    finally:
        conv.close()


def test_straggler_from_retired_generation_is_refused():
    from antigravity_acp_mcp.parked_mcp import ParkedCall
    conv = Conversation("k", lambda key, cwd: None)
    try:
        conv.gen = 3
        call = ParkedCall("fetch", {"k": "a"})
        conv._on_call(2, call)
        assert call.state != "parked" and call.is_error and conv.events.empty()
    finally:
        conv.close()


def test_guest_while_in_flight_does_not_touch_the_owned_turn(tmp_path):
    from antigravity_acp_mcp.matcher import BTW_FORK_MARKER
    conv, log = make_conv(tmp_path, [[{"silent": 2}, {"text": "main done"}]])
    try:
        out = {}
        th = threading.Thread(target=lambda: out.update(r=conv.run([SYS, U1], TOOLS, "m")))
        th.start()
        time.sleep(0.8)
        fork = [SYS, U1, {"role": "user", "content": BTW_FORK_MARKER + " ... what is a?"}]
        assert conv.run(fork, [], "m") == {"guest": True}
        th.join(10)
        assert out["r"]["text"] == "main done"
        assert not any(e["ev"] == "cancel" for e in events(log))
    finally:
        conv.close()


def test_native_tool_update_trips_and_cancels(tmp_path):
    from antigravity_acp_mcp.conversation import ProviderError
    conv, log = make_conv(tmp_path, [[{"foreign": True}, {"silent": 10}]])
    try:
        with pytest.raises(ProviderError, match="native tool"):
            conv.run([SYS, U1], TOOLS, "m")
        assert any(e["ev"] == "cancel" for e in events(log))
    finally:
        conv.close()


def test_model_change_switches_in_place_on_the_live_session(tmp_path):
    # Issue #180: a model change mid-conversation re-selects on the live session when the
    # server accepts the switch; the fail-closed replay fallback is pinned in the media tests.
    conv, log = make_conv(tmp_path, [[{"text": "one"}], [{"text": "two"}]])
    try:
        msgs = [SYS, U1]
        conv.run(msgs, TOOLS, "m1")
        msgs += [{"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}]
        conv.run(msgs, TOOLS, "m2")
        ev = events(log)
        assert len({e["sid"] for e in ev if e["ev"] == "prompt"}) == 1
        assert any(e["ev"] == "set_model" and e.get("modelId") == "m2" for e in ev)
    finally:
        conv.close()


def test_guard_loop_stops_with_a_visible_message_and_guard_clears_after_end(tmp_path):
    from antigravity_acp_mcp.conversation import GUARD_LOOP_TEXT
    a = {"call": {"name": "fetch", "arguments": {"k": "a"}}}
    conv, _ = make_conv(tmp_path, [[a], [a, a, {"silent": 5}]], call_deadline=0.5)
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        time.sleep(1.2)  # deadline -> retired
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A"])]
        r2 = conv.run(msgs, TOOLS, "m")
        assert r2["text"] == GUARD_LOOP_TEXT and r2["tool_calls"] == []
    finally:
        conv.close()


def test_cancel_while_the_session_is_opening_returns_within_5s(tmp_path):
    conv, _ = make_conv(tmp_path, [[{"text": "late"}]], new_delay=12)
    try:
        err, token = {}, threading.Event()

        def go():
            try:
                conv.run([SYS, U1], TOOLS, "m", token)
            except Exception as exc:  # noqa: BLE001
                err["e"] = exc

        th = threading.Thread(target=go)
        th.start()
        time.sleep(1.0)
        t = time.monotonic()
        conv.cancel(token)
        th.join(6)
        assert not th.is_alive() and time.monotonic() - t < 5
        assert isinstance(err.get("e"), CancelledByUser)
    finally:
        conv.close()


def test_btw_guest_while_the_owner_is_opening_is_a_guest(tmp_path):
    from antigravity_acp_mcp.matcher import BTW_FORK_MARKER
    conv, log = make_conv(tmp_path, [[{"text": "main done"}]], new_delay=2)
    try:
        out = {}
        th = threading.Thread(target=lambda: out.update(r=conv.run([SYS, U1], TOOLS, "m")))
        th.start()
        time.sleep(0.8)
        fork = [SYS, U1, {"role": "user", "content": BTW_FORK_MARKER + " ... what is a?"}]
        assert conv.run(fork, [], "m") == {"guest": True}
        th.join(10)
        assert out["r"]["text"] == "main done"
        assert not any(e["ev"] == "cancel" for e in events(log))
    finally:
        conv.close()


def test_failed_open_is_a_provider_error_and_not_live(tmp_path):
    from antigravity_acp_mcp.conversation import ProviderError

    def spawn(key, cwd):
        raise FileNotFoundError("no such launcher")

    conv = Conversation("k1", spawn)
    try:
        with pytest.raises(ProviderError, match="could not open"):
            conv.run([SYS, U1], TOOLS, "m")
        assert conv.live is False
    finally:
        conv.close()


def test_child_spawned_after_close_is_reaped(tmp_path):
    started, gate = [], threading.Event()
    log = tmp_path / "agy.log"
    behaviour = json.dumps({"script": [[{"text": "x"}]], "log": str(log)})

    def spawn(key, cwd):
        gate.wait(5)  # still spawning when the conversation is closed (close() removes its cwd)
        conn = AcpConnection(sys.executable, [FAKE, behaviour], str(tmp_path))
        conn.start()
        started.append(conn)
        return conn

    conv = Conversation("", spawn, stateless=True)
    token = threading.Event()
    def go():
        with contextlib.suppress(Exception):
            conv.run([SYS, U1], TOOLS, "m", token)

    th = threading.Thread(target=go)
    th.start()
    time.sleep(0.5)
    conv.cancel(token)
    conv.close()
    gate.set()
    th.join(10)
    deadline = time.monotonic() + 10
    while started and not started[0].exited and time.monotonic() < deadline:
        time.sleep(0.1)
    assert started and started[0].exited


def test_refused_native_attempt_does_not_cancel_the_turn(tmp_path):
    conv, log = make_conv(tmp_path, [[{"refused_native": True}, {"text": "fine"}]])
    try:
        assert conv.run([SYS, U1], TOOLS, "m")["text"] == "fine"
        assert not any(e["ev"] == "cancel" for e in events(log))
    finally:
        conv.close()


_M3_FAKE_AGY = r'''
import json, os, sys, threading, time, urllib.request

B = json.loads(sys.argv[1])
LOG = B["log"]
lock = threading.Lock()
state = {"sessions": {}, "inflight": None, "next_sid": 0, "pending": {}}


def log(**kw):
    with lock, open(LOG, "a") as fh:
        fh.write(json.dumps(kw) + "\n")


def emit(obj):
    with lock:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def update(sid, payload):
    emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": payload}})


def request_permission(sid, tcid, server_name, tool_name, raw_input=None):
    rid = f"perm-{time.monotonic_ns()}"
    ev = threading.Event()
    slot = {"event": ev, "resp": None}
    with lock:
        state["pending"][rid] = slot
    tool_call = {
        "toolCallId": tcid,
        "title": f"{server_name}_{tool_name}",
        "_meta": {"is_mcp_tool_call": True, "mcp": {"server": server_name, "tool": tool_name}},
    }
    if raw_input is not None:
        tool_call["rawInput"] = raw_input
    emit({
        "jsonrpc": "2.0",
        "id": rid,
        "method": "session/request_permission",
        "params": {
            "sessionId": sid,
            "toolCall": tool_call,
            "options": [{"optionId": "allow", "name": "allow_once", "kind": "allow_once"}],
        },
    })
    ev.wait(10.0)
    with lock:
        state["pending"].pop(rid, None)


def mcp_call(server, name, arguments):
    headers = {h["name"]: h["value"] for h in server.get("headers", [])}
    headers.update({"Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    body = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }).encode()
    req = urllib.request.Request(server["url"], data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read() or b"{}")
    except Exception as exc:
        return {"error": type(exc).__name__}
    res = data.get("result") or {}
    text = "".join(c.get("text", "") for c in res.get("content", []))
    return {"text": text, "isError": bool(res.get("isError"))}


def do_call(sid, server, call_spec, *, sync_perm=False, skip_completed=False):
    tcid = f"tc{time.monotonic_ns()}"
    name, args = call_spec["name"], call_spec.get("arguments", {})
    if sync_perm:
        request_permission(sid, tcid, server["name"], name)
    update(sid, {
        "sessionUpdate": "tool_call",
        "toolCallId": tcid,
        "status": "in_progress",
        "title": server["name"] + "_" + name,
        "_meta": {"is_mcp_tool_call": True, "mcp": {"server": server["name"], "tool": name}},
    })
    ans = mcp_call(server, name, args)
    log(ev="answer", sid=sid, name=name, args=args, **ans)
    failed = bool(ans.get("isError") or ans.get("error"))
    if failed:
        update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": tcid, "status": "failed"})
    elif not skip_completed:
        update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": tcid, "status": "completed"})
    return ans, failed


def run_prompt(rid, sid, steps, token):
    server = state["sessions"][sid]
    last = ""
    for step in steps:
        if token["cancelled"]:
            return
        if "call" in step:
            ans, failed = do_call(
                sid, server, step["call"],
                sync_perm=bool(step.get("sync_perm")),
                skip_completed=bool(step.get("skip_completed")),
            )
            if failed and step.get("retry_on_error"):
                ans, _ = do_call(sid, server, step["call"], skip_completed=bool(step.get("skip_completed")))
            last = ans.get("text", "")
        elif "concurrent_rhgo" in step:
            spec = step["concurrent_rhgo"]
            name = spec["name"]
            args_a = spec["args_a"]
            args_b = spec["args_b"]
            with_raw = bool(spec.get("agy152_raw_input"))
            tc_a = f"tcA-{time.monotonic_ns()}"
            tc_b = f"tcB-{time.monotonic_ns()}"
            raw_a = {"arguments": args_a, **args_a} if with_raw else None
            raw_b = {"arguments": args_b, **args_b} if with_raw else None

            def emit_call_start(tcid, raw_input):
                if with_raw:
                    update(sid, {
                        "sessionUpdate": "tool_call", "toolCallId": tcid, "status": "pending",
                        "title": server["name"] + "_" + name,
                        "_meta": {"is_mcp_tool_call": True, "mcp": {"server": server["name"], "tool": name}},
                        "rawInput": raw_input,
                    })
                request_permission(sid, tcid, server["name"], name, raw_input=raw_input)
                in_prog = {
                    "sessionUpdate": "tool_call_update", "toolCallId": tcid, "status": "in_progress",
                    "title": server["name"] + "_" + name,
                    "_meta": {"is_mcp_tool_call": True, "mcp": {"server": server["name"], "tool": name}},
                }
                if raw_input is not None:
                    in_prog["rawInput"] = raw_input
                update(sid, in_prog)

            emit_call_start(tc_a, raw_a)
            emit_call_start(tc_b, raw_b)

            a_sent = threading.Event()
            b_completed = threading.Event()
            res_holder = {}

            def run_a():
                a_sent.set()
                lost = mcp_call(server, name, args_a)
                log(ev="answer", sid=sid, name=name, args=args_a, phase="lost_after_200", **lost)
                b_completed.wait(10.0)
                retried = mcp_call(server, name, args_a)
                log(ev="answer", sid=sid, name=name, args=args_a, phase="retry", **retried)
                res_holder["a"] = retried.get("text", "")
                update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": tc_a, "status": "completed"})

            def run_b():
                a_sent.wait(5.0)
                time.sleep(0.02)
                ans_b = mcp_call(server, name, args_b)
                log(ev="answer", sid=sid, name=name, args=args_b, phase="sibling", **ans_b)
                res_holder["b"] = ans_b.get("text", "")
                update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": tc_b, "status": "completed"})
                request_permission(sid, tc_a, server["name"], name, raw_input=raw_a)
                b_completed.set()

            ta = threading.Thread(target=run_a, daemon=True)
            tb = threading.Thread(target=run_b, daemon=True)
            ta.start()
            tb.start()
            ta.join(15.0)
            tb.join(15.0)

            tc_a2 = f"tcA2-{time.monotonic_ns()}"
            request_permission(sid, tc_a2, server["name"], name, raw_input=raw_a)
            in_prog2 = {
                "sessionUpdate": "tool_call", "toolCallId": tc_a2, "status": "in_progress",
                "title": server["name"] + "_" + name,
                "_meta": {"is_mcp_tool_call": True, "mcp": {"server": server["name"], "tool": name}},
            }
            if raw_a is not None:
                in_prog2["rawInput"] = raw_a
            update(sid, in_prog2)
            fresh_a = mcp_call(server, name, args_a)
            log(ev="answer", sid=sid, name=name, args=args_a, phase="post_batch_repeat", **fresh_a)
            update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": tc_a2, "status": "completed"})
            last = f"{res_holder.get('a', '')}|{res_holder.get('b', '')}|{fresh_a.get('text', '')}"
        elif "text" in step:
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": step["text"]}})
        elif step.get("echo_last"):
            update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": last}})
    with lock:
        if token["done"]:
            return
        token["done"] = True
    emit({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})


for line in sys.stdin:
    msg = json.loads(line)
    method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if method is None and rid is not None:
        with lock:
            slot = state["pending"].get(rid)
        if slot is not None:
            slot["resp"] = msg
            slot["event"].set()
        continue
    if method == "initialize":
        emit({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentInfo": {"name": "antigravity-acp", "version": "1.5.2"},
            "agentCapabilities": {"mcpCapabilities": {"http": True}, "promptCapabilities": {"image": True}},
        }})
    elif method == "session/new":
        state["next_sid"] += 1
        sid = f"s{state['next_sid']}"
        state["sessions"][sid] = params["mcpServers"][0]
        log(ev="new", sid=sid)
        emit({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": sid}})
    elif method in ("session/set_model", "session/set_config_option", "session/close"):
        emit({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif method == "session/prompt":
        sid = params["sessionId"]
        n = sum(1 for ln in open(LOG) if '"ev": "prompt"' in ln) if os.path.exists(LOG) else 0
        log(ev="prompt", sid=sid, n=n)
        steps = B["script"][n] if n < len(B["script"]) else [{"text": "ok"}]
        token = {"cancelled": False, "done": False, "rid": rid}
        state["inflight"] = token
        threading.Thread(target=run_prompt, args=(rid, sid, steps, token), daemon=True).start()
    elif method == "session/cancel":
        token = state["inflight"]
        log(ev="cancel", sid=params.get("sessionId"))
        if token and not token["done"]:
            token["cancelled"] = True
            token["done"] = True
            emit({"jsonrpc": "2.0", "id": token["rid"], "result": {"stopReason": "cancelled"}})
    elif rid is not None and method:
        emit({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "nf"}})
'''


def _make_m3_conv(tmp_path, script, **kw):
    fake = tmp_path / "m3_fake_agy.py"
    fake.write_text(_M3_FAKE_AGY)
    log = tmp_path / "m3_agy.log"
    behaviour = json.dumps({"script": script, "log": str(log)})

    def spawn(key, cwd):
        conn = AcpConnection(sys.executable, [str(fake), behaviour], cwd)
        conn.start()
        conn.initialize()
        return conn

    return Conversation("k-m3", spawn, **kw), log


def _inject_drop_on_sends(server, drop_indices):
    handler_cls = server._httpd.RequestHandlerClass
    orig_send = handler_cls._send
    counter = {"n": 0}

    def wrapped_send(self, status, payload=None):
        if (
            status == 200
            and isinstance(payload, dict)
            and isinstance(payload.get("result"), dict)
            and "content" in payload["result"]
        ):
            counter["n"] += 1
            if counter["n"] in drop_indices:
                raise ConnectionResetError(f"simulated drop #{counter['n']}")
        return orig_send(self, status, payload)

    handler_cls._send = wrapped_send


def test_probe1_dropped_http_200_retry_hits_completed_cache_single_handoff(tmp_path):
    conv, log = _make_m3_conv(tmp_path, [[
        {"call": {"name": "fetch", "arguments": {"k": "a"}}, "retry_on_error": True},
        {"echo_last": True},
    ]])
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r1["tool_calls"]] == [{"k": "a"}]
        _inject_drop_on_sends(conv.server, {1})
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A-cached"])]
        r2 = conv.run(msgs, TOOLS, "m")
        assert r2["tool_calls"] == [] and r2["text"] == "A-cached"
        ev = events(log)
        answers = [e for e in ev if e["ev"] == "answer"]
        assert len(answers) == 2
        assert "error" in answers[0]
        assert answers[1]["text"] == "A-cached"
        assert [e["n"] for e in ev if e["ev"] == "prompt"] == [0]
    finally:
        conv.close()


def test_probe2_intentional_repeat_after_completed_hands_out_twice(tmp_path):
    conv, log = _make_m3_conv(tmp_path, [[
        {"call": {"name": "fetch", "arguments": {"k": "a"}}},
        {"call": {"name": "fetch", "arguments": {"k": "a"}}, "sync_perm": True},
        {"echo_last": True},
    ]])
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r1["tool_calls"]] == [{"k": "a"}]
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["FIRST"])]
        r2 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r2["tool_calls"]] == [{"k": "a"}]
        assert r2["tool_calls"][0].id != r1["tool_calls"][0].id
        msgs += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["SECOND"])]
        r3 = conv.run(msgs, TOOLS, "m")
        assert r3["tool_calls"] == [] and r3["text"] == "SECOND"
        ev = events(log)
        assert [e["text"] for e in ev if e["ev"] == "answer"] == ["FIRST", "SECOND"]
        assert [e["n"] for e in ev if e["ev"] == "prompt"] == [0]
    finally:
        conv.close()


def test_degenerate_nudge_clears_completed_cache_before_reissue(tmp_path):
    conv, log = _make_m3_conv(tmp_path, [
        [{"call": {"name": "fetch", "arguments": {"k": "a"}}, "skip_completed": True}, {"text": "}"}],
        [{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"echo_last": True}],
    ])
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r1["tool_calls"]] == [{"k": "a"}]
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["BEFORE-NUDGE"])]
        r2 = conv.run(msgs, TOOLS, "m")
        # Degenerate "}" triggered nudge + clear_completed(); re-issued call parks freshly.
        assert [c.arguments for c in r2["tool_calls"]] == [{"k": "a"}]
        assert r2["tool_calls"][0].id != r1["tool_calls"][0].id
        msgs += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["AFTER-NUDGE"])]
        r3 = conv.run(msgs, TOOLS, "m")
        assert r3["tool_calls"] == [] and r3["text"] == "AFTER-NUDGE"
        ev = events(log)
        prompts = [e for e in ev if e["ev"] == "prompt"]
        assert len(prompts) == 2 and prompts[0]["sid"] == prompts[1]["sid"]
        assert [e["text"] for e in ev if e["ev"] == "answer"] == ["BEFORE-NUDGE", "AFTER-NUDGE"]
    finally:
        conv.close()


def test_resume_held_tool_result_images_are_priced_exactly_once(tmp_path):
    """Round-2 review P1 (round-3 P3 hardening): resume_held answers handed
    calls directly (no ``_start_prompt`` on that branch), so tool-result
    images must be priced at that point — and priced EXACTLY ONCE.  Two-run
    differencing (identical scenario with / without the image part) isolates
    the image cost from the round's prompt text, so a double charge cannot
    hide behind a ``>=``."""
    from antigravity_acp_mcp.conversation import tool_answer
    from antigravity_acp_mcp.usage_contract import estimate_tokens, image_estimate_tokens

    image_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="

    def run_round(dir_name: str, with_image: bool) -> int:
        base = tmp_path / dir_name
        base.mkdir()
        conv, _log = _make_m3_conv(base, [[
            {"call": {"name": "fetch", "arguments": {"k": "r1"}}, "retry_on_error": False},
            {"call": {"name": "fetch", "arguments": {"k": "r2"}}, "retry_on_error": True},
            {"call": {"name": "fetch", "arguments": {"k": "r1"}}},
            {"echo_last": True},
        ]])
        try:
            msgs = [SYS, U1]
            r1 = conv.run(msgs, TOOLS, "m")
            assert [c.arguments for c in r1["tool_calls"]] == [{"k": "r1"}]
            _inject_drop_on_sends(conv.server, {1, 2})
            content: object = "frame"
            if with_image:
                content = [
                    {"type": "text", "text": "frame"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]
            tool_row = {
                "role": "tool",
                "tool_call_id": r1["tool_calls"][0].id,
                "content": content,
            }
            before = conv._sent_est
            msgs += [asst(r1["tool_calls"]), tool_row]
            conv.run(msgs, TOOLS, "m")
            return conv._sent_est - before
        finally:
            conv.close()

    with_image = run_round("with_image", True)
    text_only = run_round("text_only", False)
    # The image part also contributes its [image] placeholder text (charged
    # via the answer text); the IMAGE cost itself must appear EXACTLY ONCE.
    img_text, img_parts = tool_answer([
        {"type": "text", "text": "frame"},
        {"type": "image_url", "image_url": {"url": image_url}},
    ])
    txt_text, _ = tool_answer("frame")
    expected = (
        estimate_tokens(img_text)
        + image_estimate_tokens(len(img_parts))
        - estimate_tokens(txt_text)
    )
    assert with_image - text_only == expected, (
        "resume_held must price a handed tool-result image exactly once: "
        f"with_image delta={with_image}, text-only delta={text_only}, "
        f"expected diff={expected}"
    )


def test_resume_held_clears_prior_round_cache_while_preserving_handed_round(tmp_path):
    conv, log = _make_m3_conv(tmp_path, [[
        {"call": {"name": "fetch", "arguments": {"k": "r1"}}, "retry_on_error": False},
        {"call": {"name": "fetch", "arguments": {"k": "r2"}}, "retry_on_error": True},
        {"call": {"name": "fetch", "arguments": {"k": "r1"}}},
        {"echo_last": True},
    ]])
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r1["tool_calls"]] == [{"k": "r1"}]
        # Drop HTTP 200 for both round 1 (r1) and round 2's first send (r2).
        _inject_drop_on_sends(conv.server, {1, 2})
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["R1-DROPPED"])]
        r2 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r2["tool_calls"]] == [{"k": "r2"}]
        # Round 1's un-retried dropped entry is still cached until round 2 enters resume_held.
        assert len(conv.server._completed) == 1

        msgs += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["R2-CACHED"])]
        r3 = conv.run(msgs, TOOLS, "m")
        # Round 2's retry of r2 hit _completed (preserved by preserve_parked=True), while r1 was cleared
        # on round 2 resume_held and therefore parks freshly for Hermes.
        assert [c.arguments for c in r3["tool_calls"]] == [{"k": "r1"}]
        assert r3["tool_calls"][0].id != r1["tool_calls"][0].id

        msgs += [asst(r3["tool_calls"]), *tool_rows(r3["tool_calls"], ["R1-FRESH"])]
        r4 = conv.run(msgs, TOOLS, "m")
        assert r4["tool_calls"] == [] and r4["text"] == "R1-FRESH"

        answers = [e for e in events(log) if e["ev"] == "answer"]
        assert len(answers) == 4
        assert answers[0]["args"] == {"k": "r1"} and "error" in answers[0]
        assert answers[1]["args"] == {"k": "r2"} and "error" in answers[1]
        assert answers[2]["args"] == {"k": "r2"} and answers[2]["text"] == "R2-CACHED"
        assert answers[3]["args"] == {"k": "r1"} and answers[3]["text"] == "R1-FRESH"
    finally:
        conv.close()


@pytest.mark.parametrize("agy152_raw_input", [True, False], ids=["layer1-rawInput", "layer2-no-rawInput"])
def test_rhgo1749_concurrent_same_name_sibling_completion_does_not_evict_retry(tmp_path, agy152_raw_input):
    """Regression for PR #83 concurrent same-name different-arg M3 edge case.

    Call A (k="alpha") and Call B (k="beta") run concurrently on the same tool name:
    - Call A writes HTTP 200 locally (delivery_ok=True) then response is lost in transit.
    - Sibling Call B completes first and ACP emits tool_call_update(completed).
    - Call A retries and MUST hit the completed cache (tool executes ONCE, not twice).
    - After both A and B complete, a post-batch intentional repeat of A executes fresh.
    """
    conv, log = _make_m3_conv(
        tmp_path,
        [[
            {
                "concurrent_rhgo": {
                    "name": "fetch",
                    "args_a": {"k": "alpha"},
                    "args_b": {"k": "beta"},
                    "agy152_raw_input": agy152_raw_input,
                },
            },
            {"echo_last": True},
        ]],
        collect_window=0.5,
    )
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, TOOLS, "m")
        assert len(r1["tool_calls"]) == 2
        by_k = {c.arguments["k"]: c for c in r1["tool_calls"]}
        assert set(by_k) == {"alpha", "beta"}
        answers_r1 = [
            "ALPHA-1" if c.arguments["k"] == "alpha" else "BETA-1"
            for c in r1["tool_calls"]
        ]
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], answers_r1)]

        # Call A's retry hits cache (zero extra handoff); next handoff is the post-batch intentional repeat.
        r2 = conv.run(msgs, TOOLS, "m")
        assert [c.arguments for c in r2["tool_calls"]] == [{"k": "alpha"}]
        assert r2["tool_calls"][0].id != by_k["alpha"].id

        msgs += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["ALPHA-FRESH"])]
        r3 = conv.run(msgs, TOOLS, "m")
        assert r3["tool_calls"] == []
        assert r3["text"] == "ALPHA-1|BETA-1|ALPHA-FRESH"

        ev = events(log)
        answers = [e for e in ev if e["ev"] == "answer"]
        by_phase = {e["phase"]: e for e in answers}
        assert by_phase["lost_after_200"]["text"] == "ALPHA-1"
        assert by_phase["sibling"]["text"] == "BETA-1"
        assert by_phase["retry"]["text"] == "ALPHA-1"
        assert by_phase["post_batch_repeat"]["text"] == "ALPHA-FRESH"
        assert [e["n"] for e in ev if e["ev"] == "prompt"] == [0]
    finally:
        conv.close()


def test_await_prefers_cancelled_over_process_exit_error_race(tmp_path):
    conv = Conversation("k1", lambda *_a: None, cwd=str(tmp_path))
    try:
        token = threading.Event()
        gen = conv.gen
        orig_get = conv.events.get

        def raced_get(*args, **kwargs):
            item = orig_get(*args, **kwargs)
            # Simulate cancel() setting token + advancing gen right as teardown
            # kills the child and emits AcpProcessExit(-15) into events.
            token.set()
            with conv.lock:
                conv.gen += 1
                conv.retire_reason = "cancelled"
            return item

        conv.events.put((gen, "error", AcpProcessExit("killed", exit_status=-15, retry_class=None)))
        conv.events.get = raced_get
        with pytest.raises(CancelledByUser):
            conv._await([SYS, U1], gen, token)
    finally:
        conv.close()


@pytest.mark.parametrize("window", [0.0, 30.0], ids=["zero-window", "open-window"])
def test_await_batches_already_queued_calls_and_zero_window_never_blocks(tmp_path, window):
    from antigravity_acp_mcp.parked_mcp import ParkedCall

    conv = Conversation("k1", lambda *_a: None, collect_window=window, cwd=str(tmp_path))
    try:
        gen = conv.gen
        first, second = ParkedCall("fetch", {"k": "a"}), ParkedCall("fetch", {"k": "b"})
        conv.events.put((gen, "call", first))
        conv.events.put((gen, "call", second))
        if window:
            # A same-generation non-call event ends the window without waiting on the clock.
            conv.events.put((gen, "end", types.SimpleNamespace(stop_reason="end_turn")))
        orig_get = conv.events.get
        blocking_waits: list[float] = []

        def recording_get(block=True, timeout=None):
            if block and timeout != 0.2:  # 0.2 is _await's idle poll before the first call arrives
                blocking_waits.append(timeout)
            return orig_get(block, timeout)

        conv.events.get = recording_get
        result = conv._await([SYS, U1], gen, threading.Event())
        assert result["tool_calls"] == [first, second]
        if not window:
            assert blocking_waits == []
    finally:
        conv.close()


def test_open_interruptibly_prefers_cancelled_when_opener_exits_on_teardown(tmp_path, monkeypatch):
    conv = Conversation("k1", lambda *_a: None, cwd=str(tmp_path))
    try:
        token = threading.Event()
        gen = conv.gen

        def fake_open(*_args, **_kwargs):
            token.set()
            raise AcpProcessExit("killed", exit_status=-15, retry_class=None)

        monkeypatch.setattr(conv, "_open_and_prompt", fake_open)
        with pytest.raises(CancelledByUser):
            conv._open_interruptibly(gen, [SYS, U1], [], "m", "[]", token)
    finally:
        conv.close()


@pytest.mark.parametrize(
    ("case", "expected", "match"),
    [
        ("opener-failure", "ModelUnsupported", "Unknown model ID: fake-model-a"),
        ("external-supersession", "ProviderError", "superseded by a newer request"),
    ],
)
def test_open_interruptibly_surfaces_opener_failure_and_still_honours_supersession(
        tmp_path, monkeypatch, case, expected, match):
    """HAP-10: an opener whose own _fail() advanced gen while conn.close() is still running must surface
    its real error, not "superseded"; a gen advanced by someone else still interrupts the wait."""
    from antigravity_acp_mcp import conversation as conv_mod
    from antigravity_acp_mcp.acp_connection import AcpRpcError

    blocked = threading.Event()  # the opener thread is parked inside the gated step
    checked = threading.Event()  # a whole poll ran while it was parked, so the gen check after it has run
    polled = threading.Event()  # the create thread came back for another poll: release the opener
    real_join = threading.Thread.join

    def join(self, timeout=None):
        if not self.name.startswith("acp-open-"):
            return real_join(self, timeout)
        if checked.is_set():
            polled.set()
        parked_at_entry = blocked.is_set()
        result = real_join(self, timeout)
        if parked_at_entry:
            checked.set()
        return result

    def park():
        blocked.set()
        assert polled.wait(5)

    class GatedConn:
        exited = False

        def close(self):
            if case == "opener-failure":
                park()  # a slow child teardown inside the opener's own _fail(drop_conn=True)

    def fake_new_session(*_a, **_kw):
        if case == "opener-failure":
            raise AcpRpcError(-32602, "Unknown model ID: fake-model-a")
        with conv.lock:
            conv.gen += 1  # a newer request took the conversation while session/new is still blocked
        park()
        raise AcpRpcError(-32603, "late session/new")

    monkeypatch.setattr(threading.Thread, "join", join)
    monkeypatch.setattr(conv_mod, "new_session", fake_new_session)
    conv = Conversation("k1", lambda *_a: GatedConn(), cwd=str(tmp_path))
    try:
        with pytest.raises(getattr(conv_mod, expected), match=match) as info:
            conv._open_interruptibly(conv.gen, [SYS, U1], [], "m", "[]", threading.Event())
        assert type(info.value).__name__ == expected
    finally:
        polled.set()
        for th in threading.enumerate():
            if th.name.startswith("acp-open-"):
                real_join(th, 5)
        conv.close()


def test_cancel_allows_prompt_thread_to_flush_session_cancel_before_conn_close(tmp_path):
    conv = Conversation("k1", lambda *_a: None, cwd=str(tmp_path))
    try:
        events_seq: list[str] = []
        cancel_sent = threading.Event()
        prompt_done = threading.Event()

        class _FakeConn:
            exited = False

            def close(self):
                events_seq.append(f"conn_close:prompt_done={prompt_done.is_set()}")

        class _FakeSession:
            def cancel(self):
                events_seq.append("session_cancel")
                cancel_sent.set()

            def close(self):
                pass

        def _prompt_worker():
            if cancel_sent.wait(timeout=2.0):
                time.sleep(0.05)
                prompt_done.set()
                events_seq.append("prompt_finished")

        th = threading.Thread(target=_prompt_worker, daemon=True)
        th.start()

        token = threading.Event()
        with conv.lock:
            conv.owner_token = token
            conv.conn = _FakeConn()
            conv.session = _FakeSession()
            conv.prompt_thread = th

        conv.cancel(token)
        assert events_seq == [
            "session_cancel",
            "prompt_finished",
            "conn_close:prompt_done=True",
        ]
    finally:
        conv.close()


def test_cancel_idle_reap_and_concurrent_external_isolation(tmp_path):
    h = tree_helpers()
    s_a, script, cmd_a, args_a = h._write_fixture(tmp_path, "conv_a", {"ignore_sigterm": True, "hang_prompt": True})
    s_b, _, cmd_b, args_b = h._write_fixture(tmp_path, "conv_b", {"ignore_sigterm": True})
    s_live, _, cmd_l, args_l = h._write_fixture(tmp_path, "conv_live", {"ignore_sigterm": True})
    s_idle, _, cmd_i, args_i = h._write_fixture(tmp_path, "conv_idle", {"ignore_sigterm": True})
    s_ext = tmp_path / "ext"
    s_ext.mkdir()
    ext_kw = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name != "nt":
        ext_kw["start_new_session"] = True
    ext = subprocess.Popen([sys.executable, str(script), "gc", str(s_ext), json.dumps({"max_seconds": 30.0})], **ext_kw)
    cmds = {"b": (cmd_l, args_l), "idle": (cmd_i, args_i)}
    reg = Registry(lambda k, c: _spawn_factory(*cmds[k])(k, c), idle_ttl=0.05)
    conv_a = Conversation("a", _spawn_factory(cmd_a, args_a))
    conv_b = Conversation("b", _spawn_factory(cmd_b, args_b))
    pids_a, pids_b, pids_idle, pids_reg_b = [], [], [], []
    try:
        assert conv_b.run([SYS, {"role": "user", "content": "b"}], TOOLS, "fake-model-a")["text"] == "ok"
        pids_b = h._tree_pids(s_b)
        token, err = threading.Event(), {}

        def _go():
            try:
                conv_a.run([SYS, {"role": "user", "content": "a"}], TOOLS, "fake-model-a", token)
            except BaseException as exc:  # noqa: BLE001
                err["exc"] = exc

        th = threading.Thread(target=_go)
        th.start()
        pids_a = h._tree_pids(s_a)
        time.sleep(0.2)
        conv_a.cancel(token)
        th.join(timeout=8.0)
        assert not th.is_alive() and isinstance(err.get("exc"), CancelledByUser)
        assert h._wait_until(lambda: all(not h._pid_alive(p) for p in pids_a), timeout=5.0)
        ext_pid = h._read_pid(s_ext / "grandchild.pid")
        assert all(h._pid_alive(p) for p in pids_b) and h._pid_alive(ext_pid)
        conv_a.close()
        conv_a.close()
        conv_b.close()

        c_idle = reg.get("idle")
        assert c_idle.run([SYS, {"role": "user", "content": "i"}], TOOLS, "fake-model-a")["text"] == "ok"
        pids_idle = h._tree_pids(s_idle)
        time.sleep(0.15)
        c_live = reg.get("b")
        assert h._wait_until(lambda: all(not h._pid_alive(p) for p in pids_idle), timeout=5.0)
        assert c_live.run([SYS, {"role": "user", "content": "live"}], TOOLS, "fake-model-a")["text"] == "ok"
        pids_reg_b = h._tree_pids(s_live)
        assert all(h._pid_alive(p) for p in pids_reg_b)
    finally:
        with contextlib.suppress(Exception):
            conv_a.close()
            conv_b.close()
        reg.close_all()
        ext.terminate()
        with contextlib.suppress(Exception):
            ext.wait(timeout=3.0)
        for sdir, pids in ((s_a, pids_a), (s_b, pids_b), (s_live, pids_reg_b), (s_idle, pids_idle), (s_ext, [ext.pid])):
            h._cleanup_state(sdir, pids)


def test_failed_handshake_and_discover_models_reap_wrapper_descendants(tmp_path, monkeypatch):
    h = tree_helpers()
    monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_MCP_COMMAND", raising=False)
    monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_COMMAND", raising=False)
    if "providers" not in sys.modules:
        class _StubProviderProfile:
            def __init__(self, **kw):
                for k, v in kw.items():
                    setattr(self, k, v)
        p_mod = types.ModuleType("providers")
        p_mod.register_provider = lambda *_a, **_kw: None
        p_base = types.ModuleType("providers.base")
        p_base.ProviderProfile = _StubProviderProfile
        monkeypatch.setitem(sys.modules, "providers", p_mod)
        monkeypatch.setitem(sys.modules, "providers.base", p_base)
    from antigravity_acp_mcp._plugin_entry import AntigravityAcpMcpProfile

    if os.name != "nt":
        s1, _, cmd1, args1 = h._write_fixture(tmp_path, "fail_init", {"fail_init_after_spawn": True, "init_exit_code": 5, "ignore_sigterm": True})
        cwd1 = tmp_path / "cwd1"
        cwd1.mkdir()
        pids1 = []
        try:
            with pytest.raises(AcpProcessExit) as exc_info:
                _spawn_factory(cmd1, args1)("k-init", str(cwd1))
            assert exc_info.value.exit_status == 5
            pids1 = h._tree_pids(s1)
            assert h._wait_until(lambda: all(not h._pid_alive(p) for p in pids1), timeout=5.0)
        finally:
            h._cleanup_state(s1, pids1)

    sh, _, cmd_h, args_h = h._write_fixture(tmp_path, "hang_init", {"hang_init": True, "ignore_sigterm": True, "shell_wrapper": True})
    cwd_h = tmp_path / "cwd_h"
    cwd_h.mkdir()
    conn_h, pids_h = AcpConnection(cmd_h, args_h, str(cwd_h)), []
    try:
        conn_h.start()
        pids_h = [conn_h._proc.pid, *h._tree_pids(sh)]
        with pytest.raises(TimeoutError):
            conn_h.initialize(timeout=0.3)
        conn_h.close()
        assert h._wait_until(lambda: all(not h._pid_alive(p) for p in pids_h), timeout=5.0)
    finally:
        with contextlib.suppress(Exception):
            conn_h.close()
        h._cleanup_state(sh, pids_h, conn_h._proc)

    s2, _, cmd2, args2 = h._write_fixture(tmp_path, "fail_disc", {"fail_session_new": True, "ignore_sigterm": True})
    pids2 = []
    try:
        prof = AntigravityAcpMcpProfile(
            name="antigravity-acp", display_name="Antigravity ACP", description="test",
            api_mode="chat_completions", base_url="acp://antigravity", auth_type="external_process",
            process_command=cmd2, process_args=tuple(args2),
        )
        assert prof.discover_models() is None
        pids2 = h._tree_pids(s2)
        assert h._wait_until(lambda: all(not h._pid_alive(p) for p in pids2), timeout=5.0)
    finally:
        h._cleanup_state(s2, pids2)


def test_registry_caps_idle_warm_children_across_conversations(tmp_path, monkeypatch):
    """Each Hermes conversation parks one warm agy child between turns. Distinct conversations (cron runs,
    delegated children) must not accumulate children for the whole idle TTL: beyond the process-wide cap the
    least-recently-used idle ones are reaped, and a conversation mid-turn is never touched."""
    from dataclasses import replace

    from antigravity_acp_mcp.conversation import IDLE_TTL_ENV, MAX_IDLE_WARM, MAX_IDLE_WARM_ENV, Registry

    assert MAX_IDLE_WARM == 4
    behaviour = json.dumps({"script": [[{"text": "hi"}]], "log": str(tmp_path / "r.log"), "new_delay": 0})
    conns: dict[str, AcpConnection] = {}

    def spawn(key: str, cwd: str):
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        conns[key] = conn
        return conn

    monkeypatch.setenv(MAX_IDLE_WARM_ENV, "2")
    monkeypatch.delenv(IDLE_TTL_ENV, raising=False)
    reg = Registry(spawn)  # default (long) idle TTL: only the cap can reap here
    try:
        convs = {}
        for key in ("k1", "k2", "k3"):
            convs[key] = reg.get(key)
            convs[key].run([SYS, {"role": "user", "content": key}], [], "m")
            time.sleep(0.01)
        convs["k1"].view = replace(convs["k1"].view, live=True)  # mid-turn: tool calls handed to Hermes
        reg.get("k4")
        assert not convs["k1"].closed and conns["k1"]._proc.poll() is None
        assert not convs["k3"].closed and conns["k3"]._proc.poll() is None
        assert not convs["k2"].closed  # 2 idle warm children (k2, k3) == cap
        convs["k4"] = reg.get("k4")
        convs["k4"].run([SYS, {"role": "user", "content": "k4"}], [], "m")
        convs["k1"].view = replace(convs["k1"].view, live=False)
        reg.get("k5")  # idle warm now k1, k2, k3, k4 -> the two least recently used go
        assert convs["k1"].closed and convs["k2"].closed
        assert conns["k1"]._proc.poll() is not None and conns["k2"]._proc.poll() is not None
        assert not convs["k3"].closed and not convs["k4"].closed

        # Invalid/non-finite env values fall back to default MAX_IDLE_WARM (4) and IDLE_TTL_SECONDS (1800).
        for bad in ("not-a-number", "-1", "nan", "inf"):
            monkeypatch.setenv(MAX_IDLE_WARM_ENV, bad)
            monkeypatch.setenv(IDLE_TTL_ENV, bad)
            assert reg._limits() == (1800.0, 4)

        # Operator override for IDLE_TTL_ENV reaps expired idle conversations on next get().
        monkeypatch.setenv(MAX_IDLE_WARM_ENV, "10")
        monkeypatch.setenv(IDLE_TTL_ENV, "0.02")
        time.sleep(0.05)
        reg.get("k6")
        assert convs["k3"].closed and convs["k4"].closed
    finally:
        reg.close_all()


def test_warm_child_recycled_after_max_sessions_per_conn(tmp_path, monkeypatch):
    from antigravity_acp_mcp.conversation import MAX_SESSIONS_PER_CONN, MAX_SESSIONS_PER_CONN_ENV

    assert MAX_SESSIONS_PER_CONN == 3
    monkeypatch.setenv(MAX_SESSIONS_PER_CONN_ENV, "2")

    log = tmp_path / "recycle.log"
    behaviour = json.dumps({
        "script": [
            [{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"text": "ok"}],
            [{"text": "ok"}],
            [{"text": "ok"}],
            [{"text": "ok"}],
        ],
        "log": str(log),
    })
    spawned: list[tuple[AcpConnection, str | None]] = []

    def spawn(key: str, cwd: str, model: str | None = None) -> AcpConnection:
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        spawned.append((conn, model))
        return conn

    conv = Conversation("k-recycle", spawn, cwd=str(tmp_path))
    try:
        # Turn 1 opens session #1 on child #1, then resume_held answers the tool call on the same session/child.
        msgs = [SYS, {"role": "user", "content": "u1"}]
        r1 = conv.run(msgs, TOOLS, "fake-model-a")
        assert len(r1["tool_calls"]) == 1
        assert len(spawned) == 1 and conv._conn_sessions == 1
        msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A"])]
        assert conv.run(msgs, TOOLS, "fake-model-a")["text"] == "ok"
        assert len(spawned) == 1 and conv._conn_sessions == 1
        # Continue turns stay on session #1 and never trigger child recycling.
        msgs += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "u2"}]
        assert conv.run(msgs, TOOLS, "fake-model-a")["text"] == "ok"
        msgs += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "u3"}]
        assert conv.run(msgs, TOOLS, "fake-model-a")["text"] == "ok"
        assert len(spawned) == 1 and not spawned[0][0].exited and conv._conn_sessions == 1

        # First replay opens session #2 on the SAME child #1 (limit=2).
        assert conv.run([SYS, {"role": "user", "content": "fresh-2"}], TOOLS, "fake-model-a")["text"] == "ok"
        assert len(spawned) == 1 and not spawned[0][0].exited

        # Second replay (3rd session open) exceeds limit=2 -> recycles child #1 and spawns child #2.
        assert conv.run([SYS, {"role": "user", "content": "fresh-3"}], TOOLS, "fake-model-a")["text"] == "ok"
        assert len(spawned) == 2
        assert spawned[0][0].exited
        assert spawned[0][0]._proc is not None and spawned[0][0]._proc.poll() is not None
        assert conv.conn is spawned[1][0] and not spawned[1][0].exited
        assert conv._conn_sessions == 1

        # Model change (#135) respawns child #3 and resets the session counter to 0 before opening session #1 on it.
        assert conv.run([SYS, {"role": "user", "content": "model-b-1"}], TOOLS, "fake-model-b")["text"] == "ok"
        assert len(spawned) == 3
        assert spawned[1][0].exited
        assert spawned[2][1] == "fake-model-b"
        assert conv._conn_sessions == 1

        # A second replay on fake-model-b stays on child #3 (session #2 of limit=2).
        assert conv.run([SYS, {"role": "user", "content": "model-b-2"}], TOOLS, "fake-model-b")["text"] == "ok"
        assert len(spawned) == 3 and not spawned[2][0].exited
        assert conv._conn_sessions == 2
    finally:
        conv.close()

    for bad in ("not-a-number", "0", "-3", "nan", "inf"):
        monkeypatch.setenv(MAX_SESSIONS_PER_CONN_ENV, bad)
        c_bad = Conversation("k-bad-sess", spawn, cwd=str(tmp_path))
        assert c_bad._max_sessions_per_conn() == MAX_SESSIONS_PER_CONN

    c_explicit = Conversation("k-exp-sess", spawn, cwd=str(tmp_path), max_sessions_per_conn=5)
    assert c_explicit._max_sessions_per_conn() == 5


def test_step_deadline_default_and_env_override(tmp_path, monkeypatch):
    from antigravity_acp_mcp.conversation import STEP_DEADLINE_ENV, STEP_DEADLINE_SECONDS

    assert STEP_DEADLINE_SECONDS == 300.0
    monkeypatch.delenv(STEP_DEADLINE_ENV, raising=False)
    c_default = Conversation("k-default", lambda k, c: None, cwd=str(tmp_path))
    assert c_default.step_deadline == 300.0

    monkeypatch.setenv(STEP_DEADLINE_ENV, "420")
    c_env = Conversation("k-env", lambda k, c: None, cwd=str(tmp_path))
    assert c_env.step_deadline == 420.0

    c_explicit = Conversation("k-explicit", lambda k, c: None, step_deadline=12.5, cwd=str(tmp_path))
    assert c_explicit.step_deadline == 12.5

    for bad in ("not-a-number", "0", "-5", "nan", "inf"):
        monkeypatch.setenv(STEP_DEADLINE_ENV, bad)
        c_bad = Conversation("k-bad", lambda k, c: None, cwd=str(tmp_path))
        assert c_bad.step_deadline == STEP_DEADLINE_SECONDS


def test_spawn_factory_initialize_timeout_default_and_env_override(tmp_path, monkeypatch):
    import antigravity_acp_mcp.client as parked_client

    seen_timeouts: list[float | None] = []

    class _FakeConn:
        def __init__(self, command, args, cwd, mux_env=None):
            self.closed = False

        def start(self):
            pass

        def initialize(self, timeout=None):
            seen_timeouts.append(timeout)
            return {}

        def close(self):
            self.closed = True

    monkeypatch.setattr(parked_client, "AcpConnection", _FakeConn)
    monkeypatch.delenv(parked_client.INITIALIZE_TIMEOUT_ENV, raising=False)
    _spawn_factory("fake-cmd", [])("k1", str(tmp_path))
    assert seen_timeouts[-1] == 60.0

    monkeypatch.setenv(parked_client.INITIALIZE_TIMEOUT_ENV, "95")
    _spawn_factory("fake-cmd", [])("k2", str(tmp_path))
    assert seen_timeouts[-1] == 95.0

    for bad in ("0", "-10", "nan", "inf", "garbage"):
        monkeypatch.setenv(parked_client.INITIALIZE_TIMEOUT_ENV, bad)
        _spawn_factory("fake-cmd", [])("k3", str(tmp_path))
        assert seen_timeouts[-1] == 60.0


def test_auxiliary_guardian_call_does_not_reset_main_parked_or_continued_conversation(tmp_path, monkeypatch):
    """Main -> aux guardian -> main keeps the main parked/continued ACP session intact."""
    import antigravity_acp_mcp.client as acp_mcp_client
    from antigravity_acp_mcp._hermes_seam import _conversation_affinity

    monkeypatch.setitem(sys.modules, "hermes_cli.plugin_session", None)
    gateway = types.ModuleType("gateway")
    gateway.__path__ = []
    session_context = types.ModuleType("gateway.session_context")
    session_env = {
        "HERMES_SESSION_ID": f"session-aux-iso-{tmp_path.name}",
        "HERMES_SESSION_KEY": f"agent:main:telegram:dm:aux-iso:{tmp_path.name}",
    }
    session_context.get_session_env = lambda name, default="": session_env.get(name, default)
    tools_pkg = types.ModuleType("tools")
    tools_pkg.__path__ = []
    tools_envs = types.ModuleType("tools.environments")
    tools_envs.__path__ = []
    tools_local = types.ModuleType("tools.environments.local")
    setattr(tools_local, "hermes_subprocess_env", lambda *, inherit_credentials=True: dict(os.environ))
    provenance = types.ModuleType("tools.skill_provenance")
    setattr(provenance, "get_current_write_origin", lambda: "assistant_tool")
    hermes_constants = types.ModuleType("hermes_constants")
    setattr(hermes_constants, "get_hermes_home", lambda: tmp_path / "hermes-home")
    setattr(hermes_constants, "apply_subprocess_home_env", lambda env: None)
    agent_pkg = types.ModuleType("agent")
    agent_pkg.__path__ = []
    delegation = types.ModuleType("agent.delegation_context")
    setattr(delegation, "is_delegated_child_context", lambda: False)
    aux_var: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
        "auxiliary_relay_call", default=None
    )
    aux_mod = types.ModuleType("agent.auxiliary_client")
    setattr(aux_mod, "_RELAY_AUX_CALL_CONTEXT", aux_var)

    monkeypatch.setitem(sys.modules, "gateway", gateway)
    monkeypatch.setitem(sys.modules, "gateway.session_context", session_context)
    monkeypatch.setitem(sys.modules, "tools", tools_pkg)
    monkeypatch.setitem(sys.modules, "tools.environments", tools_envs)
    monkeypatch.setitem(sys.modules, "tools.environments.local", tools_local)
    monkeypatch.setitem(sys.modules, "tools.skill_provenance", provenance)
    monkeypatch.setitem(sys.modules, "hermes_constants", hermes_constants)
    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.setitem(sys.modules, "agent.delegation_context", delegation)
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", aux_mod)

    log = tmp_path / "agy.log"
    behaviour = json.dumps({
        "script": [
            [{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"text": "main-turn-1-done"}],
            [{"text": "guardian-allow-1"}],
            [{"text": "guardian-allow-2"}],
            [{"text": "main-turn-2-done"}],
            [{"text": "compression-summary"}],
        ],
        "log": str(log),
    })
    client = AntigravityAcpMcpClient(acp_command=sys.executable, acp_args=[FAKE, behaviour])
    reg_key = (client._command, tuple(client._args))
    try:
        main_msgs = [SYS, {"role": "user", "content": "main turn 1"}]
        main_key = _conversation_affinity(main_msgs, os.getcwd())

        # 1. Main starts a parked tool-call turn.
        c1 = client.chat.completions.create(model="m", messages=main_msgs, tools=TOOLS)
        tc = c1.choices[0].message.tool_calls
        assert c1.choices[0].finish_reason == "tool_calls"
        assert tc is not None and json.loads(tc[0].function.arguments) == {"k": "a"}

        reg = acp_mcp_client._registry(client._command, client._args)
        main_conv = reg._conversations[main_key]
        main_gen_initial = main_conv.gen
        assert main_conv.live is True

        # 2. Auxiliary guardian runs while main is parked on the tool call.
        tok = aux_var.set({"task": "guardian", "request_id": "aux-1"})
        try:
            guard_msgs_1 = [
                {"role": "system", "content": "You are the guardian."},
                {"role": "user", "content": "Inspect fetch(a)"},
            ]
            guardian_key = _conversation_affinity(guard_msgs_1, os.getcwd())
            assert guardian_key != main_key
            g1 = client.chat.completions.create(model="m", messages=guard_msgs_1)
            assert g1.choices[0].message.content == "guardian-allow-1"
        finally:
            aux_var.reset(tok)

        # Main parked conversation stayed alive and untouched (no cancel/reset).
        assert main_conv.live is True
        assert main_conv.gen == main_gen_initial
        assert not [e for e in events(log) if e["ev"] == "cancel"]

        # 3. Main delivers tool result and resumes the held prompt without replay.
        main_msgs += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc[0].id,
                        "type": "function",
                        "function": {"name": "fetch", "arguments": tc[0].function.arguments},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": tc[0].id, "content": "A"},
        ]
        c2 = client.chat.completions.create(model="m", messages=main_msgs, tools=TOOLS)
        assert c2.choices[0].message.content == "main-turn-1-done"
        assert main_conv.gen == main_gen_initial
        assert main_conv.live is False

        # 4. Second guardian call with a new request_id reuses the same guardian slot.
        guardian_conv = reg._conversations[guardian_key]
        tok = aux_var.set({"task": "guardian", "request_id": "aux-2"})
        try:
            guard_msgs_2 = [
                {"role": "system", "content": "You are the guardian."},
                {"role": "user", "content": "Inspect step 2"},
            ]
            assert _conversation_affinity(guard_msgs_2, os.getcwd()) == guardian_key
            g2 = client.chat.completions.create(model="m", messages=guard_msgs_2)
            assert g2.choices[0].message.content == "guardian-allow-2"
        finally:
            aux_var.reset(tok)
        assert reg._conversations[guardian_key] is guardian_conv
        assert set(reg._conversations) == {main_key, guardian_key}

        # 5. Main follow-up turn continues on its existing idle ACP session (no replay).
        main_msgs += [
            {"role": "assistant", "content": "main-turn-1-done"},
            {"role": "user", "content": "main turn 2"},
        ]
        c3 = client.chat.completions.create(model="m", messages=main_msgs, tools=TOOLS)
        assert c3.choices[0].message.content == "main-turn-2-done"
        assert main_conv.gen == main_gen_initial

        # 6. A different auxiliary task gets its own distinct conversation slot.
        tok = aux_var.set({"task": "compression", "request_id": "aux-3"})
        try:
            comp_msgs = [
                {"role": "system", "content": "Compress context."},
                {"role": "user", "content": "Summarize history"},
            ]
            comp_key = _conversation_affinity(comp_msgs, os.getcwd())
            assert comp_key not in {main_key, guardian_key}
            comp_resp = client.chat.completions.create(model="m", messages=comp_msgs)
            assert comp_resp.choices[0].message.content == "compression-summary"
        finally:
            aux_var.reset(tok)

        assert set(reg._conversations) == {main_key, guardian_key, comp_key}
        assert main_conv.gen == main_gen_initial
        ev = events(log)
        prompts = [e for e in ev if e["ev"] == "prompt"]
        assert [p["n"] for p in prompts] == [0, 1, 2, 3, 4]
        assert "main turn 2" in prompts[3]["text"]
        assert "main turn 1" not in prompts[3]["text"]
        cancels = [e for e in ev if e["ev"] == "cancel"]
        assert len(cancels) <= 1
    finally:
        client.close()
        with acp_mcp_client._registries_lock:
            reg_to_close = acp_mcp_client._registries.pop(reg_key, None)
        if reg_to_close is not None:
            reg_to_close.close_all()


def test_resume_held_after_hermes_expanded_tool_call_batch_stays_on_same_prompt(tmp_path):
    tools_with_bridge = [
        *TOOLS,
        {
            "type": "function",
            "function": {
                "name": "tool_call",
                "description": "invoke deferred tools",
                "parameters": {"type": "object", "properties": {"calls": {"type": "array"}}},
            },
        },
    ]
    conv, log = make_conv(tmp_path, [
        [{"call": {"name": "tool_call", "arguments": {
            "calls": [{"name": "todo_list", "arguments": {"a": 1}}, {"name": "process_manage", "arguments": {"b": 2}}]
        }}}, {"text": "batch done"}],
        [{"text": "follow-up ok"}],
    ])
    try:
        msgs = [SYS, U1]
        r1 = conv.run(msgs, tools_with_bridge, "m")
        assert len(r1["tool_calls"]) == 1
        parent = r1["tool_calls"][0]
        assert parent.name == "tool_call"

        # Simulate Hermes expand_local_tool_batches() splitting 1 tool_call into [parent.id, synth_id].
        synth_id = "call_synth_expanded_1"
        msgs += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": parent.id, "type": "function", "function": {
                        "name": "tool_call",
                        "arguments": json.dumps({"calls": [{"name": "todo_list", "arguments": {"a": 1}}]}),
                    }},
                    {"id": synth_id, "type": "function", "function": {
                        "name": "tool_call",
                        "arguments": json.dumps({"calls": [{"name": "process_manage", "arguments": {"b": 2}}]}),
                    }},
                ],
            },
            {"role": "tool", "tool_call_id": parent.id, "content": '{"todo":"ok"}'},
            {"role": "tool", "tool_call_id": synth_id, "content": '{"proc":"running"}'},
        ]
        r2 = conv.run(msgs, tools_with_bridge, "m")
        assert r2["tool_calls"] == [] and r2["text"] == "batch done"
        ev = events(log)
        # Same single ACP prompt (resume_held, NOT replay) and combined JSON answer delivered to parked MCP call.
        assert [e["n"] for e in ev if e["ev"] == "prompt"] == [0]
        answers = [e["text"] for e in ev if e["ev"] == "answer"]
        assert len(answers) == 1
        assert json.loads(answers[0]) == {"results": [{"todo": "ok"}, {"proc": "running"}]}

        # Subsequent user turn continues on the same ACP session with delta only (view adopted expanded ids).
        msgs += [
            {"role": "assistant", "content": "batch done"},
            {"role": "user", "content": "next step"},
        ]
        r3 = conv.run(msgs, tools_with_bridge, "m")
        assert r3["text"] == "follow-up ok"
        prompts = [e for e in events(log) if e["ev"] == "prompt"]
        assert len(prompts) == 2 and prompts[1]["sid"] == prompts[0]["sid"] and prompts[1]["text"] == "next step"
    finally:
        conv.close()


# ---- Issue #170: per-conversation cwd lifecycle ------------------------------------------

TOOLS2 = [{"type": "function",
           "function": {"name": "fetch_b", "description": "fetch another key",
                        "parameters": {"type": "object", "properties": {"k": {"type": "string"}}}}}]


def test_default_cwd_root_outside_scratch(tmp_path, monkeypatch):
    """The dedicated cwd is created under <HERMES_HOME>/cache/acp-cwd, not under TMPDIR."""
    home = tmp_path / "home"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TMPDIR", str(scratch))
    conv = Conversation("k-cwd-root", lambda key, cwd: None)
    try:
        assert conv.cwd.startswith(str(home / "cache" / "acp-cwd") + os.sep)
        assert os.path.basename(conv.cwd).startswith("acp-mcp-cwd-")
        assert os.path.isdir(conv.cwd)
        assert not conv.cwd.startswith(str(scratch))
    finally:
        conv.close()


def test_missing_owned_cwd_recreated_before_spawn(tmp_path, caplog):
    """Issue #170: an externally removed dedicated cwd is recreated before the respawn."""
    conv, log = make_conv(tmp_path, [[{"text": "one"}]], max_sessions_per_conn=1)
    try:
        r1 = conv.run([SYS, U1], TOOLS, "m")
        assert r1["text"] == "one"
        old = conv.cwd
        assert os.path.isdir(old)
        shutil.rmtree(old)  # stand in for the host pruner deleting the dedicated directory
        with caplog.at_level(logging.WARNING):
            # The changed tool list forces the replay decision; the session cap forces the
            # respawn, which is where the recreate-before-spawn guard runs.
            r2 = conv.run([SYS, U1, {"role": "user", "content": "two"}], TOOLS2, "m")
        assert r2["text"] == "ok"
        assert conv.cwd != old and os.path.isdir(conv.cwd)
        assert os.path.basename(conv.cwd).startswith("acp-mcp-cwd-")
        assert any("removed externally" in rec.getMessage() for rec in caplog.records)
    finally:
        conv.close()


def test_caller_cwd_not_redirected(tmp_path, monkeypatch):
    """A caller-provided cwd removed externally fails loudly; it is never silently redirected."""
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    ws = tmp_path / "workspace"
    ws.mkdir()
    conv, log = make_conv(tmp_path, [[{"text": "one"}]], cwd=str(ws))
    try:
        shutil.rmtree(ws)
        with pytest.raises(ProviderError) as ei:
            conv.run([SYS, U1], TOOLS, "m")
        assert "FileNotFoundError" in str(ei.value)
        assert conv.cwd == str(ws)
        assert not (home / "cache" / "acp-cwd").exists()
    finally:
        conv.close()


def test_recreated_cwd_removed_on_close(tmp_path):
    """The recreated directory keeps conversation ownership: close() removes it."""
    conv, log = make_conv(tmp_path, [[{"text": "one"}]], max_sessions_per_conn=1)
    conv.run([SYS, U1], TOOLS, "m")
    shutil.rmtree(conv.cwd)
    conv.run([SYS, U1, {"role": "user", "content": "two"}], TOOLS2, "m")
    recreated = conv.cwd
    assert os.path.isdir(recreated)
    conv.close()
    assert not os.path.isdir(recreated)


def test_registry_background_reaper_closes_idle_child_without_followup_get(tmp_path):
    """An idle Registry conversation and its child are reaped after TTL with no follow-up get()."""
    behaviour = json.dumps({"script": [[{"text": "hi"}]], "log": str(tmp_path / "r.log"), "new_delay": 0})
    conns: dict[str, AcpConnection] = {}
    spawn_done: dict[str, float] = {}

    def spawn(key: str, cwd: str):
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        conns[key] = conn
        spawn_done[key] = time.monotonic()
        return conn

    reg = Registry(spawn, idle_ttl=0.05)
    try:
        conv = reg.get("k-auto")
        res = conv.run([SYS, U1], [], "m")
        assert res["text"] == "hi"
        # last_used must refresh when the turn settles back to idle (after spawn/finish), not only at begin().
        assert conv.last_used >= spawn_done["k-auto"]
        proc = conns["k-auto"]._proc
        assert proc is not None
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pytest.fail("Registry background reaper did not close expired idle child within 10s")
        assert proc.poll() is not None
        assert conv.closed
        assert "k-auto" not in reg._conversations
        reaper = getattr(reg, "_reaper", None)
        assert reaper is not None and not reaper.is_armed
    finally:
        reg.close_all()


def test_registry_background_reaper_preserves_live_conversation_until_turn_finishes(tmp_path):
    """Background reaping never closes a live mid-turn conversation, and reaps it once idle."""
    live_behaviour = json.dumps({
        "script": [[{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"text": "live done"}]],
        "log": str(tmp_path / "live.log"),
        "new_delay": 0,
    })
    idle_behaviour = json.dumps({
        "script": [[{"text": "idle done"}]],
        "log": str(tmp_path / "idle.log"),
        "new_delay": 0,
    })
    behaviours = {"live": live_behaviour, "idle": idle_behaviour}
    conns: dict[str, AcpConnection] = {}

    def spawn(key: str, cwd: str):
        conn = AcpConnection(sys.executable, [FAKE, behaviours[key]], cwd)
        conn.start()
        conn.initialize()
        conns[key] = conn
        return conn

    reg = Registry(spawn, idle_ttl=0.05)
    try:
        c_live = reg.get("live")
        live_msgs = [SYS, U1]
        r1 = c_live.run(live_msgs, TOOLS, "m")
        assert c_live.live and r1["tool_calls"]

        c_idle = reg.get("idle")
        assert c_idle.run([SYS, U1], TOOLS, "m")["text"] == "idle done"

        # Waiting for the later-idle sibling proves the background timer fired past c_live's TTL too.
        idle_proc = conns["idle"]._proc
        assert idle_proc is not None
        try:
            idle_proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pytest.fail("Registry background reaper did not reap idle sibling within 10s")
        assert c_idle.closed and "idle" not in reg._conversations
        assert not c_live.closed and "live" in reg._conversations
        live_proc = conns["live"]._proc
        assert live_proc is not None and live_proc.poll() is None
        reaper = getattr(reg, "_reaper", None)
        assert reaper is not None and not reaper.is_armed

        # Completing c_live's turn settles it to idle and arms the background reaper.
        live_msgs += [asst(r1["tool_calls"]), *tool_rows(r1["tool_calls"], ["A"])]
        r2 = c_live.run(live_msgs, TOOLS, "m")
        assert r2["text"] == "live done" and not c_live.live
        try:
            live_proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pytest.fail("Registry background reaper did not reap newly settled conversation within 10s")
        assert c_live.closed and "live" not in reg._conversations
    finally:
        reg.close_all()


def test_registry_max_idle_warm_zero_closes_child_immediately_after_turn(tmp_path):
    """max_idle_warm=0 disables idle retention without waiting for a second conversation."""
    behaviour = json.dumps({"script": [[{"text": "hi"}]], "log": str(tmp_path / "z.log"), "new_delay": 0})
    conns: dict[str, AcpConnection] = {}

    def spawn(key: str, cwd: str):
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        conns[key] = conn
        return conn

    reg = Registry(spawn, idle_ttl=1800.0, max_idle_warm=0)
    try:
        conv = reg.get("k-zero")
        res = conv.run([SYS, U1], [], "m")
        assert res["text"] == "hi"
        assert conv.closed
        proc = conns["k-zero"]._proc
        assert proc is not None and proc.poll() is not None
        assert "k-zero" not in reg._conversations
        reaper = getattr(reg, "_reaper", None)
        assert reaper is not None and not reaper.is_armed
    finally:
        reg.close_all()


def test_registry_close_all_cancels_armed_background_timer(tmp_path):
    """Registry.close_all() cancels any armed background timer cleanly."""
    behaviour = json.dumps({"script": [[{"text": "hi"}]], "log": str(tmp_path / "c.log"), "new_delay": 0})

    def spawn(key: str, cwd: str):
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        return conn

    reg = Registry(spawn, idle_ttl=1800.0)
    try:
        conv = reg.get("k-close")
        assert conv.run([SYS, U1], [], "m")["text"] == "hi"
        reaper = getattr(reg, "_reaper", None)
        assert reaper is not None and reaper.is_armed
        timer = reaper._timer
        assert timer is not None and timer.daemon

        reg.close_all()
        assert not reaper.is_armed
        timer.join(timeout=10.0)
        assert not timer.is_alive()
    finally:
        reg.close_all()


def test_registry_idle_eviction_is_atomic_with_begin(tmp_path, monkeypatch):
    """Eviction and begin() coordinate under conv.lock so a live turn is never killed by a sweep."""
    behaviour = json.dumps({"script": [[{"text": "one"}], [{"text": "two"}]], "log": str(tmp_path / "a.log"), "new_delay": 0})

    def spawn(key: str, cwd: str):
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        return conn

    reg = Registry(spawn, idle_ttl=1800.0)
    try:
        # Case 1: sweep claims eviction before begin() acquires conv.lock (pausing right before _close_reaped).
        conv = reg.get("k-evict")
        assert conv.run([SYS, U1], [], "m")["text"] == "one"
        conv.last_used = -10_000.0
        gen_before = conv.gen

        real_close_reaped = reg._close_reaped
        begin_outcome: dict[str, object] = {}

        def _paused_close_reaped(reaped, ttl, cap):
            # Reproduces a request holding a previously returned conv calling begin() mid-sweep.
            try:
                conv.begin([SYS, U1, {"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}], [], "m")
                begin_outcome["started"] = True
            except ConversationClosed as exc:
                begin_outcome["exc"] = exc
                begin_outcome["live_at_refusal"] = conv.live
                begin_outcome["gen_at_refusal"] = conv.gen
            real_close_reaped(reaped, ttl, cap)

        monkeypatch.setattr(reg, "_close_reaped", _paused_close_reaped)
        reg.reap_idle()
        assert isinstance(begin_outcome.get("exc"), ConversationClosed)
        assert begin_outcome.get("live_at_refusal") is False
        assert begin_outcome.get("gen_at_refusal") == gen_before
        assert conv.closed and "k-evict" not in reg._conversations

        # Case 2: begin() claims the turn first; a concurrent sweep must preserve the live conversation.
        monkeypatch.setattr(reg, "_close_reaped", real_close_reaped)
        conv2 = reg.get("k-live-win")
        handle = conv2.begin([SYS, U1], [], "m")
        conv2.last_used = -10_000.0
        reg.reap_idle()
        assert not conv2.closed and "k-live-win" in reg._conversations
        assert conv2.finish(handle)["text"] == "two"
    finally:
        reg.close_all()
