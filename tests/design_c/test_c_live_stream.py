"""HAP-3: ``stream=True`` yields ACP text/thought chunks live, while the step is still running.

The fake agy holds each script on a gate only ``x/open_gate`` releases, so "before the prompt completed" is a
fact of the script, never a timing guess. ``POLL_SECONDS`` is raised far above the gate's 10s bound, so a
chunk that is not woken by its ACP update surfaces only after the gate timed out (logged as ``gate_open``).
"""

import asyncio
import json
import sys

import pytest

from antigravity_acp_mcp import client as client_mod, conversation as conversation_mod
from antigravity_acp_mcp.client import AntigravityAcpMcpClient
from antigravity_acp_mcp.conversation import RateLimited

from ._support import FAKE_AGY, SYS, TOOLS, events, make_conv

GATE = {"gate": True}
FETCH = {"call": {"name": "fetch", "arguments": {"k": "a"}}}
SAMPLE_429 = ("E1123 02:31:21.478230     119 errorreport.go:273] Error 429, Message: Resource has been exhausted "
              "(e.g. check quota)., Status: RESOURCE_EXHAUSTED, Details: []")


@pytest.fixture
def slow_poll(monkeypatch):
    monkeypatch.setattr(conversation_mod, "POLL_SECONDS", 30.0)


@pytest.fixture
def stream_client(tmp_path, slow_poll):
    made = []

    def factory(script):
        log = tmp_path / "agy.log"
        behaviour = json.dumps({"script": script, "log": str(log)})
        client = AntigravityAcpMcpClient(acp_command=sys.executable, acp_args=[FAKE_AGY, behaviour])
        made.append(client)
        return client, log

    yield factory
    for client in made:
        client_mod._registry(client._command, client._args).close_all()


def _conv(client):
    conv, = client_mod._registry(client._command, client._args)._conversations.values()
    return conv


def _gate_opened(log):
    return any(e["ev"] == "gate_open" for e in events(log))


def _assert_full_turn(chunks):
    deltas = [c.choices[0].delta for c in chunks if c.choices]
    assert "".join(d.content or "" for d in deltas) == "Hello world"
    assert "".join(d.reasoning_content or "" for d in deltas) == "thinking "
    calls = [tc for d in deltas for tc in d.tool_calls or ()]
    assert [(tc.function.name, json.loads(tc.function.arguments)) for tc in calls] == [("fetch", {"k": "a"})]
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["tool_calls"]
    assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens > 0


TURN = [[{"thought": "thinking "}, {"text": "Hello"}, GATE, {"text": " world"}, FETCH]]


def test_sync_stream_yields_chunks_before_the_prompt_completes(tmp_path, stream_client):
    client, log = stream_client(TURN)
    stream = client.chat.completions.create(
        model="m", messages=[SYS, {"role": "user", "content": "sync " + tmp_path.name}], tools=TOOLS, stream=True)
    it = iter(stream)
    head = [next(it), next(it)]
    assert not _gate_opened(log)
    assert head[0].choices[0].delta.reasoning_content == "thinking "
    assert head[1].choices[0].delta.content == "Hello"
    _conv(client).conn.request("x/open_gate", {}, timeout=10)
    _assert_full_turn(head + list(it))


def test_async_stream_yields_chunks_before_the_prompt_completes(tmp_path, stream_client):
    client, log = stream_client(TURN)

    async def consume():
        stream = await client.chat.completions.create(
            model="m", messages=[SYS, {"role": "user", "content": "async " + tmp_path.name}], tools=TOOLS,
            stream=True)
        agen = stream.__aiter__()
        head = [await agen.__anext__(), await agen.__anext__()]
        gate_open_at_head = _gate_opened(log)
        _conv(client).conn.request("x/open_gate", {}, timeout=10)
        return gate_open_at_head, head + [c async for c in agen]

    gate_open_at_head, chunks = asyncio.run(consume())
    assert not gate_open_at_head
    _assert_full_turn(chunks)


@pytest.mark.parametrize("stop", ["close", "cancel"])
def test_leaving_the_stream_cancels_the_in_flight_step(tmp_path, stream_client, stop):
    client, log = stream_client([[{"text": "partial answer"}, GATE, {"text": "never sent"}]])
    stream = client.chat.completions.create(
        model="m", messages=[SYS, {"role": "user", "content": "stop " + tmp_path.name}], tools=TOOLS, stream=True)
    conv = _conv(client)
    for chunk in stream:
        assert chunk.choices[0].delta.content == "partial answer"
        if stop == "cancel":
            client.cancel()
        break  # closes the generator; "close" relies on that alone
    stream._thread.join(5)
    assert not stream._thread.is_alive()
    assert client._inflight is None
    assert conv.retire_reason == "cancelled"
    if stop == "close":  # non-terminal: the warm child stays and saw session/cancel
        conv.conn.request("x/sync", {}, timeout=10)
        assert any(e["ev"] == "cancel" for e in events(log))
    else:  # Hermes interrupt stays terminal
        assert conv.closed


def test_degenerate_reply_is_nudged_without_streaming_it(tmp_path, slow_poll):
    conv, log = make_conv(tmp_path, [[{"text": "}"}], [{"text": "Real answer"}]])
    deltas = []
    try:
        result = conv.run([SYS, {"role": "user", "content": "q"}], TOOLS, "m",
                          on_delta=lambda kind, text: deltas.append((kind, text)))
    finally:
        conv.close()
    assert result["text"] == "Real answer"
    assert len([e for e in events(log) if e["ev"] == "prompt"]) == 2
    assert deltas == [("text", "Real answer")]


def test_segmented_replay_parts_do_not_stream(tmp_path, slow_poll, monkeypatch):
    monkeypatch.setattr(conversation_mod, "render_replay_prompts", lambda *a, **k: [
        [{"type": "text", "text": "<CONTEXT PART 1/2>"}], [{"type": "text", "text": "<ACTIVE_REQUEST>"}]])
    conv, log = make_conv(tmp_path, [[{"thought": "part thought"}, {"text": "ACK"}],
                                     [{"thought": "final thought"}, {"text": "final answer"}]])
    deltas = []
    try:
        result = conv.run([SYS, {"role": "user", "content": "q"}], TOOLS, "m",
                          on_delta=lambda kind, text: deltas.append((kind, text)))
    finally:
        conv.close()
    assert result["text"] == "final answer"
    assert len([e for e in events(log) if e["ev"] == "prompt"]) == 2
    assert deltas == [("reasoning", "final thought"), ("text", "final answer")]


def test_rate_limit_after_a_streamed_delta_is_not_replayed(tmp_path):
    conv, log = make_conv(tmp_path, [[{"text": "partial answer"}, GATE, {"stderr": SAMPLE_429}, {"silent": 10}],
                                     [{"text": "replayed"}]], max_failovers=1)
    deltas = []

    def on_delta(kind, text):
        deltas.append((kind, text))
        conv.conn.request("x/open_gate", {}, timeout=10)  # the 429 follows the delta, never races it

    try:
        with pytest.raises(RateLimited):
            conv.run([SYS, {"role": "user", "content": "q"}], TOOLS, "m", on_delta=on_delta)
    finally:
        conv.close()
    assert deltas == [("text", "partial answer")]
    assert len([e for e in events(log) if e["ev"] == "prompt"]) == 1
