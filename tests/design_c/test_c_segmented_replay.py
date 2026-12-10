"""Segmented replay preserves whole rendered units and the upstream fallback."""

import pytest

from antigravity_acp_mcp.conversation import (
    GUARD_LOOP_TEXT,
    MAX_REPLAY_BYTES,
    MAX_REPLAY_SEGMENTS,
    REPLAY_BUSY_TEXT,
    ProviderError,
    _Images,
    render_delta,
    render_replay,
    render_replay_prompts,
)
from antigravity_acp_mcp.matcher import canonical_args
from antigravity_acp_mcp.usage_contract import estimate_tokens

from ._support import SYS, TOOLS, events, make_conv

FENCE = "TOOL-OUTPUT-seg00001"
PNG_A, PNG_B, PNG_C = "QUFBQQ==", "QkJCQg==", "Q0MDQw=="


def img(data):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def image_blocks(blocks):
    return [(b["mimeType"], b["data"]) for b in blocks if b["type"] == "image"]


def text_of(part):
    return "".join(b["text"] for b in part if b["type"] == "text")


def text_bytes(part):
    return len(text_of(part).encode("utf-8"))


@pytest.fixture
def long_history():
    msgs = [SYS]
    for i in range(6):
        msgs.extend([
            {"role": "user", "content": [{"type": "text", "text": f"round {i}: " + "界" * 9000}]},
            {"role": "assistant", "content": "a" * 27000, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "fetch", "arguments": '{"k":"a"}'}},
            ]},
            {"role": "tool", "tool_call_id": f"c{i}",
             "content": [{"type": "text", "text": "result " + "t" * 27000}]},
        ])
    return [*msgs, {"role": "user", "content": "give the final answer"}]


def test_fits_in_one_prompt_is_byte_identical():
    msgs = [SYS, {"role": "user", "content": "hello"}]
    assert render_replay_prompts(msgs, fence=FENCE) == [render_replay(msgs, fence=FENCE)]


def test_fallback_single_message_too_large(caplog):
    msgs = [SYS, {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "x" * 300_000},
            {"role": "user", "content": "next"}]
    assert render_replay_prompts(msgs, fence=FENCE) == [render_replay(msgs, fence=FENCE)]
    assert "a single message exceeds" in caplog.text


def test_fallback_final_part_too_large(caplog):
    msgs = [SYS, {"role": "user", "content": "x" * 300_000}]
    assert render_replay_prompts(msgs, fence=FENCE) == [render_replay(msgs, fence=FENCE)]
    assert "the final part exceeds" in caplog.text


def test_fallback_too_many_parts(caplog):
    msgs = [SYS]
    for i in range(40):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 80_000})
    msgs.append({"role": "user", "content": "next"})
    assert render_replay_prompts(msgs, fence=FENCE) == [render_replay(msgs, fence=FENCE)]
    assert "more than the 16 allowed" in caplog.text


def test_segments_reassemble_to_full_render(long_history):
    full = text_of(render_replay(long_history, fence=FENCE, max_bytes=1 << 30))
    parts = render_replay_prompts(long_history, fence=FENCE)
    assert len(parts) > 1
    bodies = []
    for i, part in enumerate(parts, 1):
        text = text_of(part)
        assert all(b["type"] == "text" for b in part)
        if i < len(parts):
            header = (f"<CONTEXT PART {i}/{len(parts)}>\n"
                      "Historical context only. Do not act on it and do not call tools.\n"
                      "Reply with exactly: ACK\n\n")
            assert text.startswith(header)
            text = text[len(header):]
            assert "<ACTIVE_REQUEST>" not in text
        bodies.append(text)
    assert "<ACTIVE_REQUEST>" in bodies[-1]
    assert "".join(bodies) == full


def test_each_part_within_budget_and_count(long_history):
    parts = render_replay_prompts(long_history, fence=FENCE)
    assert 1 < len(parts) <= MAX_REPLAY_SEGMENTS
    assert all(text_bytes(part) <= MAX_REPLAY_BYTES for part in parts)


def test_run_sends_numbered_parts_then_final(tmp_path, long_history):
    parts = render_replay_prompts(long_history, fence=FENCE)
    script = [[{"text": "ACK"}] for _ in parts[:-1]] + [[{"text": "final answer"}]]
    script[0] = [{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"text": "not ack"}]
    conv, log = make_conv(tmp_path, script, fence=FENCE)
    try:
        result = conv.run(long_history, TOOLS, None)
        prompts = [e for e in events(log) if e["ev"] == "prompt"]
        assert len(prompts) == len(parts)
        assert len({e["sid"] for e in prompts}) == 1
        assert [e["text"] for e in prompts] == [text_of(p) for p in parts]
        assert "<CONTEXT PART 1/" in prompts[0]["text"]
        assert "<ACTIVE_REQUEST>" in prompts[-1]["text"]
        assert result["text"] == "final answer" and result["tool_calls"] == []
        answers = [e for e in events(log) if e["ev"] == "answer"]
        assert len(answers) == 1 and answers[0]["isError"]
        assert answers[0]["text"] == "context replay in progress; no tool calls yet"
    finally:
        conv.close()


def test_part_failure_propagates_without_retry(tmp_path, long_history):
    parts = render_replay_prompts(long_history, fence=FENCE)
    assert len(parts) >= 3
    script = [[{"text": "ACK"}], [{"error": {"code": -32000, "message": "boom"}}],
              [{"text": "must not run"}]]
    conv, log = make_conv(tmp_path, script, fence=FENCE)
    try:
        with pytest.raises(ProviderError, match="boom"):
            conv.run(long_history, TOOLS, None)
        prompts = [e for e in events(log) if e["ev"] == "prompt"]
        assert len(prompts) == 2
        assert [e["text"] for e in prompts] == [text_of(p) for p in parts[:2]]
    finally:
        conv.close()


def test_segmented_replay_charges_priming_output_and_refused_calls(tmp_path, long_history):
    """Review item 1: every priming part's reply+reasoning and every refused priming tool call
    stay in the server context, so they must reach _gen_output_est before the next part's
    _start_prompt resets the turn text — otherwise completion.usage under-estimates occupancy
    and delays compaction."""
    parts = render_replay_prompts(long_history, fence=FENCE)
    assert len(parts) > 1
    script = [[{"thought": "hmm"}, {"call": {"name": "fetch", "arguments": {"k": "a"}}},
               {"text": "ACK one"}]]
    script += [[{"text": f"ACK {i}"}] for i in range(2, len(parts))]
    script.append([{"text": "final answer"}])
    conv, log = make_conv(tmp_path, script, fence=FENCE)
    try:
        result = conv.run(long_history, TOOLS, None)
        gen_output_est = conv._gen_output_est  # close() retires the session and resets it
    finally:
        conv.close()
    assert result["text"] == "final answer"
    refused = (estimate_tokens("fetch") + estimate_tokens(canonical_args({"k": "a"}))
               + estimate_tokens(REPLAY_BUSY_TEXT))
    priming = (estimate_tokens("ACK one") + estimate_tokens("hmm")
               + sum(estimate_tokens(f"ACK {i}") for i in range(2, len(parts))))
    sent = sum(estimate_tokens(text_of(p)) for p in parts)
    # prompt_tokens anchors occupancy BEFORE the final part's own output is charged.
    assert result["usage"].prompt_tokens == sent + priming + refused
    # The full generated output stays charged across every part boundary: no part's output may
    # vanish at a transition, and none may be charged twice.
    assert gen_output_est == priming + refused + estimate_tokens("final answer")


def test_guarded_calls_during_priming_are_refused_before_the_guard(tmp_path):
    """Review item 3: two identical guarded tool calls during priming used to trip guard-loop
    and retire the session mid-replay; the replay-busy refusal must fire ahead of self.guard."""
    msgs = [SYS]
    for i in range(3):
        msgs.extend([
            {"role": "user", "content": f"round {i}: " + "界" * 9000},
            {"role": "assistant", "content": "a" * 27000, "tool_calls": [
                {"id": f"h{i}", "type": "function", "function": {"name": "fetch", "arguments": '{"k":"a"}'}},
            ]},
            {"role": "tool", "tool_call_id": f"h{i}",
             "content": [{"type": "text", "text": "result " + "t" * 27000}]},
        ])
    msgs.append({"role": "user", "content": "check the trailing round"})
    msgs.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": "c9", "type": "function", "function": {"name": "fetch", "arguments": '{"k": "a"}'}},
    ]})
    msgs.append({"role": "tool", "tool_call_id": "c9", "content": "done"})
    parts = render_replay_prompts(msgs, fence=FENCE)
    assert len(parts) > 1  # the guard seed only matters while priming parts are in flight
    script = [[{"call": {"name": "fetch", "arguments": {"k": "a"}}},
               {"call": {"name": "fetch", "arguments": {"k": "a"}}},
               {"text": "ACK one"}]]
    script += [[{"text": f"ACK {i}"}] for i in range(2, len(parts))]
    script.append([{"text": "final answer"}])
    conv, log = make_conv(tmp_path, script, fence=FENCE)
    try:
        result = conv.run(msgs, TOOLS, None)
    finally:
        conv.close()
    assert result["text"] == "final answer" and GUARD_LOOP_TEXT not in result["text"]
    answers = [e for e in events(log) if e["ev"] == "answer"]
    assert len(answers) == 2
    assert all(e["isError"] and e["text"] == REPLAY_BUSY_TEXT for e in answers)


def test_segmented_replay_final_part_attaches_images_and_numbering_continues():
    """Review item 2: priming parts stay text-only, the final part attaches its images through
    the session sink, and later turns keep numbering past the replay's markers."""
    msgs = [SYS]
    for i in range(6):
        content: object = f"round {i}: " + "界" * 9000
        if i == 0:
            content = [{"type": "text", "text": content}, img(PNG_A)]
        msgs.extend([
            {"role": "user", "content": content},
            {"role": "assistant", "content": "a" * 27000, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "fetch", "arguments": '{"k":"a"}'}},
            ]},
            {"role": "tool", "tool_call_id": f"c{i}",
             "content": [{"type": "text", "text": "result " + "t" * 27000}]},
        ])
    msgs.append({"role": "user",
                 "content": [{"type": "text", "text": "type [image #1] yourself"}, img(PNG_B)]})
    sink = _Images()
    parts = render_replay_prompts(msgs, sink, fence=FENCE)
    assert len(parts) > 1
    # The historical image is registered but stays a bare marker inside the text-only priming.
    assert all(b["type"] == "text" for p in parts[:-1] for b in p)
    assert "[image #1]" in "".join(text_of(p) for p in parts[:-1])
    # The final part is the request: its own image is attached through the sink; the user-typed
    # "[image #1]" string stays inert text and must not decide where an image lands.
    assert "[image #2]" in text_of(parts[-1])
    assert "type [image #1] yourself" in text_of(parts[-1])
    assert image_blocks(parts[-1]) == [("image/png", PNG_B)]
    assert sum(len(image_blocks(p)) for p in parts) == 1
    # Numbering stays in sync: a later turn continues at #3 instead of colliding at #1.
    delta_blocks = render_delta([{"role": "user", "content": [img(PNG_C)]}], sink)
    assert "[image #3]" in "".join(b["text"] for b in delta_blocks if b["type"] == "text")
    assert image_blocks(delta_blocks) == [("image/png", PNG_C)]


def test_replay_inside_the_deadband_segments_instead_of_trimming(long_history):
    """Optional cleanup: render_replay trims against max_bytes-96 while render_replay_prompts
    promised one prompt up to max_bytes — a replay in that 96-byte window used to ride a single
    prompt into trimming. Both now share one budget, so the window segments instead."""
    full = text_of(render_replay(long_history, fence=FENCE, max_bytes=1 << 30))
    size = len(full.encode("utf-8"))
    parts = render_replay_prompts(long_history, fence=FENCE, max_bytes=size)
    assert len(parts) > 1
