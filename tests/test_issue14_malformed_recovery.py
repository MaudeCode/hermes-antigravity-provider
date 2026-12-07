"""Issue #14: bounded same-session recovery for malformed tool calls.

The read-evidence correction path previously let ``MalformedToolCallError``
escape ``chat.completions.create`` while the primary extraction path already
corrected the same error class in-session.  These tests pin the shared,
bounded recovery contract:

- only recoverable ``MalformedToolCallError`` enters the correction path;
- at most two additional generations per failed tool-call generation,
  composed across the primary and read-evidence paths (request-wide cap 2);
- regeneration resumes the same ACP session, never a silent new session;
- invalid calls are never dispatched and never re-appear alongside the
  regenerated call;
- permission denials, unadvertised tools, and arbitrary exceptions are not
  JSON-correction events.
"""

from __future__ import annotations

import json
import sys

import pytest

from test_standalone_client import _load, _tool_schema

_REVIEW_MESSAGE = {
    "role": "user",
    "content": (
        "Read-only independent review. MUST inspect actual git diff and actual "
        "source/test/doc files. Report blocking findings with exact file/line "
        "plus actual tool-read evidence."
    ),
}


def _malformed_call(name: str = "read_file", call_id: str = "call-bad") -> str:
    # function.arguments is missing its closing brace: json.loads fails inside
    # bridge._parse_tool_call, raising a recoverable MalformedToolCallError.
    return (
        "<tool_call>"
        + json.dumps(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": '{"path": "router.py"'},
            }
        )
        + "</tool_call>"
    )


def _valid_call(
    name: str = "read_file", call_id: str = "call-good", path: str = "router.py"
) -> str:
    return (
        "<tool_call>"
        + json.dumps(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"path": path}),
                },
            }
        )
        + "</tool_call>"
    )


def _fake_run_prompt(client, monkeypatch, responses):
    """Queue scripted responses; record every generation turn."""
    turns: list[dict] = []

    def fake_run_prompt(prompt_text, **kwargs):
        turns.append(
            {
                "prompt": prompt_text,
                "resume": kwargs["resume_session_id"],
                "full": kwargs["full_prompt_text"],
            }
        )
        kwargs["session_result"].update(
            session_id="session-re",
            resumed=bool(kwargs["resume_session_id"]),
            native_activity={"native_tool_calls": []},
        )
        return responses[len(turns) - 1], ""

    monkeypatch.setattr(client, "_run_prompt", fake_run_prompt)
    return turns


def _create(client, tools=None):
    return client.chat.completions.create(
        model="fake-model-b-high",
        messages=[_REVIEW_MESSAGE],
        tools=tools or [_tool_schema("read_file")],
    )


def _duplicate_messages(review=False):
    return [
        _REVIEW_MESSAGE if review else {"role": "user", "content": "inspect"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "previous", "type": "function", "function": {
                "name": "read_state", "arguments": json.dumps({"path": "x"}),
            },
        }]},
        {"role": "tool", "tool_call_id": "previous", "name": "read_state",
         "content": '{"unchanged":true}'},
    ]


def _script_corrections(monkeypatch, client, responses):
    turns = []

    def run(prompt, **kwargs):
        turns.append((prompt, kwargs.copy()))
        session = kwargs["resume_session_id"] or f"session-{len(turns)}"
        kwargs["session_result"].update(session_id=session, native_activity={"native_tool_calls": []})
        return responses[len(turns) - 1], ""

    monkeypatch.setattr(client, "_run_prompt", run)
    return turns


def test_duplicate_correction_recovers_on_new_session_without_blocked_tool(monkeypatch):
    _, client, client_module = _load(monkeypatch)
    extract = client_module._extract_advertised_tool_calls
    advertised = []

    def record_extract(text, tools):
        advertised.append([tool["function"]["name"] for tool in tools])
        return extract(text, tools)

    monkeypatch.setattr(client_module, "_extract_advertised_tool_calls", record_extract)
    turns = _script_corrections(monkeypatch, client, [
        _valid_call("read_state", path="x"),
        _valid_call("read_file", call_id="discard") + _malformed_call(),
        _valid_call(call_id="accepted"),
    ])
    result = client.chat.completions.create(
        model="gemini-test", messages=_duplicate_messages(),
        tools=[_tool_schema("read_state"), _tool_schema("read_file")],
    )
    assert [call.id for call in result.choices[0].message.tool_calls] == ["accepted"]
    assert turns[1][1]["resume_session_id"] == ""
    assert turns[2][1]["resume_session_id"] == "session-2"
    assert turns[2][1]["strict_same_session"] is True
    assert advertised == [["read_state", "read_file"], ["read_file"], ["read_file"]]


def test_scratch_correction_recovers_in_producing_session(monkeypatch, tmp_path):
    _, client, _ = _load(monkeypatch)
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    missing = home / "cache" / "scratch" / "missing.json"
    turns = _script_corrections(monkeypatch, client, [
        f"Evidence file saved at {missing}.", _malformed_call(), _valid_call(),
    ])
    result = client.chat.completions.create(
        model="gemini-test", messages=[{"role": "user", "content": "produce evidence"}],
        tools=[_tool_schema("read_file")],
    )
    assert result.choices[0].message.tool_calls[0].id == "call-good"
    assert turns[2][1]["resume_session_id"] == "session-1"
    assert turns[2][1]["strict_same_session"] is True
    assert not missing.exists()


def test_scratch_malformed_then_repeated_missing_claim_still_fails(monkeypatch, tmp_path):
    _, client, _ = _load(monkeypatch)
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    missing = home / "cache" / "scratch" / "missing.json"
    claim = f"Evidence file saved at {missing}."
    turns = _script_corrections(monkeypatch, client, [claim, _malformed_call(), claim])
    with pytest.raises(RuntimeError, match="still claims scratch artifacts"):
        client.chat.completions.create(
            model="gemini-test", messages=[{"role": "user", "content": "produce evidence"}],
            tools=[_tool_schema("read_file")],
        )
    assert len(turns) == 3
    assert not missing.exists()


def test_duplicate_and_read_evidence_share_malformed_budget(monkeypatch):
    _, client, client_module = _load(monkeypatch)
    monkeypatch.setattr(client_module, "_completed_hermes_read_evidence", lambda messages: False)
    turns = _script_corrections(monkeypatch, client, [
        _malformed_call("read_state"),
        _valid_call("read_state", path="x"),
        _malformed_call("terminal"),
        _valid_call("terminal"),
        _malformed_call(),
    ])
    with pytest.raises(RuntimeError, match="request-wide malformed budget is exhausted"):
        client.chat.completions.create(
            model="gemini-test", messages=_duplicate_messages(review=True),
            tools=[_tool_schema("read_state"), _tool_schema("terminal"), _tool_schema("read_file")],
        )
    assert len(turns) == 5
    assert sum(bool(kwargs.get("strict_same_session")) for _, kwargs in turns) == 2


def test_nested_duplicate_recoveries_exhaust_budget_before_scratch(monkeypatch, tmp_path):
    _, client, _ = _load(monkeypatch)
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    missing = home / "cache" / "scratch" / "missing.json"
    turns = _script_corrections(monkeypatch, client, [
        _valid_call("read_state", path="x"),
        _malformed_call(),
        _malformed_call(),
        f"Evidence file saved at {missing}.",
        _malformed_call(),
    ])
    with pytest.raises(RuntimeError, match="request-wide malformed budget is exhausted"):
        client.chat.completions.create(
            model="gemini-test", messages=_duplicate_messages(),
            tools=[_tool_schema("read_state"), _tool_schema("read_file")],
        )
    assert len(turns) == 5
    assert sum(bool(kwargs.get("strict_same_session")) for _, kwargs in turns) == 2
    assert not missing.exists()


def test_duplicate_regeneration_rejects_blocked_tool(monkeypatch):
    _, client, _ = _load(monkeypatch)
    turns = _script_corrections(monkeypatch, client, [
        _valid_call("read_state", path="x"),
        _malformed_call(),
        _valid_call("read_state", path="x"),
    ])
    with pytest.raises(RuntimeError, match="unadvertised"):
        client.chat.completions.create(
            model="gemini-test", messages=_duplicate_messages(),
            tools=[_tool_schema("read_state"), _tool_schema("read_file")],
        )
    assert len(turns) == 3


def test_ledger_anchor_survives_same_session_correction(monkeypatch) -> None:
    """Round-4 review P2: an in-session correction must NOT collapse the
    occupancy anchor onto the last instruction sent.  The anchor is the
    prompt that ESTABLISHED the surviving session; the real
    _run_prompt_traced machinery must be exercised (stubbing only
    _run_prompt_once), because a _run_prompt stub never emits the
    metadata."""
    _, client, client_module = _load(monkeypatch)
    seen: list[tuple[str, str]] = []

    def fake_once(prompt_text, **kwargs):
        seen.append((prompt_text, str(kwargs.get("resume_session_id") or "")))
        sr = kwargs["session_result"]
        sr.update(
            session_id="session-a",
            resumed=bool(kwargs.get("resume_session_id")),
            native_activity={"native_tool_calls": []},
        )
        if len(seen) == 1:
            return "I inspected router.py:42 and found a race.", ""
        return _valid_call(), ""

    monkeypatch.setattr(client, "_run_prompt_once", fake_once)
    completion = _create(client)
    est = client_module.estimate_tokens
    assert len(seen) == 2 and seen[1][1] == "session-a"
    establishing_prompt = seen[0][0]
    assert completion.usage.prompt_tokens == est(establishing_prompt), (
        "anchor collapsed onto the correction instruction instead of the "
        "prompt that established the session"
    )


def test_ledger_anchor_follows_rebuilt_session(monkeypatch) -> None:
    """Round-4 review P2: when a correction call's resume misses and the
    transport rebuilds with a full replay, the anchor must price THAT
    replay (which may carry correction labels), not the original prompt."""
    _, client, client_module = _load(monkeypatch)
    seen: list[tuple[str, str]] = []

    def fake_once(prompt_text, **kwargs):
        seen.append((prompt_text, str(kwargs.get("resume_session_id") or "")))
        sr = kwargs["session_result"]
        if len(seen) == 1:
            sr.update(
                session_id="session-a", resumed=False,
                native_activity={"native_tool_calls": []},
            )
            return "I inspected router.py:42 and found a race.", ""
        if len(seen) == 2:
            raise RuntimeError("No session with this id")
        sr.update(
            session_id="session-b", resumed=False,
            native_activity={"native_tool_calls": []},
        )
        return _valid_call(), ""

    monkeypatch.setattr(client, "_run_prompt_once", fake_once)
    completion = _create(client)
    est = client_module.estimate_tokens
    assert len(seen) == 3 and seen[1][1] == "session-a" and seen[2][1] == ""
    replay = seen[2][0]
    assert completion.usage.prompt_tokens == est(replay), (
        "anchor must price the full replay that established the surviving session"
    )


def test_ledger_anchor_survives_strict_regeneration_after_rebuild(monkeypatch) -> None:
    """Round-5 review P2: a strict malformed regeneration replaces the
    session_result dict with a fresh one; the establishing prompt of the
    SURVIVING session (here, a correction-triggered rebuild replay that is
    strictly larger than the original prompt) must carry across the swap,
    not collapse onto the original-prompt fallback."""
    _, client, client_module = _load(monkeypatch)
    seen: list[tuple[str, str]] = []

    def fake_once(prompt_text, **kwargs):
        seen.append((prompt_text, str(kwargs.get("resume_session_id") or "")))
        sr = kwargs["session_result"]
        if len(seen) == 1:
            sr.update(
                session_id="session-a", resumed=False,
                native_activity={"native_tool_calls": []},
            )
            return "I inspected router.py:42 and found a race.", ""
        if len(seen) == 2:
            raise RuntimeError("No session with this id")
        if len(seen) == 3:
            sr.update(
                session_id="session-b", resumed=False,
                native_activity={"native_tool_calls": []},
            )
            return _malformed_call(), ""
        sr.update(
            session_id="session-b", resumed=True,
            native_activity={"native_tool_calls": []},
        )
        return _valid_call(), ""

    monkeypatch.setattr(client, "_run_prompt_once", fake_once)
    completion = client.chat.completions.create(
        model="fake-model-b-high",
        messages=[dict(_REVIEW_MESSAGE, content=_REVIEW_MESSAGE["content"] + " (case E)")],
        tools=[_tool_schema("read_file")],
    )
    est = client_module.estimate_tokens
    assert len(seen) == 4
    assert seen[1][1] == "session-a" and seen[2][1] == "" and seen[3][1] == "session-b"
    establishing_replay = seen[2][0]
    assert completion.usage.prompt_tokens == est(establishing_replay), (
        "strict regeneration dropped the survivor's establishing prompt; "
        "anchor must carry across the session_result dict swap"
    )
    assert (
        completion.usage.prompt_tokens + completion.usage.completion_tokens
        == completion.usage.total_tokens
    )


def test_resume_identity_mismatch_is_class_local_not_textual(monkeypatch) -> None:
    """Round-4 review P1: the rebuild trigger is the dedicated exception
    CLASS, never free text — a server error merely naming the phrase must
    not arm a full replay after native side effects."""
    _, _, client_module = _load(monkeypatch)
    assert client_module._resume_session_missing(
        RuntimeError("server hiccup: resume identity mismatch detected upstream")
    ) is False
    assert issubclass(client_module._ResumeIdentityMismatchError, RuntimeError)


def test_rebuilt_correction_session_discards_stale_dropped_charges(monkeypatch) -> None:
    """Round-3 review P2: when a correction call rebuilds the session (resume
    miss / failover / resume identity mismatch), outputs discarded in the
    ABANDONED session must not be charged to the survivor."""
    _, client, client_module = _load(monkeypatch)
    responses = [
        "I inspected router.py:42 and found a race.",  # ungrounded -> gate
        _valid_call(),  # correction turn (rebuilds the session)
    ]
    state = {"n": 0}

    def fake_run_prompt(prompt_text, **kwargs):
        state["n"] += 1
        kwargs["session_result"].update(
            session_id=f"session-{state['n']}",
            resumed=bool(kwargs["resume_session_id"]),
            native_activity={"native_tool_calls": []},
        )
        if state["n"] == 2:
            kwargs["session_result"]["session_rebuilt"] = True
        return responses[state["n"] - 1], ""

    monkeypatch.setattr(client, "_run_prompt", fake_run_prompt)
    completion = _create(client)
    est = client_module.estimate_tokens
    final_call = est("read_file") + est(json.dumps({"path": "router.py"}))
    # The ungrounded reply and the correction instruction lived in the
    # ABANDONED session: only the survivor's own output is charged.
    assert abs(completion.usage.completion_tokens - final_call) <= 2, (
        f"completion_tokens={completion.usage.completion_tokens}, "
        f"expected~={final_call} (stale pre-rebuild charges leaked)"
    )


def test_correction_discarded_outputs_are_charged_to_usage_ledger(monkeypatch) -> None:
    """Round-2 review P2: the ungrounded reply, the malformed envelope and
    both correction instructions stay in the SAME native session; the usage
    ledger must charge them, not only the final surfaced output."""
    _, client, client_module = _load(monkeypatch)
    _fake_run_prompt(
        client,
        monkeypatch,
        [
            "I inspected router.py:42 and found a race.",  # ungrounded -> gate
            _malformed_call(),  # malformed inside read-evidence correction
            _valid_call(),  # regenerated (final)
        ],
    )

    completion = _create(client)
    est = client_module.estimate_tokens
    dropped = (
        est("I inspected router.py:42 and found a race.")
        + est(client_module._READ_EVIDENCE_CORRECTION)
        + est(_malformed_call())
        + est(client_module._MALFORMED_TOOL_CALL_CORRECTION)
    )
    final_call = est("read_file") + est(json.dumps({"path": "router.py"}))
    # Exact within whitespace noise of the cleaned final text: the discarded
    # attempts are charged ONCE each, the final output once.
    assert abs(completion.usage.completion_tokens - (dropped + final_call)) <= 2, (
        f"completion_tokens={completion.usage.completion_tokens}, "
        f"expected~={dropped + final_call} (dropped={dropped}, final={final_call})"
    )


def test_malformed_in_read_evidence_correction_recovers_in_same_session(monkeypatch) -> None:
    """One malformed read-evidence turn recovers with one same-session regeneration."""
    _, client, _ = _load(monkeypatch)
    turns = _fake_run_prompt(
        client,
        monkeypatch,
        [
            "I inspected router.py:42 and found a race.",  # ungrounded -> gate
            _malformed_call(),  # malformed inside read-evidence correction
            _valid_call(),  # regenerated
        ],
    )

    completion = _create(client)

    assert len(turns) == 3
    assert turns[2]["resume"] == "session-re"
    assert "malformed JSON" in turns[2]["prompt"]
    assert "Previous malformed model output (not executed)" in turns[2]["full"]
    tool_call = completion.choices[0].message.tool_calls[0]
    assert tool_call.function.name == "read_file"
    assert tool_call.id == "call-good"


def test_two_malformed_read_evidence_turns_recover_on_third_generation(monkeypatch) -> None:
    """Two malformed generations recover on the third (initial + 2 corrections)."""
    _, client, _ = _load(monkeypatch)
    turns = _fake_run_prompt(
        client,
        monkeypatch,
        [
            "I inspected router.py:42 and found a race.",
            _malformed_call(call_id="call-bad-1"),
            _malformed_call(call_id="call-bad-2"),
            _valid_call(),
        ],
    )

    completion = _create(client)

    assert len(turns) == 4
    assert turns[2]["resume"] == "session-re"
    assert turns[3]["resume"] == "session-re"
    assert completion.choices[0].message.tool_calls[0].id == "call-good"


def test_third_consecutive_malformed_read_evidence_turn_terminates_bounded(monkeypatch) -> None:
    """Initial + 2 corrections all malformed -> bounded, identifiable failure."""
    _, client, _ = _load(monkeypatch)
    turns = _fake_run_prompt(
        client,
        monkeypatch,
        [
            "I inspected router.py:42 and found a race.",
            _malformed_call(call_id="call-bad-1"),
            _malformed_call(call_id="call-bad-2"),
            _malformed_call(call_id="call-bad-3"),
        ],
    )

    with pytest.raises(RuntimeError, match="malformed Hermes tool-call JSON again"):
        _create(client)

    # 1 ungrounded + 1 malformed + 2 corrections; no fourth generation.
    assert len(turns) == 4


def test_primary_and_read_evidence_share_one_malformed_budget(monkeypatch) -> None:
    """A correction spent in the primary path shrinks the read-evidence budget."""
    _, client, _ = _load(monkeypatch)
    turns = _fake_run_prompt(
        client,
        monkeypatch,
        [
            _malformed_call(name="terminal", call_id="call-bad-1"),  # primary fails
            _valid_call(name="terminal", call_id="call-term"),  # primary recovers (1 spent)
            _malformed_call(call_id="call-bad-2"),  # read-evidence turn malformed
            _malformed_call(call_id="call-bad-3"),  # only 1 budget left -> terminate
        ],
    )

    with pytest.raises(RuntimeError, match="malformed Hermes tool-call JSON again"):
        _create(client, tools=[_tool_schema("read_file"), _tool_schema("terminal")])

    # No fifth generation: read-evidence did not get a fresh 2-correction budget.
    assert len(turns) == 4


def test_mixed_valid_and_invalid_calls_never_double_dispatch(monkeypatch) -> None:
    """A mixed valid+invalid response is never dispatched; only the regenerated call is returned."""
    _, client, _ = _load(monkeypatch)
    mixed = _valid_call(call_id="call-first") + "\n" + _malformed_call(call_id="call-bad")
    turns = _fake_run_prompt(
        client,
        monkeypatch,
        [
            "I inspected router.py:42 and found a race.",
            mixed,  # valid call never dispatched alongside the invalid one
            _valid_call(call_id="call-regen"),
        ],
    )

    completion = _create(client)

    assert len(turns) == 3
    tool_calls = completion.choices[0].message.tool_calls
    assert [call.id for call in tool_calls] == ["call-regen"]


def test_malformed_recovery_without_session_id_fails_closed(monkeypatch) -> None:
    """No confirmed session continuity -> explicit error, no new session opened."""
    _, client, _ = _load(monkeypatch)
    turns: list[dict] = []

    def fake_run_prompt(prompt_text, **kwargs):
        turns.append(prompt_text)
        kwargs["session_result"].update(
            session_id="",  # session identity lost
            native_activity={"native_tool_calls": []},
        )
        if len(turns) == 1:
            return "I inspected router.py:42 and found a race.", ""
        return _malformed_call(), ""

    monkeypatch.setattr(client, "_run_prompt", fake_run_prompt)

    with pytest.raises(RuntimeError, match="session"):
        _create(client)

    # The malformed generation is the last one; no regeneration was attempted.
    assert len(turns) == 2


def test_arbitrary_exception_in_read_evidence_is_not_retried(monkeypatch) -> None:
    """Non-malformed exceptions (e.g. permission policy) bypass the correction path."""
    module, client, client_module = _load(monkeypatch)
    real_extract = client_module._extract_advertised_tool_calls

    def flaky_extract(text, tools):
        if "DENIED" in text:
            raise ValueError("permission denied by native tool policy")
        return real_extract(text, tools)

    monkeypatch.setattr(client_module, "_extract_advertised_tool_calls", flaky_extract)
    turns = _fake_run_prompt(
        client,
        monkeypatch,
        [
            "I inspected router.py:42 and found a race.",
            "DENIED",
            _valid_call(),  # must never be reached
        ],
    )

    with pytest.raises(ValueError, match="permission denied"):
        _create(client)

    assert len(turns) == 2


def test_unadvertised_tool_in_read_evidence_fails_closed_without_correction(monkeypatch) -> None:
    """Unrecoverable MalformedToolCallError stays a hard failure, not a correction event."""
    _, client, _ = _load(monkeypatch)
    turns = _fake_run_prompt(
        client,
        monkeypatch,
        [
            "I inspected router.py:42 and found a race.",
            _valid_call(name="rm_rf", call_id="call-evil"),
            _valid_call(),  # must never be reached
        ],
    )

    with pytest.raises(RuntimeError, match="unadvertised"):
        _create(client)

    assert len(turns) == 2


# --- strict same-session transport (independent review of PR #29) ---
#
# The malformed regeneration inside _extract_with_malformed_recovery must never
# let _run_prompt's transport fall back to a resume-miss full replay or a
# fresh-session failover, and must reject a response that reports a different
# session id than the pinned one.  The ordinary conversation transport policy
# must stay byte-identical.


def _strict_transport(monkeypatch, client, fake_once):
    attempts: list[dict] = []

    def recording_once(prompt_text, **kwargs):
        attempts.append(
            {"resume": kwargs["resume_session_id"], "prompt": prompt_text}
        )
        return fake_once(prompt_text, attempts=len(attempts), **kwargs)

    monkeypatch.setattr(client, "_run_prompt_once", recording_once)
    return attempts


def test_strict_same_session_blocks_resume_miss_replay(monkeypatch) -> None:
    """A resume miss during malformed regeneration refuses, never replays."""
    _, client, _ = _load(monkeypatch)

    def resume_miss(prompt_text, *, attempts, **kwargs):
        raise RuntimeError("session not found: durable-session")

    calls = _strict_transport(monkeypatch, client, resume_miss)

    with pytest.raises(RuntimeError, match="strict same-session"):
        client._run_prompt(
            "malformed correction delta",
            timeout_seconds=30,
            resume_session_id="durable-session",
            full_prompt_text="full original prompt",
            session_result={},
            strict_same_session=True,
        )

    # Exactly one wire attempt: no fresh-session full replay was issued.
    assert len(calls) == 1


def test_strict_same_session_blocks_rate_limit_failover(monkeypatch) -> None:
    """A failover-eligible error during malformed regeneration never rotates."""
    _, client, _ = _load(monkeypatch)

    def rate_limited(prompt_text, *, attempts, **kwargs):
        raise RuntimeError("429 too many requests")

    calls = _strict_transport(monkeypatch, client, rate_limited)

    with pytest.raises(RuntimeError, match="strict same-session"):
        client._run_prompt(
            "malformed correction delta",
            timeout_seconds=30,
            resume_session_id="durable-session",
            full_prompt_text="full original prompt",
            session_result={},
            strict_same_session=True,
        )

    # Exactly one wire attempt: no fresh-session failover was issued.
    assert len(calls) == 1


def test_strict_same_session_rejects_unconfirmed_session_id(monkeypatch) -> None:
    """A response reported by a different session id than pinned is refused."""
    _, client, _ = _load(monkeypatch)

    def wrong_session(prompt_text, *, attempts, **kwargs):
        kwargs["session_result"].update(session_id="other-session", resumed=False)
        return _valid_call(), ""

    calls = _strict_transport(monkeypatch, client, wrong_session)

    with pytest.raises(RuntimeError, match="strict same-session"):
        client._run_prompt(
            "malformed correction delta",
            timeout_seconds=30,
            resume_session_id="durable-session",
            full_prompt_text="full original prompt",
            session_result={},
            strict_same_session=True,
        )

    assert len(calls) == 1


def test_strict_same_session_happy_path_returns_pinned_session(monkeypatch) -> None:
    """Same-session regeneration succeeds when the server confirms the pinned id."""
    _, client, _ = _load(monkeypatch)

    def same_session(prompt_text, *, attempts, **kwargs):
        kwargs["session_result"].update(session_id="durable-session", resumed=True)
        return _valid_call(), ""

    calls = _strict_transport(monkeypatch, client, same_session)

    answer, _reasoning = client._run_prompt(
        "malformed correction delta",
        timeout_seconds=30,
        resume_session_id="durable-session",
        full_prompt_text="full original prompt",
        session_result={},
        strict_same_session=True,
    )

    assert answer == _valid_call()
    assert len(calls) == 1


def test_normal_conversation_resume_miss_replay_policy_unchanged(monkeypatch) -> None:
    """Sibling non-strict traffic keeps the existing resume-miss full replay."""
    _, client, _ = _load(monkeypatch)

    def miss_then_rebuild(prompt_text, *, attempts, **kwargs):
        if attempts == 1:
            raise RuntimeError("session not found: durable-session")
        kwargs["session_result"].update(session_id="fresh-session", resumed=False)
        return "rebuilt answer", ""

    calls = _strict_transport(monkeypatch, client, miss_then_rebuild)

    answer, _reasoning = client._run_prompt(
        "delta text",
        timeout_seconds=30,
        resume_session_id="durable-session",
        full_prompt_text="full replay text",
        session_result={},
    )

    assert answer == "rebuilt answer"
    assert len(calls) == 2
    assert calls[1]["resume"] == ""
    assert calls[1]["prompt"] == "full replay text"


def test_normal_conversation_rate_limit_failover_policy_unchanged(monkeypatch) -> None:
    """Sibling non-strict traffic keeps the bounded fresh-session failover."""
    _, client, _ = _load(monkeypatch)

    def limited_then_ok(prompt_text, *, attempts, **kwargs):
        if attempts == 1:
            raise RuntimeError("429 too many requests")
        kwargs["session_result"].update(session_id="failover-session", resumed=False)
        return "failover answer", ""

    calls = _strict_transport(monkeypatch, client, limited_then_ok)

    answer, _reasoning = client._run_prompt(
        "delta text",
        timeout_seconds=30,
        resume_session_id="durable-session",
        full_prompt_text="full replay text",
        session_result={},
    )

    assert answer == "failover answer"
    assert len(calls) == 2
    assert calls[1]["resume"] == ""


def test_malformed_regeneration_requests_strict_same_session(monkeypatch) -> None:
    """Only the malformed regeneration turns pin strict mode; siblings do not."""
    _, client, _ = _load(monkeypatch)
    turns: list[dict] = []

    def fake_run_prompt(prompt_text, **kwargs):
        turns.append(
            {
                "prompt": prompt_text,
                "strict": bool(kwargs.get("strict_same_session", False)),
            }
        )
        kwargs["session_result"].update(
            session_id="session-re",
            resumed=bool(kwargs.get("resume_session_id")),
            native_activity={"native_tool_calls": []},
        )
        if len(turns) == 1:
            return "I inspected router.py:42 and found a race.", ""
        if len(turns) == 2:
            return _malformed_call(), ""
        return _valid_call(), ""

    monkeypatch.setattr(client, "_run_prompt", fake_run_prompt)

    _create(client)

    assert len(turns) == 3
    assert turns[0]["strict"] is False  # primary generation: existing policy
    assert turns[1]["strict"] is False  # read-evidence turn: existing policy
    assert turns[2]["strict"] is True  # malformed regeneration: pinned session


# --- P1 round 3 (independent re-review of PR #29): pre-prompt wire blocking ---
#
# The strict session-id equality check ran after _run_prompt_once() completed,
# but a session/resume response carrying a foreign sessionId would already
# have been used as the target of session/prompt inside that call.  Strict
# mode must block the mismatch at the resume response, before any prompt
# crosses the wire.  A resume response that legally omits sessionId (the ACP
# shape the repo's own fake servers emit) stays accepted via the pinned id.

_WIRE_FAKE_SERVER = r'''
import json
import os
import sys

log_path = sys.argv[1]
counter_path = sys.argv[2]

MODEL_CONFIG = {
    "configOptions": [{
        "id": "model",
        "category": "model",
        "currentValue": "fake-model-a",
        "options": [{"value": "fake-model-a"}],
    }],
}

MALFORMED = (
    "<tool_call>"
    + json.dumps({
        "id": "call-bad",
        "type": "function",
        "function": {"name": "read_state", "arguments": '{"path":"unterminated"'},
    })
    + "</tool_call>"
)
VALID = (
    "<tool_call>"
    + json.dumps({
        "id": "call-good",
        "type": "function",
        "function": {
            "name": "read_state",
            "arguments": json.dumps({"path": "x"}),
        },
    })
    + "</tool_call>"
)


def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def log(payload):
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")


def issued():
    try:
        n = int(open(counter_path, encoding="utf-8").read().strip())
    except (OSError, ValueError):
        n = 0
    n += 1
    with open(counter_path, "w", encoding="utf-8") as fh:
        fh.write(str(n))
    return f"wire-session-{os.getpid()}-{n}"


for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    params = msg.get("params") or {}
    row = {"id": msg.get("id"), "method": method, "params": params}
    if method == "initialize":
        log(row)
        emit({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
    elif method == "session/new":
        sid = issued()
        row["issued_session_id"] = sid
        log(row)
        emit({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {"sessionId": sid, **MODEL_CONFIG},
        })
    elif method == "session/resume":
        row["resumed_session_id"] = str(params.get("sessionId") or "")
        log(row)
        result = dict(MODEL_CONFIG)
        if MODE in ("wrong_id", "duplicate_wrong_id"):
            # An explicitly different id is a protocol anomaly strict mode must
            # refuse; a legal omission is the else branch (no sessionId key).
            result["sessionId"] = "usurper-session-999"
        emit({"jsonrpc": "2.0", "id": msg["id"], "result": result})
    elif method == "session/prompt":
        text = ((params.get("prompt") or [{}])[0].get("text") or "")
        log(row)
        if MODE == "duplicate_wrong_id":
            with open(log_path, encoding="utf-8") as fh:
                prompts = sum(json.loads(line).get("method") == "session/prompt" for line in fh)
            response = VALID if prompts == 1 else MALFORMED
        else:
            response = VALID if "malformed JSON" in text else MALFORMED
        emit({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": response},
                }
            },
        })
        emit({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
    elif msg.get("id") is not None:
        log(row)
        emit({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
    else:
        log(row)
'''


def _write_wire_server(tmp_path, mode: str):
    script = tmp_path / "wire_acp_server.py"
    script.write_text(f"MODE = {mode!r}\n" + _WIRE_FAKE_SERVER, encoding="utf-8")
    return script


def _wire_client(module, tmp_path, mode: str):
    return module.antigravity_acp_replay.create_client(
        command=sys.executable,
        args=[
            str(_write_wire_server(tmp_path, mode)),
            str(tmp_path / "wire_acp_log.jsonl"),
            str(tmp_path / "wire_counter"),
        ],
        acp_cwd=str(tmp_path),
        rate_limit_retries=0,
    )


def _wire_rows(tmp_path):
    log_path = tmp_path / "wire_acp_log.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]


def _wire_create(client):
    return client.chat.completions.create(
        model="fake-model-a",
        messages=[{"role": "user", "content": "inspect state"}],
        tools=[_tool_schema()],
    )


def test_strict_regeneration_wire_never_prompts_foreign_session(monkeypatch, tmp_path) -> None:
    """A resume response with a foreign sessionId is refused before any prompt."""
    module, _, _ = _load(monkeypatch)
    client = _wire_client(module, tmp_path, "wrong_id")

    with pytest.raises(RuntimeError, match="strict same-session"):
        _wire_create(client)

    rows = _wire_rows(tmp_path)
    assert len([row for row in rows if row["method"] == "session/resume"]) == 1
    # The only prompt ever sent is the original malformed generation; the
    # strict regeneration was blocked before session/prompt crossed the wire.
    assert len([row for row in rows if row["method"] == "session/prompt"]) == 1


def test_duplicate_regeneration_wire_never_prompts_foreign_session(monkeypatch, tmp_path) -> None:
    module, _, _ = _load(monkeypatch)
    client = _wire_client(module, tmp_path, "duplicate_wrong_id")
    with pytest.raises(RuntimeError, match="strict same-session"):
        client.chat.completions.create(
            model="fake-model-a", messages=_duplicate_messages(),
            tools=[_tool_schema("read_state"), _tool_schema("read_file")],
        )
    rows = _wire_rows(tmp_path)
    prompts = [row for row in rows if row["method"] == "session/prompt"]
    resumes = [row for row in rows if row["method"] == "session/resume"]
    assert len(prompts) == 2
    assert len(resumes) == 1
    assert resumes[0]["params"]["sessionId"] == prompts[1]["params"]["sessionId"]
    assert all(row["params"]["sessionId"] != "usurper-session-999" for row in prompts)


def test_strict_regeneration_wire_accepts_resume_omitting_session_id(monkeypatch, tmp_path) -> None:
    """The legal ACP resume shape without sessionId stays accepted via the pin."""
    module, _, _ = _load(monkeypatch)
    client = _wire_client(module, tmp_path, "omit_id")

    completion = _wire_create(client)

    assert completion.choices[0].message.tool_calls[0].id == "call-good"
    rows = _wire_rows(tmp_path)
    assert len([row for row in rows if row["method"] == "session/prompt"]) == 2
    assert len([row for row in rows if row["method"] == "session/resume"]) == 1


def test_tool_postprocess_client_reexports_and_monkeypatch_seams(monkeypatch) -> None:
    """Phase 3 seam: client re-exports and monkeypatch paths stay intact."""
    import importlib

    _, client, client_module = _load(monkeypatch)
    pkg_name = client_module.__name__.rsplit(".", 1)[0]
    postprocess_mod = importlib.import_module(f"{pkg_name}.replay.tool_postprocess")
    bridge_mod = importlib.import_module(f"{pkg_name}.bridge")

    for name in (
        "_DUPLICATE_NO_PROGRESS_CORRECTION",
        "_MAX_DUPLICATE_NO_PROGRESS_CORRECTIONS",
        "_MALFORMED_TOOL_CALL_CORRECTION",
        "_MAX_MALFORMED_TOOL_CALL_CORRECTIONS",
        "_MAX_MALFORMED_TOOL_CALL_CORRECTIONS_TOTAL",
        "_redact_inline_image_payloads",
        "_fp_render_message_content",
        "_fp_render_prompt_message",
        "_render_message_content",
        "_tool_execution_failed",
        "_tool_result_status",
        "_latest_tool_result_failed",
        "_normalized_tool_arguments",
        "_tool_result_reports_unchanged",
        "_latest_unchanged_tool_signature",
        "_repeats_latest_unchanged_call",
        "_without_openai_tool",
        "_extract_advertised_tool_calls",
        "_tool_bridge_activity",
        "_sha256_text",
        "_fingerprint_prompt_message",
        "_message_fingerprint",
        "_context_fingerprint",
        "_mint_unique_tool_call_ids",
        "_response_fingerprint",
    ):
        assert getattr(client_module, name) is getattr(postprocess_mod, name)

    assert (
        client_module._extract_with_malformed_recovery_impl
        is postprocess_mod.extract_with_malformed_recovery
    )
    assert (
        client_module._correct_duplicate_no_progress
        is postprocess_mod.correct_duplicate_no_progress
    )
    for name in (
        "MalformedToolCallError",
        "advertised_tool_names",
        "extract_tool_calls_from_text",
    ):
        assert getattr(client_module, name) is getattr(bridge_mod, name)

    seen_mint: list[list[str]] = []
    orig_mint = client_module._mint_unique_tool_call_ids

    def wrapped_mint(tool_calls, messages):
        seen_mint.append([getattr(call, "id", "") for call in tool_calls])
        return orig_mint(tool_calls, messages)

    seen_extract: list[list[str]] = []
    orig_extract = client_module._extract_advertised_tool_calls

    def wrapped_extract(text, tools):
        seen_extract.append([tool["function"]["name"] for tool in tools])
        return orig_extract(text, tools)

    monkeypatch.setattr(client_module, "_mint_unique_tool_call_ids", wrapped_mint)
    monkeypatch.setattr(client_module, "_extract_advertised_tool_calls", wrapped_extract)
    _fake_run_prompt(client, monkeypatch, [_malformed_call(), _valid_call(call_id="call-seam")])

    completion = client.chat.completions.create(
        model="fake-model-a",
        messages=[{"role": "user", "content": "seam check"}],
        tools=[_tool_schema("read_file")],
    )
    assert completion.choices[0].message.tool_calls[0].id == "call-seam"
    assert seen_extract == [["read_file"], ["read_file"]]
    assert seen_mint == [["call-seam"]]
