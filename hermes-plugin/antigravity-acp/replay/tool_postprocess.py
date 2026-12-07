"""Tool-call extraction, unique ID minting, fingerprinting, and recovery helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from ..bridge import (
    MalformedToolCallError,
    advertised_tool_names,
    extract_tool_calls_from_text,
    render_tool_bridge_sections,
)
from ..parked.usage_contract import estimate_tokens

logger = logging.getLogger(__name__)

_DUPLICATE_NO_PROGRESS_CORRECTION = (
    "Your proposed tool call exactly repeats the most recent completed call, and that call's tool response explicitly "
    "reported that the result/state is unchanged. That exact tool is deliberately unavailable for this correction "
    "turn. Do not emit it again. Continue from the existing result: choose a different available tool only if it "
    "advances the task, otherwise answer or perform the next required action."
)
_MAX_DUPLICATE_NO_PROGRESS_CORRECTIONS = 2
_MALFORMED_TOOL_CALL_CORRECTION = (
    "Your immediately previous response attempted a Hermes tool call with malformed JSON or delimiters "
    "and was NOT accepted. "
    "Do not repeat any earlier completed tools. Re-emit ONLY the same intended "
    "<tool_call>{...}</tool_call>, with function.arguments as valid JSON. "
    "Do not invent a different action or claim that a setting was changed."
)
_MAX_MALFORMED_TOOL_CALL_CORRECTIONS = 1
# Request-wide hard cap on malformed tool-call regeneration shared by the
# primary extraction path and the read-evidence correction path (issue #14).
# The primary path keeps its local cap of 1; the read-evidence path may only
# spend what the primary path left of this budget, so one request never emits
# more than two additional generations for a malformed sequence.
_MAX_MALFORMED_TOOL_CALL_CORRECTIONS_TOTAL = 2


def _redact_inline_image_payloads(value: Any) -> Any:
    """Keep image/video bytes out of prompt text; ACP media blocks carry payloads."""
    if isinstance(value, list):
        return [_redact_inline_image_payloads(item) for item in value]
    if not isinstance(value, dict):
        return value
    copied = dict(value)
    part_type = str(copied.get("type") or "").lower()
    if part_type == "image_url":
        image = copied.get("image_url")
        if isinstance(image, dict):
            image = dict(image)
            if str(image.get("url") or "").startswith("data:"):
                image["url"] = "[image pixels are attached as an ACP image block]"
            copied["image_url"] = image
        elif isinstance(image, str) and image.startswith("data:"):
            copied["image_url"] = "[image pixels are attached as an ACP image block]"
        return copied
    if part_type == "image" and isinstance(copied.get("data"), str):
        copied["data"] = "[image pixels are attached as an ACP image block]"
        return copied
    if part_type == "video_url":
        video = copied.get("video_url")
        if isinstance(video, dict):
            video = dict(video)
            if str(video.get("url") or "").startswith("data:"):
                video["url"] = "[video payload is attached as an ACP video block]"
            copied["video_url"] = video
        elif isinstance(video, str) and video.startswith("data:"):
            copied["video_url"] = "[video payload is attached as an ACP video block]"
        return copied
    if part_type == "video" and isinstance(copied.get("data"), str):
        copied["data"] = "[video payload is attached as an ACP video block]"
        return copied
    return {key: _redact_inline_image_payloads(item) for key, item in copied.items()}


def _fp_render_message_content(content: Any) -> str:
    """Fingerprint-path renderer. VERBATIM copy of the pre-redaction
    ``_render_message_content``; the persisted ``request_fingerprints`` in the
    conversation checkpoint were built from this exact text, so any drift
    silently forces a full replay and loses native resume for existing
    sessions. Never change this function to "match" the prompt renderers.
    """
    if content is None:
        return ""
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "").strip()
        if isinstance(content.get("content"), str):
            return content["content"].strip()
        return json.dumps(content, ensure_ascii=True)
    if isinstance(content, list):
        parts = [
            item if isinstance(item, str) else item["text"].strip()
            for item in content
            if isinstance(item, str)
            or (
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            )
        ]
        return "\n".join(parts).strip()
    return str(content).strip()


def _fp_render_prompt_message(message: dict[str, Any], role: str) -> str:
    """Fingerprint-path row renderer; pinned to the pre-redaction version for
    the same checkpoint-compatibility reason as ``_fp_render_message_content``.
    The base64 it may include is only ever hashed in memory, never persisted
    or sent — only the SHA-256 fingerprint reaches the checkpoint, and prompt
    traffic goes through the redacting ``_render_prompt_message`` instead.
    """
    content = _fp_render_message_content(message.get("content"))
    if role == "assistant":
        parts = [content] if content else []
        for tool_call in message.get("tool_calls") or []:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or not str(function.get("name") or "").strip():
                continue
            payload = {
                "id": str(tool_call.get("id") or ""),
                "type": str(tool_call.get("type") or "function"),
                "function": {
                    "name": str(function.get("name") or ""),
                    "arguments": function.get("arguments", "{}"),
                },
            }
            parts.append(
                f"<tool_call>\n{json.dumps(payload, ensure_ascii=False, default=str)}\n</tool_call>"
            )
        return "\n".join(parts).strip()
    if role == "tool" and message.get("tool_call_id"):
        result: Any = content
        if content.lstrip().startswith(("{", "[")):
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                pass
        payload: dict[str, Any] = {
            "tool_call_id": str(message["tool_call_id"]),
            "content": result,
        }
        if message.get("name"):
            payload["name"] = str(message["name"])
        return (
            f"<tool_response>\n{json.dumps(payload, ensure_ascii=False, default=str)}\n"
            "</tool_response>"
        )
    return content


def _render_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, dict):
        if content.get("_multimodal") is True:
            text = _render_message_content(content.get("content"))
            summary = str(content.get("text_summary") or "").strip()
            if summary and summary not in text:
                return "\n".join(part for part in (text, summary) if part)
            return text
        if "text" in content:
            return str(content.get("text") or "").strip()
        if isinstance(content.get("content"), str):
            return content["content"].strip()
        return json.dumps(_redact_inline_image_payloads(content), ensure_ascii=True)
    if isinstance(content, list):
        parts = [
            item if isinstance(item, str) else item["text"].strip()
            for item in content
            if isinstance(item, str)
            or (
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            )
        ]
        return "\n".join(parts).strip()
    return str(content).strip()


def _tool_execution_failed(content: Any) -> bool:
    """Only explicit execution status/outcome is proof of failure, not arbitrary text."""
    if isinstance(content, dict):
        result = content
    else:
        raw = _render_message_content(content)
        try:
            result = json.loads(raw)
        except (ValueError, TypeError):
            return bool(re.search(
                r"(?i)(?:\[(?:failed|error)\]|\bexit_code\s*[:=]\s*[1-9]\d*|"
                r"\bstatus\s*[:=]\s*['\"]?(?:error|failed)\b)", raw
            ))
    if not isinstance(result, dict):
        return False
    statuses = {
        str(result.get(field) or "").strip().lower()
        for field in ("status", "outcome")
    }
    if statuses & {"error", "failed", "failure"}:
        return True
    exit_code = result.get("exit_code")
    return isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0


def _tool_result_status(content: Any) -> str:
    """Classify only explicit Hermes tool-result states; never infer from prose."""
    if isinstance(content, dict):
        result = content
    else:
        try:
            result = json.loads(_render_message_content(content))
        except (ValueError, TypeError):
            return "FAILED" if _tool_execution_failed(content) else "RESULT_RECEIVED"
    if not isinstance(result, dict):
        return "RESULT_RECEIVED"
    status = str(result.get("status") or "").strip().lower()
    outcome = str(result.get("outcome") or "").strip().lower()
    reported_status = status or outcome
    denied_statuses = {"denied", "refused", "blocked", "permission_denied"}
    cancelled_statuses = {"cancelled", "canceled", "cancel"}
    successful_statuses = {"success", "succeeded", "complete", "completed", "ok"}
    if reported_status in denied_statuses:
        return "DENIED"
    if reported_status in cancelled_statuses:
        return "CANCELLED"
    if status in successful_statuses and outcome in denied_statuses:
        return "DENIED"
    if status in successful_statuses and outcome in cancelled_statuses:
        return "CANCELLED"
    if _tool_execution_failed(result):
        return "FAILED"
    if reported_status in successful_statuses:
        return "COMPLETED"
    return "RESULT_RECEIVED"


def _latest_tool_result_failed(messages: list[dict[str, Any]]) -> bool:
    """Look only at the most recent Hermes tool result for the active request."""
    last_user = max(
        (i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"),
        default=-1,
    )
    for message in reversed(messages[last_user + 1:]):
        if isinstance(message, dict) and message.get("role") == "tool":
            return _tool_execution_failed(message.get("content"))
    return False


def _normalized_tool_arguments(arguments: Any) -> str:
    if isinstance(arguments, str):
        text = arguments.strip() or "{}"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return json.dumps(
        arguments if arguments is not None else {},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _tool_result_reports_unchanged(content: Any) -> bool:
    text = _render_message_content(content)
    if not text:
        return False
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and parsed.get("unchanged") is True:
        return True
    return '"unchanged":true' in "".join(text.lower().split())


def _latest_unchanged_tool_signature(
    messages: list[dict[str, Any]],
) -> tuple[str, str] | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (
            not isinstance(message, dict)
            or str(message.get("role") or "").strip().lower() != "tool"
        ):
            continue
        call_id = str(message.get("tool_call_id") or "").strip()
        if not call_id or not _tool_result_reports_unchanged(message.get("content")):
            return None
        for prior in range(index - 1, -1, -1):
            assistant = messages[prior]
            if (
                not isinstance(assistant, dict)
                or str(assistant.get("role") or "").strip().lower() != "assistant"
            ):
                continue
            for tool_call in assistant.get("tool_calls") or []:
                if (
                    not isinstance(tool_call, dict)
                    or str(tool_call.get("id") or "").strip() != call_id
                ):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    return None
                name = str(function.get("name") or "").strip()
                if not name:
                    return None
                return name, _normalized_tool_arguments(function.get("arguments", "{}"))
        return None
    return None


def _repeats_latest_unchanged_call(
    messages: list[dict[str, Any]], tool_calls: list[Any]
) -> bool:
    if len(tool_calls) != 1:
        return False
    previous = _latest_unchanged_tool_signature(messages)
    if previous is None:
        return False
    call = tool_calls[0]
    function = getattr(call, "function", None)
    name = str(getattr(function, "name", "") or "").strip()
    arguments = getattr(function, "arguments", "{}")
    return (name, _normalized_tool_arguments(arguments)) == previous


def _without_openai_tool(
    tools: list[dict[str, Any]] | None, blocked_name: str
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = str(function.get("name") or "").strip() if isinstance(function, dict) else ""
        if name != blocked_name:
            filtered.append(tool)
    return filtered


def _extract_advertised_tool_calls(
    text: str, tools: list[dict[str, Any]] | None
) -> tuple[list[Any], str]:
    """Reject model-emitted calls that Hermes did not advertise to this request."""
    tool_calls, cleaned_text = extract_tool_calls_from_text(text)
    allowed = set(advertised_tool_names(tools))
    for call in tool_calls:
        function = getattr(call, "function", None)
        name = str(getattr(function, "name", "") or "").strip()
        if name in allowed:
            continue
        safe_name = (
            name
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]{0,63}", name)
            else "unknown"
        )
        raise MalformedToolCallError(
            f"Antigravity ACP emitted unadvertised Hermes tool call {safe_name!r}; "
            "refusing to pass it to Hermes.",
            tool_name=safe_name,
            unrecoverable=True,
            reason="unadvertised_tool",
        )
    return tool_calls, cleaned_text


def _tool_bridge_activity(
    tools: list[dict[str, Any]] | None,
    messages: list[dict[str, Any]],
    current_tool_calls: list[Any],
) -> dict[str, Any]:
    """Build privacy-safe provenance from advertised tools, calls, and returned results."""
    advertised = advertised_tool_names(tools)
    allowed = set(advertised)
    events_by_id: dict[str, dict[str, str]] = {}
    call_names_by_id: dict[str, list[tuple[str, int]]] = {}
    tool_results: list[tuple[int, dict[str, object]]] = []
    last_user = max(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, dict)
            and str(message.get("role") or "").strip().lower() == "user"
        ),
        default=-1,
    )
    active_messages = messages[last_user + 1 :]

    def add_event(call_id: str, name: str) -> None:
        call_id = str(call_id or "").strip()
        name = str(name or "").strip()
        if not call_id or name not in allowed or call_id in events_by_id:
            return
        safe_name = (
            name
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]{0,63}", name)
            else "unknown"
        )
        call_hash = "sha256:" + hashlib.sha256(
            f"antigravity-acp-tool-bridge\0{call_id}".encode(
                "utf-8", errors="surrogatepass"
            )
        ).hexdigest()
        events_by_id[call_id] = {
            "tool_call_id_hash": call_hash,
            "tool_name": safe_name,
            "origin": "hermes_tool_bridge",
            "status": "PENDING",
        }

    def record_call(call_id: str, name: str, message_index: int) -> None:
        normalized_id = str(call_id or "").strip()
        if normalized_id:
            call_names_by_id.setdefault(normalized_id, []).append((name, message_index))

    for message_index, message in enumerate(active_messages):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function")
                name = (
                    str(function.get("name") or "").strip()
                    if isinstance(function, dict)
                    else ""
                )
                record_call(
                    str(call.get("id") or "").strip(), name, message_index
                )
        elif role == "tool":
            tool_results.append((message_index, message))

    for call in current_tool_calls:
        function = getattr(call, "function", None)
        record_call(
            str(getattr(call, "id", "") or "").strip(),
            str(getattr(function, "name", "") or "").strip(),
            len(active_messages),
        )

    for call_id, call_entries in call_names_by_id.items():
        name = next(
            (name for name, _ in call_entries if name in allowed), ""
        )
        if name:
            add_event(call_id, name)

    for message_index, message in tool_results:
        call_id = str(message.get("tool_call_id") or "").strip()
        call_entries = call_names_by_id.get(call_id, [])
        event = events_by_id.get(call_id)
        if (
            not call_id
            or len(call_entries) != 1
            or call_entries[0][1] >= message_index
            or call_entries[0][0] not in allowed
            or event is None
            or event["status"] != "PENDING"
        ):
            continue
        call_name = call_entries[0][0]
        result_name = str(message.get("name") or "").strip()
        if result_name and result_name != call_name:
            continue
        event["status"] = _tool_result_status(message.get("content"))

    events = list(events_by_id.values())[-128:]
    web_events = [event for event in events if event.get("tool_name") == "web_search"]
    if web_events:
        web_status = web_events[-1]["status"]
    elif "web_search" in allowed:
        web_status = "NOT_ATTEMPTED"
    else:
        web_status = "NOT_AVAILABLE"
    safe_advertised = [
        name
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]{0,63}", name)
        else "unknown"
        for name in advertised[:128]
    ]
    return {
        "schema_id": "antigravity-acp-tool-bridge-v1",
        "advertised_tools": safe_advertised,
        "calls": events,
        "web_research_status": web_status,
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def _fingerprint_prompt_message(message: dict[str, Any], role: str) -> str:
    if role != "assistant":
        return _fp_render_prompt_message(message, role)
    content = _fp_render_message_content(message.get("content"))
    parts = [content] if content else []
    for tool_call in message.get("tool_calls") or []:
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function")
        if not isinstance(function, dict) or not str(function.get("name") or "").strip():
            continue
        payload = {
            "id": str(tool_call.get("id") or ""),
            "type": str(tool_call.get("type") or "function"),
            "function": {
                "name": str(function.get("name") or ""),
                "arguments": _normalized_tool_arguments(function.get("arguments", "{}")),
            },
        }
        parts.append(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
        )
    return "\n".join(parts).strip()


def _message_fingerprint(message: dict[str, Any]) -> str:
    role = str(message.get("role") or "unknown").strip().lower()
    return _sha256_text(f"{role}\0{_fingerprint_prompt_message(message, role)}")


def _context_fingerprint(
    model: str | None,
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
) -> str:
    payload_obj: dict[str, Any] = {
        "model": str(model or ""),
        "tool_bridge": render_tool_bridge_sections(tools, tool_choice),
    }
    payload = json.dumps(
        payload_obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return _sha256_text(payload)


def _mint_unique_tool_call_ids(
    tool_calls: list[Any],
    request_messages: Sequence[dict[str, Any]],
) -> None:
    """Give every emitted tool call an id no earlier call in the conversation has.

    Antigravity models (Neon in particular) name their calls ``call_1``,
    ``call_2`` ... on EVERY turn.  Hermes Core then renames the duplicate to
    ``call_1_dNN`` (``Model reused tool call id``) after this client returned,
    so the assistant message Hermes sends back no longer matches the stored
    ``response_fingerprint`` and every follow-up takes a full replay
    (``reason=frontier_mismatch``).  Minting the conversation-unique id here,
    before the fingerprint is computed, means Hermes never renames and both
    sides of the frontier hash the same id.  The model's id is kept as the
    prefix; the suffix is a deterministic per-request nonce plus ordinal, so a
    retried identical request mints identical ids.
    """
    if not tool_calls:
        return
    taken: set[str] = set()
    for message in request_messages or ():
        if not isinstance(message, dict):
            continue
        for tc in message.get("tool_calls") or ():
            if isinstance(tc, dict):
                raw = str(tc.get("call_id") or tc.get("id") or "").strip()
                if raw:
                    taken.add(raw.split("|", 1)[0])
        tool_call_id = str(message.get("tool_call_id") or "").strip()
        if tool_call_id:
            taken.add(tool_call_id.split("|", 1)[0])
    if (
        not taken
        and len(
            {
                str(getattr(c, "call_id", None) or getattr(c, "id", "") or "")
                .strip()
                .split("|", 1)[0]
                for c in tool_calls
            }
        )
        == len(tool_calls)
    ):
        return
    seed = _sha256_text(
        "\0".join(
            _message_fingerprint(message)
            for message in (request_messages or ())
            if isinstance(message, dict)
        )
    )
    seen = set(taken)
    for ordinal, call in enumerate(tool_calls):
        raw_id = str(getattr(call, "id", "") or "").strip()
        raw_call_id = str(getattr(call, "call_id", "") or "").strip()
        raw = raw_id or raw_call_id
        cid = raw.split("|", 1)[0]
        if not cid:
            continue
        if cid not in seen:
            seen.add(cid)
            continue
        attempt = 0
        while True:
            nonce = _sha256_text(f"{seed}\0{ordinal}\0{attempt}\0{cid}")[:8]
            new_id = f"{cid}_{nonce}"
            if new_id not in seen:
                break
            attempt += 1
        seen.add(new_id)
        try:
            call.id = f"{new_id}|{raw.split('|', 1)[1]}" if "|" in raw else new_id
            if getattr(call, "call_id", None):
                call.call_id = new_id
        except Exception:  # pragma: no cover - immutable foreign call objects
            continue


def _response_fingerprint(content: str, tool_calls: list[Any]) -> str:
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": str(getattr(call, "id", "") or ""),
                "type": str(getattr(call, "type", "function") or "function"),
                "function": {
                    "name": str(getattr(getattr(call, "function", None), "name", "") or ""),
                    "arguments": getattr(getattr(call, "function", None), "arguments", "{}"),
                },
            }
            for call in tool_calls
        ]
    return _message_fingerprint(message)


def extract_with_malformed_recovery(
    response_text: str,
    tools: list[dict[str, Any]] | None,
    *,
    session_result: dict[str, Any],
    budget: list[int],
    model: str | None,
    affinity_key: str,
    full_prompt_text: str,
    replay_image_blocks: tuple[dict[str, str], ...],
    thinking_level: str | None,
    timeout_seconds: float,
    thinking_level_source: str = "request",
    started: float,
    reasoning: str = "",
    dropped_output_acc: list[int] | None = None,
    sent_anchor: list[str] | None = None,
    run_prompt_fn: Callable[..., tuple[str, str]],
    trace_event_fn: Callable[..., None],
    extract_advertised_fn: Callable[[str, list[dict[str, Any]] | None], tuple[list[Any], str]] | None = None,
    log: logging.Logger | None = None,
) -> tuple[list[Any], str, dict[str, Any], str, int]:
    """Extract advertised tool calls, correcting malformed envelopes in-session.

    Shared by the primary and correction paths. ``budget`` is a
    single-element remaining-count list. Only recoverable
    ``MalformedToolCallError`` enters the correction loop; unadvertised
    tools, leaked tool-result protocol data, and every other exception keep
    their existing fail-closed behavior. The invalid call is never
    dispatched. Regeneration resumes the same ACP session under
    ``strict_same_session`` (no resume-miss replay, no fresh-session
    failover, confirmed session id); when the session identity is
    unavailable the request terminates instead of silently opening a new
    session and replaying the prompt.

    Returns ``(tool_calls, cleaned_text, session_result, reasoning,
    corrections_used)``.
    """
    active_logger = log or logger
    extractor = extract_advertised_fn or _extract_advertised_tool_calls
    current_session_result = session_result
    corrections = 0
    while True:
        try:
            tool_calls, cleaned_text = extractor(response_text, tools)
        except MalformedToolCallError as exc:
            # Local response-rejection classification (issue #26): the
            # guard class is directly observable here; the discarded
            # response text never is and is never recorded.
            trace_event_fn(
                "response_rejected",
                detail={
                    "classification": str(exc.reason or "malformed_tool_call"),
                    "unrecoverable": bool(exc.unrecoverable),
                    "attempt": corrections + 1,
                },
            )
            if exc.unrecoverable:
                if exc.reason == "unadvertised_tool":
                    raise RuntimeError(str(exc)) from exc
                raise RuntimeError(
                    "Antigravity ACP leaked malformed tool-result protocol data; "
                    "outcome is UNKNOWN, refusing to replay any action or expose the result."
                ) from exc
            if budget[0] <= 0:
                trace_event_fn(
                    "response_rejected",
                    detail={
                        "classification": "correction_exhausted",
                        "unrecoverable": True,
                        "attempt": corrections,
                    },
                )
                count_word = {0: "no", 1: "one", 2: "two"}.get(
                    corrections, str(corrections)
                )
                raise RuntimeError(
                    "Antigravity ACP emitted malformed Hermes tool-call JSON again after "
                    f"{count_word} correction{'' if corrections == 1 else 's'}; the "
                    "request-wide malformed budget is exhausted, refusing to expose or "
                    "execute the invalid action."
                ) from exc
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError(
                    "Timed out while correcting malformed Antigravity ACP tool-call JSON."
                ) from exc
            prior_session_id = str(
                current_session_result.get("session_id") or ""
            ).strip()
            if not prior_session_id:
                raise RuntimeError(
                    "Antigravity ACP cannot recover a malformed tool call: the ACP session "
                    "id is unavailable, so same-session regeneration cannot be confirmed; "
                    "refusing to open a new session or replay the request."
                ) from exc
            budget[0] -= 1
            corrections += 1
            trace_event_fn(
                "retry_attempt",
                detail={"reason": "malformed_correction", "attempt": corrections},
            )
            correction_full_prompt = (
                f"{full_prompt_text}\n\nPrevious malformed model output (not executed):\n{response_text}"
                f"\n\n{_MALFORMED_TOOL_CALL_CORRECTION}"
            )
            if dropped_output_acc is not None:
                # strict_same_session regeneration: the malformed
                # envelope and the correction instruction stay in the
                # session that survives this request (round-2 review P2).
                dropped_output_acc[0] += (
                    estimate_tokens(response_text)
                    + estimate_tokens(reasoning or "")
                    + estimate_tokens(_MALFORMED_TOOL_CALL_CORRECTION)
                )
            correction_result: dict[str, Any] = {}
            active_logger.warning(
                "Antigravity ACP emitted malformed tool-call JSON%s; requesting in-session "
                "correction %d (request-wide malformed budget remaining %d).",
                f" for {exc.tool_name!r}" if exc.tool_name else "",
                corrections,
                budget[0],
            )
            response_text, reasoning = run_prompt_fn(
                _MALFORMED_TOOL_CALL_CORRECTION,
                timeout_seconds=remaining,
                model=model,
                affinity_key=affinity_key,
                resume_session_id=prior_session_id,
                full_prompt_text=correction_full_prompt,
                session_result=correction_result,
                image_blocks=(),
                replay_image_blocks=replay_image_blocks,
                thinking_level=thinking_level,
                thinking_level_source=thinking_level_source,
                strict_same_session=True,
                sent_anchor=sent_anchor,
            )
            # The ledger anchor lives in the request-wide sent_anchor
            # holder, not in these dicts, so this dict swap cannot lose
            # it (round-5 review P2 class, killed architecturally).
            current_session_result = correction_result
            continue
        if corrections:
            active_logger.info(
                "Antigravity ACP malformed tool-call recovery produced a valid extraction "
                "after %d in-session correction(s).",
                corrections,
            )
        else:
            active_logger.debug(
                "Antigravity ACP tool-call extraction succeeded on the first pass."
            )
        return tool_calls, cleaned_text, current_session_result, reasoning, corrections


def correct_duplicate_no_progress(
    *,
    request_messages: list[dict[str, Any]],
    tool_calls: list[Any],
    cleaned_text: str,
    active_tools: list[dict[str, Any]] | None,
    session_result: dict[str, Any],
    reasoning: str,
    context_fingerprint: str,
    remaining_malformed_budget: list[int],
    dropped_output_est: list[int],
    model: str | None,
    tool_choice: Any,
    affinity_key: str,
    replay_image_blocks: tuple[dict[str, str], ...],
    thinking_level: str | None,
    thinking_level_source: str,
    timeout_seconds: float,
    started: float,
    sent_anchor: list[str] | None,
    llm_backend_postprocessing: bool,
    format_messages_fn: Callable[..., str],
    run_prompt_fn: Callable[..., tuple[str, str]],
    extract_with_malformed_recovery_fn: Callable[..., tuple[list[Any], str, dict[str, Any], str, int]],
) -> tuple[list[Any], str, list[dict[str, Any]] | None, dict[str, Any], str, str]:
    """Re-prompt on a fresh session without the blocked tool when an unchanged call repeats."""
    # Duplicate no-progress tool-action checking is an
    # agent-interactive guard; llm_backend mode skips it by keeping
    # the signature empty (the block below never engages).
    duplicate_signature = (
        None
        if llm_backend_postprocessing
        else _latest_unchanged_tool_signature(request_messages)
    )
    if duplicate_signature is not None and _repeats_latest_unchanged_call(
        request_messages, tool_calls
    ):
        blocked_name, _ = duplicate_signature
        correction_tools = _without_openai_tool(active_tools, blocked_name)
        correction_choice = tool_choice if correction_tools else None
        correction_base = format_messages_fn(
            request_messages,
            model=model,
            tools=correction_tools,
            tool_choice=correction_choice,
        )
        for correction_index in range(_MAX_DUPLICATE_NO_PROGRESS_CORRECTIONS):
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                break
            # Every duplicate-correction attempt replays into a FRESH
            # session; the previous attempt's session (and any output
            # discarded inside it) is abandoned and must not be
            # charged to the survivor (round-3 review P2).
            dropped_output_est[0] = 0
            corrected_prompt = (
                f"{correction_base}\n\n{_DUPLICATE_NO_PROGRESS_CORRECTION} "
                f"Blocked tool: {blocked_name}. Correction attempt {correction_index + 1}."
            )
            correction_result: dict[str, Any] = {}
            response_text, reasoning = run_prompt_fn(
                corrected_prompt,
                timeout_seconds=remaining,
                model=model,
                affinity_key=affinity_key,
                resume_session_id="",
                full_prompt_text=corrected_prompt,
                session_result=correction_result,
                image_blocks=replay_image_blocks,
                replay_image_blocks=replay_image_blocks,
                thinking_level=thinking_level,
                thinking_level_source=thinking_level_source,
                sent_anchor=sent_anchor,
            )
            tool_calls, cleaned_text, correction_result, reasoning, _used = (
                extract_with_malformed_recovery_fn(
                    response_text,
                    correction_tools,
                    session_result=correction_result,
                    budget=remaining_malformed_budget,
                    model=model,
                    affinity_key=affinity_key,
                    full_prompt_text=corrected_prompt,
                    replay_image_blocks=replay_image_blocks,
                    thinking_level=thinking_level,
                    thinking_level_source=thinking_level_source,
                    timeout_seconds=timeout_seconds,
                    started=started,
                    reasoning=reasoning,
                    dropped_output_acc=dropped_output_est,
                    sent_anchor=sent_anchor,
                )
            )
            if not _repeats_latest_unchanged_call(request_messages, tool_calls):
                active_tools = correction_tools
                session_result = correction_result
                context_fingerprint = _context_fingerprint(
                    model, correction_tools, correction_choice
                )
                break
        if _repeats_latest_unchanged_call(request_messages, tool_calls):
            raise RuntimeError(
                f"Antigravity ACP repeated unchanged no-progress tool call {blocked_name!r} "
                f"after {_MAX_DUPLICATE_NO_PROGRESS_CORRECTIONS} correction attempts; refusing to execute it again."
            )
    return tool_calls, cleaned_text, active_tools, session_result, reasoning, context_fingerprint
