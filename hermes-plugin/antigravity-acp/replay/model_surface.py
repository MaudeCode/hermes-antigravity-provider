"""ACP model surface and thinking-level resolution for the replay engine."""

from __future__ import annotations

import os
from typing import Any

from ..parked import plugin_config as _plugin_config

_THINKING_LEVEL_ENV = "HERMES_ANTIGRAVITY_ACP_THINKING_LEVEL"
_REASONING_EFFORT_TO_THINKING_LEVEL = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
    "ultra": "high",
}
# Values are mapped into the server's own option list; nothing here asserts
# which levels a given account exposes.  The eight Hermes reasoning-effort
# levels clamp monotonically onto the thinking levels the server exposes:
# efforts below the low floor (none/minimal) land on low, efforts above the
# high ceiling (xhigh/max/ultra) clamp onto high.
_VALID_THINKING_LEVELS = frozenset({"low", "medium", "high"})


def _mux_model_env_value(model: str | None) -> str:
    value = str(model or "").strip()
    if not value or value in ("antigravity-acp", "antigravity-acp-mcp"):
        return ""
    return value


def _enabled_id_list(entries: Any, key: str) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        value = str(entry.get(key) or "").strip()
        if (
            not value
            or value in seen
            or str((entry.get("_meta") or {}).get("copilotEnablement") or "").strip().lower()
            == "disabled"
        ):
            continue
        seen.add(value)
        result.append(value)
    return result


def _model_config_options(session: dict[str, Any]) -> list[dict[str, Any]]:
    """Every model-category ``configOptions`` group the server authored.

    Matched on the declared ``category``/``id`` only; the values inside each
    group come from the session itself and no model name is asserted here.
    This is a list rather than a single ``next(...)`` because a server is free
    to split its models across groups (a second model family is exactly the
    case that would otherwise disappear from the picker silently).
    """
    return [
        option
        for option in (session.get("configOptions") or [])
        if isinstance(option, dict) and "model" in (option.get("category"), option.get("id"))
    ]


def _model_config_option(session: dict[str, Any]) -> dict[str, Any] | None:
    options = _model_config_options(session)
    return options[0] if options else None


def _thinking_level_config_option(session: dict[str, Any]) -> dict[str, Any] | None:
    """The server-authored thinking-level select, or None when it has none.

    Matched on the declared ``category``/``id`` only; option values come from
    the session itself and are never assumed here.
    """
    return next(
        (
            option
            for option in (session.get("configOptions") or [])
            if isinstance(option, dict)
            and str(option.get("category") or "").strip().lower() == "thought_level"
            and str(option.get("id") or "").strip().lower() in {"", "thinking_level", "thought_level"}
        ),
        None,
    )


def _desired_thinking_level(reasoning_effort: object) -> tuple[str | None, str]:
    """``(level, source)`` from env override, else plugin UI setting, else the
    request's ``reasoning_effort`` mapped into thinking levels. ``(None, "")``
    when the caller expressed nothing — the server session default then stands."""
    override = os.environ.get(_THINKING_LEVEL_ENV, "").strip().lower()
    if override:
        return (override, "env") if override in _VALID_THINKING_LEVELS else (None, "env")
    cfg = _plugin_config.get_setting("thinking_level")
    if isinstance(cfg, str):
        cfg_norm = cfg.strip().lower()
        if cfg_norm and cfg_norm != "auto":
            if cfg_norm in _VALID_THINKING_LEVELS:
                return cfg_norm, "config"
            mapped = _REASONING_EFFORT_TO_THINKING_LEVEL.get(cfg_norm)
            if mapped:
                return mapped, "config"
    effort = str(reasoning_effort or "").strip().lower()
    if not effort:
        return None, ""
    if effort in _VALID_THINKING_LEVELS:
        return effort, "reasoning_effort"
    mapped = _REASONING_EFFORT_TO_THINKING_LEVEL.get(effort)
    return (mapped, "reasoning_effort") if mapped else (None, "")


def _thinking_level_selection(
    session: dict[str, Any], desired: str
) -> tuple[str, dict[str, str]] | None:
    """``session/set_config_option`` args for a desired level, or None.

    The desired value must be one the server actually authored for this
    session; an unoffered level is refused here and reported by the caller,
    never force-sent and never silently substituted.
    """
    option = _thinking_level_config_option(session)
    if option is None:
        return None
    offered = [
        str(entry.get("value") or "").strip()
        for entry in (option.get("options") or [])
        if isinstance(entry, dict)
    ]
    if desired not in offered:
        return None
    return (
        "session/set_config_option",
        {
            "sessionId": str(session.get("sessionId") or "").strip(),
            "configId": str(option.get("id") or "thinking_level"),
            "value": desired,
        },
    )


def _legacy_session_model_ids(session: dict[str, Any]) -> list[str]:
    return _enabled_id_list((session.get("models") or {}).get("availableModels"), "modelId")


def _session_model_ids(session: dict[str, Any]) -> list[str]:
    """Every model id this session offers, across both server surfaces.

    The official 1.4.x server authors two axes with different contents: a
    base-model ``configOptions`` group and the composite legacy
    ``models.availableModels`` rows, each tracking its own current id.  The
    offered set is the union of both, never one preferred over the other --
    preferring one surface hid the other's ids from resume-time validation and
    from ``list_models``.
    """
    ids: list[str] = []
    for option in _model_config_options(session):
        ids.extend(_enabled_id_list(option.get("options"), "value"))
    ids.extend(_legacy_session_model_ids(session))
    return list(dict.fromkeys(ids))


def _model_selection_request(
    session: dict[str, Any], requested_model: str
) -> tuple[str, dict[str, str]] | None:
    """The request that actually selects ``requested_model``, or ``None``.

    Two server-authored axes, two methods.  A value a ``configOptions`` model
    group offered is set through that group; an id the legacy
    ``models.availableModels`` surface offered is set through
    ``session/set_model``, which the official 1.4.x server accepts for exactly
    those ids.  Routing the legacy ids through the config group instead made
    them unselectable no-ops, so a picker could display rows that changed
    nothing.  An id neither surface authored is refused here, never force-sent
    and never silently substituted.  When the server authored no model surface
    at all there is nothing to check against, so the legacy method is
    attempted and the caller judges the server's answer.
    """
    session_id = str(session.get("sessionId") or "").strip()
    requested_model = str(requested_model or "").strip()
    if not session_id or not requested_model or requested_model == "antigravity-acp":
        return None
    config_options = _model_config_options(session)
    for option in config_options:
        if requested_model in _enabled_id_list(option.get("options"), "value"):
            return (
                "session/set_config_option",
                {
                    "sessionId": session_id,
                    "configId": str(option.get("id") or "model"),
                    "value": requested_model,
                },
            )
    available = _legacy_session_model_ids(session)
    if requested_model in available:
        return "session/set_model", {"sessionId": session_id, "modelId": requested_model}
    if available or config_options:
        return None
    return "session/set_model", {"sessionId": session_id, "modelId": requested_model}


def _session_current_model(session: dict[str, Any]) -> str:
    models = session.get("models")
    if isinstance(models, dict):
        current_model = str(models.get("currentModelId") or "").strip()
        if current_model:
            return current_model

    option = _model_config_option(session)
    if option:
        return str(option.get("currentValue") or "").strip()
    return ""
