"""Parked-MCP profile construction and registration (called by the plugin's ``__init__.py``).

Since plugin 0.9.0 the Parked-MCP engine owns the public default surface:
``antigravity-acp`` (with the historical aliases) is the default profile and
``antigravity-acp-mcp`` (alias ``agy-mcp``) remains registered unchanged for
existing opt-in configurations.  The Replay engine is a separate profile
(``antigravity-acp-replay``) registered by the parent package.  Registration is
an explicit call — importing this module has no side effects — so tests can
construct profiles without touching the global registry.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from . import plugin_config as _plugin_config
from .client import (
    _DISCOVERY_TTL_DEFAULT_SECONDS,  # noqa: F401 - re-exported for the profile's TTL contract tests
    _DISCOVERY_TTL_MAX_SECONDS,  # noqa: F401
    _capture_turn_env,
    _configured_command,
    _default_official_command,
    _discovery_ttl,
    _profile_raw_env,
    _turn_registry,
    cached_models,
    can_prewarm_standby,
    models_key,
    prewarm_standby,
    remember_models,
)


logger = logging.getLogger(__name__)
_FOREIGN_PROVIDER_COMMANDS = frozenset({
    "claude", "claude.cmd", "claude.exe",
    "codex", "codex.cmd", "codex.exe",
    "opencode", "opencode.cmd", "opencode.exe",
})


def _is_foreign_provider_command(command: Any, own_commands: set[str]) -> bool:
    """True when ``command`` belongs to another external-process provider (e.g. stale fallback ``acp_command``)."""
    if not isinstance(command, str):
        return False
    cmd = command.strip()
    if not cmd:
        return False
    own_norm = {c.strip() for c in own_commands if isinstance(c, str) and c.strip()}
    own_bases = {os.path.basename(c).lower() for c in own_norm}
    base = os.path.basename(cmd).lower()
    if cmd in own_norm or base in own_bases:
        return False
    if base in _FOREIGN_PROVIDER_COMMANDS:
        return True
    try:
        from providers import list_providers

        for profile in list_providers():
            pname = str(getattr(profile, "name", "") or "").strip().lower()
            if pname.startswith("antigravity") or pname.startswith("agy"):
                continue
            if getattr(profile, "auth_type", "") != "external_process":
                continue
            pc = str(getattr(profile, "process_command", "") or "").strip()
            if pc and (cmd == pc or base == os.path.basename(pc).lower()):
                return True
    except Exception:  # noqa: BLE001 - best-effort check; fail open to avoid breaking custom wrappers
        pass
    return False


def _collapse_effort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace each effort sibling group with one base-id row, at the position of its first sibling."""
    from .session import effort_groups

    groups = effort_groups([row["id"] for row in rows])
    base_of = {model_id: base for base, group in groups.items() for model_id in group}
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        base = base_of.get(row["id"])
        if base is None:
            out[row["id"]] = row
            continue
        collapsed = out.setdefault(base, {"id": base})
        level = row["id"].rpartition("-")[2]
        suffix = rf"(?:\s*\(\s*{level}\s*\)|[\s_-]+{level})\s*$"
        label, stripped = re.subn(suffix, "", row.get("label", ""), flags=re.IGNORECASE)
        if stripped and label and label != base:
            collapsed.setdefault("label", label)
    return list(out.values())


class AntigravityAcpMcpProfile(ProviderProfile):
    def create_client(self, **client_kwargs: Any) -> Any:
        from .client import AntigravityAcpMcpClient

        own_cmd = _configured_command() or self.process_command
        own_commands = {c for c in (_configured_command(), self.process_command, _default_official_command()) if c}
        if _is_foreign_provider_command(client_kwargs.get("acp_command"), own_commands):
            logger.warning(
                "antigravity-acp: ignoring foreign provider acp_command=%r; using %r",
                client_kwargs.get("acp_command"),
                own_cmd,
            )
            client_kwargs.pop("acp_command", None)
            client_kwargs.pop("acp_args", None)
        if _is_foreign_provider_command(client_kwargs.get("command"), own_commands):
            logger.warning(
                "antigravity-acp: ignoring foreign provider command=%r; using %r",
                client_kwargs.get("command"),
                own_cmd,
            )
            client_kwargs["command"] = own_cmd
            client_kwargs["args"] = list(self.process_args)
        if not client_kwargs.get("command"):
            client_kwargs["command"] = own_cmd
        if not client_kwargs.get("args"):
            client_kwargs["args"] = list(self.process_args)
        if not client_kwargs.get("base_url"):
            client_kwargs["base_url"] = self.base_url
        client = AntigravityAcpMcpClient(**client_kwargs)
        # HAP-13: warm the first turn's child while Hermes loads tools, skills, and memory.
        prewarm_standby(client._command, client._args, explicit=client._explicit)
        return client

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        """The bound account's live ``models.availableModels`` from one ``session/new`` — no inference.

        Mirrors the standalone antigravity-acp profile's contract: server rows only, ``None`` on any
        failure (the picker then shows ``fallback_models``, which is intentionally empty — an
        unverified model is never offered). A fresh cached listing answers without spawning the server;
        the cache is keyed by the resolved launcher, so repointing the launcher invalidates it. A standby
        warm-up or a turn of the same launch fills the same cache (HAP-15).
        With ``collapse_effort_models`` on, effort sibling ids are listed as one base-id row.
        """
        rows = self._server_model_rows()
        if rows and _plugin_config.collapse_effort_models():
            return _collapse_effort_rows(rows)
        return rows

    def _server_model_rows(self) -> list[dict[str, Any]] | None:
        try:
            raw_env = _profile_raw_env()
            launcher_command, launcher_args = _plugin_config.resolve_launch(
                self.process_command, self.process_args, source_env=raw_env
            )
            raw_env, owner_home, isolated_home, child_env = _capture_turn_env(
                command=launcher_command, args=launcher_args, raw_env=raw_env
            )
        except Exception:  # noqa: BLE001 - discovery must fail closed on broken profile policy
            return None
        cache_key = models_key(owner_home, isolated_home, launcher_command, launcher_args)
        cached = cached_models(cache_key, _discovery_ttl(raw_env))
        if cached is not None:
            return cached
        try:
            if can_prewarm_standby(launcher_command, launcher_args, raw_env):
                registry, _ = _turn_registry(
                    launcher_command, launcher_args, raw_env, discovery_env=(owner_home, isolated_home, child_env)
                )
                return registry.discover_models()

            from .acp_connection import AcpConnection

            with tempfile.TemporaryDirectory(prefix="hermes-acp-discover-") as discover_cwd:
                conn = AcpConnection(launcher_command, list(launcher_args), discover_cwd, base_env=child_env)
                try:
                    conn.start()
                    conn.initialize(timeout=60.0)
                    sess = conn.request("session/new", {"cwd": conn.cwd, "mcpServers": []}, timeout=90.0)
                    sid = str(sess.get("sessionId") or "") if isinstance(sess, dict) else ""
                    if sid:
                        conn.close_session(sid)  # ACP v1 courtesy before the process teardown
                finally:
                    conn.close()
        except Exception:  # noqa: BLE001 - discovery failure must fail closed, never fake a picker
            return None
        return remember_models(cache_key, sess) or None

    def fetch_models(self, *, api_key: str | None = None, base_url: str | None = None,
                     timeout: float = 8.0) -> list[str] | None:
        rows = self.discover_models()
        if not rows:
            return None
        return [str(row["id"]) for row in rows if row.get("id")] or None

    def build_api_kwargs_extras(self, *, reasoning_config: dict | None = None, **_: Any) -> tuple[dict, dict]:
        """Hermes' reasoning effort reaches the client as ``reasoning_effort`` (mapped to agy's thinking level)."""
        if not isinstance(reasoning_config, dict):
            return {}, {}
        effort = "none" if reasoning_config.get("enabled") is False else str(reasoning_config.get("effort") or "")
        return {}, ({"reasoning_effort": effort} if effort else {})


def register_parked_profiles(
    *,
    stored_process_command: str | None = None,
    stored_process_args: tuple[str, ...] = (),
) -> AntigravityAcpMcpProfile:
    """Register the single default ``antigravity-acp`` Parked-MCP profile.

    A default install creates exactly one provider profile.  The
    historical compatibility ids ``antigravity-acp-mcp``/``agy-mcp`` are plain
    aliases on this profile: they resolve for existing configs but are never
    created as separate providers and never appear in a picker.  Hermes core
    does not match config ``base_url`` against profile ``base_url``, and the
    ``acp://`` marker plays no routing role, so aliasing is resolution-safe.
    ``stored_process_command``/``stored_process_args`` carry the
    installer-preserved launch config so a host pinned by
    ``deploy_hermes_profiles.py`` keeps its launch target across the engine
    switch.  Returns the default profile for test introspection.
    """
    default = AntigravityAcpMcpProfile(
        name="antigravity-acp",
        aliases=(
            "antigravity-cli",
            "agy",
            "antigravity",
            "agy-acp",
            "antigravity-official-acp",
            # Compatibility ids (pre-0.9.0 Parked-MCP identity): aliases only,
            # never separately-created providers.
            "antigravity-acp-mcp",
            "agy-mcp",
        ),
        display_name="Antigravity ACP",
        description=(
            "Google Antigravity through Google's official ACP server; Hermes tools over a "
            "parked loopback MCP endpoint (default engine since 0.9.0)"
        ),
        api_mode="chat_completions",
        env_vars=(),
        base_url="acp://antigravity",
        auth_type="external_process",
        supports_vision=True,
        process_command=stored_process_command or _default_official_command(),
        process_args=tuple(stored_process_args),
        process_command_env_vars=(
            "HERMES_ANTIGRAVITY_ACP_MCP_COMMAND",
            "HERMES_ANTIGRAVITY_ACP_COMMAND",
        ),
        process_args_env_var="HERMES_ANTIGRAVITY_ACP_ARGS",
        fallback_models=(),
    )
    register_provider(default)
    return default
