"""PlanC component 9: the OpenAI-client facade Hermes calls (``chat.completions.create``, ``cancel()``, ``close()``)."""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import hashlib
import json
import logging
import os
import queue
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import native_agy_installer as _native_agy_installer
from . import plugin_config as _plugin_config
from ._hermes_seam import _conversation_affinity, _DualModeCompletionCreate, completion_to_stream_chunks
from ._upstream import (
    _acp_launch_is_mux,
    _build_subprocess_env,
    _resolve_isolated_home,
    build_hermes_subprocess_env,
    get_hermes_home,
    hermes_runtime_present,
)
from .acp_connection import AcpConnection
from .conversation import (
    MAX_SESSIONS_PER_CONN,
    NATIVE_AGY_MAX_SESSIONS_PER_CONN,
    Conversation,
    ConversationClosed,
    ProviderError,
    Registry,
    default_max_failovers,
    standby_target,
)
from .session import NATIVE_TOOLS
from .usage_store import parked_state_path

ACP_MARKER_BASE_URL = "acp://antigravity-mcp"
THINKING_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_THINKING_LEVEL"  # low|medium|high|xhigh; overrides reasoning_effort
MAX_FAILOVERS_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_FAILOVERS"  # issue #116; 0..2 (Conversation clamps), default 1
INITIALIZE_TIMEOUT_SECONDS = 60.0  # cold agy startup under host load can exceed 30s (matches discover_models)
INITIALIZE_TIMEOUT_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_INITIALIZE_TIMEOUT_SECONDS"
AUTO_INSTALL_NATIVE_AGY_ENV = "HERMES_ANTIGRAVITY_ACP_AUTO_INSTALL_NATIVE_AGY"
_EFFORT_TO_THINKING = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high",
                       "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh"}


logger = logging.getLogger(__name__)

DISCOVERY_TTL_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_DISCOVERY_TTL_SECONDS"
_DISCOVERY_TTL_DEFAULT_SECONDS = 600.0
_DISCOVERY_TTL_MAX_SECONDS = 86400.0
ModelsKey = tuple[str, str, tuple[str, tuple[str, ...]]]  # (owner home, isolated home, (command, launch args))
_models_cache: dict[ModelsKey, tuple[float, list[dict[str, Any]]]] = {}
_models_cache_lock = threading.Lock()


def _discovery_ttl(source_env: Mapping[str, str] | None = None) -> float:
    """Operator TTL override, read per call; garbage/negative/NaN fall back to the default, never crash."""
    return _plugin_config.resolve_float(
        "discovery_ttl_seconds",
        DISCOVERY_TTL_ENV,
        _DISCOVERY_TTL_DEFAULT_SECONDS,
        minimum=0.0,
        maximum_clamp=_DISCOVERY_TTL_MAX_SECONDS,
        source_env=source_env,
    )


def models_key(owner_home: str, isolated_home: str, command: str, args: Sequence[str]) -> ModelsKey:
    """Model-discovery cache key: the launch as resolved, before native ``agy`` profile flags are added."""
    return (owner_home, isolated_home, (command, tuple(args)))


def parse_available_models(sess: Any) -> list[dict[str, Any]]:
    """Picker rows from a ``session/new`` result's ``models.availableModels``; malformed entries are skipped."""
    models = sess.get("models") if isinstance(sess, Mapping) else None
    entries = models.get("availableModels") if isinstance(models, Mapping) else None
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("modelId")
        model_id = raw_id.strip() if isinstance(raw_id, str) else ""
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        row: dict[str, Any] = {"id": model_id}
        raw_name = entry.get("name")
        label = raw_name.strip() if isinstance(raw_name, str) else ""
        if label and label != model_id:
            row["label"] = label
        rows.append(row)
    return rows


def remember_models(key: ModelsKey, sess: Any) -> list[dict[str, Any]]:
    """Cache the rows a ``session/new`` under launch ``key`` returned (discovery, standby probe or turn)."""
    rows = parse_available_models(sess)
    if rows:
        with _models_cache_lock:
            _models_cache[key] = (time.monotonic(), list(rows))
    return rows


def cached_models(key: ModelsKey, ttl: float) -> list[dict[str, Any]] | None:
    """Rows cached for ``key`` less than ``ttl`` seconds ago, else ``None``."""
    with _models_cache_lock:
        hit = _models_cache.get(key)
    if hit is None or time.monotonic() - hit[0] >= ttl:
        return None
    return list(hit[1])


def max_failovers() -> int:
    """Bounded in-turn mux-lane failovers per turn (issue #116); default 1."""
    return default_max_failovers()


def thinking_level(reasoning_effort: Any, source_env: Mapping[str, str] | None = None) -> str | None:
    """agy thinking level for Hermes' effort; None keeps the model id's own level."""
    env_view = source_env if source_env is not None else os.environ
    override = str(env_view.get(THINKING_ENV, "") or "").strip().lower()
    if override:
        return _EFFORT_TO_THINKING.get(override)
    cfg = _plugin_config.get_setting("thinking_level")
    if isinstance(cfg, str):
        cfg_norm = cfg.strip().lower()
        if cfg_norm and cfg_norm != "auto":
            mapped = _EFFORT_TO_THINKING.get(cfg_norm)
            if mapped is not None:
                return mapped
    return _EFFORT_TO_THINKING.get(str(reasoning_effort or "").strip().lower())


def _default_official_command() -> str:
    """Resolve the user-scoped official launcher without assuming a fixed home."""
    launcher_name = (
        "antigravity-acp-official.cmd" if os.name == "nt" else "antigravity-acp-official"
    )
    launcher = Path.home() / ".local" / "bin" / launcher_name
    if launcher.is_file():
        return str(launcher)
    return shutil.which(launcher_name) or launcher_name


def _configured_command(source_env: Mapping[str, str] | None = None) -> str:
    return _plugin_config.configured_command(source_env)


def _default_command(source_env: Mapping[str, str] | None = None) -> tuple[str, list[str]]:
    """Launch target without a constructor override (env > config.yaml > default launcher)."""
    return _plugin_config.resolve_launch(_default_official_command(), source_env=source_env)


_native_agy_install_failed = False  # a failed auto-install with the pinned launcher to fall back on is not retried


def _auto_install_native_agy(source_env: Mapping[str, str]) -> bool:
    """HAP-11 opt-out; an unconfigured test run (no manifest override) never reaches Google's manifest."""
    if os.environ.get("PYTEST_CURRENT_TEST") and not (
        source_env.get(_native_agy_installer.MANIFEST_URL_ENV) or os.environ.get(_native_agy_installer.MANIFEST_URL_ENV)
    ):
        return False
    return _plugin_config.resolve_bool_flag(
        "auto_install_native_agy", AUTO_INSTALL_NATIVE_AGY_ENV, default=True, source_env=source_env
    )


def _installs_native_agy(resolved_command: str, source_env: Mapping[str, str]) -> bool:
    """True when a turn launching *resolved_command* first installs native ``agy`` (HAP-11)."""
    if not _plugin_config.native_agy_missing(resolved_command, source_env) or not _auto_install_native_agy(source_env):
        return False
    return not (_native_agy_install_failed and _plugin_config.launcher_installed(resolved_command))


def _resolve_launch_installing_agy(
    command: str, args: Sequence[str], *, explicit: bool, source_env: Mapping[str, str]
) -> tuple[str, list[str]]:
    """``resolve_launch``, first installing native ``agy`` (HAP-11) when the default launch wants it but it is
    missing.  A failed install falls back to the pinned launcher when that is installed; otherwise the turn fails."""
    global _native_agy_install_failed
    resolved = _plugin_config.resolve_launch(command, args, explicit=explicit, source_env=source_env)
    if not _installs_native_agy(resolved[0], source_env):
        return resolved
    fallback = _plugin_config.launcher_installed(resolved[0])
    try:
        _native_agy_installer.ensure_native_agy_installed(get_hermes_home(), source_env=source_env)
    except Exception as exc:  # noqa: BLE001 - any install failure falls back or fails the turn
        if not fallback:
            raise ProviderError(f"could not install the native agy CLI and {resolved[0]} is not installed: {exc}") from exc
        _native_agy_install_failed = True
        logger.warning("could not install the native agy CLI (%s); launching %s instead", exc, resolved[0])
        return resolved
    return _plugin_config.resolve_launch(command, args, explicit=explicit, source_env=source_env)


NATIVE_AGY_AGENT = "hermes-parked"
NATIVE_AGY_APP_DATA = "antigravity-cli"  # agy's default relative --app-data-dir, resolved under --gemini-dir
NATIVE_AGY_LOGIN_FILE = "antigravity-oauth-token"


def _link_native_agy_app_data(profile: Path, app_data_home: Path) -> None:
    """HAP-14: point the profile's ``antigravity-cli`` at the turn home's, where ``agy login`` stores its token."""
    source = app_data_home / ".gemini" / NATIVE_AGY_APP_DATA
    link = profile / NATIVE_AGY_APP_DATA
    try:
        source.mkdir(mode=0o700, parents=True, exist_ok=True)
        if link.is_symlink():
            if link.resolve() == source.resolve():
                return
            link.unlink()
        elif link.is_dir():
            if (link / NATIVE_AGY_LOGIN_FILE).exists():
                return  # someone logged into the profile directly: never delete those credentials
            shutil.rmtree(link)
        os.symlink(source, link, target_is_directory=True)
    except OSError as exc:
        logger.warning("could not link %s to the agy login store %s (%s); agy may ask to log in", link, source, exc)


def ensure_native_agy_parked_profile(
    hermes_home: str | os.PathLike[str], *, app_data_home: str | os.PathLike[str] | None = None
) -> Path:
    """Write (only when missing or stale) the private ``--gemini-dir`` whose agent disables every native tool.

    HAP-9: native ``agy acp`` 1.5.26 ignores ``_meta.antigravity.disabledTools`` and, by default, loads
    ``~/.gemini`` skills that call native tools on turn 1; this agent profile is what it does honour.
    With *app_data_home*, the profile is that home's own and shares its ``agy`` login (HAP-14): live
    registries for different homes never share one ``--gemini-dir``, so none can read another's token.
    """
    base = profile = Path(hermes_home) / "cache" / "agy-parked-profile"
    if app_data_home is not None:
        profile = base / hashlib.sha256(os.fsencode(os.path.abspath(app_data_home))).hexdigest()[:16]
    agents = profile / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    for directory in {base, profile, agents}:
        directory.chmod(0o700)
    if app_data_home is not None:
        _link_native_agy_app_data(profile, Path(app_data_home))
    agent = agents / f"{NATIVE_AGY_AGENT}.md"
    text = "".join([
        f"---\nname: {NATIVE_AGY_AGENT}\ndescription: Hermes Parked-MCP agent (native tools disabled)\n",
        "tools: []\ndisabledTools:\n", *(f"  - {tool}\n" for tool in NATIVE_TOOLS), "---\n",
    ])
    try:
        current = agent.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        current = None
    if current == text:
        agent.chmod(0o600)
        return profile
    fd, tmp = tempfile.mkstemp(prefix=f".{NATIVE_AGY_AGENT}-", suffix=".md", dir=agents)  # created 0o600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, agent)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return profile


def _has_flag(args: Sequence[str], name: str) -> bool:
    return any(arg.lstrip("-").split("=", 1)[0] == name for arg in args if arg.startswith("-"))


def _with_native_agy_profile(
    command: str, args: Sequence[str], hermes_home: Path, *, isolated_home: str, child_env: Mapping[str, str]
) -> list[str]:
    """Append the isolation flags native ``agy acp`` is missing; flags the operator set win."""
    if not _plugin_config.launches_native_agy_acp(command, args):
        return list(args)
    added: list[str] = []
    if not _has_flag(args, "include-default-customizations"):
        added.append("--include-default-customizations=false")
    if not _has_flag(args, "gemini-dir"):
        turn_home = isolated_home or child_env.get("HOME") or str(Path.home())
        added += ["--gemini-dir", str(ensure_native_agy_parked_profile(hermes_home, app_data_home=turn_home))]
    if not _has_flag(args, "agent"):
        added += ["--agent", NATIVE_AGY_AGENT]
    return [*args, *added]


def _profile_raw_env() -> dict[str, str]:
    """Profile-scoped raw env: Hermes' policy result, else the process env."""
    hermes_env = build_hermes_subprocess_env()
    return hermes_env if hermes_env is not None else dict(os.environ)


def _capture_turn_env(
    command: str = "",
    args: Sequence[str] = (),
    raw_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], str, str, dict[str, str]]:
    """Capture profile-scoped raw env, owner home, isolated home, and filtered child env
    on the active turn thread before handing off to any opener thread.

    *command*/*args* name the eventual launch target so the isolated-home policy
    (issue #182) can bypass isolation for mux entry points; *raw_env* accepts the
    caller's already-resolved profile env to avoid a second policy call.
    """
    resolved_raw = dict(raw_env) if raw_env is not None else _profile_raw_env()
    owner_home = str(get_hermes_home().resolve()) if hermes_runtime_present() else ""
    launch_is_mux = _acp_launch_is_mux(command, args) if command else False
    isolated_home = _resolve_isolated_home(resolved_raw, launch_is_mux=launch_is_mux) or ""
    child_env = _build_subprocess_env(raw_env=resolved_raw, launch_is_mux=launch_is_mux)
    return resolved_raw, owner_home, isolated_home, child_env


def _mux_model_env_value(model: str | None) -> str:
    value = str(model or "").strip()
    if not value or value in ("antigravity-acp", "antigravity-acp-mcp"):
        return ""
    return value


def _spawn_factory(
    command: str,
    args: list[str],
    *,
    env_state: dict[str, dict[str, str] | None] | None = None,
    env_lock: threading.Lock | None = None,
    base_env: Mapping[str, str] | None = None,
    source_env: Mapping[str, str] | None = None,
):
    state = env_state if env_state is not None else {
        "base_env": dict(base_env) if base_env is not None else None,
        "source_env": dict(source_env) if source_env is not None else None,
    }
    lock = env_lock or threading.Lock()

    def spawn(key: str, cwd: str, model: str | None = None) -> AcpConnection:
        with lock:
            cur_base = dict(state["base_env"]) if state.get("base_env") is not None else None
            cur_source = dict(state["source_env"]) if state.get("source_env") is not None else None
        mux_env: dict[str, str] = {}
        if key:
            mux_env["ACP_MUX_AFFINITY"] = key
        norm_model = _mux_model_env_value(model)
        if norm_model:
            mux_env["ACP_MUX_MODEL"] = norm_model
        conn_kwargs: dict[str, Any] = {"mux_env": mux_env or None}
        if cur_base is not None:
            conn_kwargs["base_env"] = cur_base
        conn = AcpConnection(command, args, cwd, **conn_kwargs)
        try:
            conn.start()
            conn.initialize(
                timeout=_plugin_config.resolve_float(
                    "initialize_timeout_seconds",
                    INITIALIZE_TIMEOUT_ENV,
                    INITIALIZE_TIMEOUT_SECONDS,
                    minimum=1.0,
                    source_env=cur_source,
                )
            )
        except BaseException:
            conn.close()  # never leak a child whose handshake failed
            raise
        return conn
    return spawn


_registries: dict[tuple[str, str, str, tuple[str, ...]], Registry] = {}
_registry_env_states: dict[tuple[str, str, str, tuple[str, ...]], tuple[dict[str, dict[str, str] | None], threading.Lock]] = {}
_registries_lock = threading.Lock()


def _registry(
    command: str,
    args: list[str],
    *,
    owner_home: str | None = None,
    isolated_home: str | None = None,
    base_env: Mapping[str, str] | None = None,
    source_env: Mapping[str, str] | None = None,
    discovery_key: ModelsKey | None = None,
    prewarm_on_create: bool = True,
) -> Registry:
    resolved_owner = (
        owner_home
        if owner_home is not None
        else (str(get_hermes_home().resolve()) if hermes_runtime_present() else "")
    )
    resolved_iso = (
        isolated_home
        if isolated_home is not None
        else (
            _resolve_isolated_home(
                source_env, launch_is_mux=_acp_launch_is_mux(command, args)
            )
            or ""
        )
    )
    key = (resolved_owner, resolved_iso, command, tuple(args))
    resume_store = parked_state_path(owner_home=resolved_owner, source_env=source_env)
    resume_scope = hashlib.sha256(
        f"{resolved_iso}\0{command}\0{json.dumps(list(args))}".encode("utf-8")
    ).hexdigest()[:32]
    with _registries_lock:
        reg = _registries.get(key)
        if reg is None:
            env_state: dict[str, dict[str, str] | None] = {
                "base_env": dict(base_env) if base_env is not None else None,
                "source_env": dict(source_env) if source_env is not None else None,
            }
            env_lock = threading.Lock()
            _registry_env_states[key] = (env_state, env_lock)
            mux = _acp_launch_is_mux(command, args)
            native = not mux and _plugin_config.launches_native_agy_acp(command, args)
            cache_key = discovery_key or models_key(resolved_owner, resolved_iso, command, args)
            reg = _registries[key] = Registry(
                _spawn_factory(command, args, env_state=env_state, env_lock=env_lock),
                env_source=source_env,
                resume_store_path=resume_store,
                resume_scope=resume_scope,
                prewarm_enabled=not mux,
                prewarm_on_create=prewarm_on_create,
                # HAP-15: native agy boots its backend on the first session/new and leaks no per-session child.
                prewarm_session_probe=native,
                default_max_sessions=NATIVE_AGY_MAX_SESSIONS_PER_CONN if native else MAX_SESSIONS_PER_CONN,
                on_models_discovered=lambda sess: remember_models(cache_key, sess),
            )
        else:
            pair = _registry_env_states.get(key)
            if pair is not None:
                env_state, env_lock = pair
                with env_lock:
                    if base_env is not None:
                        env_state["base_env"] = dict(base_env)
                    if source_env is not None:
                        env_state["source_env"] = dict(source_env)
            if source_env is not None:
                with reg._lock:
                    reg._env_source = dict(source_env)
        return reg


def _turn_registry(
    command: str, args: Sequence[str], raw_env: dict[str, str], *,
    discovery_env: tuple[str, str, dict[str, str]] | None = None,
) -> tuple[Registry, dict[str, str]]:
    """The registry a turn of the resolved launch opens, and the turn's profile env.

    Discovery supplies the first standby itself, under the same key a turn looks up.
    """
    if discovery_env is None:
        raw_env, owner_home, isolated_home, child_env = _capture_turn_env(command=command, args=args, raw_env=raw_env)
    else:
        owner_home, isolated_home, child_env = discovery_env
    discovery_key = models_key(owner_home, isolated_home, command, args)  # what discover_models() looks up
    # The registry key and resume scope include these effective args.
    args = _with_native_agy_profile(
        command, args, Path(owner_home) if owner_home else get_hermes_home(),
        isolated_home=isolated_home, child_env=child_env,
    )
    registry = _registry(
        command, args, owner_home=owner_home, isolated_home=isolated_home, base_env=child_env, source_env=raw_env,
        discovery_key=discovery_key, prewarm_on_create=discovery_env is None,
    )
    return registry, raw_env


def can_prewarm_standby(command: str, args: Sequence[str], env: Mapping[str, str]) -> bool:
    """Whether this resolved launcher can supply a standby for the next turn."""
    return (
        not _acp_launch_is_mux(command, args)
        and _plugin_config.launcher_installed(command)
        and not _installs_native_agy(command, env)
        and standby_target(env) > 0
    )


def prewarm_standby(
    command: str, args: Sequence[str], *, explicit: bool = False, raw_env: Mapping[str, str] | None = None
) -> None:
    """HAP-13: start warming the standby child the first turn of this launch adopts, without blocking.

    No registry, child, or native ``agy`` install (HAP-11) when pre-warming cannot apply: a mux launch,
    a launcher that is not installed (or that the first turn replaces by installing ``agy``), or a zero
    standby target. Never raises.
    """
    try:
        env = dict(raw_env) if raw_env is not None else _profile_raw_env()
        command, launch_args = _plugin_config.resolve_launch(command, args, explicit=explicit, source_env=env)
        if can_prewarm_standby(command, launch_args, env):
            _turn_registry(command, launch_args, env)[0].schedule_prewarm()
    except Exception as exc:  # noqa: BLE001 - pre-warming is best effort; the first turn spawns cold
        logger.warning("acp-mcp: standby pre-warm skipped: %s: %s", type(exc).__name__, exc)


@atexit.register
def _shutdown_all() -> None:
    with _registries_lock:
        regs = list(_registries.values())
    for reg in regs:
        reg.close_all()


def _completion(result: dict, model: str) -> SimpleNamespace:
    tool_calls = [
        SimpleNamespace(id=c.id, type="function",
                        function=SimpleNamespace(name=c.name, arguments=json.dumps(c.arguments, ensure_ascii=False)))
        for c in result["tool_calls"]
    ] or None
    message = SimpleNamespace(content=result["text"], tool_calls=tool_calls,
                              reasoning=result["reasoning"] or None, reasoning_content=result["reasoning"] or None,
                              reasoning_details=None)
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=result["finish_reason"])],
        # Adapter-local CJK-aware token estimate built by the shared contract
        # (parked/usage_contract.py rule 1). Server-reported readings — the
        # prompt-result consumption sum and usage_update frames (#102) — never
        # enter this channel; Core's occupancy anchor and accounting consume
        # only this adapter's own text estimate (docs/acp-usage-telemetry.md).
        usage=result.get("usage"), model=model)
    # One honest observation channel (never billing): the latest usage_update frame readings, explicitly
    # labelled semantically-unverified per docs/acp-usage-telemetry.md — NOT a verified occupancy claim.
    obs = result.get("usage_observation")
    completion.antigravity_usage_observations = obs
    return completion


def _delta_chunk(model: str, kind: str, text: str) -> SimpleNamespace:
    reasoning = text if kind == "reasoning" else None
    delta = SimpleNamespace(role="assistant", content=None if reasoning else text, tool_calls=None,
                            reasoning_content=reasoning, reasoning=reasoning, reasoning_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)], model=model,
                           usage=None)


def _unsent(full: str | None, sent: str) -> str | None:
    """The part of ``full`` the live deltas did not already carry (a nudge re-ask streams its reasoning twice)."""
    if not full or sent.endswith(full):
        return None
    return full[len(sent):] if full.startswith(sent) else full


_END = object()


class LiveStreamChunks:
    """HAP-3: ``stream=True`` result that yields chunks while the ACP step runs.

    The turn runs on a worker thread from construction: text/reasoning deltas stream as they arrive, then
    the terminal chunk (tool calls, finish_reason, anything not yet streamed) and the usage chunk. Sync
    (``for``) and async (``async for``) iteration share one consumption cursor; indexing drains the turn.
    Leaving iteration early (or ``close()``) interrupts the step. Response-level attributes such as
    ``antigravity_usage_observations`` are set once the turn completes.
    """

    def __init__(self, turn: Callable[[Callable[[str, str], None]], SimpleNamespace], model: str,
                 interrupt: Callable[[], None]) -> None:
        self._model = model
        self._interrupt = interrupt
        self._queue: queue.Queue[Any] = queue.Queue()
        self._chunks: list[SimpleNamespace] = []
        self._ended = False
        self._finished = threading.Event()
        self.antigravity_usage_observations: Any = None
        ctx = contextvars.copy_context()  # the turn reads Hermes session identity from contextvars
        self._thread = threading.Thread(target=ctx.run, args=(self._work, turn), name="acp-stream", daemon=True)
        self._thread.start()

    def _work(self, turn: Callable[[Callable[[str, str], None]], SimpleNamespace]) -> None:
        sent = {"text": "", "reasoning": ""}

        def on_delta(kind: str, text: str) -> None:
            sent[kind] += text
            self._queue.put(_delta_chunk(self._model, kind, text))

        try:
            chunks = completion_to_stream_chunks(turn(on_delta))
            delta = chunks[0].choices[0].delta
            delta.content = _unsent(delta.content, sent["text"])
            delta.reasoning_content = delta.reasoning = _unsent(delta.reasoning_content, sent["reasoning"])
            for key, value in vars(chunks).items():
                setattr(self, key, value)
            for chunk in chunks:
                self._queue.put(chunk)
            self._queue.put(_END)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the consuming thread
            self._queue.put(exc)
        finally:
            self._finished.set()

    def _pull(self) -> bool:
        """Append the next chunk to ``_chunks``; False once the turn ended. Re-raises the turn's error."""
        if self._ended:
            return False
        item = self._queue.get()
        if item is _END or isinstance(item, BaseException):
            self._ended = True
            if item is _END:
                return False
            raise item
        self._chunks.append(item)
        return True

    def close(self) -> None:
        if not self._finished.is_set():
            self._interrupt()

    def __iter__(self):
        i = 0
        try:
            while i < len(self._chunks) or self._pull():
                yield self._chunks[i]
                i += 1
        finally:
            self.close()

    async def _aiter(self):
        i = 0
        try:
            while i < len(self._chunks) or await asyncio.to_thread(self._pull):
                yield self._chunks[i]
                i += 1
        finally:
            self.close()

    def __aiter__(self):
        return self._aiter()

    def __getitem__(self, index: int) -> SimpleNamespace:
        while self._pull():
            pass
        return self._chunks[index]

    def __len__(self) -> int:
        while self._pull():
            pass
        return len(self._chunks)

    def __bool__(self) -> bool:  # never drain the turn just to test truthiness
        return True


class AntigravityAcpMcpClient:
    """OpenAI-client-compatible facade: one ACP prompt per Hermes user turn, tools over a parked MCP endpoint."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None,
                 command: str | None = None, args: list[str] | None = None,
                 acp_command: str | None = None, acp_args: list[str] | None = None, **_: Any) -> None:
        self.api_key = api_key or "antigravity-acp-mcp"
        self.base_url = base_url or ACP_MARKER_BASE_URL
        self._explicit = bool(acp_command)
        if acp_command or command:
            self._command = acp_command or command or ""
            selected = acp_args if acp_args is not None else args
            self._args = list(selected) if selected else []
        else:
            self._command, self._args = _default_command()
        self._inflight: tuple[Conversation, threading.Event] | None = None
        self._inflight_lock = threading.Lock()
        self.is_closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_DualModeCompletionCreate(self)))

    def _create_chat_completion(self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
                                tools: list[dict[str, Any]] | None = None, stream: bool = False,
                                reasoning_effort: Any = None, **_: Any) -> Any:
        messages = list(messages or [])
        raw_env = _profile_raw_env()
        command, args = _resolve_launch_installing_agy(
            self._command, self._args, explicit=self._explicit, source_env=raw_env
        )
        registry, raw_env = _turn_registry(command, args, raw_env)
        key = _conversation_affinity(messages, os.getcwd())
        thinking = thinking_level(reasoning_effort, raw_env)
        conv = registry.get(key)
        token = threading.Event()  # request-scoped cancel token
        with self._inflight_lock:
            self._inflight = (conv, token)

        def turn(on_delta: Callable[[str, str], None] | None = None) -> SimpleNamespace:
            nonlocal conv
            for attempt in range(2):
                if attempt:
                    conv = registry.get(key)
                    with self._inflight_lock:
                        self._inflight = (conv, token)
                try:
                    result = conv.run(messages, tools, model, token, thinking, on_delta=on_delta)
                    if result.get("guest"):
                        guest = registry.guest()
                        with self._inflight_lock:
                            self._inflight = (guest, token)
                        try:
                            result = guest.run(messages, tools, model, token, thinking, on_delta=on_delta)
                        finally:
                            guest.close()
                    break
                except ConversationClosed:
                    if attempt == 0 and getattr(conv, "_reaped_idle", False) and not token.is_set():
                        continue
                    raise
                finally:
                    with self._inflight_lock:
                        self._inflight = None
                    if conv.stateless:
                        conv.close()
            return _completion(result, model or "antigravity-acp-mcp")

        if not stream:
            return turn()
        return LiveStreamChunks(turn, model or "antigravity-acp-mcp", lambda: self._interrupt(token))

    def _interrupt(self, token: threading.Event) -> None:
        """A live stream was left early: end its step (non-terminal, unlike ``cancel``; the child stays warm)."""
        token.set()
        with self._inflight_lock:
            inflight = self._inflight
        if inflight is not None and inflight[1] is token:
            inflight[0].wake()

    def cancel(self) -> None:
        """Hermes interrupt path (``client_lifecycle._abort_request_slot_client`` prefers ``cancel``)."""
        with self._inflight_lock:
            inflight = self._inflight
        if inflight is not None:
            conv, token = inflight
            conv.cancel(token)

    def close(self) -> None:
        """Lifecycle only: conversations are process-global and stay warm."""
        self.is_closed = True
