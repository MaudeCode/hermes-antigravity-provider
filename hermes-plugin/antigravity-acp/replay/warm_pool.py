"""Warm ACP subprocess pool for the replay engine.

The ACP protocol's intended topology is a persistent server: one
``initialize`` handshake followed by many ``session/new`` round-trips on
the same stdio connection (verified against the official 1.4.4 server:
three distinct sessionIds on one process, 0.55-1.48s each).  The
historical default spawned one short-lived child per session, paying a
full cold start of the official binary inside every TTFT — seconds on
warm Linux, 10s+ on a cold Windows ARM64 laptop.  A finished session's
process is parked here and reused by the next session with the same
launch identity until an idle TTL expires.  Parked processes are outside
``_active_processes`` so ``close()`` never kills them; ``atexit``, the
idle TTL, the per-key pool cap, and the process-wide pool cap bound their
lifetime instead.
"""

from __future__ import annotations

import atexit
import queue
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

from .. import cgroup_containment
from ..parked import plugin_config as _plugin_config
from ..parked.idle_reaper import IdleReaper
from ..process_teardown import (
    proc_dead_unreaped,
    terminate_contained_tree,
    terminate_process_tree,
)


def _warm_idle_ttl_seconds() -> float:
    return _plugin_config.resolve_float(
        "warm_ttl_seconds",
        "HERMES_ANTIGRAVITY_ACP_WARM_TTL_SECONDS",
        30.0,
        minimum=0.0,
    )


def _warm_pool_max_per_key() -> int:
    return _plugin_config.resolve_int(
        "warm_max_per_key",
        "HERMES_ANTIGRAVITY_ACP_WARM_MAX_PER_KEY",
        2,
        minimum=0,
    )


def _warm_pool_max_total() -> int:
    return _plugin_config.resolve_int(
        "warm_max_total",
        "HERMES_ANTIGRAVITY_ACP_WARM_MAX_TOTAL",
        6,
        minimum=0,
    )


_WARM_IDLE_TTL_SECONDS = _warm_idle_ttl_seconds()
_WARM_POOL_MAX_PER_KEY = _warm_pool_max_per_key()
_WARM_POOL_MAX_TOTAL = _warm_pool_max_total()
_INITIAL_WARM_IDLE_TTL_SECONDS = _WARM_IDLE_TTL_SECONDS
_INITIAL_WARM_POOL_MAX_PER_KEY = _WARM_POOL_MAX_PER_KEY
_INITIAL_WARM_POOL_MAX_TOTAL = _WARM_POOL_MAX_TOTAL


def _effective_warm_idle_ttl() -> float:
    if _WARM_IDLE_TTL_SECONDS != _INITIAL_WARM_IDLE_TTL_SECONDS:
        return max(0.0, float(_WARM_IDLE_TTL_SECONDS))
    return _warm_idle_ttl_seconds()


def _effective_warm_max_per_key() -> int:
    if _WARM_POOL_MAX_PER_KEY != _INITIAL_WARM_POOL_MAX_PER_KEY:
        return max(0, int(_WARM_POOL_MAX_PER_KEY))
    return _warm_pool_max_per_key()


def _effective_warm_max_total() -> int:
    if _WARM_POOL_MAX_TOTAL != _INITIAL_WARM_POOL_MAX_TOTAL:
        return max(0, int(_WARM_POOL_MAX_TOTAL))
    return _warm_pool_max_total()


_warm_pool_lock = threading.Lock()
# key: (command, args tuple, cwd, affinity key, model) -> list of parked entries.
# entry: {proc, inbox, stderr_tail, stderr_reader, next_id, idle_since, key}
_warm_pool: dict[tuple[str, tuple[str, ...], str, str, str], list[dict[str, Any]]] = {}
_warm_pool_atexit_armed = False


def _terminate_acp_tree(
    proc: subprocess.Popen[str], *, graceful_stdin: bool = False
) -> None:
    """Single teardown dispatch for every plugin-managed ACP child.

    A spawn whose cgroup containment was CONFIRMED at spawn time (issue #25)
    takes the cgroup ladder — the only ladder that reaches ``setsid``-escaped
    descendants; every other process keeps the legacy group/taskkill ladder
    unchanged.  A containment whose ownership proof is lost mid-teardown
    degrades to UNVERIFIED inside the ladder; it is never promoted.
    """
    containment = cgroup_containment.of(proc)
    if containment is not None:
        terminate_contained_tree(proc, containment, graceful_stdin=graceful_stdin)
    else:
        terminate_process_tree(proc, graceful_stdin=graceful_stdin)


def _terminate_parked(proc: subprocess.Popen[str]) -> None:
    # A parked process has no active writer, so the cooperative stdin-EOF
    # shutdown is safe here; the tree escalation guarantees a parked mux never
    # leaves its bound official-server child behind (issue #23 P1 review).
    _terminate_acp_tree(proc, graceful_stdin=True)


def _shutdown_warm_pool() -> None:
    with _warm_pool_lock:
        _warm_pool_reaper.cancel()
        pools = list(_warm_pool.values())
        _warm_pool.clear()
    for entries in pools:
        for entry in entries:
            _terminate_parked(entry["proc"])


def _entry_idle_ttl(
    parked: dict[str, Any], override_ttl: float | None, fallback_ttl: float
) -> float:
    stored = parked.get("idle_ttl")
    if stored is None:
        return fallback_ttl if override_ttl is None else override_ttl
    stored_ttl = max(0.0, float(stored))
    if override_ttl is None:
        return stored_ttl
    return min(stored_ttl, override_ttl)


def _earliest_warm_deadline_locked() -> float | None:
    fallback_ttl: float | None = None
    earliest: float | None = None
    for entries in _warm_pool.values():
        for parked in entries:
            stored = parked.get("idle_ttl")
            if stored is not None:
                entry_ttl = max(0.0, float(stored))
            else:
                if fallback_ttl is None:
                    fallback_ttl = _effective_warm_idle_ttl()
                entry_ttl = fallback_ttl
            deadline = parked["idle_since"] + entry_ttl
            if earliest is None or deadline < earliest:
                earliest = deadline
    return earliest


def _sweep_warm_pool_locked(
    now: float,
    victims: list[dict[str, Any]],
    *,
    idle_ttl: float | None = None,
    is_dead: Callable[[subprocess.Popen[str]], bool] = proc_dead_unreaped,
) -> None:
    """Evict dead and TTL-expired entries across all pool keys and remove empty buckets."""
    override_ttl = None if idle_ttl is None else max(0.0, float(idle_ttl))
    fallback_ttl = _effective_warm_idle_ttl() if override_ttl is None else override_ttl
    for pool_key, entries in list(_warm_pool.items()):
        kept: list[dict[str, Any]] = []
        for parked in entries:
            # Non-reaping liveness (issue #25): a dead leader must reach
            # terminate_process_tree UNREAPED so its owned group can
            # still be captured and swept.
            entry_ttl = _entry_idle_ttl(parked, override_ttl, fallback_ttl)
            if is_dead(parked["proc"]) or (now - parked["idle_since"] > entry_ttl):
                victims.append(parked)
            else:
                kept.append(parked)
        if kept:
            _warm_pool[pool_key] = kept
        else:
            _warm_pool.pop(pool_key, None)


def _reap_warm_pool() -> float | None:
    """Background reaper sweep: evict dead/expired entries and terminate outside the lock."""
    now = time.monotonic()
    victims: list[dict[str, Any]] = []
    with _warm_pool_lock:
        _sweep_warm_pool_locked(now, victims)
        next_deadline = _earliest_warm_deadline_locked()
    for victim in victims:
        _terminate_parked(victim["proc"])
    return next_deadline


_warm_pool_reaper = IdleReaper(_reap_warm_pool, name="acp-warm-pool-reaper")


def _drain_parked_inbox(inbox: queue.Queue) -> None:
    """Discard late lines from the previous session on this connection.

    A parked server may still emit trailing notifications/responses after a
    session ends; they must never reach the next session's request loop.
    Drain until the pipe is quiet for 200ms (bounded to 1s total).
    """
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        try:
            inbox.get(timeout=0.2)
        except queue.Empty:
            return


def warm_acquire(
    key: tuple[str, tuple[str, ...], str, str, str],
    *,
    read_par_pin: Callable[[], str | None],
    idle_ttl: float | None = None,
    is_dead: Callable[[subprocess.Popen[str]], bool] = proc_dead_unreaped,
    on_chosen: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any] | None:
    """Pop a live parked process with this launch identity, if any."""
    effective_ttl = (
        _effective_warm_idle_ttl() if idle_ttl is None else max(0.0, float(idle_ttl))
    )
    now = time.monotonic()
    chosen: dict[str, Any] | None = None
    victims: list[dict[str, Any]] = []
    current_pin: str | None = None
    with _warm_pool_lock:
        _sweep_warm_pool_locked(
            now, victims, idle_ttl=effective_ttl, is_dead=is_dead
        )
        kept: list[dict[str, Any]] = []
        for entry in _warm_pool.get(key, []):
            if chosen is None:
                if current_pin is None:
                    current_pin = read_par_pin() or ""
                if str(entry.get("par_pin") or "") == current_pin:
                    chosen = entry
                    continue
            kept.append(entry)
        if kept:
            _warm_pool[key] = kept
        else:
            _warm_pool.pop(key, None)
        next_deadline = _earliest_warm_deadline_locked()
        if next_deadline is None:
            _warm_pool_reaper.cancel()
        else:
            _warm_pool_reaper.arm_at(next_deadline)
    for victim in victims:
        _terminate_parked(victim["proc"])
    if chosen is None:
        return None
    if on_chosen is not None:
        on_chosen(chosen)
    _drain_parked_inbox(chosen["inbox"])
    return chosen


def warm_park(
    entry: dict[str, Any],
    *,
    release_process: Callable[[subprocess.Popen[str]], None] | None = None,
    on_before_park: Callable[[subprocess.Popen[str]], None] | None = None,
    idle_ttl: float | None = None,
    max_per_key: int | None = None,
    max_total: int | None = None,
) -> None:
    """Park a healthy child for reuse, enforcing idle TTL and pool caps."""
    global _warm_pool_atexit_armed
    if proc_dead_unreaped(entry["proc"]):
        # The child died between the last request and release; never
        # park a corpse.  Handed off UNREAPED (issue #25) so the
        # teardown can still capture group ownership and sweep.
        if release_process is not None:
            release_process(entry["proc"])
        else:
            _terminate_parked(entry["proc"])
        return
    now = time.monotonic()
    effective_ttl = (
        _effective_warm_idle_ttl() if idle_ttl is None else max(0.0, float(idle_ttl))
    )
    entry["idle_since"] = now
    entry["idle_ttl"] = effective_ttl
    if on_before_park is not None:
        on_before_park(entry["proc"])
    victims: list[dict[str, Any]] = []
    effective_max_per_key = (
        _effective_warm_max_per_key() if max_per_key is None else max_per_key
    )
    effective_max_total = (
        _effective_warm_max_total() if max_total is None else max_total
    )
    with _warm_pool_lock:
        _sweep_warm_pool_locked(now, victims, idle_ttl=effective_ttl)
        bucket = _warm_pool.setdefault(entry["key"], [])
        bucket.append(entry)
        while len(bucket) > effective_max_per_key:
            oldest_idx = min(
                range(len(bucket)), key=lambda i: bucket[i]["idle_since"]
            )
            victims.append(bucket.pop(oldest_idx))
        if not bucket:
            _warm_pool.pop(entry["key"], None)
        total_parked = sum(len(entries) for entries in _warm_pool.values())
        while total_parked > effective_max_total:
            oldest_key, oldest_idx, _ = min(
                (
                    (pool_key, idx, parked["idle_since"])
                    for pool_key, entries in _warm_pool.items()
                    for idx, parked in enumerate(entries)
                ),
                key=lambda item: item[2],
            )
            oldest_bucket = _warm_pool[oldest_key]
            victims.append(oldest_bucket.pop(oldest_idx))
            if not oldest_bucket:
                _warm_pool.pop(oldest_key, None)
            total_parked -= 1
        if _warm_pool and not _warm_pool_atexit_armed:
            atexit.register(_shutdown_warm_pool)
            _warm_pool_atexit_armed = True
        next_deadline = _earliest_warm_deadline_locked()
        if next_deadline is None:
            _warm_pool_reaper.cancel()
        else:
            _warm_pool_reaper.arm_at(next_deadline)
    for victim in victims:
        _terminate_parked(victim["proc"])
