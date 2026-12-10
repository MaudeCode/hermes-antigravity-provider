"""Stdlib-only background idle reaper shared by Replay warm pool and Parked Registry.

Lives inside ``parked/`` (alongside ``plugin_config.py``, ``usage_contract.py``,
and ``usage_store.py``) so both Parked-MCP modules (when mounted standalone as
``antigravity_acp_mcp`` in tests) and top-level Replay modules share one
single-owner implementation with zero third-party dependencies.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

# Small positive cushion past the exact TTL boundary so timer wake-ups land
# strictly after ``idle_since + ttl`` (avoiding an extra wake on strict ``>``
# expiry checks or minor OS timer jitter).
_WAKE_EPSILON_SECONDS = 0.002


class IdleReaper:
    """Lazy daemon-timer scheduler for proactive idle-child reaping.

    Allocates a daemon ``threading.Timer`` only when armed with an upcoming
    monotonic deadline.  ``sweep`` runs *outside* the reaper's internal lock
    and returns the earliest remaining monotonic deadline (or ``None`` when
    nothing idle remains, in which case no timer is re-armed).  ``cancel()``
    stops any pending timer cleanly so no idle thread lingers when a pool or
    registry empties or shuts down.
    """

    def __init__(
        self,
        sweep: Callable[[], float | None],
        *,
        name: str = "acp-idle-reaper",
    ) -> None:
        self._sweep = sweep
        self._name = name
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._deadline: float | None = None
        self._cancel_gen = 0

    @property
    def is_armed(self) -> bool:
        with self._lock:
            return self._timer is not None

    def arm_at(self, deadline: float) -> None:
        """Ensure a daemon timer is armed to fire at or before *deadline* (monotonic)."""
        target = float(deadline)
        if not math.isfinite(target):
            return
        with self._lock:
            old = self._arm_locked(target)
        if old is not None:
            old.cancel()

    def cancel(self) -> None:
        """Cancel any pending timer and prevent an in-flight sweep from re-arming stale state."""
        with self._lock:
            self._cancel_gen += 1
            old = self._timer
            self._timer = None
            self._deadline = None
        if old is not None:
            old.cancel()

    def _arm_locked(self, target: float) -> threading.Timer | None:
        if (
            self._timer is not None
            and self._deadline is not None
            and self._deadline <= target
        ):
            return None
        old = self._timer
        self._start_timer_locked(target)
        return old

    def _start_timer_locked(self, target: float) -> None:
        delay = max(0.0, target - time.monotonic()) + _WAKE_EPSILON_SECONDS

        def _run() -> None:
            self._fire(timer)

        timer = threading.Timer(delay, _run)
        timer.daemon = True
        timer.name = self._name
        self._timer = timer
        self._deadline = target
        try:
            timer.start()
        except RuntimeError:
            # Interpreter shutdown refuses new threads; leave disarmed cleanly.
            self._timer = None
            self._deadline = None

    def _fire(self, timer_ref: threading.Timer) -> None:
        with self._lock:
            if self._timer is not timer_ref:
                return
            self._timer = None
            self._deadline = None
            cancel_gen = self._cancel_gen
        try:
            next_deadline = self._sweep()
        except Exception:  # noqa: BLE001 - background daemon must not die unhandled
            logger.debug("%s: sweep failed", self._name, exc_info=True)
            return
        if next_deadline is None:
            return
        target = float(next_deadline)
        if not math.isfinite(target):
            return
        with self._lock:
            if self._cancel_gen != cancel_gen:
                return
            old = self._arm_locked(target)
        if old is not None:
            old.cancel()
