"""Suite-wide test hygiene for the isolated-home default (issue #182).

Since issue #182 a non-mux launch with ``HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME``
unset creates and applies the default isolated home. Without this pin every
test that builds a child environment would create/apply
``${XDG_STATE_HOME:-~/.local/state}/hermes-antigravity-acp/isolated-home`` in
the runner's real home, and pre-#182 HOME/GEMINI_HOME assertions would flip.

The autouse opt-out keeps the historical (non-isolated) child environment as
the suite default. Tests that exercise the default policy explicitly remove
or override this value (see ``tests/test_issue182_isolated_home_policy.py``);
the ``XDG_STATE_HOME`` pin is a second hermeticity net for env builds that
read a caller-supplied raw env without the key.

The default launcher falls back to Google's native ``agy`` CLI when one is
installed (``~/.local/bin`` or ``PATH``), so the runner's own ``agy`` is hidden
too: tests that want one place a fake under their own ``HOME``.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_home_suite_opt_out(monkeypatch, tmp_path):
    """Opt every test out of the default isolated home unless it opts back in."""
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME", "0")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    path = os.environ.get("PATH", "").split(os.pathsep)
    monkeypatch.setenv("PATH", os.pathsep.join(d for d in path if not (Path(d) / "agy").is_file()))


@pytest.fixture(autouse=True)
def _teardown_plugin_idle_pools(monkeypatch):
    """Drain module-level warm pools, parked registries and model caches before monkeypatch unloads them.

    Depends on ``monkeypatch`` so pytest runs this teardown *before* monkeypatch
    pops dynamically loaded plugin modules from ``sys.modules``, preventing
    background idle-reaper timers from firing into a later test in the worker.
    """
    _ = monkeypatch
    yield
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        shutdown_warm = getattr(mod, "_shutdown_warm_pool", None)
        if callable(shutdown_warm) and hasattr(mod, "_warm_pool"):
            with contextlib.suppress(Exception):
                shutdown_warm()
        shutdown_all = getattr(mod, "_shutdown_all", None)
        if callable(shutdown_all) and hasattr(mod, "_registries"):
            with contextlib.suppress(Exception):
                shutdown_all()
            models_cache = getattr(mod, "_models_cache", None)
            if isinstance(models_cache, dict):
                models_cache.clear()  # HAP-15: discovered models are process-wide; never leak into a later test
