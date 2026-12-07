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
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_home_suite_opt_out(monkeypatch, tmp_path):
    """Opt every test out of the default isolated home unless it opts back in."""
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME", "0")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))