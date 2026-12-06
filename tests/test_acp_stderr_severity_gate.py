"""Issue #127: stderr severity gate — glog INFO lines are diagnostics, never failures.

The official Antigravity server logs account/plan diagnostics at glog INFO
severity (header ``[IWEF]mmdd hh:mm:ss.uuuuuu threadid file:line]``), and on
some platforms those lines reach the ACP child's stderr.  A Pro-account plan
dump containing "higher rate limits" matched the broad rate-limit signature
and the Parked-MCP engine killed every healthy in-flight turn with a fake
429 (issue #127, reported by @ebreen).

Contract pinned here:
- A line whose start carries the glog INFO header (``I<MMDD> hh:mm:ss``) is
  informational: it is forwarded and preserved but never classified as a
  rate-limit/authentication failure at ANY surface — the Replay engine
  (client.py), the vendored Parked-MCP copy (parked/_upstream.py), or the
  mux relay (scripts/acp_mux.py pump_upstream_err).
- W/E/F-prefixed and unprefixed lines still classify (the real stderr-only
  stuck-provider case is a glog ERROR line followed by silence).
- The three surfaces must agree on identical inputs (behavior matrix below),
  and the shared signatures plus the gate pattern must not drift apart.

No vendor plan wording, plan tier, or model name appears in any classifier:
the gate reads only the severity header.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "hermes-plugin" / "antigravity-acp"
PARKED_DIR = PLUGIN_DIR / "parked"

# ---------------------------------------------------------------- fixtures --

# Synthetic glog-headed lines (issue #127 shapes; no live account data).
INFO_PLAN_LINE = (
    "I1130 09:15:32.114512     1 onboard.py:417] loadCodeAssist response: "
    "{'paidTier': {'id': 'g1-pro-tier', 'name': 'Google AI Pro', "
    "'upgradeSubscriptionText': 'You can upgrade to a Google AI Ultra plan to "
    "receive higher rate limits.'}}"
)
INFO_GENERIC_QUOTA_LINE = (
    "I1130 09:15:33.000000     1 usage.py:88] billing summary: quota exceeded, "
    "HTTP 429 too many requests, rate limit reached — see console for details"
)
INFO_AUTH_LINE = (
    "I1130 09:15:34.000000     1 auth.py:88] authentication required: run login "
    "to connect a Google account (token expired is informational here)"
)
ERROR_429_LINE = (
    "E1123 02:31:21.478230     119 errorreport.go:273] Error 429, Message: Resource "
    "has been exhausted (e.g. check quota)., Status: RESOURCE_EXHAUSTED, Details: []"
)
ERROR_AUTH_LINE = (
    "E1123 02:31:22.000000     119 auth.go:42] 401 unauthenticated: token revoked "
    "by the identity provider"
)
WARN_429_LINE = "W1123 02:31:23.000000     119 client.cc:9] too many requests; backing off"
UNPREFIXED_429 = "Error 429, Message: RESOURCE_EXHAUSTED"
UNPREFIXED_AUTH = "401 unauthenticated"
BENIGN_LINE = "routine bootstrap chatter from the fake acp server"

# (input, expected engine class) — the severity policy, not vendor wording.
BEHAVIOR_MATRIX: list[tuple[str, str | None]] = [
    (INFO_PLAN_LINE, None),
    (INFO_GENERIC_QUOTA_LINE, None),
    (INFO_AUTH_LINE, None),
    (ERROR_429_LINE, "rate-limit"),
    (ERROR_AUTH_LINE, "authentication"),
    (WARN_429_LINE, "rate-limit"),
    (UNPREFIXED_429, "rate-limit"),
    (UNPREFIXED_AUTH, "authentication"),
    (BENIGN_LINE, None),
]
_MUX_CLASS = {"rate-limit": "quota", "authentication": "auth", None: None}


# ------------------------------------------------------------- module load --


def _load_replay_client():
    class FakeProviderProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    providers = types.ModuleType("providers")
    providers.register_provider = lambda *a, **k: None
    providers_base = types.ModuleType("providers.base")
    providers_base.ProviderProfile = FakeProviderProfile
    sys.modules.setdefault("providers", providers)
    sys.modules.setdefault("providers.base", providers_base)

    name = "antigravity_acp_severity_gate"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, PLUGIN_DIR / "__init__.py", submodule_search_locations=[str(PLUGIN_DIR)])
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(f"{name}.client")


def _load_parked_upstream():
    existing = sys.modules.get("antigravity_acp_mcp")
    if existing is None or str(PARKED_DIR) not in list(getattr(existing, "__path__", ())):
        pkg = types.ModuleType("antigravity_acp_mcp")
        pkg.__file__ = str(PARKED_DIR / "__init__.py")
        pkg.__path__ = [str(PARKED_DIR)]
        pkg.__package__ = "antigravity_acp_mcp"
        sys.modules["antigravity_acp_mcp"] = pkg
    spec = importlib.util.spec_from_file_location(
        "antigravity_acp_mcp._upstream", PARKED_DIR / "_upstream.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["antigravity_acp_mcp._upstream"] = module
    spec.loader.exec_module(module)
    return module


def _load_acp_mux():
    spec = importlib.util.spec_from_file_location("acp_mux_severity_gate", ROOT / "scripts" / "acp_mux.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SURFACES: dict = {}


def _surfaces() -> tuple:
    """Load the three classifier surfaces at TEST time, never at collection.

    Loading at module import would install the ``providers`` stub into
    ``sys.modules`` during pytest collection, and
    ``test_vanilla_hermes_seam.py`` decides skip-vs-run by importing
    ``providers`` at its own collection time: a stubbed registry there turns a
    genuine-Hermes-only seam test into a false failure.
    """
    if not _SURFACES:
        _SURFACES["replay"] = _load_replay_client()
        _SURFACES["parked"] = _load_parked_upstream()
        _SURFACES["mux"] = _load_acp_mux()
    return _SURFACES["replay"], _SURFACES["parked"], _SURFACES["mux"]


# ------------------------------------------------- per-line severity gate --


@pytest.mark.parametrize(("line", "expected"), BEHAVIOR_MATRIX)
def test_replay_classifier_respects_severity(line, expected):
    replay, _parked, _mux = _surfaces()
    assert replay._acp_stderr_retry_class([line]) == expected


@pytest.mark.parametrize(("line", "expected"), BEHAVIOR_MATRIX)
def test_parked_classifier_respects_severity(line, expected):
    _replay, parked, _mux = _surfaces()
    assert parked._acp_stderr_retry_class([line]) == expected


@pytest.mark.parametrize(("line", "expected"), BEHAVIOR_MATRIX)
def test_mux_effective_stderr_classification_respects_severity(line, expected):
    # Mirrors pump_upstream_err: INFO-prefixed lines are forwarded but never
    # classified; everything else goes through _classify_failure unchanged.
    _replay, _parked, mux = _surfaces()
    if mux._is_glog_info_line(line):
        effective = None
    else:
        effective = mux._classify_failure(line)
    assert effective == _MUX_CLASS[expected]


def test_info_rate_limit_wording_does_not_contribute_to_a_mixed_capture():
    # INFO plan dump (rate-limit shape) plus a real ERROR auth line: only the
    # ERROR record may drive classification.  Pre-gate code returned
    # "rate-limit" here because the INFO plan dump matched first.
    replay, parked, _mux = _surfaces()
    lines = [INFO_PLAN_LINE, ERROR_AUTH_LINE]
    assert replay._acp_stderr_retry_class(lines) == "authentication"
    assert parked._acp_stderr_retry_class(lines) == "authentication"


def test_info_line_does_not_mask_a_real_error_in_the_same_capture():
    replay, parked, _mux = _surfaces()
    lines = [INFO_AUTH_LINE, BENIGN_LINE, ERROR_429_LINE]
    assert replay._acp_stderr_retry_class(lines) == "rate-limit"
    assert parked._acp_stderr_retry_class(lines) == "rate-limit"


def test_excluding_info_records_never_splices_a_cross_record_signature():
    # Two plain lines whose words form a signature ONLY if the INFO record
    # between them is deleted instead of neutralized: "quota" + INFO record +
    # "unavailable" must never collapse into a "quota\\nunavailable" match.
    replay, parked, _mux = _surfaces()
    lines = [
        "checking account quota",
        "I1130 09:15:33.000000     1 usage.py:88] startup handshake complete",
        "unavailable models will be skipped",
    ]
    assert replay._acp_stderr_retry_class(lines) is None
    assert parked._acp_stderr_retry_class(lines) is None


def test_info_only_capture_classifies_as_none_in_both_engine_copies():
    replay, parked, _mux = _surfaces()
    lines = [INFO_PLAN_LINE, INFO_GENERIC_QUOTA_LINE, INFO_AUTH_LINE]
    assert replay._acp_stderr_retry_class(lines) is None
    assert parked._acp_stderr_retry_class(lines) is None


# ------------------------------------------------- cross-surface equality --


@pytest.mark.parametrize(("line", "_expected"), BEHAVIOR_MATRIX)
def test_all_three_surfaces_agree_on_identical_input(line, _expected):
    replay, parked, mux = _surfaces()
    replay_class = replay._acp_stderr_retry_class([line])
    parked_class = parked._acp_stderr_retry_class([line])
    mux_class = None if mux._is_glog_info_line(line) else mux._classify_failure(line)
    assert replay_class == parked_class
    assert _MUX_CLASS[replay_class] == mux_class


def test_gate_and_signature_patterns_do_not_drift_across_surfaces():
    replay, parked, mux = _surfaces()
    assert replay._RATE_LIMIT_RE.pattern == parked._RATE_LIMIT_RE.pattern
    assert replay._RATE_LIMIT_RE.pattern == mux._QUOTA_RE.pattern
    assert replay._AUTH_RE.pattern == parked._AUTH_RE.pattern
    assert replay._AUTH_RE.pattern == mux._AUTH_RE.pattern
    assert replay._GLOG_INFO_RE.pattern == parked._GLOG_INFO_RE.pattern
    assert replay._GLOG_INFO_RE.pattern == mux._GLOG_INFO_RE.pattern


def test_classifier_lockstep_signature_and_gate_info_semantics():
    # The vendored copy must keep the same signature and the same
    # gate_info opt-out semantics as the Replay original: an INFO-headered
    # line carrying its own signature is gated by default and classified
    # when the caller (the parked physical-line state machine) owns severity.
    import inspect

    replay, parked, _mux = _surfaces()
    assert (inspect.signature(replay._acp_stderr_retry_class)
            == inspect.signature(parked._acp_stderr_retry_class))
    info_shaped_with_signature = (
        "I1130 09:15:32.114512     1 echo.py:1] plan echo: "
        "Error 429, Message: Resource has been exhausted (check quota)."
    )
    for classifier in (replay._acp_stderr_retry_class, parked._acp_stderr_retry_class):
        assert classifier([info_shaped_with_signature]) is None
        assert classifier([info_shaped_with_signature], gate_info=False) == "rate-limit"
        assert classifier([ERROR_429_LINE], gate_info=False) == "rate-limit"
        assert classifier([BENIGN_LINE], gate_info=False) is None


def test_gate_is_severity_only_no_vendor_wording():
    # The gate matches the glog INFO header alone: identical text with an
    # ERROR header still classifies, and INFO lines are exempt regardless of
    # which words they contain.
    replay, _parked, _mux = _surfaces()
    assert replay._is_glog_info_line(INFO_GENERIC_QUOTA_LINE)
    assert not replay._is_glog_info_line(ERROR_429_LINE)
    assert not replay._is_glog_info_line(UNPREFIXED_429)
    assert not replay._is_glog_info_line(BENIGN_LINE)


# ------------------------------------------------ mux quarantine end-to-end --

_FAKE_UPSTREAM = """#!/usr/bin/env python3
import json, sys
sys.stderr.write({line!r} + "\\n")
sys.stderr.flush()
for line in sys.stdin:
    req = json.loads(line)
    if req.get("method") == "initialize":
        print(json.dumps({{"jsonrpc": "2.0", "id": req.get("id"),
                           "result": {{"protocolVersion": 1}}}}), flush=True)
"""


def _run_mux_entry(entry: Path, tmp_path: Path, stderr_line: str):
    fake = tmp_path / "fake-acp"
    fake.write_text(_FAKE_UPSTREAM.format(line=stderr_line))
    fake.chmod(0o755)
    home = tmp_path / "account-home"
    home.mkdir()
    registry = tmp_path / "accounts.json"
    registry.write_text(json.dumps({"accounts": [{"home": str(home), "label": "fake", "priority": 0}]}))
    state = tmp_path / "state.json"
    env = os.environ.copy()
    env.update({
        "ACP_MUX_PAR": str(fake),
        "ACP_MUX_ACCOUNTS": str(registry),
        "ACP_MUX_STATE": str(state),
        "ACP_MUX_LOG": str(tmp_path / "mux.log"),
        "ACP_MUX_HOME": str(tmp_path),
        "HOME": str(tmp_path),
        "HERMES_REAL_HOME": str(tmp_path),
        "HERMES_HOME": str(tmp_path / ".hermes"),
    })
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
    completed = subprocess.run(
        [sys.executable, str(entry)],
        input=request, text=True, capture_output=True, env=env, timeout=15, check=False,
    )
    return completed, state, home


@pytest.mark.parametrize("entry", [
    pytest.param(ROOT / "scripts" / "acp_mux.py", id="base"),
    pytest.param(ROOT / "scripts" / "antigravity-acp-mux.py", id="guard"),
])
def test_mux_info_stderr_never_quarantines_and_is_still_forwarded(tmp_path, entry):
    completed, state, home = _run_mux_entry(entry, tmp_path, INFO_PLAN_LINE)
    assert completed.returncode == 0, completed.stderr
    reply = json.loads(completed.stdout.strip())
    assert reply["result"]["protocolVersion"] == 1
    # No fake quota quarantine...
    accounts = json.loads(state.read_text())["accounts"] if state.exists() else {}
    assert accounts == {}, f"INFO diagnostics quarantined the lane: {accounts}"
    # ...while the diagnostic itself is preserved on the mux stderr surface.
    assert "loadCodeAssist response" in completed.stderr


def test_mux_info_stderr_is_redacted_before_forwarding(tmp_path):
    # INFO diagnostics are forwarded, but the redaction contract applies to
    # every forwarded line: credential-shaped material must not survive.
    line = (
        "I1130 09:15:35.000000     1 auth.py:99] token cache refreshed "
        "access_token=SYNTHETICfake0123456789 ya29.SYNTHETICfake0123456789"
    )
    completed, state, home = _run_mux_entry(ROOT / "scripts" / "acp_mux.py", tmp_path, line)
    assert completed.returncode == 0, completed.stderr
    assert "access_token=***" in completed.stderr
    assert "ya29.***" in completed.stderr
    assert "SYNTHETICfake0123456789" not in completed.stderr
    accounts = json.loads(state.read_text())["accounts"] if state.exists() else {}
    assert accounts == {}


@pytest.mark.parametrize("entry", [
    pytest.param(ROOT / "scripts" / "acp_mux.py", id="base"),
    pytest.param(ROOT / "scripts" / "antigravity-acp-mux.py", id="guard"),
])
def test_mux_error_stderr_still_quarantines(tmp_path, entry):
    completed, state, home = _run_mux_entry(entry, tmp_path, ERROR_429_LINE)
    assert completed.returncode == 0, completed.stderr
    accounts = json.loads(state.read_text())["accounts"]
    record = accounts[f"fake\t{home}"]
    assert record["reason"] == "quota"
    assert record["failures"] == 1
    # Redaction contract: the raw line is never echoed into the state detail
    # beyond the redacted form, and the credential-shape scrub is untouched.
    assert "ya29." not in json.dumps(record)


def test_replay_stderr_classifier_reexports_from_submodule():
    replay, _parked, _mux = _surfaces()
    pkg_name = replay.__name__.rsplit(".", 1)[0]
    stderr_mod = importlib.import_module(f"{pkg_name}.replay.stderr_classifier")
    for name in (
        "_RATE_LIMIT_RE",
        "_AUTH_RE",
        "_MODEL_UNSUPPORTED_RE",
        "_GLOG_INFO_RE",
        "_is_glog_info_line",
        "_acp_stderr_retry_class",
        "_acp_stderr_diagnostic",
        "_redact_acp_error_detail",
        "_AcpEarlyExitError",
        "_is_failover_error",
    ):
        assert getattr(replay, name) is getattr(stderr_mod, name)
