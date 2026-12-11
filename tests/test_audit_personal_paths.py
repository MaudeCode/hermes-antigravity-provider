"""Generic personal-identifier rules in the repository hygiene scanner.

Class: personal identifiers leaked into the public tree three times before
any generic rule existed (#64 embedded a desktop-username home path and host
identifiers in issue-25 docs, #104 hardcoded deployment homes in gateway
scripts and docs, #122 carried plaintext personal ops names inside the
scanner itself). The exact-token list only catches names someone already
knew to list; these rules catch the identifier SHAPES.

Witness strings are built by concatenation so this test file never carries a
literal that the scanner itself would flag.
"""
from __future__ import annotations

import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_audit():
    spec = importlib.util.spec_from_file_location(
        "apt_personal_paths", ROOT / "scripts" / "audit_public_tree.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit = _load_audit()

# Past-mistake witness: the #64 leak shape was a desktop username under the
# Linux home root (username neutralized here; the historical file carried it
# verbatim in public docs).
_LEAKED_HOME = "/home/" + "Operator" + "/issue25-plan.md"
_LEAKED_HOST = "box-01" + ".ts" + ".net"


def test_personal_home_path_shape_is_flagged():
    assert audit.scan_text(_LEAKED_HOME) == ["personal_home_path"]


def test_allowlisted_ci_and_product_homes_pass():
    assert audit.scan_text("/home/runner/work/acp/ci.yml") == []
    assert audit.scan_text("/home/hermes/.hermes/profiles") == []
    assert audit.scan_text("/home/user/app") == []
    assert audit.scan_text("/home/example/project") == []
    assert audit.scan_text("/home/$USER/app") == []


def test_clean_room_probe_account_home_passes():
    # The hosted clean-room integrity scan feeds installed provider configs
    # through these same rules; they legitimately carry the CI probe
    # account's own home path (this interaction failed the first PR run).
    config = (
        '{"command": "/home/acpcr94/upstream-hermes/.venv/bin/python", '
        '"home": "/home/acpcr94/hermes-home/plugins/model-providers/antigravity-acp"}'
    )
    assert audit.scan_text(config) == []


def test_personal_users_path_shape_is_flagged():
    assert audit.scan_text("/Users/" + "operator" + "/Desktop") == ["personal_users_path"]
    assert audit.scan_text("/Users/runner/work/acp") == []
    assert audit.scan_text("/Users/Shared/tools") == []


def test_tailscale_hostname_shape_is_flagged():
    assert audit.scan_text(_LEAKED_HOST) == ["tailscale_hostname"]
    assert audit.scan_text("BOX-01" + ".TS" + ".NET") == ["tailscale_hostname"]
    assert audit.scan_text("example.com") == []


def test_inline_marker_suppresses_only_its_own_rule_and_line():
    future = (date.today() + timedelta(days=30)).isoformat()
    marker = (
        "audit-allow: personal_home_path (reason: documented product example; "
        f"expires: {future})"
    )
    assert audit.scan_text(_LEAKED_HOME + "  # " + marker) == []
    # A marker naming a different rule does not suppress this one.
    other = (
        "audit-allow: tailscale_hostname (reason: unrelated; "
        f"expires: {future})"
    )
    assert audit.scan_text(_LEAKED_HOME + "  # " + other) == ["personal_home_path"]
    # Suppression is line-local: the next line still fires.
    assert audit.scan_text(
        _LEAKED_HOME + "  # " + marker + "\n" + _LEAKED_HOME
    ) == ["personal_home_path"]


def test_expired_or_malformed_marker_suppresses_nothing():
    past = (date.today() - timedelta(days=1)).isoformat()
    expired = (
        "audit-allow: personal_home_path (reason: lapsed example; "
        f"expires: {past})"
    )
    assert audit.scan_text(_LEAKED_HOME + "  # " + expired) == ["personal_home_path"]
    malformed = "audit-allow: personal_home_path (reason: no expiry)"
    assert audit.scan_text(_LEAKED_HOME + "  # " + malformed) == ["personal_home_path"]


def test_scanner_still_reports_secret_rules_line_locally():
    synthetic = "Authorization: Bearer " + ("z" * 40)
    assert audit.scan_text("intro line\n" + synthetic + "\noutro line") == ["bearer_token"]
    assert audit.scan_text("https://accounts.google.com/o/oauth2/v2/auth?client_id=" + ("x" * 40)) == ["oauth_url"]
    assert audit.scan_text("nothing to see: docs, registry, YOUR_API_KEY") == []


def test_provider_tree_rejects_hermes_hardcoded_secret_shape():
    path = "hermes-plugin/antigravity-acp/parked/client.py"
    flagged = "NATIVE_AGY_" + "TOKEN = \"antigravity-oauth-token\""
    assert audit._public_surface_findings(path, flagged) == ["hermes_hardcoded_secret"]
    assert audit._public_surface_findings(path, 'NATIVE_AGY_LOGIN_FILE = "antigravity-oauth-token"') == []
    assert audit._public_surface_findings(path, 'TOKEN_ENV = "ANTIGRAVITY_OAUTH_TOKEN"') == []
