#!/usr/bin/env python3
"""Scan tracked and unignored local repository files without echoing secrets.

The scanner reports only rule names and counts. It never prints matched content,
OAuth URLs, or file paths, so its output is safe to copy into public CI logs.
"""
from __future__ import annotations

import argparse
import base64
import re
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path


CONTENT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("google_access_token", re.compile(r"(?<![A-Za-z0-9])ya29\.[A-Za-z0-9_-]{24,}")),
    ("google_client_secret", re.compile(r"\bGOCSPX-[A-Za-z0-9_-]{16,}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{24,}")),
    (
        "oauth_url",
        re.compile(
            r"(?i)https?://[^\s\"'<>]*(?:oauth|authorize)[^\s\"'<>]*"
            r"[?&](?:client_id|redirect_uri|state|code|access_token|refresh_token)="
            r"[^&\s\"'<>]{16,}"
        ),
    ),
    # Generic personal-identifier rules. Exact personal tokens above only
    # catch names someone already knew to list; these catch the identifier
    # SHAPES that leaked before anyone added them to a list (#64 embedded a
    # desktop username home path in public docs, #104 hardcoded deployment
    # homes, #122 leaked personal ops names through the scanner itself).
    # The allowlist covers CI/product/placeholder names (safe direction:
    # fewer false positives); known personal names stay in
    # PERSONAL_OPS_TOKENS. Leading-dot components and mid-word slashes
    # (prose like "candidate/home/runtime") are not usernames. acpcr94 is
    # the CI-created clean-room probe account (ci.yml); its own home path
    # legitimately appears in installed clean-room provider configs, which
    # the hosted clean-room integrity scan feeds through these rules.
    (
        "personal_home_path",
        re.compile(
            r"(?<![A-Za-z0-9._-])/home/"
            r"(?!(?i:runner|hermes|user|username|example|other|someone|victim|"
            r"shared|vagrant|ubuntu|admin|dev|test|testing|ci|actions|acpuser|"
            r"acpcr94)\b)"
            r"[A-Za-z0-9_-][A-Za-z0-9._-]*"
        ),
    ),
    (
        "personal_users_path",
        re.compile(
            r"(?<![A-Za-z0-9._-])/Users/"
            r"(?!(?i:runner|user|username|example|shared|you|name)\b)"
            r"[A-Za-z0-9_-][A-Za-z0-9._-]*"
        ),
    ),
    ("tailscale_hostname", re.compile(r"(?i)\.ts\.net\b")),
)

# Inline exception marker. A marker suppresses named rules on its own line
# only and must carry a reason and an ISO expiry date; once the expiry has
# passed the marker stops suppressing and the rule fires again. Format:
#   audit-allow: <rule>[, <rule>] (reason: <text>; expires: YYYY-MM-DD)
AUDIT_ALLOW_MARKER = re.compile(
    r"audit-allow:\s*(?P<rules>[A-Za-z0-9_,\s]+?)\s*"
    r"\(reason:\s*[^;()]+;\s*expires:\s*(?P<expires>\d{4}-\d{2}-\d{2})\)"
)


def _suppressed_rules(line: str, today: date | None = None) -> set[str]:
    suppressed: set[str] = set()
    for match in AUDIT_ALLOW_MARKER.finditer(line):
        try:
            expires = date.fromisoformat(match.group("expires"))
        except ValueError:
            continue
        if expires < (today or date.today()):
            continue
        for rule in match.group("rules").split(","):
            rule = rule.strip()
            if rule:
                suppressed.add(rule)
    return suppressed

SENSITIVE_NAMES = {
    ".env",
    "credentials.json",
    "client_secret.json",
    "token.json",
    "acp-accounts.json",
    "acp-mux-state.json",
    "acp-mux.log",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".log", ".par", ".zip"}
SENSITIVE_DIRS = {
    "logs",
    "plugin-backups",
    "deployment-artifacts",
    ".deploy",
    ".local-deploy",
    "dist",
    "build",
}

# Distribution boundary. The Hermes plugin catalog and the default
# install ship exactly the canonical provider fileset; personal host-deploy,
# mux, and portfolio-ops tooling must never be referenced from the public
# distribution closure. These rules enforce that boundary from the same
# credential-free scanner CI already runs.
PUBLIC_PROVIDER_DIR = "hermes-plugin/antigravity-acp/"
PUBLIC_PROVIDER_FILES = frozenset(
    {
        "plugin.yaml",
        "__init__.py",
        "client.py",
        "bridge.py",
        "cgroup_containment.py",
        "conversation_state.py",
        "native_limit_state.py",
        "process_teardown.py",
        "request_trace.py",
        "hermes_compat.py",
        "login.py",
        # 0.9.0: the Parked-MCP default engine lives under parked/ and is
        # part of the canonical public provider fileset (mirrored by
        # scripts/deploy_hermes_profiles.REQUIRED and
        # tests/test_public_distribution_surface.CANONICAL_PROVIDER_FILES).
        "parked/__init__.py",
        "parked/_hermes_seam.py",
        "parked/_plugin_entry.py",
        "parked/_upstream.py",
        "parked/acp_connection.py",
        "parked/client.py",
        "parked/conversation.py",
        "parked/idle_reaper.py",
        "parked/matcher.py",
        "parked/native_agy_installer.py",
        "parked/parked_mcp.py",
        "parked/permission.py",
        "parked/plugin_config.py",
        "parked/session.py",
        # Turn-usage validity contract shared by BOTH engines (issue #87 drift).
        "parked/usage_contract.py",
        # Durable per-session usage writer shared by BOTH engines (issue #124).
        "parked/usage_store.py",
        # Replay-engine submodules (issue #164).
        "replay/__init__.py",
        "replay/acp_transport.py",
        "replay/model_surface.py",
        "replay/stderr_classifier.py",
        "replay/tool_postprocess.py",
        "replay/warm_pool.py",
    }
)
PUBLIC_CLOSURE_FILES = frozenset(
    {
        "scripts/install_acp.py",
        "scripts/install_official.py",
        "scripts/deploy_hermes_profiles.py",
        "scripts/acp_probe.py",
        "scripts/acp_login.py",
        "README.md",
        "docs/plugin-catalog-entry.draft.yaml",
        ".github/workflows/ci.yml",
        "antigravity_acp/registry.py",
    }
)
# Exact personal-ops tokens (private script paths, container identities,
# account-registry filenames, and the overlay module filename). The provider
# tree carries no token-scan exemption — with the
# public client now carrying a domain-neutral obligation-evidence contract,
# there is no fail-closed naming rationale left, so PERSONAL_OPS_TOKENS are
# findings in the provider tree AND the public distribution closure alike.
# Personal host/container/profile/script names are stored base64-encoded so
# the public tree carries no plaintext personal names; the scan matches the
# decoded values exactly as before. Product-surface tokens stay plaintext.
_PERSONAL_OPS_TOKENS_ENCODED = (
    "aGVybWVzLWNsb3VkY2xpLWFnZW50",
    "ZGVwbG95X2FjcF9ob3N0",
    "ZGVwbG95X2ZpbmFuY2VfaG90Zml4X2hvc3Q=",
    "ZGVwbG95X3BvcnRmb2xpb19wb2xpY3k=",
    "cG9ydGZvbGlvX3BvbGljeQ==",
    "cG9ydGZvbGlvLW1hbmFnZXI=",
)

PERSONAL_OPS_TOKENS = (
    "acp-accounts.json",
    "acp-mux-state.json",
    "antigravity-acp-mux",
    "scripts/acp_mux",
) + tuple(
    base64.b64decode(encoded).decode("ascii")
    for encoded in _PERSONAL_OPS_TOKENS_ENCODED
)


@dataclass(frozen=True)
class Finding:
    relative_path: str
    rule: str


def sensitive_path(path: str | Path) -> str | None:
    """Return a safe finding category for secret or deployment artifact paths."""
    parts = Path(path).parts
    lower_parts = tuple(part.lower() for part in parts)
    basename = lower_parts[-1] if lower_parts else ""
    if basename == ".env.example" or basename.endswith(".example.json"):
        return None
    if basename in SENSITIVE_NAMES:
        return "sensitive_filename"
    if basename.startswith(".env."):
        return "sensitive_filename"
    if Path(basename).suffix in SENSITIVE_SUFFIXES:
        return "local_artifact_filename"
    if any(part in SENSITIVE_DIRS for part in lower_parts[:-1]):
        return "local_deployment_artifact"
    return None


def scan_text(text: str) -> list[str]:
    """Return matching rule names only; matched bytes are intentionally omitted.

    Scanning is line-local (every content rule matches within one line). A
    line may carry an inline exception marker naming rules to suppress with
    a reason and an ISO expiry date; expired or malformed markers suppress
    nothing.
    """
    hits: set[str] = set()
    for line in text.splitlines():
        suppressed = _suppressed_rules(line)
        for name, pattern in CONTENT_RULES:
            if name in suppressed:
                continue
            if pattern.search(line):
                hits.add(name)
    return [name for name, _ in CONTENT_RULES if name in hits]


def _repository_files(root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        check=True,
        capture_output=True,
    )
    paths = result.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    return [root / value for value in paths if value]


# Hermes Agent's plugin install scanner (tools/skills_guard.py) flags any
# assignment of a 20+ character literal to a name ending in api_key/token/
# secret/password as CRITICAL hardcoded_secret (Verdict: DANGEROUS, which
# hard-blocks `hermes plugins install/update` even with --force). Checking
# the shipped plugin tree against the same rule keeps benign filename/label
# constants from breaking installs (HAP-16).
HERMES_HARDCODED_SECRET_RE = re.compile(
    r"(?i)(?:api[_-]?key|token|secret|password)\s*[=:]\s*[\"']"
    r"(?!(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)[\"'])"
    r"[A-Za-z0-9+/=_-]{20,}"
)


def _public_surface_findings(relative: str, text: str) -> list[str]:
    """Boundary rules over the public distribution surface."""
    rules: list[str] = []
    if relative.startswith(PUBLIC_PROVIDER_DIR):
        # Exact relative path from the provider root, not the
        # basename. A nested file whose basename happens to be canonical
        # (extra/client.py, private_secrets/__init__.py, ...) is NOT part of
        # the public provider contract and is a finding.
        if relative[len(PUBLIC_PROVIDER_DIR) :] not in PUBLIC_PROVIDER_FILES:
            rules.append("public_provider_tree_file")
        # The provider tree is token-scanned like the rest of the
        # public closure; it carries no personal-ops naming whatsoever.
        if any(token in text for token in PERSONAL_OPS_TOKENS):
            rules.append("personal_ops_reference")
        if any(
            "hermes_hardcoded_secret" not in _suppressed_rules(line)
            and HERMES_HARDCODED_SECRET_RE.search(line)
            for line in text.splitlines()
        ):
            rules.append("hermes_hardcoded_secret")
    elif relative in PUBLIC_CLOSURE_FILES:
        if any(token in text for token in PERSONAL_OPS_TOKENS):
            rules.append("personal_ops_reference")
    return rules


def scan_repository(root: Path) -> list[Finding]:
    """Scan tracked and non-ignored worktree files without reading symlink targets."""
    root = root.resolve()
    findings: list[Finding] = []
    for path in _repository_files(root):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.is_file():
            continue
        if path_rule := sensitive_path(relative):
            findings.append(Finding(relative, path_rule))
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\0" in raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        findings.extend(Finding(relative, rule) for rule in scan_text(text))
        findings.extend(Finding(relative, rule) for rule in _public_surface_findings(relative, text))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        findings = scan_repository(args.root)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"repository audit failed ({type(exc).__name__}); details suppressed")
        return 2
    if findings:
        counts: dict[str, int] = {}
        for finding in findings:
            counts[finding.rule] = counts.get(finding.rule, 0) + 1
        summary = ", ".join(f"{rule}={count}" for rule, count in sorted(counts.items()))
        print(f"repository audit found {len(findings)} issue(s): {summary}; paths and values suppressed")
        return 1
    print("repository audit clean; matched values and local paths were not emitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
