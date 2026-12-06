"""Severity-gated stderr classification and redaction for the replay engine.

Keep regex patterns, severity gating, and ``_acp_stderr_retry_class``
signature in lockstep with ``parked/_upstream.py`` (enforced by
``tests/test_acp_stderr_severity_gate.py``).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

_RATE_LIMIT_RE = re.compile(
    r"(?:\b429\b|resource[_ -]?exhausted|too many requests|rate[_ -]?limit(?:ed)?|"
    r"quota(?:\s+(?:exceeded|exhausted|depleted|reached|unavailable)))",
    re.IGNORECASE,
)
_AUTH_RE = re.compile(
    r"(?:\b401\b|\b403\b|unauthenticated|invalid[_ -]?grant|"
    r"authentication\s+(?:failed|failure|required)|authorization\s+(?:failed|failure)|"
    r"(?:access|refresh|id)?\s*token\s+(?:expired|revoked|invalid))",
    re.IGNORECASE,
)
_MODEL_UNSUPPORTED_RE = re.compile(
    r"(?:"
    r"\b(?:unsupported|unknown|unavailable|disallowed)[_ -]+model\b"
    r"|\bmodel(?:[_ -]+(?:id|name))?(?:\s+['\"`]?[A-Za-z0-9._:-]+['\"`]?)?\s+(?:is\s+)?"
    r"(?:not\s+(?:supported|available|found|offered|allowed|enabled|accessible)"
    r"|unsupported|unavailable|unknown|does\s+not\s+exist)\b"
    r"|\b(?:does not|doesn't)\s+(?:support|offer)\s+(?:requested\s+)?model\b"
    r"|\bmodel[_ -](?:not[_ -]found|unavailable|unsupported)\b"
    r"|\bprovider\s+model-unsupported\s+failure\b"
    r")",
    re.IGNORECASE,
)

# glog/absl severity header observed on the official server's stderr:
#   [IWEF]mmdd hh:mm:ss.uuuuuu threadid file:line] msg
# An I-prefixed line is vendor INFO-severity diagnostics (plan dumps, billing
# summaries, login hints) and is never a failure signal, whatever words its
# message happens to contain (issue #127: a plan dump containing "higher rate
# limits" killed every healthy Parked-MCP turn as a fake 429).  W/E/F-prefixed
# and unprefixed lines still classify: the real stderr-only stuck-provider
# case is a glog ERROR line followed by silence.
_GLOG_INFO_RE = re.compile(r"^I\d{4} \d{2}:\d{2}:\d{2}")


def _is_glog_info_line(line: str) -> bool:
    """True for lines that begin with the glog INFO severity header."""
    return bool(_GLOG_INFO_RE.match(line))


_ACP_DIAGNOSTIC_MAX_CHARS = 512
_ACP_DIAGNOSTIC_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_ACP_OAUTH_URL_RE = re.compile(
    r"(?:oauth|authorize|accounts\.google|googleapis\.com/(?:auth|token)|openid-connect)",
    re.IGNORECASE,
)
_ACP_OAUTH_QUERY_RE = re.compile(
    r"[?&](?:code|access_token|refresh_token|id_token|token|authorization_code)=",
    re.IGNORECASE,
)
_ACP_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)(\b(?:access[_ -]?token|refresh[_ -]?token|id[_ -]?token|token|"
    r"authorization[_ -]?code|auth[_ -]?code)\b\\?[\"']?\s*[:=]\s*)"
    r"(?:\\?\"[^\"]*\\?\"|\\?'[^']*\\?'|[^\s,;<>]+)"
)
_ACP_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:access_token|refresh_token|id_token|token|code|"
    r"authorization_code|auth_code)=)[^&#\s]+"
)
_ACP_BARE_AUTH_CODE_RE = re.compile(
    r"(?i)(\b(?:authorization|auth)\s+code\s+)"
    r"(?!(?:expired|invalid|required|missing|was|is|not)\b)([A-Za-z0-9._~-]{6,})"
)
_ACP_BARE_TOKEN_RE = re.compile(
    r"(?i)(\b(?:access|refresh|id)[ _-]?token\s+)([A-Za-z0-9._~+/-]{20,})"
)


def _redact_acp_error_detail(value: Any) -> str:
    """Redact credentials and bound a human-readable ACP error detail."""
    if not isinstance(value, str):
        return ""

    text = value.strip()
    text = re.sub(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*",
        "Bearer [REDACTED]",
        text,
    )
    text = _ACP_SECRET_ASSIGNMENT_RE.sub(r"\1[REDACTED]", text)
    text = _ACP_BARE_AUTH_CODE_RE.sub(r"\1[REDACTED]", text)
    text = _ACP_BARE_TOKEN_RE.sub(r"\1[REDACTED]", text)

    def redact_url(match: re.Match[str]) -> str:
        url = match.group(0)
        if _ACP_OAUTH_URL_RE.search(url) or _ACP_OAUTH_QUERY_RE.search(url):
            return "[REDACTED_OAUTH_URL]"
        return _ACP_SECRET_QUERY_RE.sub(r"\1[REDACTED]", url)

    text = _ACP_DIAGNOSTIC_URL_RE.sub(redact_url, text)
    if len(text) > _ACP_DIAGNOSTIC_MAX_CHARS:
        text = text[: _ACP_DIAGNOSTIC_MAX_CHARS - 1].rstrip() + "…"
    return text


# ACP child-process stderr is UNTRUSTED output: a server stuck in a login or
# headless-auth wait can print live credentials in shapes no fixed scrubber
# can anticipate, so the runtime never echoes raw stderr into exceptions,
# default logs, chat responses, or telemetry (historical reference).  Diagnostics carry
# only a deterministic, non-reversible summary: captured-tail line/byte
# counts, a truncated sha256 fingerprint for correlation, and which
# credential-shape CLASS names were observed (names, never values).  This is
# a deliberate runtime-local copy of the standalone installer script's
# no-echo principle; the standalone runtime plugin must not import installer
# code.
_ACP_STDERR_CREDENTIAL_SHAPES = (
    (
        "token-assignment",
        re.compile(
            r"(?i)\b(access[_ -]?token|refresh[_ -]?token|id[_ -]?token|api[_ -]?key|"
            r"client[_ -]?secret|oauth[_ -]?token)\b\s*[:=]"
        ),
    ),
    ("authorization-header", re.compile(r"(?i)\bauthorization\b\s*[:=]")),
    ("bearer-token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{6,}={0,2}")),
    ("oauth-url", re.compile(r"(?i)https?://[^\s]*(?:accounts\.google\.com|oauth)[^\s]*")),
    ("google-access-token-prefix", re.compile(r"\bya29\.[A-Za-z0-9._-]{4,}")),
    ("google-api-key-prefix", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}")),
    ("github-token-prefix", re.compile(r"\bgh[opurs]_[A-Za-z0-9]{20,}")),
    ("pem-private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("cookie-header", re.compile(r"(?i)\bcookie\b\s*[:=]")),
)


def _acp_stderr_diagnostic(lines: list[str]) -> str:
    """Non-echoing, non-reversible summary of untrusted ACP child stderr.

    Deterministic for identical input; bounded; contains no substring of the
    child's output beyond fixed class names and the fingerprint.
    """
    raw = "\n".join(lines).encode("utf-8", "replace")
    decoded = raw.decode("utf-8", "replace")
    nonempty = [line for line in decoded.splitlines() if line.strip()]
    observed = sorted(
        name
        for name, pattern in _ACP_STDERR_CREDENTIAL_SHAPES
        if any(pattern.search(line) for line in nonempty)
    )
    return (
        "server stderr suppressed (untrusted text is never echoed; "
        "credential-shaped material may be live): captured tail "
        f"{len(nonempty)} line(s), {len(raw)} byte(s), "
        f"sha256={hashlib.sha256(raw).hexdigest()[:16]}; "
        f"credential-shape classes observed: "
        f"{', '.join(observed) if observed else 'none'}"
    )


# Retry/failure classification for the early-exit path (historical reference rework,
# Reviewer review-record): suppressing the stderr echo must not suppress
# previously-eligible failover.  The client's pre-existing failover
# signature regexes run over the captured untrusted stderr AT CAPTURE
# TIME; only the resulting FIXED class name travels to the retry/failover
# decision on a structured exception attribute, so the exception TEXT
# stays the bounded no-echo summary and string classification never sees
# raw child output.
_ACP_STDERR_RETRY_CLASSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rate-limit", _RATE_LIMIT_RE),
    ("authentication", _AUTH_RE),
)
_FAILOVER_RETRY_CLASSES = frozenset(name for name, _ in _ACP_STDERR_RETRY_CLASSES)


def _acp_stderr_retry_class(lines: list[str], *, gate_info: bool = True) -> str | None:
    """Structured retry/failure class derived from captured child stderr.

    Returns one of the fixed ``_FAILOVER_RETRY_CLASSES`` names, or ``None``.
    The return value is always one of the client's own constants — never a
    substring of the child's output.  glog INFO-severity lines are replaced
    with a neutral placeholder: diagnostics never contribute to a signature,
    and removing them must never splice two records into a signature that no
    single line contained (issue #127).

    ``gate_info=False`` skips that placeholder for callers that already own
    severity themselves: the parked reader's physical-line state machine has
    decided the whole line is not INFO, so a continuation chunk whose bytes
    merely start with an INFO header must still classify (issue #127).
    """
    text = "\n".join(
        ("[glog-info]" if gate_info and _is_glog_info_line(line) else line)
        for line in lines
    )
    return next(
        (name for name, pattern in _ACP_STDERR_RETRY_CLASSES if pattern.search(text)),
        None,
    )


class _AcpEarlyExitError(RuntimeError):
    """Early-exit RuntimeError carrying a safe, structured retry signal.

    ``acp_retry_class`` holds only a fixed class name from
    ``_FAILOVER_RETRY_CLASSES`` (or ``None``); the public message remains
    the bounded no-echo diagnostic, and the attribute never appears in
    ``str()``/``repr()`` output.
    """

    def __init__(self, message: str, *, acp_retry_class: str | None = None) -> None:
        super().__init__(message)
        self.acp_retry_class = acp_retry_class


def _is_failover_error(exc: BaseException) -> bool:
    if isinstance(exc, _AcpEarlyExitError):
        # historical reference rework 2 (Reviewer review-record / run 458): early-exit
        # classification is EXCLUSIVELY structured.  The bounded no-echo
        # diagnostic embeds the captured stderr byte count, so a benign
        # tail of exactly 401/403/429 bytes matched the word-boundary
        # auth/rate-limit signatures when the string path below consumed
        # it.  Use only the capture-time class here; never parse the
        # generated diagnostic or any stderr-derived summary as a
        # fallback.  Legacy string classification is retained verbatim
        # for unrelated (non-early-exit) errors.
        return exc.acp_retry_class in _FAILOVER_RETRY_CLASSES
    text = str(exc)
    return bool(
        _RATE_LIMIT_RE.search(text)
        or _AUTH_RE.search(text)
        or _MODEL_UNSUPPORTED_RE.search(text)
    )
