"""Attended, vendor-owned ACP browser login driver (no model request).

The Google official ACP server owns the OAuth flow and its credential store.
This command sends only ACP ``initialize`` and ``authenticate``; it never
reads, copies, or inspects vendor credential files. Nothing about the account
or its models is hardcoded: authentication methods are validated against the
methods the server advertises, and the official binary is accepted only when
the launcher matches this project's installer-managed bytes exactly.

Since issue #182 the provider isolates official-server children in a default
isolated home; this driver authenticates into the SAME resolved isolated home
(one-time attended re-login after the isolation upgrade — existing vendor
credential files are never copied into it). ``--isolated-home PATH`` targets
an explicit home, and ``HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME=0`` (or
``false``/``off``/``disabled``) opts isolation out for this login.

Run as ``python /path/to/plugins/model-providers/antigravity-acp/login.py``
from an interactive terminal, or let ``hermes model`` start it inline when
the server reports it is not logged in.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
from urllib.parse import parse_qs, urlsplit

class LoginError(RuntimeError):
    """Safe, fixed-text failure without untrusted server output."""


_MAX_LINE = 65536
_PROMPT = "Open the following link to authenticate the ACP server: "
_MANAGED_MARKER = "# managed by hermes-antigravity-acp"
# The ACP protocol majors this driver speaks; the server's advertised
# protocolVersion must be one of these, never a single pinned literal.
_SUPPORTED_PROTOCOL_VERSIONS = frozenset({1})
_ENV_KEYS = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM",
    "TMPDIR", "TEMP", "TMP", "PYTHONUTF8", "HERMES_REAL_HOME", "HERMES_HOME",
    "GEMINI_HOME", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LC_COLLATE",
    "LC_MONETARY", "LC_NUMERIC", "LC_TIME", "SYSTEMROOT", "WINDIR",
    # Windows profile roots: HOME is usually unset in Windows shells, so
    # without these the official server has no home directory at all and
    # dies at startup before answering initialize (verified on hosted
    # windows-2022/windows-11-arm: full env OK, filtered env silent-timeout).
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
})


def _safe_auth_url(line: str) -> str | None:
    if not line.startswith(_PROMPT):
        return None
    candidate = line[len(_PROMPT):].strip()
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in candidate):
        raise LoginError("Server supplied an invalid login URL; refused.")
    try:
        url = urlsplit(candidate)
        if (url.scheme != "https" or url.hostname != "accounts.google.com"
                or url.username is not None or url.password is not None
                or url.port not in (None, 443) or url.fragment
                or url.path not in ("/o/oauth2/auth", "/o/oauth2/v2/auth")):
            raise ValueError
        query = parse_qs(url.query, strict_parsing=True, keep_blank_values=True)
        forbidden = {"code", "access_token", "refresh_token", "id_token", "client_secret", "code_verifier"}
        if forbidden.intersection(key.lower() for key in query):
            raise ValueError
        redirect_values = query.get("redirect_uri", [])
        if len(redirect_values) != 1:
            raise ValueError
        redirect = urlsplit(redirect_values[0])
        if (redirect.scheme != "http" or redirect.hostname != "127.0.0.1"
                or redirect.port is None or not 1 <= redirect.port <= 65535
                or redirect.username is not None or redirect.password is not None
                or redirect.path != "/" or redirect.query or redirect.fragment):
            raise ValueError
        if query.get("response_type") != ["code"] or not query.get("client_id"):
            raise ValueError
    except (TypeError, ValueError):
        raise LoginError("Server supplied an invalid login URL; refused.") from None
    return candidate


_ISOLATED_HOME_ENV = "HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME"
# Same opt-out tokens as the engines' three-mode policy (issue #182).
_ISOLATED_HOME_OPT_OUTS = frozenset({"0", "false", "off", "disabled"})


def _create_default_isolated_home() -> str:
    """The same default isolated home the engines create for non-mux launches.

    Hermes runtime (or a Hermes CLI child carrying ``HERMES_HOME``):
    ``<home>/plugin-data/antigravity-acp/isolated-home``. Standalone:
    ``${XDG_STATE_HOME:-~/.local/state}/hermes-antigravity-acp/isolated-home``.
    Created ``0700``. Vendor credential files are never read or copied into it.
    """
    base: Path | None = None
    try:
        from hermes_constants import get_hermes_home as _resolve_home

        base = Path(_resolve_home())
    except Exception:
        base = None
    if base is None:
        configured = str(os.environ.get("HERMES_HOME", "") or "").strip()
        if configured:
            base = Path(os.path.expandvars(os.path.expanduser(configured)))
    if base is not None:
        target = base / "plugin-data" / "antigravity-acp" / "isolated-home"
    else:
        xdg_state = str(os.environ.get("XDG_STATE_HOME", "") or "").strip()
        state_root = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
        target = state_root / "hermes-antigravity-acp" / "isolated-home"
    try:
        target.mkdir(parents=True, exist_ok=True)
        target.chmod(0o700)
    except OSError:
        raise LoginError(
            "The default isolated home could not be created; login refused. "
            f"Fix the path or set {_ISOLATED_HOME_ENV}=0."
        ) from None
    return str(target)


def _resolve_isolated_home(*, override: str | None = None) -> str | None:
    """Resolve the isolated home this login authenticates into (issue #182).

    Mirrors the engines' three-mode policy. An explicit ``--isolated-home``
    override wins and is created ``0700`` when missing; opt-out tokens disable
    isolation; an explicit absolute path is validated fail-closed (it must
    already exist, like the engines require); unset falls back to the same
    default isolated home the engines create. Returns None when isolation is
    off. Never reads or copies vendor credential files.
    """
    if override is not None and override.strip():
        candidate = Path(override.strip()).expanduser()
        if not candidate.is_absolute():
            raise LoginError("--isolated-home must be an absolute directory path.")
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            candidate.chmod(0o700)
        except OSError:
            raise LoginError(
                "--isolated-home could not be created as a 0700 directory."
            ) from None
        return str(candidate.resolve())
    raw = str(os.environ.get(_ISOLATED_HOME_ENV, "") or "").strip()
    if not raw:
        return _create_default_isolated_home()
    if raw.lower() in _ISOLATED_HOME_OPT_OUTS:
        return None
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        raise LoginError(
            f"{_ISOLATED_HOME_ENV} must be an absolute directory path; login refused."
        )
    if not candidate.is_dir():
        raise LoginError(
            f"{_ISOLATED_HOME_ENV} points to a missing or non-directory path; login refused."
        )
    return str(candidate.resolve())


def _child_env(*, isolated_home: str | None = None) -> dict[str, str]:
    # No ambient provider keys, mux control variables, or session identifiers.
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_KEYS}
    home = isolated_home if isolated_home is not None else _resolve_isolated_home()
    if home:
        env["HOME"] = home
        env["GEMINI_HOME"] = str(Path(home) / ".gemini")
    return env


def _port_from_auth_url(auth_url: str) -> int | None:
    """The loopback port the vendor server bound on THIS host.

    ``_safe_auth_url`` has already refused anything whose ``redirect_uri`` is
    not exactly one ``http://127.0.0.1:<port>/``, so this only re-reads that
    validated port. Returns ``None`` for any other shape instead of raising:
    it runs mid-authentication, where a formatting bug must never abort a
    login that would otherwise succeed.
    """
    try:
        redirect_values = parse_qs(urlsplit(auth_url).query).get("redirect_uri", [])
        if len(redirect_values) != 1:
            return None
        return urlsplit(redirect_values[0]).port
    except (AttributeError, TypeError, ValueError):
        return None


def _reachable_host() -> str:
    """An address another machine can reach this host on, or ``"<host>"``.

    The default route's source address is the address a peer would use.
    ``hostname -I`` is deliberately not consulted: it is missing on macOS and
    minimal containers, and on Linux it lists bridge/VPN addresses first, so
    the first token is often one no peer can reach. When the probe is
    unavailable the placeholder keeps the printed command usable.
    """
    try:
        probe = subprocess.run(["ip", "route", "get", "192.0.2.1"],
                               capture_output=True, text=True, timeout=5)
        tokens = probe.stdout.split() if probe.returncode == 0 else []
        if "src" in tokens:
            address = tokens[tokens.index("src") + 1]
            if address and not address.startswith("127."):
                return address
    except (OSError, IndexError, subprocess.SubprocessError):
        pass
    return "<host>"


def _tunnel_guidance(auth_url: str, expires_in: float) -> list[str] | None:
    """Printable instructions for reaching a loopback-only login port from elsewhere.

    The OAuth callback is ``http://127.0.0.1:<port>/`` bound on the machine
    running this script, so a browser anywhere else resolves 127.0.0.1 to
    itself and delivers the authorization code to a dead port. Returns ``None``
    when the port cannot be read. Never repeats the auth URL (it carries a live
    authorization code) and never names a vendor credential file.

    Advisory only: never raises, because it is appended mid-authentication.
    """
    port = _port_from_auth_url(auth_url)
    if port is None:
        return None
    try:
        user = os.environ.get("USER") or os.environ.get("LOGNAME") or "<user>"
        return [
            "",
            "Listening on 127.0.0.1:%d — reachable only from THIS machine." % port,
            "If your browser runs elsewhere, forward the port first, from the machine",
            "with the browser, and leave it open until this command finishes:",
            "",
            "    ssh -N -L %d:127.0.0.1:%d %s@%s" % (port, port, user, _reachable_host()),
            "",
            "Then open the URL above there. The browser's 'authentication successful'",
            "page appears even when the code never arrives, so wait for this command's",
            "own completion line:",
            "",
            "    Official ACP authenticate completed. Model inference was not run.",
            "",
            "A timeout instead means the code never reached this machine. This URL",
            "expires in %d seconds and the port changes on every run."
            % int(max(expires_in, 0)),
            "",
        ]
    except Exception:
        # Advisory text only; it must never take down authentication.
        return None


def _show_login_url(output: TextIO, auth_url: str, expires_in: float) -> None:
    """Print the sign-in URL, then (best effort) how to reach its loopback port.

    The banner line stays first and byte-identical to the pre-hint output.
    """
    output.write("Open this Google sign-in URL privately in your browser:\n" + auth_url + "\n")
    guidance = _tunnel_guidance(auth_url, expires_in)
    if guidance:
        output.write("\n".join(guidance))
    output.flush()


def run_login(command: list[str], *, env: dict[str, str], method: str,
              timeout: float, output: TextIO,
              confirm_method=None) -> None:
    """Run the bounded stdio exchange; the command list is caller-validated.

    No server text is printed except a validated Google authorization URL to
    the user's terminal. Terminal recording or browser history may retain
    that URL. ``confirm_method`` receives the server's advertised method ids
    after ``initialize``; the requested method must be among them.
    """
    if not method or not isinstance(method, str):
        raise LoginError("An authentication method must be requested.")
    if not 0 < timeout <= 3600:
        raise LoginError("Invalid login timeout.")
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
    except OSError:
        raise LoginError("Could not start the official ACP server.") from None
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    child_in, child_out, child_err = proc.stdin, proc.stdout, proc.stderr
    events: queue.Queue[tuple[str, str | None]] = queue.Queue(maxsize=128)
    overflow = threading.Event()

    def emit(source: str, line: str | None) -> None:
        try:
            events.put_nowait((source, line))
        except queue.Full:
            overflow.set()

    def pump(source: str, stream: TextIO) -> None:
        try:
            while True:
                line = stream.readline(_MAX_LINE + 1)
                if not line:
                    break
                if len(line) > _MAX_LINE or not line.endswith("\n"):
                    overflow.set()
                    break
                emit(source, line)
        finally:
            emit(source, None)

    threads = [threading.Thread(target=pump, args=(name, stream), daemon=True)
               for name, stream in (("stdout", child_out), ("stderr", child_err))]
    for thread in threads:
        thread.start()

    def send(identifier: int, rpc_method: str, params: dict) -> None:
        try:
            child_in.write(json.dumps({"jsonrpc": "2.0", "id": identifier,
                                       "method": rpc_method, "params": params}) + "\n")
            child_in.flush()
        except (OSError, ValueError):
            raise LoginError("Official ACP server stopped before login completed.") from None

    deadline = time.monotonic() + timeout
    phase = "initialize"
    shown_url = False
    success = False
    auth_sent = False
    reported: LoginError | None = None
    try:
        send(1, "initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False},
                                   "terminal": False},
            "clientInfo": {"name": "antigravity-acp-login", "version": "1.0"},
        })
        while not success:
            if overflow.is_set():
                raise LoginError("Official ACP server output exceeded safety limits.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LoginError("Login timed out; no automatic retry was attempted.")
            try:
                source, line = events.get(timeout=remaining)
            except queue.Empty:
                raise LoginError("Login timed out; no automatic retry was attempted.") from None
            if line is None:
                if source == "stdout":
                    raise LoginError("Official ACP server stopped before login completed.")
                continue
            if source == "stderr":
                url = _safe_auth_url(line)
                if url is not None:
                    if phase != "authenticate" or shown_url:
                        raise LoginError("Unexpected login URL; refused.")
                    _show_login_url(output, url, deadline - time.monotonic())
                    shown_url = True
                continue
            try:
                message = json.loads(line)
            except (ValueError, TypeError):
                raise LoginError("Official ACP server returned malformed protocol data.") from None
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                raise LoginError("Official ACP server returned malformed protocol data.")
            expected = 1 if phase == "initialize" else 2
            if type(message.get("id")) is not int or message["id"] != expected:
                raise LoginError("Unexpected ACP protocol message; login refused.")
            if "error" in message or not isinstance(message.get("result"), dict):
                raise LoginError("Official ACP server did not complete the requested step.")
            result = message["result"]
            if phase == "initialize":
                version = result.get("protocolVersion")
                methods = result.get("authMethods")
                if (type(version) is not int or version not in _SUPPORTED_PROTOCOL_VERSIONS
                        or not isinstance(methods, list)):
                    raise LoginError("Official ACP server returned an unsupported initialize result.")
                advertised = [
                    str(entry.get("id") or "")
                    for entry in methods if isinstance(entry, dict)
                ]
                if callable(confirm_method):
                    confirm_method(advertised)
                if method not in advertised:
                    raise LoginError("Requested authentication method is not advertised.")
                phase = "authenticate"
                auth_sent = True
                send(2, "authenticate", {"methodId": method})
            else:
                success = True
    except LoginError as exc:
        if auth_sent:
            reported = LoginError(
                f"{exc} Authentication may have completed; check before retrying."
            )
        else:
            reported = exc
        raise reported from None
    finally:
        cleanup_failed = False
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except (subprocess.TimeoutExpired, OSError):
                    cleanup_failed = True
            except OSError:
                cleanup_failed = True
        for thread in threads:
            thread.join(timeout=2)
        try:
            child_in.close()
        except (OSError, ValueError):
            pass
        for stream, thread in zip((child_out, child_err), threads):
            # Closing a TextIOWrapper while another thread is blocked reading
            # can itself hang on its internal lock. Leave it to process exit.
            if thread.is_alive():
                cleanup_failed = True
            else:
                stream.close()
        if cleanup_failed:
            if success:
                # The authenticate response arrived before cleanup hung on a
                # pipe handle still held open by a server child process
                # (normal on Windows). The outcome is known; surfacing the
                # same failure text as a real failure sends users into
                # needless retries.
                output.write(
                    "Warning: server process cleanup was incomplete; "
                    "authentication itself completed.\n"
                )
            elif reported is not None:
                raise LoginError(
                    f"{reported} (server cleanup was also incomplete)"
                ) from None
            else:
                raise LoginError(
                    "Server cleanup did not complete; authentication outcome "
                    "may be unknown. Check before retrying."
                ) from None
    # Process any stderr lines that raced the final JSON-RPC response. This is
    # important for validating a promptly exiting server, including tests.
    while not events.empty():
        source, line = events.get_nowait()
        if source == "stderr" and line is not None:
            try:
                url = _safe_auth_url(line)
            except LoginError:
                raise LoginError(
                    "A login URL was refused after the server response; "
                    "authentication may have completed. Check before retrying."
                ) from None
            if url is not None:
                if phase != "authenticate" or shown_url:
                    raise LoginError(
                        "Unexpected login URL after the server response; "
                        "authentication may have completed. Check before retrying."
                    )
                _show_login_url(output, url, deadline - time.monotonic())
                shown_url = True
    if overflow.is_set():
        raise LoginError(
            "Official ACP server output exceeded safety limits; "
            "authentication may have completed. Check before retrying."
        )


def _launcher_name() -> str:
    return "antigravity-acp-official.cmd" if os.name == "nt" else "antigravity-acp-official"


def _managed_launcher_bodies(target: str, args: tuple[str, ...] | list[str]) -> set[str]:
    """Exactly the launcher bodies the official installer writes (POSIX + cmd).

    Mirrors scripts/install_official._launcher_variants; a launcher is only
    ever spawned when its full text is one of these byte-for-byte.
    """
    if os.name == "nt":
        joined = " ".join(args)
        return {
            f'@echo off\nREM managed by hermes-antigravity-acp\n"{target}" {joined} %*\n',
            f'@echo off\n"{target}" {joined} %*\n',
        }
    quoted_target = target.replace("'", "'\\''")
    quoted_args = " ".join("'" + arg.replace("'", "'\\''") + "'" for arg in args)
    suffix = f" {quoted_args}" if quoted_args else ""
    command = f"exec '{quoted_target}'{suffix} \"$@\"\n"
    return {
        f"#!/bin/sh\n{_MANAGED_MARKER}\n{command}",
        f"#!/bin/sh\n{command}",
    }


@dataclass(frozen=True)
class _DistributionPin:
    url: str
    executable: str
    sha256: str
    args: tuple[str, ...] = ()


_PUBLISHER_VERSION = "1.5.2"
_PUBLISHER_PINS: dict[tuple[str, str], _DistributionPin] = {
    ("linux", "x86_64"): _DistributionPin(
        url=(
            "https://dl.google.com/agy-extensions/releases/linux/"
            f"agy-acp-server-{_PUBLISHER_VERSION}-linux-x86_64.zip"
        ),
        executable="agy_acp_server.par",
        sha256="99dd8612450805011619d7b8447ce374c289e00549d8557f36790e1dd6256852",
        args=("--uid=",),
    ),
    ("linux", "aarch64"): _DistributionPin(
        url=(
            "https://dl.google.com/agy-extensions/releases/linux/"
            f"agy-acp-server-{_PUBLISHER_VERSION}-linux-arm64.zip"
        ),
        executable="agy_acp_server.par",
        sha256="e729e05ef54ef0763e48900032466b47fa7c9939cde257f93ba49410ab577acb",
        args=("--uid=",),
    ),
    ("darwin", "arm64"): _DistributionPin(
        url=(
            "https://dl.google.com/agy-extensions/releases/macos/"
            f"agy-acp-server-{_PUBLISHER_VERSION}-darwin-arm64.zip"
        ),
        executable="agy_acp_server.par",
        sha256="123a16d5c40a8ac99e20f01a62b68dd860fd96b1c528dfb8eaa37ca8733d4845",
        args=(),
    ),
    ("windows", "amd64"): _DistributionPin(
        url=(
            "https://dl.google.com/agy-extensions/releases/windows/"
            f"agy-acp-server-{_PUBLISHER_VERSION}-windows-x86_64.zip"
        ),
        executable="agy_acp_server.exe",
        sha256="5cbadd4f4df698572473d8890fc26ec2dc1724501f06e3a963941daec2bd21d6",
        args=(),
    ),
    ("windows", "arm64"): _DistributionPin(
        url=(
            "https://dl.google.com/agy-extensions/releases/windows/"
            f"agy-acp-server-{_PUBLISHER_VERSION}-windows-arm64.zip"
        ),
        executable="agy_acp_server.exe",
        sha256="8a4b2ea8df2ffefae33309348752e9119d21a6d36090c0eb48631c2e8f5781ab",
        args=(),
    ),
}


def _normalize_platform(system: str | None = None, machine: str | None = None) -> tuple[str, str]:
    import platform as _platform

    sys_name = (system or _platform.system()).strip().lower()
    mach_name = (machine or _platform.machine()).strip().lower()
    aliases = {
        "x86-64": "amd64" if sys_name == "windows" else "x86_64",
        "x64": "amd64" if sys_name == "windows" else "x86_64",
        "x86_64": "amd64" if sys_name == "windows" else "x86_64",
        "amd64": "amd64" if sys_name == "windows" else "x86_64",
        "aarch64": "arm64" if sys_name in {"darwin", "windows"} else "aarch64",
        "arm64": "arm64" if sys_name in {"darwin", "windows"} else "aarch64",
    }
    return sys_name, aliases.get(mach_name, mach_name)


def _registry_path() -> Path:
    """The publisher-pin registry source for this driver.

    Repository checkout by default; ``HERMES_ANTIGRAVITY_ACP_REGISTRY`` may
    point at an explicit registry file (used by offline tests and by any
    packaging layout that vendors the pin beside the plugin).
    """
    override = os.environ.get("HERMES_ANTIGRAVITY_ACP_REGISTRY", "").strip()
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[2] / "antigravity_acp" / "registry.py"


def _load_publisher_pins() -> dict[str, dict[tuple[str, str], _DistributionPin]]:
    """``{version: {(system, machine): DistributionPin}}`` from registry or embedded pins.

    When running inside an installed plugin without a repository checkout,
    the trustworthy publisher pins embedded in this plugin are used.
    ``HERMES_ANTIGRAVITY_ACP_REGISTRY`` may point to an explicit registry file
    (used by offline tests and custom layouts); missing explicit registry files
    fail closed.
    """
    override = os.environ.get("HERMES_ANTIGRAVITY_ACP_REGISTRY", "").strip()
    if override:
        registry_path = Path(override).expanduser()
        if not registry_path.is_file():
            raise LoginError("Publisher pin registry is unavailable; login refused.")
    else:
        registry_path = _registry_path()

    if registry_path.is_file():
        try:
            source = registry_path.read_text(encoding="utf-8")
            namespace: dict = {}
            exec(compile(source, str(registry_path), "exec"), namespace)
            version = str(namespace["VERSION"])
            raw_dists = namespace["_DISTRIBUTIONS"]
            pins: dict[tuple[str, str], _DistributionPin] = {}
            for key, dist in raw_dists.items():
                pins[key] = _DistributionPin(
                    url=getattr(dist, "url", ""),
                    executable=dist.executable,
                    sha256=dist.sha256,
                    args=tuple(getattr(dist, "args", ())),
                )
            return {version: pins}
        except (OSError, UnicodeError, SyntaxError, KeyError, TypeError, ValueError):
            raise LoginError("Publisher pin registry is unreadable; login refused.") from None

    return {_PUBLISHER_VERSION: dict(_PUBLISHER_PINS)}


def _pinned_digests() -> dict[str, dict[str, str]]:
    """``{version: {executable: sha256}}`` view from the publisher pin registry."""
    pins = _load_publisher_pins()
    return {
        version: {dist.executable: dist.sha256 for dist in dists.values()}
        for version, dists in pins.items()
    }


def _find_or_acquire_archive(version_dir: Path, dist: _DistributionPin) -> Path | None:
    """Find a retained, publisher-pinned archive without network access."""
    import hashlib as _hashlib
    import urllib.parse as _urlparse

    expected_sha = dist.sha256.strip().lower()
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        return None

    candidate_names: list[str] = []
    if dist.url:
        parsed_name = Path(_urlparse.urlsplit(dist.url).path).name
        if parsed_name:
            candidate_names.append(parsed_name)
    candidate_names.extend(["official.zip", "archive.zip"])

    candidates: list[Path] = [version_dir / name for name in candidate_names]
    if version_dir.is_dir():
        for p in sorted(version_dir.iterdir()):
            if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".zip":
                if p not in candidates:
                    candidates.append(p)

    for candidate in candidates:
        if candidate.is_file() and not candidate.is_symlink():
            try:
                digest = _hashlib.sha256()
                with candidate.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() == expected_sha:
                    return candidate
            except OSError:
                continue

    # Login must never download or replace files implicitly.
    return None


def _verify_binary_against_archive(
    target: Path, archive_path: Path, executable_name: str
) -> bool:
    """Verify that target executable bytes match the publisher archive member."""
    import zipfile as _zipfile

    try:
        with _zipfile.ZipFile(archive_path) as zf:
            members = [
                m
                for m in zf.infolist()
                if not m.is_dir() and Path(m.filename).name == executable_name
            ]
            if len(members) != 1:
                return False
            with zf.open(members[0]) as archived, target.open("rb") as installed:
                while True:
                    chunk = archived.read(1024 * 1024)
                    if chunk != installed.read(1024 * 1024):
                        return False
                    if not chunk:
                        return True
    except (OSError, _zipfile.BadZipFile, KeyError, RuntimeError):
        return False


def _resolve_official_command() -> tuple[list[str], list[str]]:
    """The installer-managed official launcher and its recorded extra args.

    The launcher is accepted only when its exact text is a body the official
    installer writes for a binary that (a) sits at the installer's versioned
    path, (b) matches the publisher's pinned archive executable byte-for-byte,
    and (c) whose archive matches the verified publisher SHA-256 pin. Returns
    (spawn_command, launcher_extra_args).
    """
    command = str(Path.home() / ".local" / "bin" / _launcher_name())
    launcher = Path(command)
    if not launcher.is_file() or launcher.is_symlink():
        raise LoginError("Official ACP launcher is missing; run the project installer first.")
    try:
        raw = launcher.read_bytes().decode("utf-8")
    except (OSError, UnicodeError):
        raise LoginError("Official ACP launcher is unreadable; login refused.") from None
    texts = {raw, raw.replace("\r\n", "\n")}

    pins = _load_publisher_pins()
    missing_archive = False
    verified_archive = False
    prefix = Path.home() / ".local" / "opt" / "antigravity-acp"
    for version, dists in pins.items():
        version_dir = prefix / version
        if version_dir.is_symlink() or not version_dir.is_dir():
            continue
        dist = dists.get(_normalize_platform())
        if dist is None:
            continue
        target = version_dir / dist.executable
        if target.is_symlink() or not target.is_file():
            continue
        archive_path = _find_or_acquire_archive(version_dir, dist)
        if archive_path is None:
            missing_archive = True
            continue
        verified_archive = True
        if not _verify_binary_against_archive(target, archive_path, dist.executable):
            continue
        for args in _candidate_launch_args(target):
            for body in _managed_launcher_bodies(str(target), args):
                if body in texts:
                    # Windows CreateProcess cannot execute a .cmd directly.
                    # After validating it, start the pinned executable itself.
                    if os.name == "nt":
                        return [str(target), *args], list(args)
                    return [command], list(args)
    if missing_archive and not verified_archive:
        raise LoginError("Verified official ACP archive is missing or invalid; run the project installer again.")
    raise LoginError("Official ACP launcher is not managed; login refused.")


def _candidate_launch_args(target: Path) -> tuple[tuple[str, ...], ...]:
    """Launcher argument sets this project's installers have shipped.

    Historical plus current contracts: no-args (user-scoped generic install)
    and the ``--uid=`` registry form. The launcher text must match one of
    these bodies byte-for-byte; unknown shapes are refused.
    """
    return ((), ("--uid=",))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default=None,
                        help="ACP authentication method id; defaults to oauth-personal "
                             "and is always re-validated against the server's advertised methods.")
    parser.add_argument("--timeout", type=float, default=330.0)
    parser.add_argument("--isolated-home", default=None,
                        help="Absolute directory to authenticate into (the isolated home); "
                             "overrides HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME. Created 0700 "
                             "when missing.")
    args = parser.parse_args(argv)
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("Interactive terminal required; unattended login is refused.", file=sys.stderr)
        return 2
    if any(os.environ.get(key, "").strip() for key in (
        "HERMES_ANTIGRAVITY_ACP_COMMAND", "HERMES_ANTIGRAVITY_ACP_ARGS",
    )):
        print("Custom ACP command is set; select a direct official server instead.", file=sys.stderr)
        return 2
    plugin_dir = Path(__file__).resolve().parent
    if any((plugin_dir / name).exists() or (plugin_dir / name).is_symlink()
           for name in ("launch_config.json", "par.txt")):
        print("Custom provider launch configuration detected; direct login refused.", file=sys.stderr)
        return 2
    method = args.method or "oauth-personal"
    try:
        isolated_home = _resolve_isolated_home(override=args.isolated_home)
    except LoginError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("The official server performs login and manages its own credentials.")
    if isolated_home:
        print(f"This login authenticates into the isolated home: {isolated_home}")
        print("Existing vendor credentials are never copied into it; after the "
              "default-isolation upgrade this is a one-time attended re-login.")
    else:
        print("Isolation is opted out for this login "
              f"({_ISOLATED_HOME_ENV} opt-out); the server uses the regular home.")
    print("Confirm that this route is permitted by your Google terms before continuing.")
    print("Do not share the login URL or record the terminal. No model prompt is sent.")
    try:
        if input("Type LOGIN to continue: ").strip() != "LOGIN":
            print("Login cancelled.")
            return 1
        command, _ = _resolve_official_command()
        run_login(command, env=_child_env(isolated_home=isolated_home), method=method,
                  timeout=args.timeout, output=sys.stdout)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        # Vendor output and exception text are not trusted.
        message = str(exc) if isinstance(exc, LoginError) else "Login could not be completed."
        print(message, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Login interrupted. If the server started, authentication may "
              "have completed; check before retrying.", file=sys.stderr)
        return 130
    print("Official ACP authenticate completed. Model inference was not run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
