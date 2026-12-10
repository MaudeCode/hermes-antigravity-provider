"""HAP-11: provision Google's native ``agy`` CLI from its release manifest, SHA-512 verified.

Every download comes from a loopback HTTP origin serving synthetic manifests and payloads:
zero outbound network, zero real downloads.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import pytest

from ._support import PLUGIN_DIR, ROOT

AGY = b"#!/bin/sh\necho native agy\n"
AGY_NAME = "agy.exe" if os.name == "nt" else "agy"
MANIFEST_ENV = "HERMES_ANTIGRAVITY_ACP_NATIVE_AGY_MANIFEST_URL"


def _tarball(members: list[tuple[str, bytes | str]]) -> bytes:
    """A ``.tar.gz``; a ``str`` member body is a symlink target."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, body in members:
            info = tarfile.TarInfo(name)
            if isinstance(body, str):
                info.type, info.linkname = tarfile.SYMTYPE, body
                tar.addfile(info)
            else:
                info.size, info.mode = len(body), 0o755
                tar.addfile(info, io.BytesIO(body))
    return buffer.getvalue()


ARCHIVE = _tarball([("antigravity", AGY)])


class _Origin:
    """Loopback HTTP origin with fixed routes; records each requested path. ``gate`` holds payload replies."""

    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, dict[str, str], bytes]] = {}
        self.requests: list[str] = []
        self.gate = threading.Event()
        self.gate.set()
        self.payload_held = threading.Event()
        origin = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - http.server API
                origin.requests.append(self.path)
                if not self.path.endswith(".json"):
                    origin.payload_held.set()
                    origin.gate.wait(30)
                status, headers, body = origin.routes.get(self.path, (404, {}, b""))
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def publish(self, payload: bytes = ARCHIVE, *, name: str = "agy.tar.gz", sha512: str | None = None,
                manifest: str = "/manifest.json", payload_url: str | None = None) -> str:
        self.routes["/" + name] = (200, {}, payload)
        body = {"version": "1.5.28", "url": payload_url or f"{self.url}/{name}",
                "sha512": sha512 or hashlib.sha512(payload).hexdigest()}
        self.routes[manifest] = (200, {"Content-Type": "application/json"}, json.dumps(body).encode())
        return self.url + manifest

    def close(self) -> None:
        self.gate.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(10)


@pytest.fixture
def origin(monkeypatch):
    for var in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.delenv(MANIFEST_ENV, raising=False)
    server = _Origin()
    yield server
    server.close()


@pytest.fixture
def installer():
    return importlib.import_module("antigravity_acp_mcp.native_agy_installer")


def _load_installer_copy(name: str):
    """A second, independent load of the installer: its own in-process lock, like another process."""
    spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / "native_agy_installer.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("system", "machine", "musl", "key"),
    [
        ("Darwin", "arm64", False, "darwin_arm64"),
        ("Darwin", "x86_64", False, "darwin_amd64"),
        ("Linux", "x86_64", False, "linux_amd64"),
        ("Linux", "aarch64", False, "linux_arm64"),
        ("Linux", "x86_64", True, "linux_amd64_musl"),
        ("Linux", "arm64", True, "linux_arm64_musl"),
        ("Windows", "AMD64", False, "windows_amd64"),
        ("Windows", "ARM64", False, "windows_arm64"),
    ],
)
def test_platform_key_names_googles_manifest(installer, system, machine, musl, key):
    assert installer.platform_key(system, machine, musl=musl) == key


def test_platform_key_refuses_an_unpublished_platform(installer):
    with pytest.raises(installer.NativeAgyInstallError, match="no native agy build for freebsd/x86_64"):
        installer.platform_key("FreeBSD", "x86_64", musl=False)


@pytest.mark.parametrize("name", ["agy.tar.gz", "antigravity"])  # archive, flat binary
def test_ensure_installs_the_verified_binary_once(installer, origin, tmp_path, name):
    manifest = origin.publish(ARCHIVE if name.endswith(".tar.gz") else AGY, name=name)
    target_dir = tmp_path / "bin"

    agy = installer.ensure_native_agy_installed(tmp_path / "hermes", target_dir=target_dir, manifest_url=manifest)

    assert agy == target_dir / AGY_NAME
    assert agy.read_bytes() == AGY
    if os.name != "nt":
        assert stat.S_IMODE(agy.stat().st_mode) == 0o755
    assert sorted(p.name for p in target_dir.iterdir()) == [AGY_NAME]  # no staging file left behind
    assert installer.ensure_native_agy_installed(tmp_path / "hermes", target_dir=target_dir, manifest_url=manifest) == agy
    assert origin.requests == ["/manifest.json", "/" + name]  # an installed agy is never downloaded again


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("sha512_mismatch", "SHA-512 mismatch"),
        ("malformed_manifest", "manifest sha512"),
        ("untrusted_host", "untrusted payload URL"),
        ("cross_host_redirect", "cross-host redirect"),
        ("tar_traversal", "unsafe archive member"),
        ("tar_symlink", "unsafe archive member"),
    ],
)
def test_untrusted_payload_fails_closed_without_touching_agy(installer, origin, tmp_path, monkeypatch, case, reason):
    target_dir = tmp_path / "bin"
    target_dir.mkdir()
    existing = target_dir / AGY_NAME
    existing.write_bytes(b"previous agy")
    manifest: str | None = origin.publish()
    if case == "sha512_mismatch":
        origin.publish(sha512=hashlib.sha512(b"other bytes").hexdigest())
    elif case == "malformed_manifest":
        origin.publish(sha512=hashlib.sha512(ARCHIVE).hexdigest().upper())
    elif case == "untrusted_host":  # the default (Google) manifest pins the payload host
        monkeypatch.setattr(installer, "MANIFEST_BASE", origin.url + "/manifests/")
        origin.publish(manifest=f"/manifests/{installer.platform_key()}.json")
        manifest = None
    elif case == "cross_host_redirect":
        port = origin.server.server_address[1]
        origin.routes["/agy.tar.gz"] = (302, {"Location": f"http://localhost:{port}/moved.tar.gz"}, b"")
        origin.routes["/moved.tar.gz"] = (200, {}, ARCHIVE)
    elif case == "tar_traversal":
        origin.publish(_tarball([("../antigravity", AGY)]))
    else:
        origin.publish(_tarball([("antigravity", "/bin/sh")]))

    with pytest.raises(installer.NativeAgyInstallError, match=reason):
        installer.install_native_agy(target_dir, manifest_url=manifest)

    assert existing.read_bytes() == b"previous agy"
    assert sorted(p.name for p in target_dir.iterdir()) == [AGY_NAME]
    assert "/moved.tar.gz" not in origin.requests


@pytest.mark.parametrize(
    "separate_process",
    [False, pytest.param(True, marks=pytest.mark.skipif(os.name == "nt", reason="lockfile is POSIX flock"))],
)
def test_concurrent_ensure_calls_download_once(installer, origin, tmp_path, separate_process):
    manifest = origin.publish()
    hermes_home, target_dir = tmp_path / "hermes", tmp_path / "bin"
    other = _load_installer_copy("native_agy_installer_other") if separate_process else installer
    origin.gate.clear()
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(installer.ensure_native_agy_installed, hermes_home, target_dir=target_dir,
                            manifest_url=manifest)
        try:
            assert origin.payload_held.wait(30)  # the first install holds the lock mid-download
            second = pool.submit(other.ensure_native_agy_installed, hermes_home, target_dir=target_dir,
                                 manifest_url=manifest)
            assert not wait([second], timeout=0.3).done  # waits on the install lock
            assert origin.requests == ["/manifest.json", "/agy.tar.gz"]
        finally:
            origin.gate.set()
        assert first.result(30) == second.result(30) == target_dir / AGY_NAME
    assert origin.requests == ["/manifest.json", "/agy.tar.gz"]
    assert (hermes_home / "cache" / "agy-install.lock").is_file()


class _Launched(Exception):
    pass


@pytest.fixture(autouse=True)
def _clean_launch_state(monkeypatch):
    """No ambient launcher override, and no failed-install memo left by an earlier test."""
    for key in list(os.environ):
        if key.startswith("HERMES_ANTIGRAVITY_ACP_") and key != "HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME":
            monkeypatch.delenv(key)
    monkeypatch.setattr(importlib.import_module("antigravity_acp_mcp.client"), "_native_agy_install_failed", False)


def _parked_turn(monkeypatch, *, official_installed: bool):
    """Run one parked turn on the default launcher; returns the captured launch or raises the turn's error."""
    parked = importlib.import_module("antigravity_acp_mcp.client")
    importlib.import_module("antigravity_acp_mcp.plugin_config").reset_cache()
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_PREFER_NATIVE_AGY_CLI", "1")
    local_bin = Path.home() / ".local" / "bin"
    if official_installed:
        local_bin.mkdir(parents=True, exist_ok=True)
        official = local_bin / "antigravity-acp-official"
        official.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        official.chmod(0o755)
    launched: list[tuple[str, list[str]]] = []

    def capture(command, args, **_kwargs):
        launched.append((command, list(args)))
        raise _Launched

    monkeypatch.setattr(parked, "_registry", capture)
    client = parked.AntigravityAcpMcpClient()
    with pytest.raises(_Launched):
        client._create_chat_completion(model="m", messages=[{"role": "user", "content": "hi"}])
    return launched[0]


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher scripts")
def test_parked_turn_auto_installs_native_agy_and_launches_agy_acp(origin, monkeypatch):
    monkeypatch.setenv(MANIFEST_ENV, origin.publish())

    command, args = _parked_turn(monkeypatch, official_installed=False)

    agy = Path.home() / ".local" / "bin" / "agy"
    assert command == str(agy)
    assert agy.read_bytes() == AGY
    assert args[0] == "acp" and args[-2:] == ["--agent", "hermes-parked"]  # HAP-9 isolation applies
    assert origin.requests == ["/manifest.json", "/agy.tar.gz"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher scripts")
def test_parked_turn_falls_back_to_the_pinned_launcher_when_auto_install_fails(origin, monkeypatch):
    monkeypatch.setenv(MANIFEST_ENV, origin.publish(sha512=hashlib.sha512(b"other bytes").hexdigest()))

    command, _args = _parked_turn(monkeypatch, official_installed=True)
    again, _args = _parked_turn(monkeypatch, official_installed=True)

    assert command == again == str(Path.home() / ".local" / "bin" / "antigravity-acp-official")
    assert not (Path.home() / ".local" / "bin" / "agy").exists()
    assert origin.requests == ["/manifest.json", "/agy.tar.gz"]  # the failed install is not retried every turn


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher scripts")
def test_parked_turn_without_any_launcher_reports_the_failed_install(origin, monkeypatch):
    monkeypatch.setenv(MANIFEST_ENV, origin.publish(sha512=hashlib.sha512(b"other bytes").hexdigest()))
    error = importlib.import_module("antigravity_acp_mcp.conversation").ProviderError

    with pytest.raises(error, match="could not install the native agy CLI.*SHA-512 mismatch"):
        _parked_turn(monkeypatch, official_installed=False)


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher scripts")
@pytest.mark.parametrize("opt_out", ["setting", "pytest_without_manifest_override"])
def test_parked_turn_skips_auto_install_when_disabled(origin, monkeypatch, opt_out):
    if opt_out == "setting":
        monkeypatch.setenv(MANIFEST_ENV, origin.publish())
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_AUTO_INSTALL_NATIVE_AGY", "0")
    else:  # an unconfigured test run never reaches Google's real manifest
        monkeypatch.setattr(importlib.import_module("antigravity_acp_mcp.native_agy_installer"), "MANIFEST_BASE",
                            origin.url + "/manifests/")

    command, _args = _parked_turn(monkeypatch, official_installed=True)

    assert command == str(Path.home() / ".local" / "bin" / "antigravity-acp-official")
    assert origin.requests == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher scripts")
def test_install_official_native_agy_downloads_missing_agy_and_writes_the_managed_launcher(origin, tmp_path):
    spec = importlib.util.spec_from_file_location("hap11_login", ROOT / "hermes-plugin" / "antigravity-acp" / "login.py")
    assert spec is not None and spec.loader is not None
    login = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = login
    spec.loader.exec_module(login)
    bin_dir = tmp_path / "launchers"
    env = {**os.environ, MANIFEST_ENV: origin.publish()}

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "install_official.py"), "--native-agy",
         "--prefix", str(tmp_path / "opt"), "--bin-dir", str(bin_dir)],
        capture_output=True, text=True, check=False, env=env, timeout=60,
    )

    assert result.returncode == 0, result.stderr
    agy = Path.home() / ".local" / "bin" / "agy"
    assert agy.read_bytes() == AGY
    launcher = (bin_dir / "antigravity-acp-official").read_text(encoding="utf-8")
    assert launcher in login._managed_launcher_bodies(str(agy), ("acp",))
