"""HAP-11: install Google's native ``agy`` CLI from its first-party release manifest, SHA-512 verified.

Stdlib only and free of package-relative imports: ``scripts/install_official.py`` loads this file directly.
The manifest is the one Google's ``https://antigravity.google/cli/install.sh`` reads; once installed,
``agy`` updates itself.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import hmac
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath

try:
    import fcntl
except ImportError:  # Windows: the in-process lock alone serializes installs
    fcntl = None  # type: ignore[assignment]

MANIFEST_BASE = "https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/"
MANIFEST_URL_ENV = "HERMES_ANTIGRAVITY_ACP_NATIVE_AGY_MANIFEST_URL"
_TRUSTED_HOST = "storage.googleapis.com"
_TRUSTED_PATH = "/antigravity-public/antigravity-cli/"
_BINARY_NAMES = frozenset({"antigravity", "antigravity.exe"})
_ARCHES = {"x86_64": "amd64", "amd64": "amd64", "arm64": "arm64", "aarch64": "arm64"}
_TIMEOUT_SECONDS = 60.0
_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_PAYLOAD_BYTES = 1024 * 1024 * 1024
_install_lock = threading.Lock()


class NativeAgyInstallError(RuntimeError):
    """The native agy CLI could not be installed; the destination binary was left untouched."""


def _agy_name() -> str:
    return "agy.exe" if os.name == "nt" else "agy"


def default_target_dir() -> Path:
    return Path.home() / ".local" / "bin"


def platform_key(system: str | None = None, machine: str | None = None, *, musl: bool | None = None) -> str:
    """Google's manifest platform key (``darwin_arm64``, ``linux_amd64_musl``, ...) for this host."""
    os_name = (system or platform.system()).lower()
    arch_name = (machine or platform.machine()).lower()
    arch = _ARCHES.get(arch_name)
    if arch is None or os_name not in {"darwin", "linux", "windows"}:
        raise NativeAgyInstallError(f"no native agy build for {os_name}/{arch_name}")
    if os_name == "linux" and (bool(glob.glob("/lib/ld-musl-*")) if musl is None else musl):
        return f"{os_name}_{arch}_musl"
    return f"{os_name}_{arch}"


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if (old.scheme, old.netloc) != (new.scheme, new.netloc):
            raise NativeAgyInstallError(f"refusing cross-host redirect to {new.netloc or newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SameHostRedirects)


def _fetch_manifest(url: str, *, trusted: bool) -> tuple[str, str, str]:
    """``(version, payload_url, sha512)`` from a validated manifest."""
    try:
        with _opener.open(url, timeout=_TIMEOUT_SECONDS) as response:
            raw = response.read(_MAX_MANIFEST_BYTES + 1)
        manifest = json.loads(raw) if len(raw) <= _MAX_MANIFEST_BYTES else None
    except (OSError, ValueError) as exc:
        raise NativeAgyInstallError(f"could not read the agy release manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise NativeAgyInstallError("agy release manifest is not a JSON object")
    version, payload_url, sha512 = manifest.get("version"), manifest.get("url"), manifest.get("sha512")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z.+-]{0,63}", version):
        raise NativeAgyInstallError("agy release manifest version is missing or malformed")
    if not isinstance(sha512, str) or not re.fullmatch(r"[0-9a-f]{128}", sha512):
        raise NativeAgyInstallError("agy release manifest sha512 is not 128 lowercase hex characters")
    parts = urllib.parse.urlsplit(payload_url) if isinstance(payload_url, str) else None
    if parts is None or parts.scheme not in {"https", "http"} or not parts.netloc:
        raise NativeAgyInstallError("agy release manifest url is missing or malformed")
    if trusted and (
        parts.scheme != "https"
        or parts.netloc != _TRUSTED_HOST
        or not parts.path.startswith(_TRUSTED_PATH)
        or ".." in urllib.parse.unquote(parts.path).split("/")
    ):
        raise NativeAgyInstallError(f"untrusted payload URL {payload_url!r} in the agy release manifest")
    return version, str(payload_url), sha512


def _download(url: str, destination: Path, sha512: str) -> None:
    """Stream ``url`` into ``destination``; fail closed unless its SHA-512 matches byte for byte."""
    digest, size = hashlib.sha512(), 0
    try:
        with _opener.open(url, timeout=_TIMEOUT_SECONDS) as response, destination.open("wb") as out:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > _MAX_PAYLOAD_BYTES:
                    raise NativeAgyInstallError("agy payload exceeds the size limit")
                digest.update(chunk)
                out.write(chunk)
    except OSError as exc:
        raise NativeAgyInstallError(f"agy download failed: {exc}") from exc
    if not hmac.compare_digest(digest.hexdigest(), sha512):
        raise NativeAgyInstallError("agy payload SHA-512 mismatch: the download does not match the release manifest")


def _extract_binary(archive: Path, destination: Path) -> None:
    """Copy the single ``antigravity`` executable out of a verified ``.tar.gz``; any unsafe member rejects it."""
    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            for member in members:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                    raise NativeAgyInstallError(f"unsafe archive member {member.name!r} in the agy payload")
            binaries = [m for m in members if m.isfile() and PurePosixPath(m.name).name in _BINARY_NAMES]
            if len(binaries) != 1:
                raise NativeAgyInstallError(f"expected one antigravity binary in the agy payload, found {len(binaries)}")
            source = tar.extractfile(binaries[0])
            assert source is not None  # a regular file member always has a body
            with source, destination.open("wb") as out:
                shutil.copyfileobj(source, out)
    except (OSError, tarfile.TarError) as exc:
        raise NativeAgyInstallError(f"could not unpack the agy payload: {exc}") from exc


def _manifest_url(manifest_url: str | None, source_env: Mapping[str, str] | None) -> tuple[str, bool]:
    """The manifest to read and whether it is Google's own (so the payload host is pinned)."""
    env = source_env if source_env is not None else os.environ
    override = manifest_url or str(env.get(MANIFEST_URL_ENV, "") or "").strip()
    if override:
        return override, False
    return f"{MANIFEST_BASE}{platform_key()}.json", True


def install_native_agy(
    target_dir: str | os.PathLike[str] | None = None,
    *,
    manifest_url: str | None = None,
    source_env: Mapping[str, str] | None = None,
) -> Path:
    """Download, verify and atomically install ``agy`` into ``target_dir`` (default ``~/.local/bin``).

    Nothing replaces the destination until the payload's SHA-512 matched; staging files never outlive the call.
    """
    url, trusted = _manifest_url(manifest_url, source_env)
    _version, payload_url, sha512 = _fetch_manifest(url, trusted=trusted)
    directory = Path(target_dir) if target_dir is not None else default_target_dir()
    target = directory / _agy_name()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".agy-install-", dir=directory))
    except OSError as exc:
        raise NativeAgyInstallError(f"cannot write {directory}: {exc}") from exc
    try:
        payload, binary = stage / "payload", stage / "agy"
        _download(payload_url, payload, sha512)
        if urllib.parse.urlsplit(payload_url).path.endswith((".tar.gz", ".tgz")):
            _extract_binary(payload, binary)
        else:
            payload.rename(binary)
        if platform.system() == "Darwin":
            with contextlib.suppress(OSError, subprocess.SubprocessError):  # best effort: Gatekeeper quarantine
                subprocess.run(["xattr", "-d", "com.apple.quarantine", str(binary)],
                               capture_output=True, check=False, timeout=10)
        try:
            if os.name != "nt":
                binary.chmod(0o755)
            os.replace(binary, target)
        except OSError as exc:
            raise NativeAgyInstallError(f"cannot install {target}: {exc}") from exc
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return target


def _installed(target: Path) -> bool:
    return target.is_file() and os.access(target, os.X_OK)


@contextlib.contextmanager
def _locked(hermes_home: str | os.PathLike[str]) -> Iterator[None]:
    """Serialize installs across threads and (on POSIX) processes via ``<hermes_home>/cache/agy-install.lock``."""
    lock_path = Path(hermes_home) / "cache" / "agy-install.lock"
    with _install_lock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            yield


def ensure_native_agy_installed(
    hermes_home: str | os.PathLike[str],
    *,
    target_dir: str | os.PathLike[str] | None = None,
    manifest_url: str | None = None,
    source_env: Mapping[str, str] | None = None,
) -> Path:
    """The installed ``agy``; concurrent callers wait on one install instead of each downloading."""
    target = (Path(target_dir) if target_dir is not None else default_target_dir()) / _agy_name()
    if _installed(target):
        return target
    with _locked(hermes_home):
        if _installed(target):  # another thread or process finished the install while we waited
            return target
        return install_native_agy(target_dir, manifest_url=manifest_url, source_env=source_env)
