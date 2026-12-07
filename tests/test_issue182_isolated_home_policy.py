"""Issue #182: three-mode ``HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME`` policy tests.

Coverage map (issue #182 acceptance criteria):
- default isolation (env unset/empty): non-mux launches get the default
  isolated home created ``0700`` — Hermes-runtime root
  (``<get_hermes_home()>/plugin-data/antigravity-acp/isolated-home``) and
  standalone root (``${XDG_STATE_HOME:-~/.local/state}/hermes-antigravity-acp``);
- explicit opt-out tokens (``0``/``false``/``off``/``disabled``,
  case-insensitive) keep ``_resolve_home_dir()``;
- explicit absolute path: PR #179 fail-closed validation retained, and an
  explicit path combined with a mux launch fails closed (mux lane homes and
  flock leases would collide);
- mux auto-bypass in default mode across the launch forms (direct entry
  point, ``python3 ...`` interpreter form, symlinked entry points resolved
  via ``Path.resolve()``);
- ``login.py`` child-env resolution (same default, ``--isolated-home``
  override, ``=0`` opt-out honoured, ``HERMES_HOME`` fallback);
- multi-profile separation under a multiplexed Hermes runtime;
- ``parked/_upstream.py`` and ``replay/acp_transport.py`` parity for every
  isolation/mux resolution case.

The suite-wide autouse opt-out in ``tests/conftest.py`` keeps the historical
non-isolated child env as the default; the default-policy tests here remove
it explicitly.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import stat
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "hermes-plugin" / "antigravity-acp"
LOGIN_SCRIPT = PLUGIN_DIR / "login.py"
PKG = "antigravity_acp_issue182_root"

_HERMES_RUNTIME_MODULES = ("providers", "agent", "gateway", "tools", "hermes_constants")


def _bootstrap_engines():
    """Import both engines' policy modules under one root-package alias.

    The plugin root ``__init__.py`` needs the Hermes providers registry, so
    the package object is exposed WITHOUT executing it; every module below
    uses absolute-relative imports that resolve through ``__path__``.
    """
    pkg = sys.modules.get(PKG)
    if pkg is None or str(PLUGIN_DIR) not in list(getattr(pkg, "__path__", ())):
        pkg = types.ModuleType(PKG)
        pkg.__file__ = str(PLUGIN_DIR / "__init__.py")
        pkg.__path__ = [str(PLUGIN_DIR)]
        pkg.__package__ = PKG
        sys.modules[PKG] = pkg
    transport = importlib.import_module(f"{PKG}.replay.acp_transport")
    upstream = importlib.import_module(f"{PKG}.parked._upstream")
    return transport, upstream


@pytest.fixture(scope="module")
def engines():
    return _bootstrap_engines()


def _load_login():
    spec = importlib.util.spec_from_file_location("antigravity_acp_login_issue182", LOGIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _force_standalone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove any leaked Hermes runtime marker so the standalone root applies."""
    for name in _HERMES_RUNTIME_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)


def _is_0700_dir(path: Path) -> bool:
    return path.is_dir() and stat.S_IMODE(path.stat().st_mode) == 0o700


# --- default mode: isolated home for non-mux launches -------------------------


def test_default_isolated_home_standalone_root(engines, monkeypatch, tmp_path) -> None:
    transport, upstream = engines
    _force_standalone(monkeypatch)
    monkeypatch.delenv(transport.ISOLATED_HOME_ENV, raising=False)
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    monkeypatch.setenv("HOME", str(tmp_path / "real-home"))

    expected = str(xdg_state / "hermes-antigravity-acp" / "isolated-home")
    for build in (
        lambda: transport.build_subprocess_env({"PATH": "/bin"}),
        lambda: upstream._build_subprocess_env({"PATH": "/bin"}),
    ):
        env = build()
        assert env["HOME"] == expected
        assert env["GEMINI_HOME"] == str(Path(expected) / ".gemini")
    assert _is_0700_dir(Path(expected))


def test_default_isolated_home_hermes_runtime_root(engines, monkeypatch, tmp_path) -> None:
    transport, upstream = engines
    profile_home = tmp_path / "profile-home"
    monkeypatch.delenv(transport.ISOLATED_HOME_ENV, raising=False)
    # The standalone XDG root must NOT win while a Hermes runtime is loaded.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    constants = types.ModuleType("hermes_constants")
    constants.get_hermes_home = lambda: str(profile_home)  # type: ignore[attr-defined]
    constants.apply_subprocess_home_env = lambda env: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hermes_constants", constants)

    expected = str(profile_home / "plugin-data" / "antigravity-acp" / "isolated-home")
    for build in (
        lambda: transport.build_subprocess_env({"PATH": "/bin"}),
        lambda: upstream._build_subprocess_env({"PATH": "/bin"}),
    ):
        env = build()
        assert env["HOME"] == expected
        assert env["GEMINI_HOME"] == str(Path(expected) / ".gemini")
    assert _is_0700_dir(Path(expected))


# --- explicit opt-out ----------------------------------------------------------


@pytest.mark.parametrize(
    "token",
    ["0", "false", "off", "disabled", "OFF", "False", "Off", "DISABLED", "  off  "],
)
def test_opt_out_tokens_keep_resolved_home(engines, monkeypatch, tmp_path, token) -> None:
    transport, upstream = engines
    _force_standalone(monkeypatch)
    # The profile env is the only policy surface: the token lives in the raw
    # env the builder reads, not (only) in the process-global os.environ.
    raw = {
        "PATH": "/bin",
        "GEMINI_HOME": "/ambient/gemini",
        transport.ISOLATED_HOME_ENV: token,
    }
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    real_home = tmp_path / "real-home"
    monkeypatch.setenv("HOME", str(real_home))

    for build in (
        lambda: transport.build_subprocess_env(dict(raw)),
        lambda: upstream._build_subprocess_env(dict(raw)),
    ):
        env = build()
        assert env["HOME"] == str(real_home)
        # The allowlisted ambient value survives; isolation never overrides it.
        assert env["GEMINI_HOME"] == "/ambient/gemini"
    assert not (xdg_state / "hermes-antigravity-acp").exists()


# --- explicit absolute path: validation retained, mux conflict fails closed ----


def test_explicit_absolute_path_applied_and_validation_fail_closed(engines, monkeypatch, tmp_path) -> None:
    transport, upstream = engines
    _force_standalone(monkeypatch)
    explicit = tmp_path / "explicit-iso"
    explicit.mkdir()
    key = transport.ISOLATED_HOME_ENV

    for build in (
        lambda: transport.build_subprocess_env({"PATH": "/bin", key: str(explicit)}),
        lambda: upstream._build_subprocess_env({"PATH": "/bin", key: str(explicit)}),
    ):
        env = build()
        assert env["HOME"] == str(explicit.resolve())
        assert env["GEMINI_HOME"] == str(explicit.resolve() / ".gemini")

    # PR #179 fail-closed validation retained for both engines.
    for build in (
        lambda: transport.build_subprocess_env({"PATH": "/bin", key: "relative/path"}),
        lambda: upstream._build_subprocess_env({"PATH": "/bin", key: "relative/path"}),
    ):
        with pytest.raises(RuntimeError, match="absolute"):
            build()
    for build in (
        lambda: transport.build_subprocess_env({"PATH": "/bin", key: str(tmp_path / "missing")}),
        lambda: upstream._build_subprocess_env({"PATH": "/bin", key: str(tmp_path / "missing")}),
    ):
        with pytest.raises(RuntimeError, match="missing or non-directory"):
            build()


def test_explicit_path_with_mux_launch_fails_closed(engines, monkeypatch, tmp_path) -> None:
    transport, upstream = engines
    _force_standalone(monkeypatch)
    explicit = tmp_path / "explicit-iso"
    explicit.mkdir()
    key = transport.ISOLATED_HOME_ENV
    raw = {"PATH": "/bin", key: str(explicit)}

    builds = (
        lambda: transport.build_subprocess_env(dict(raw), launch_is_mux=True),
        lambda: upstream._build_subprocess_env(dict(raw), launch_is_mux=True),
    )
    for build in builds:
        with pytest.raises(RuntimeError, match="mux launch"):
            build()
    # The error names the collision (lane homes / flock leases) and the way out.
    with pytest.raises(RuntimeError) as excinfo:
        builds[0]()
    message = str(excinfo.value)
    assert "lane homes" in message
    assert "flock leases" in message
    assert key in message


# --- mux auto-bypass in default mode -------------------------------------------


def test_default_mode_mux_launch_bypasses_isolation(engines, monkeypatch, tmp_path) -> None:
    transport, upstream = engines
    _force_standalone(monkeypatch)
    monkeypatch.delenv(transport.ISOLATED_HOME_ENV, raising=False)
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    real_home = tmp_path / "real-home"
    monkeypatch.setenv("HOME", str(real_home))

    mux_forms = (
        ("/opt/mux/antigravity-acp-mux.py", []),
        ("python3", ["/opt/mux/antigravity-acp-mux.py"]),
        ("python3.12", ["/opt/mux/antigravity-acp-mux.py"]),
        ("/opt/bin/antigravity-acp-mux", []),
        ("python3", ["/opt/mux/agy-mux.py"]),
    )
    for command, args in mux_forms:
        assert transport._acp_launch_is_mux(command, args) is True
        assert upstream._acp_launch_is_mux(command, args) is True
        for build in (
            lambda: transport.build_subprocess_env({"PATH": "/bin"}, launch_is_mux=True),
            lambda: upstream._build_subprocess_env({"PATH": "/bin"}, launch_is_mux=True),
        ):
            env = build()
            assert env["HOME"] == str(real_home)
            assert "GEMINI_HOME" not in env
    # Mux lane management keeps the homes: no default isolated home created.
    assert not (xdg_state / "hermes-antigravity-acp").exists()


def test_non_mux_launch_under_same_env_is_isolated(engines, monkeypatch, tmp_path) -> None:
    """The bypass is launch-target specific: the official server still isolates."""
    transport, upstream = engines
    _force_standalone(monkeypatch)
    monkeypatch.delenv(transport.ISOLATED_HOME_ENV, raising=False)
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    monkeypatch.setenv("HOME", str(tmp_path / "real-home"))

    official = ("/opt/bin/antigravity-acp-official", [])
    assert transport._acp_launch_is_mux(*official) is False
    env = transport.build_subprocess_env({"PATH": "/bin"}, launch_is_mux=False)
    assert env["HOME"] == str(xdg_state / "hermes-antigravity-acp" / "isolated-home")
    assert upstream._build_subprocess_env({"PATH": "/bin"}, launch_is_mux=False)["HOME"] == env["HOME"]


def test_acp_launch_is_mux_resolves_symlinked_entry_points(engines, tmp_path) -> None:
    transport, upstream = engines
    real_dir = tmp_path / "real"
    bin_dir = tmp_path / "bin"
    real_dir.mkdir()
    bin_dir.mkdir()
    real_mux = real_dir / "antigravity-acp-mux.py"
    real_mux.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    real_official = real_dir / "agy_acp_server.py"
    real_official.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    renamed_mux_link = bin_dir / "agy-launcher.py"
    renamed_mux_link.symlink_to(real_mux)
    official_link = bin_dir / "agy-launch.py"
    official_link.symlink_to(real_official)
    broken_link = bin_dir / "renamed-broken.py"
    broken_link.symlink_to(real_dir / "does-not-exist.py")

    cases = (
        # A renamed symlink to a mux entry point is still the mux launch.
        (("python3", [str(renamed_mux_link)]), True),
        ((str(renamed_mux_link), []), True),
        # A symlink to a non-mux target is not.
        (("python3", [str(official_link)]), False),
        ((str(official_link), []), False),
        # A broken symlink never widens detection.
        (("python3", [str(broken_link)]), False),
        ((str(broken_link), []), False),
        # Missing paths keep their own basename (non-strict resolve).
        (("python3", ["/nonexistent/dir/agy-launcher.py"]), False),
        (("/nonexistent/dir/agy-launcher.py", []), False),
        # Unrelated names stay unmatched.
        (("python3", ["/opt/mux/agy_acp_server.py"]), False),
        (("/opt/bin/antigravity-acp-official", []), False),
    )
    for (command, args), expected in cases:
        assert transport._acp_launch_is_mux(command, args) is expected, (command, args)
        assert upstream._acp_launch_is_mux(command, args) is expected, (command, args)


# --- spawn wiring: the launch target decides the policy flag -------------------


class _StopEarly(RuntimeError):
    pass


def test_spawn_acp_process_passes_mux_detection_to_env_builder(engines, monkeypatch, tmp_path) -> None:
    transport, _ = engines
    mux_script = tmp_path / "antigravity-acp-mux.py"
    mux_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    seen: list[bool] = []

    def env_builder(*, launch_is_mux: bool = False) -> dict[str, str]:
        seen.append(launch_is_mux)
        return {"PATH": "/bin"}

    def fake_popen(argv, **kwargs):
        raise _StopEarly("captured")

    monkeypatch.setattr(
        transport.cgroup_containment.Containment, "begin", classmethod(lambda cls: None)
    )
    monkeypatch.setattr(transport.conversation_registry, "_ttl_seconds", lambda: 900.0)
    monkeypatch.setattr(transport.conversation_registry, "_max_entries", lambda: 512)
    monkeypatch.setattr(transport.subprocess, "Popen", fake_popen)

    def spawn(command: str, args: list[str]) -> None:
        with pytest.raises(_StopEarly):
            transport.spawn_acp_process(
                acp_command=command,
                acp_args=args,
                acp_cwd=str(tmp_path),
                llm_backend_postprocessing=False,
                trace_enabled=False,
                active_process_lock=threading.Lock(),
                active_processes=set(),
                on_started=None,
                build_subprocess_env_fn=env_builder,
                read_par_pin_fn=lambda: None,
                windows_hide_flags_fn=lambda: 0,
            )

    spawn("python3", [str(mux_script)])
    spawn("/opt/bin/antigravity-acp-official", [])
    assert seen == [True, False]


# --- login.py -------------------------------------------------------------------


def test_login_child_env_uses_default_isolated_home(monkeypatch, tmp_path) -> None:
    login = _load_login()
    _force_standalone(monkeypatch)
    monkeypatch.delenv(login._ISOLATED_HOME_ENV, raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    monkeypatch.setenv("HOME", str(tmp_path / "ambient-home"))
    monkeypatch.setenv("GOOGLE_API_KEY", "DUMMY_ENV_SECRET")

    env = login._child_env()
    expected = str(xdg_state / "hermes-antigravity-acp" / "isolated-home")
    assert env["HOME"] == expected
    assert env["GEMINI_HOME"] == str(Path(expected) / ".gemini")
    assert "GOOGLE_API_KEY" not in env
    assert _is_0700_dir(Path(expected))


def test_login_honours_opt_out_token(monkeypatch, tmp_path) -> None:
    login = _load_login()
    monkeypatch.setenv("HOME", str(tmp_path / "ambient-home"))
    monkeypatch.setenv("GEMINI_HOME", "/ambient/gemini")
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    for token in ("0", "false", "off", "disabled"):
        monkeypatch.setenv(login._ISOLATED_HOME_ENV, token)
        env = login._child_env()
        assert env["HOME"] == str(tmp_path / "ambient-home")
        assert env["GEMINI_HOME"] == "/ambient/gemini"
    assert not (xdg_state / "hermes-antigravity-acp").exists()


def test_login_default_home_follows_hermes_home(monkeypatch, tmp_path) -> None:
    login = _load_login()
    _force_standalone(monkeypatch)
    monkeypatch.delenv(login._ISOLATED_HOME_ENV, raising=False)
    hermes_home = tmp_path / "hermes-home"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))

    resolved = login._resolve_isolated_home()
    assert resolved == str(hermes_home / "plugin-data" / "antigravity-acp" / "isolated-home")
    assert _is_0700_dir(Path(resolved))
    # The standalone XDG root is not used while HERMES_HOME is present.
    assert not (xdg_state / "hermes-antigravity-acp").exists()


def test_login_override_flag_and_env_validation(monkeypatch, tmp_path) -> None:
    login = _load_login()
    explicit = tmp_path / "explicit-iso"
    explicit.mkdir()
    monkeypatch.setenv(login._ISOLATED_HOME_ENV, str(explicit))
    assert login._resolve_isolated_home() == str(explicit.resolve())

    # The --isolated-home override wins, including over an env opt-out.
    flag_home = tmp_path / "flag-home"
    monkeypatch.setenv(login._ISOLATED_HOME_ENV, "0")
    assert login._resolve_isolated_home(override=str(flag_home)) == str(flag_home.resolve())
    assert _is_0700_dir(flag_home)

    with pytest.raises(login.LoginError, match="absolute"):
        login._resolve_isolated_home(override="relative/path")
    monkeypatch.setenv(login._ISOLATED_HOME_ENV, str(tmp_path / "missing"))
    with pytest.raises(login.LoginError, match="missing or non-directory"):
        login._resolve_isolated_home()


def test_login_cli_rejects_relative_override_before_spawn(monkeypatch, capsys) -> None:
    login = _load_login()
    monkeypatch.setattr(login.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(login.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(
        login.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("spawned")
    )
    monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_COMMAND", raising=False)
    monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_ARGS", raising=False)
    assert login.main(["--isolated-home", "relative/path"]) == 2
    assert "absolute" in capsys.readouterr().err


# --- multi-profile separation ----------------------------------------------------


def test_default_isolated_home_is_per_profile_under_multiplexed_runtime(
    engines, monkeypatch, tmp_path
) -> None:
    transport, upstream = engines
    homes = {"profile-a": tmp_path / "profile-a", "profile-b": tmp_path / "profile-b"}
    active = {"name": "profile-a"}
    constants = types.ModuleType("hermes_constants")
    constants.get_hermes_home = lambda: str(homes[active["name"]])  # type: ignore[attr-defined]
    constants.apply_subprocess_home_env = lambda env: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hermes_constants", constants)
    monkeypatch.delenv(transport.ISOLATED_HOME_ENV, raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))

    raw = {"PATH": "/bin"}
    env_a = transport.build_subprocess_env(dict(raw))
    active["name"] = "profile-b"
    env_b = transport.build_subprocess_env(dict(raw))
    env_b_parked = upstream._build_subprocess_env(dict(raw))

    expected_a = str(homes["profile-a"] / "plugin-data" / "antigravity-acp" / "isolated-home")
    expected_b = str(homes["profile-b"] / "plugin-data" / "antigravity-acp" / "isolated-home")
    assert env_a["HOME"] == expected_a
    assert env_b["HOME"] == expected_b
    assert env_b_parked["HOME"] == expected_b
    assert expected_a != expected_b
    assert _is_0700_dir(Path(expected_a)) and _is_0700_dir(Path(expected_b))
    # No sibling-profile path bleeds into either child env.
    assert expected_b not in env_a.values()
    assert expected_a not in env_b.values()


def test_parked_capture_turn_env_bypasses_mux_and_isolates_official(
    engines, monkeypatch, tmp_path
) -> None:
    """Turn-level wiring: the resolved launch target decides the capture."""
    _bootstrap_engines()
    parked_client = importlib.import_module(f"{PKG}.parked.client")
    transport, _ = engines
    _force_standalone(monkeypatch)
    monkeypatch.delenv(transport.ISOLATED_HOME_ENV, raising=False)
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    real_home = tmp_path / "real-home"
    monkeypatch.setenv("HOME", str(real_home))
    monkeypatch.setattr(parked_client, "build_hermes_subprocess_env", lambda: None)

    mux_script = tmp_path / "antigravity-acp-mux.py"
    mux_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    raw_mux, _owner, iso_mux, child_mux = parked_client._capture_turn_env(
        command="python3", args=[str(mux_script)]
    )
    assert iso_mux == ""
    assert child_mux["HOME"] == str(real_home)

    _raw_official, _owner2, iso_official, child_official = parked_client._capture_turn_env(
        command="/opt/bin/antigravity-acp-official", args=[]
    )
    expected = str(xdg_state / "hermes-antigravity-acp" / "isolated-home")
    assert iso_official == expected
    assert child_official["HOME"] == expected
    assert child_official["GEMINI_HOME"] == str(Path(expected) / ".gemini")
    # No Hermes policy result: the capture falls back to the process env.
    assert _raw_official["PATH"] == os.environ["PATH"]


# --- parked/replay parity ---------------------------------------------------------


def test_both_engines_expose_the_same_policy_surface(engines) -> None:
    transport, upstream = engines
    for name in (
        "ISOLATED_HOME_ENV",
        "_ISOLATED_HOME_OPT_OUT_VALUES",
        "_configured_isolated_home",
        "_default_isolated_home",
        "_resolve_isolated_home",
        "_acp_launch_is_mux",
        "_MUX_COMPONENT_BASENAME_RE",
    ):
        assert hasattr(transport, name), name
        assert hasattr(upstream, name), name
    assert transport.ISOLATED_HOME_ENV == upstream.ISOLATED_HOME_ENV
    assert transport._ISOLATED_HOME_OPT_OUT_VALUES == upstream._ISOLATED_HOME_OPT_OUT_VALUES


def test_parked_replay_parity_across_all_policy_cases(engines, monkeypatch, tmp_path) -> None:
    transport, upstream = engines
    _force_standalone(monkeypatch)
    monkeypatch.delenv(transport.ISOLATED_HOME_ENV, raising=False)
    xdg_state = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    monkeypatch.setenv("HOME", str(tmp_path / "real-home"))
    explicit = tmp_path / "explicit-iso"
    explicit.mkdir()
    key = transport.ISOLATED_HOME_ENV

    cases = (
        ({"PATH": "/bin"}, False),
        ({"PATH": "/bin"}, True),
        ({"PATH": "/bin", key: "0"}, False),
        ({"PATH": "/bin", key: "DISABLED"}, False),
        ({"PATH": "/bin", key: str(explicit)}, False),
        ({"PATH": "/bin", key: str(explicit)}, True),
        ({"PATH": "/bin", key: "relative/x"}, False),
        ({"PATH": "/bin", key: str(tmp_path / "missing")}, False),
    )
    for raw, mux in cases:
        outcomes = []
        for build in (
            lambda: transport.build_subprocess_env(dict(raw), launch_is_mux=mux),
            lambda: upstream._build_subprocess_env(dict(raw), launch_is_mux=mux),
        ):
            try:
                outcomes.append(("ok", build()))
            except RuntimeError as exc:
                outcomes.append(("error", str(exc)))
        assert outcomes[0][0] == outcomes[1][0], (raw, mux)
        # Identical child env (or identical fail-closed error text) per case.
        assert outcomes[0][1] == outcomes[1][1], (raw, mux)