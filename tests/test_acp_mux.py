"""Routing/health tests for scripts/acp_mux.py — no live credentials required."""

from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("acp_mux", ROOT / "scripts" / "acp_mux.py")
assert spec is not None and spec.loader is not None
acp_mux = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acp_mux)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(acp_mux, "REGISTRY_PATH", str(tmp_path / "accounts.json"))
    monkeypatch.setattr(acp_mux, "STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setattr(acp_mux, "LOG_PATH", str(tmp_path / "mux.log"))
    monkeypatch.setattr(acp_mux, "DEFAULT_HOME", str(tmp_path / "default-home"))
    monkeypatch.setattr(acp_mux, "AUTH_COOLDOWN", 300.0)
    monkeypatch.setattr(acp_mux, "QUOTA_COOLDOWN", 900.0)
    monkeypatch.setattr(acp_mux, "CRASH_COOLDOWN", 60.0)
    (tmp_path / "default-home").mkdir()
    return tmp_path


def _registry(env: Path, accounts: list[dict]) -> None:
    Path(acp_mux.REGISTRY_PATH).write_text(json.dumps({"accounts": accounts}))


def _registry_strategy(env: Path, accounts: list[dict], strategy: str) -> None:
    Path(acp_mux.REGISTRY_PATH).write_text(
        json.dumps({"strategy": strategy, "accounts": accounts})
    )


def _health_key(label: str, home: str) -> str:
    return f"{label}\t{home}"


def _write_session_bundle(home: Path, session_id: str, mtime: float) -> list[Path]:
    conversations = home / ".gemini" / "antigravity-acp" / "conversations"
    brain = home / ".gemini" / "antigravity-acp" / "brain" / session_id
    conversations.mkdir(parents=True, exist_ok=True)
    brain.mkdir(parents=True, exist_ok=True)
    paths = [
        conversations / f"{session_id}.db",
        conversations / f"{session_id}.meta",
        brain / ".system_generated" / "logs" / "transcript_full.jsonl",
    ]
    paths[2].parent.mkdir(parents=True)
    for path in paths:
        path.write_text("fixture", encoding="utf-8")
        os.utime(path, (mtime, mtime))
    os.utime(brain, (mtime, mtime))
    return paths


def test_no_registry_falls_back_to_default_home(env):
    home, label, reason = acp_mux._pick_account(now=100.0)
    assert reason == "no-registry"
    assert home == str(env / "default-home")
    assert label == "default"


def test_legacy_mux_state_defaults_to_empty_affinity_assignments(env):
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {"0": 1},
        "accounts": {},
    }))

    assert acp_mux._load_state_unlocked()["affinities"] == {}


def test_control_home_prefers_explicit_then_hermes_real_home():
    assert acp_mux._control_home({
        "ACP_MUX_HOME": "/mux-control",
        "HERMES_REAL_HOME": "/real-home",
        "HOME": "/profile-home",
    }) == "/mux-control"
    assert acp_mux._control_home({
        "HERMES_REAL_HOME": "/real-home",
        "HOME": "/profile-home",
    }) == "/real-home"
    assert acp_mux._control_home({"HOME": "/profile-home"}) == "/profile-home"


def test_imported_default_home_uses_hermes_real_home(tmp_path):
    real_home = tmp_path / "real-home"
    profile_home = tmp_path / "profile-home"
    real_home.mkdir()
    profile_home.mkdir()
    proc_env = os.environ.copy()
    proc_env.update({
        "HOME": str(profile_home),
        "HERMES_REAL_HOME": str(real_home),
    })
    proc_env.pop("ACP_MUX_HOME", None)
    module_path = ROOT / "scripts" / "acp_mux.py"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util; "
                f"s=importlib.util.spec_from_file_location('m',{str(module_path)!r}); "
                "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.DEFAULT_HOME)"
            ),
        ],
        text=True,
        capture_output=True,
        env=proc_env,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == str(real_home)


def test_round_robin_within_same_priority_tier(env):
    a = str(env / "a")
    b = str(env / "b")
    _registry(env, [
        {"home": a, "label": "a", "priority": 0},
        {"home": b, "label": "b", "priority": 0},
    ])

    assert acp_mux._pick_account(now=100.0)[1:] == ("a", "round-robin")
    assert acp_mux._pick_account(now=100.0)[1:] == ("b", "round-robin")
    assert acp_mux._pick_account(now=100.0)[1:] == ("a", "round-robin")


def test_affinity_sticks_to_same_account_without_advancing_round_robin(env):
    a = str(env / "a")
    b = str(env / "b")
    c = str(env / "c")
    _registry(env, [
        {"home": a, "label": "a", "priority": 0},
        {"home": b, "label": "b", "priority": 0},
        {"home": c, "label": "c", "priority": 0},
    ])

    first_session = acp_mux._pick_account(now=100.0, affinity="conversation-1")
    picks = [
        acp_mux._pick_account(
            now=101.0 + index,
            affinity="conversation-1",
            pin_affinity=True,
        )
        for index in range(5)
    ]
    assert len({pick[1] for pick in [first_session, *picks]}) == 1
    assert all(pick[2] == "affinity" for pick in picks)

    # Affinity selection must not consume the legacy round-robin cursor.
    assert acp_mux._pick_account(now=100.0)[1:] == ("a", "round-robin")


def test_affinity_distributes_independent_conversations(env):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ])

    labels = [
        acp_mux._pick_account(now=100.0, affinity=f"conversation-{i}")[1]
        for i in range(32)
    ]
    counts = Counter(labels)
    assert set(counts) == {"a", "b", "c"}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_affinity_balancing_uses_only_best_healthy_priority_tier(env):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry(env, [
        {"home": homes[0], "label": "a", "priority": 0},
        {"home": homes[1], "label": "b", "priority": 0},
        {"home": homes[2], "label": "c", "priority": 1},
    ])

    labels = [
        acp_mux._pick_account(now=100.0, affinity=f"tier-conversation-{i}")[1]
        for i in range(12)
    ]

    assert set(labels) == {"a", "b"}
    assert labels.count("a") == labels.count("b")


def test_legacy_resume_keeps_rendezvous_assignment_and_persists_only_digest(env):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ])
    affinity = "legacy-conversation-private"
    rows = [
        (0, index, home, label, f"{label}\t{home}")
        for index, (home, label) in enumerate(zip(homes, ("a", "b", "c"), strict=True))
    ]
    expected = acp_mux._affinity_pick(rows, affinity)

    selected = acp_mux._pick_account(
        now=100.0,
        affinity=affinity,
        pin_affinity=True,
    )

    state_text = Path(acp_mux.STATE_PATH).read_text(encoding="utf-8")
    state = json.loads(state_text)
    affinity_digest = hashlib.sha256(affinity.encode()).hexdigest()
    assert selected[1] == expected[3]
    assert state["affinities"][affinity_digest]["account_key"] == expected[4]
    assert affinity not in state_text


def test_affinity_assignments_expire_with_continuation_ttl(env, monkeypatch):
    _registry(env, [
        {"home": str(env / "a"), "label": "a", "priority": 0},
        {"home": str(env / "b"), "label": "b", "priority": 0},
    ])
    monkeypatch.setattr(acp_mux, "AFFINITY_TTL_SECONDS", 60)
    expired_affinity = "conversation-to-expire"
    expired_digest = hashlib.sha256(expired_affinity.encode()).hexdigest()

    acp_mux._pick_account(now=100.0, affinity=expired_affinity)
    acp_mux._pick_account(now=161.0, affinity="conversation-still-active")

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    assert expired_digest not in state["affinities"]


def test_affinity_assignments_are_lru_bounded(env, monkeypatch):
    _registry(env, [
        {"home": str(env / "a"), "label": "a", "priority": 0},
        {"home": str(env / "b"), "label": "b", "priority": 0},
    ])
    monkeypatch.setattr(acp_mux, "AFFINITY_MAX_ENTRIES", 2)
    digests = [
        hashlib.sha256(value.encode()).hexdigest()
        for value in ("oldest", "newer", "newest")
    ]

    for timestamp, affinity in zip(
        (100.0, 101.0, 102.0),
        ("oldest", "newer", "newest"),
        strict=True,
    ):
        acp_mux._pick_account(now=timestamp, affinity=affinity)

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    assert set(state["affinities"]) == set(digests[1:])


def test_local_session_gc_applies_ttl_and_cap_but_preserves_checkpoint_ids(
    env, monkeypatch
):
    home = env / "account-home"
    home.mkdir()
    now = 1_000_000.0
    monkeypatch.setattr(acp_mux, "AFFINITY_TTL_SECONDS", 60)
    monkeypatch.setattr(acp_mux, "AFFINITY_MAX_ENTRIES", 2)

    active_id = "11111111-1111-4111-8111-111111111111"
    expired_id = "22222222-2222-4222-8222-222222222222"
    older_live_id = "33333333-3333-4333-8333-333333333333"
    newest_id = "44444444-4444-4444-8444-444444444444"
    # F4 review R2: deletion authority requires positive owner evidence on
    # a registered lane of this home, declared ephemeral.
    _registry(env, [{"home": str(home), "label": "gc-lane"}])
    for session_id in (expired_id, older_live_id, newest_id):
        assert acp_mux._record_session_owner(
            session_id, str(home), "gc-lane",
            origin="agent", lifecycle="ephemeral",
        )
    # F4 review R1: the per-slot fresh checkpoint view is seeded (valid
    # fresh view protects the active session), not assumed.
    checkpoint_file = env / "acp-sessions.json"
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_STATE_FILE", str(checkpoint_file))
    checkpoint_file.write_text(json.dumps({"version": 1, "states": {
        "active": {"session_id": active_id, "updated_at": time.time()}
    }}), encoding="utf-8")
    bundles = {
        active_id: _write_session_bundle(home, active_id, now - 500),
        expired_id: _write_session_bundle(home, expired_id, now - 500),
        older_live_id: _write_session_bundle(home, older_live_id, now - 30),
        newest_id: _write_session_bundle(home, newest_id, now - 10),
    }

    result = acp_mux._prune_session_store(
        str(home), {active_id}, now=now
    )

    assert result["expired"] == 1
    assert result["capacity"] == 1
    assert result["failed"] == 0
    assert result["bytes"] > 0
    assert all(path.exists() for path in bundles[active_id])
    assert not any(path.exists() for path in bundles[expired_id])
    assert not any(path.exists() for path in bundles[older_live_id])
    assert all(path.exists() for path in bundles[newest_id])


def test_local_session_gc_fails_closed_on_store_symlink(env):
    outside_home = env / "outside"
    outside_home.mkdir()
    session_id = "55555555-5555-4555-8555-555555555555"
    bundle = _write_session_bundle(outside_home, session_id, 1.0)

    home = env / "account-home"
    (home / ".gemini").mkdir(parents=True)
    (home / ".gemini" / "antigravity-acp").symlink_to(
        outside_home / ".gemini" / "antigravity-acp", target_is_directory=True
    )

    result = acp_mux._prune_session_store(str(home), set(), now=10_000_000.0)

    assert result == {"expired": 0, "capacity": 0, "bytes": 0, "failed": 0}
    assert all(path.exists() for path in bundle)


def test_active_session_inventory_reads_default_and_profile_checkpoints(tmp_path):
    real_home = tmp_path / "real-home"
    hermes_home = real_home / ".hermes"
    profile_home = hermes_home / "profiles" / "worker"
    default_cache = hermes_home / "cache" / acp_mux._SESSION_STATE_FILENAME
    profile_cache = profile_home / "cache" / acp_mux._SESSION_STATE_FILENAME
    now = 2_000_000.0
    default_id = "66666666-6666-4666-8666-666666666666"
    profile_id = "77777777-7777-4777-8777-777777777777"
    expired_id = "88888888-8888-4888-8888-888888888888"

    for path, session_id, updated_at in (
        (default_cache, default_id, now - 30),
        (profile_cache, profile_id, now - 30),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                "version": 1,
                "states": {
                    session_id: {"session_id": session_id, "updated_at": updated_at},
                    expired_id: {
                        "session_id": expired_id,
                        "updated_at": now - acp_mux.AFFINITY_TTL_SECONDS - 1,
                    },
                },
            }),
            encoding="utf-8",
        )

    active = acp_mux._active_hermes_session_ids(
        now=now,
        env={"HERMES_HOME": str(hermes_home), "HERMES_REAL_HOME": str(real_home)},
    )

    assert active == {default_id, profile_id}


def test_active_session_inventory_fails_closed_on_corrupt_checkpoint(tmp_path):
    hermes_home = tmp_path / ".hermes"
    cache = hermes_home / "cache" / acp_mux._SESSION_STATE_FILENAME
    cache.parent.mkdir(parents=True)
    cache.write_text("not-json", encoding="utf-8")

    assert acp_mux._active_hermes_session_ids(
        now=1_000_000.0, env={"HERMES_HOME": str(hermes_home)}
    ) is None


def test_failed_assignment_persistence_uses_legacy_stable_route(env, monkeypatch):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ])
    affinity = "persistence-failure"
    rows = [
        (0, index, home, label, f"{label}\t{home}")
        for index, (home, label) in enumerate(zip(homes, ("a", "b", "c"), strict=True))
    ]
    expected = acp_mux._affinity_pick(rows, affinity)
    monkeypatch.setattr(acp_mux, "_save_state_unlocked", lambda _state: False)

    selected = acp_mux._pick_account(now=100.0, affinity=affinity)

    assert selected[1] == expected[3]
    assert selected[2] == "affinity-state-fallback"


def test_affinity_fails_over_during_cooldown_then_returns(env):
    a = str(env / "a")
    b = str(env / "b")
    _registry(env, [
        {"home": a, "label": "a", "priority": 0},
        {"home": b, "label": "b", "priority": 0},
    ])
    affinity = "conversation-sticky"
    original = acp_mux._pick_account(now=100.0, affinity=affinity)
    original_home, original_label, _ = original

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    state["accounts"][_health_key(original_label, original_home)] = {"cooldown_until": 200.0}
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))

    failover = acp_mux._pick_account(
        now=101.0,
        affinity=affinity,
        pin_affinity=True,
    )
    assert failover[1] != original_label
    assert failover[2] == "affinity-failover"

    recovered = acp_mux._pick_account(
        now=201.0,
        affinity=affinity,
        pin_affinity=True,
    )
    assert recovered[1] == original_label
    assert recovered[2] == "affinity"


def test_resume_pin_survives_recovery_of_higher_priority_account(env):
    a = str(env / "a")
    b = str(env / "b")
    _registry(env, [
        {"home": a, "label": "a", "priority": 0},
        {"home": b, "label": "b", "priority": 1},
    ])
    state = acp_mux._empty_state()
    state["accounts"][_health_key("a", a)] = {"cooldown_until": 200.0}
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))

    initial = acp_mux._pick_account(now=100.0, affinity="lower-tier-session")
    assert initial[1] == "b"

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    state["accounts"][_health_key("a", a)]["cooldown_until"] = 0.0
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))
    resumed = acp_mux._pick_account(
        now=101.0,
        affinity="lower-tier-session",
        pin_affinity=True,
    )

    assert resumed[1] == "b"
    assert resumed[2] == "affinity"


def test_resume_pin_keeps_failover_lane_when_healthy_pool_changes(env):
    homes = [str(env / name) for name in ("a", "b", "c", "d")]
    _registry(env, [
        {"home": homes[0], "label": "a", "priority": 0},
        {"home": homes[1], "label": "b", "priority": 1},
        {"home": homes[2], "label": "c", "priority": 1},
        {"home": homes[3], "label": "d", "priority": 1},
    ])
    rows = [
        (1, index, homes[index], label, f"{label}\t{homes[index]}")
        for index, label in ((1, "b"), (2, "c"), (3, "d"))
    ]
    fallback_rows = rows[:2]
    affinity = next(
        f"failover-{index}"
        for index in range(100)
        if acp_mux._affinity_pick(fallback_rows, f"failover-{index}")[3] == "b"
        and acp_mux._affinity_pick(rows, f"failover-{index}")[3] != "b"
    )

    initial = acp_mux._pick_account(now=100.0, affinity=affinity)
    assert initial[1] == "a"

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    state["accounts"][_health_key("a", homes[0])] = {"cooldown_until": 200.0}
    state["accounts"][_health_key("d", homes[3])] = {"cooldown_until": 200.0}
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))
    failover = acp_mux._pick_account(
        now=101.0,
        affinity=affinity,
        pin_affinity=True,
    )
    assert failover[1:] == ("b", "affinity-failover")

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    state["accounts"][_health_key("d", homes[3])]["cooldown_until"] = 0.0
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))
    failover_resume = acp_mux._pick_account(
        now=102.0,
        affinity=affinity,
        pin_affinity=True,
    )
    assert failover_resume[1:] == ("b", "affinity-failover")

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    state["accounts"][_health_key("a", homes[0])]["cooldown_until"] = 0.0
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))
    recovered = acp_mux._pick_account(
        now=201.0,
        affinity=affinity,
        pin_affinity=True,
    )

    assert recovered[1:] == ("a", "affinity")


def test_lower_priority_is_used_when_preferred_tier_is_quarantined(env, monkeypatch):
    a = str(env / "a")
    b = str(env / "b")
    _registry(env, [
        {"home": a, "label": "a", "priority": 0},
        {"home": b, "label": "b", "priority": 1},
    ])
    monkeypatch.setattr(acp_mux.time, "time", lambda: 100.0)
    acp_mux._mark_failure(a, "a", "quota", "429 quota exhausted")

    home, label, reason = acp_mux._pick_account(now=101.0)
    assert (home, label, reason) == (b, "b", "priority")


def test_all_quarantined_probes_earliest_recovery(env):
    a = str(env / "a")
    b = str(env / "b")
    _registry(env, [
        {"home": a, "label": "a", "priority": 0},
        {"home": b, "label": "b", "priority": 0},
    ])
    state = acp_mux._empty_state()
    state["accounts"] = {
        _health_key("a", a): {"cooldown_until": 500.0},
        _health_key("b", b): {"cooldown_until": 300.0},
    }
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))

    home, label, reason = acp_mux._pick_account(now=200.0)
    assert (home, label, reason) == (b, "b", "cooldown-probe")


def test_explicit_priority_strategy_keeps_round_robin(env):
    a = str(env / "a")
    b = str(env / "b")
    _registry_strategy(env, [
        {"home": a, "label": "a", "priority": 0},
        {"home": b, "label": "b", "priority": 0},
    ], "priority")

    assert acp_mux._pick_account(now=100.0)[1:] == ("a", "round-robin")
    assert acp_mux._pick_account(now=100.0)[1:] == ("b", "round-robin")
    assert acp_mux._pick_account(now=100.0)[1:] == ("a", "round-robin")


def test_lru_rotates_new_conversations_by_last_selected(env):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry_strategy(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ], "lru")

    picks = [
        acp_mux._pick_account(now=100.0 + index)[1] for index in range(4)
    ]
    # Idle tie breaks by priority then registry order; afterwards the
    # least-recently-selected lane wins.
    assert picks == ["a", "b", "c", "a"]


def test_lru_priority_breaks_idle_ties(env):
    _registry_strategy(env, [
        {"home": str(env / "slow"), "label": "slow", "priority": 5},
        {"home": str(env / "fast"), "label": "fast", "priority": 0},
    ], "lru")

    assert acp_mux._pick_account(now=100.0)[1:] == ("fast", "lru")
    assert acp_mux._pick_account(now=101.0)[1:] == ("slow", "lru")


def test_lru_ranks_freshly_cooled_down_lane_behind_idle_lanes(env, monkeypatch):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry_strategy(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ], "lru")
    monkeypatch.setattr(acp_mux.time, "time", lambda: 100.0)
    acp_mux._mark_failure(homes[0], "a", "quota", "429 quota exhausted")

    # a's 900s cooldown expired at 1000; it must rank behind lanes that
    # have been idle longer, then re-enter rotation once they advance.
    picks = [
        acp_mux._pick_account(now=now)[1] for now in (1001.0, 1002.0, 1003.0)
    ]
    assert picks == ["b", "c", "a"]


def test_lru_preserves_healthy_affinity_pin(env):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry_strategy(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ], "lru")

    original = acp_mux._pick_account(now=100.0, affinity="conversation-1")
    picks = [
        acp_mux._pick_account(
            now=101.0 + index,
            affinity="conversation-1",
            pin_affinity=True,
        )
        for index in range(5)
    ]
    assert all(pick[1] == original[1] for pick in picks)
    assert all(pick[2] == "affinity" for pick in picks)


def test_lru_fails_over_quarantined_pin_and_returns_to_preferred(env):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry_strategy(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ], "lru")

    original = acp_mux._pick_account(now=100.0, affinity="conversation-1")
    assert original[1] == "a"

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    state["accounts"][_health_key("a", homes[0])] = {"cooldown_until": 200.0}
    Path(acp_mux.STATE_PATH).write_text(json.dumps(state))

    failover = acp_mux._pick_account(
        now=101.0, affinity="conversation-1", pin_affinity=True
    )
    assert failover[1] == "b"
    assert failover[2] == "affinity-failover"

    recovered = acp_mux._pick_account(
        now=201.0, affinity="conversation-1", pin_affinity=True
    )
    assert recovered[1] == "a"
    assert recovered[2] == "affinity"


def test_lru_loads_legacy_state_without_last_selected(env):
    homes = [str(env / name) for name in ("a", "b")]
    _registry_strategy(env, [
        {"home": homes[0], "label": "a", "priority": 0},
        {"home": homes[1], "label": "b", "priority": 0},
    ], "lru")
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {"0": 1},
        "accounts": {
            _health_key("a", homes[0]): {
                "reason": "quota",
                "cooldown_until": 500.0,
                "failures": 1,
            },
        },
    }))

    # a's expired cooldown anchors it behind never-selected b.
    assert acp_mux._pick_account(now=600.0)[1:] == ("b", "lru")
    assert acp_mux._pick_account(now=601.0)[1:] == ("a", "lru")

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    assert state["accounts"][_health_key("a", homes[0])]["cooldown_until"] == 500.0
    assert state["accounts"][_health_key("b", homes[1])]["last_selected"] == 600.0
    assert state["accounts"][_health_key("a", homes[0])]["last_selected"] == 601.0


def test_lru_affinity_save_failure_falls_back_to_rendezvous(env, monkeypatch):
    homes = [str(env / name) for name in ("a", "b", "c")]
    _registry_strategy(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c"), strict=True)
    ], "lru")
    affinity = "persistence-failure"
    rows = [
        (0, index, home, label, f"{label}\t{home}")
        for index, (home, label) in enumerate(zip(homes, ("a", "b", "c"), strict=True))
    ]
    expected = acp_mux._affinity_pick(rows, affinity)
    monkeypatch.setattr(acp_mux, "_save_state_unlocked", lambda _state: False)

    selected = acp_mux._pick_account(now=100.0, affinity=affinity)

    assert selected[1] == expected[3]
    assert selected[2] == "affinity-state-fallback"


def test_lru_ignores_malformed_selection_timestamps(env):
    homes = [str(env / name) for name in ("a", "b", "c", "d")]
    _registry_strategy(env, [
        {"home": home, "label": label, "priority": 0}
        for home, label in zip(homes, ("a", "b", "c", "d"), strict=True)
    ], "lru")
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {},
        "accounts": {
            _health_key("a", homes[0]): {"last_selected": True},
            _health_key("b", homes[1]): {"last_selected": float("nan")},
            _health_key("c", homes[2]): {"last_selected": "yesterday"},
            _health_key("d", homes[3]): {"cooldown_until": True},
        },
    }))

    # Every malformed stamp reads as 0.0, so the rotation stays the
    # deterministic priority/registry order instead of NaN poisoning.
    picks = [
        acp_mux._pick_account(now=100.0 + index)[1] for index in range(4)
    ]
    assert picks == ["a", "b", "c", "d"]


@pytest.mark.parametrize("strategy", ["round-robin", 5, True, "", None])
def test_invalid_registry_strategy_fails_closed(env, strategy):
    _registry_strategy(env, [
        {"home": str(env / "a"), "label": "a", "priority": 0},
    ], strategy)

    assert acp_mux._pick_account(now=100.0) == ("", "", "registry-invalid")


def test_doctor_reports_invalid_registry_strategy(env, capsys):
    _registry_strategy(env, [
        {"home": str(env / "a"), "label": "a", "priority": 0},
    ], "round-robin")

    code = acp_mux.run_doctor(env={
        "ACP_MUX_ACCOUNTS": str(acp_mux.REGISTRY_PATH),
        "ACP_MUX_STATE": str(acp_mux.STATE_PATH),
        "ACP_MUX_LOG": str(acp_mux.LOG_PATH),
        "HOME": str(env),
    })
    assert code == 2
    assert "registry-problem=invalid-strategy" in capsys.readouterr().out


def test_failure_classification_is_strong_and_does_not_scan_normal_content():
    assert acp_mux._classify_failure("HTTP 429 RESOURCE_EXHAUSTED") == "quota"
    assert acp_mux._classify_failure("rate limit exceeded") == "quota"
    assert acp_mux._classify_failure("401 unauthenticated") == "auth"
    assert acp_mux._classify_failure("refresh token revoked") == "auth"
    assert acp_mux._classify_failure("ordinary model response about quotas") is None

    normal = json.dumps({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"content": "429 quota exceeded is an example"}},
    })
    assert acp_mux._classify_json_error(normal) is None

    error = json.dumps({"jsonrpc": "2.0", "id": 7, "error": {"code": 429, "message": "quota exceeded"}})
    assert acp_mux._classify_json_error(error) == ("quota", '{"code": 429, "message": "quota exceeded"}')

    nested_quota = json.dumps({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "update": {
                "stepUpdate": {
                    "state": "STATE_ERROR",
                    "errorMessage": "Agent execution terminated due to error.",
                    "error": {
                        "errorMessage": "request failed (code 429): Individual quota reached",
                        "httpCode": 429,
                    },
                }
            }
        },
    })
    classified = acp_mux._classify_json_error(nested_quota)
    assert classified is not None
    assert classified[0] == "quota"
    assert '"httpCode": 429' in classified[1]

    nested_auth = json.dumps({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "update": {
                "state": "STATE_ERROR",
                "errorMessage": "401 unauthenticated",
                "httpCode": 401,
            }
        },
    })
    classified = acp_mux._classify_json_error(nested_auth)
    assert classified is not None
    assert classified[0] == "auth"

    normal_nested_content = json.dumps({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "update": {
                "content": {
                    "text": "Example JSON: {\"error\": {\"code\": 429}}",
                    "error": {"code": 429, "message": "quota exceeded"},
                }
            }
        },
    })
    assert acp_mux._classify_json_error(normal_nested_content) is None


def test_mark_failure_persists_cooldown_without_vendor_credentials(env, monkeypatch):
    home = str(env / "account")
    monkeypatch.setattr(acp_mux.time, "time", lambda: 100.0)
    acp_mux._mark_failure(home, "account", "auth", "401 unauthenticated")

    state = json.loads(Path(acp_mux.STATE_PATH).read_text())
    record = state["accounts"][_health_key("account", home)]
    assert record["reason"] == "auth"
    assert record["cooldown_until"] == 400.0
    assert record["failures"] == 1


def test_duplicate_failure_lines_do_not_extend_same_event(env, monkeypatch):
    home = str(env / "account")
    times = iter([100.0, 102.0])
    monkeypatch.setattr(acp_mux.time, "time", lambda: next(times))

    acp_mux._mark_failure(home, "account", "quota", "429")
    acp_mux._mark_failure(home, "account", "quota", "RESOURCE_EXHAUSTED")

    state = json.loads(Path(acp_mux.STATE_PATH).read_text())
    record = state["accounts"][_health_key("account", home)]
    assert record["cooldown_until"] == 1000.0
    assert record["failures"] == 1


def test_secret_redaction_never_leaks_tokens():
    line = "refresh_token=0Aabcdef... ya29.sometokenhere"
    out = acp_mux._redact(line)
    assert "0Aabcdef" not in out
    assert "ya29.sometokenhere" not in out


def test_mux_has_no_direct_google_auth_or_internal_quota_client():
    source = (ROOT / "scripts" / "acp_mux.py").read_text(encoding="utf-8")
    assert "cloudcode-pa.googleapis.com" not in source
    assert "retrieveUserQuotaSummary" not in source
    assert "urllib.request" not in source
    assert "acp_token.json" not in source


def test_protocol_relay_with_fake_official_acp(tmp_path):
    fake = tmp_path / "fake_acp.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    print(json.dumps({'jsonrpc':'2.0','id':request.get('id'),'result':{'ok':True}}), flush=True)\n"
    )
    fake.chmod(0o755)

    home = tmp_path / "account-home"
    home.mkdir()
    registry = tmp_path / "accounts.json"
    registry.write_text(json.dumps({"accounts": [{"home": str(home), "label": "fake", "priority": 0}]}))
    state = tmp_path / "state.json"
    log = tmp_path / "mux.log"

    proc_env = os.environ.copy()
    proc_env.update({
        "ACP_MUX_ACCOUNTS": str(registry),
        "ACP_MUX_STATE": str(state),
        "ACP_MUX_LOG": str(log),
        "ACP_MUX_PAR": str(fake),
        "HOME": str(tmp_path),
        "HERMES_REAL_HOME": str(tmp_path),
        "HERMES_HOME": str(tmp_path / ".hermes"),
    })
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "acp_mux.py")],
        input=request,
        text=True,
        capture_output=True,
        env=proc_env,
        timeout=10,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    reply = json.loads(completed.stdout.strip())
    assert reply == {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
    assert "selected fake" in log.read_text()


def test_lru_strategy_entrypoint_rotates_across_restarts(tmp_path):
    fake = tmp_path / "fake_acp.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    print(json.dumps({'jsonrpc':'2.0','id':request.get('id'),'result':{'ok':True}}), flush=True)\n"
    )
    fake.chmod(0o755)

    accounts = []
    for name in ("a", "b", "c"):
        home = tmp_path / name
        home.mkdir()
        accounts.append({"home": str(home), "label": name, "priority": 0})
    registry = tmp_path / "accounts.json"
    registry.write_text(json.dumps({"strategy": "lru", "accounts": accounts}))
    state = tmp_path / "state.json"
    log = tmp_path / "mux.log"

    proc_env = os.environ.copy()
    proc_env.update({
        "ACP_MUX_ACCOUNTS": str(registry),
        "ACP_MUX_STATE": str(state),
        "ACP_MUX_LOG": str(log),
        "ACP_MUX_PAR": str(fake),
        "HOME": str(tmp_path),
        "HERMES_REAL_HOME": str(tmp_path),
        "HERMES_HOME": str(tmp_path / ".hermes"),
    })
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n"
    for _ in range(3):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "acp_mux.py")],
            input=request,
            text=True,
            capture_output=True,
            env=proc_env,
            timeout=10,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr

    labels = re.findall(r"selected (\S+) via lru", log.read_text(encoding="utf-8"))
    assert labels == ["a", "b", "c"]
    persisted = json.loads(state.read_text(encoding="utf-8"))
    assert all(
        isinstance(record.get("last_selected"), (int, float))
        for record in persisted["accounts"].values()
    )


def test_invalid_strategy_entrypoint_refuses_startup(tmp_path):
    fake = tmp_path / "fake_acp.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    print(json.dumps({'jsonrpc':'2.0','id':request.get('id'),'result':{'ok':True}}), flush=True)\n"
    )
    fake.chmod(0o755)
    home = tmp_path / "account-home"
    home.mkdir()
    registry = tmp_path / "accounts.json"
    registry.write_text(json.dumps({
        "strategy": "round-robin",
        "accounts": [{"home": str(home), "label": "fake", "priority": 0}],
    }))

    proc_env = os.environ.copy()
    proc_env.update({
        "ACP_MUX_ACCOUNTS": str(registry),
        "ACP_MUX_STATE": str(tmp_path / "state.json"),
        "ACP_MUX_LOG": str(tmp_path / "mux.log"),
        "ACP_MUX_PAR": str(fake),
        "HOME": str(tmp_path),
        "HERMES_REAL_HOME": str(tmp_path),
        "HERMES_HOME": str(tmp_path / ".hermes"),
    })
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "acp_mux.py")],
        input=request,
        text=True,
        capture_output=True,
        env=proc_env,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 2
    assert "registry is present but unusable" in completed.stderr


def test_official_mux_prunes_expired_sessions_and_keeps_resumable_ones(
    tmp_path, monkeypatch
):
    fake = tmp_path / "fake_acp.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    print(json.dumps({'jsonrpc':'2.0','id':request.get('id'),'result':{'ok':True}}), flush=True)\n"
    )
    fake.chmod(0o755)

    home = tmp_path / "account-home"
    home.mkdir()
    now = time.time()
    stale_id = "99999999-9999-4999-8999-999999999999"
    active_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    stale_bundle = _write_session_bundle(home, stale_id, now - 2 * 86400)
    active_bundle = _write_session_bundle(home, active_id, now - 2 * 86400)

    hermes_home = tmp_path / ".hermes"
    checkpoint = hermes_home / "cache" / acp_mux._SESSION_STATE_FILENAME
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        json.dumps({
            "version": 1,
            "states": {
                active_id: {"session_id": active_id, "updated_at": now - 60},
            },
        }),
        encoding="utf-8",
    )
    registry = tmp_path / "accounts.json"
    registry.write_text(json.dumps({"accounts": [{"home": str(home), "label": "test", "priority": 0}]}))
    mux_state = tmp_path / "mux-state.json"
    # F4 review R2: the stale bundle needs positive owner evidence
    # (registered lane, ephemeral) for the subprocess GC to delete it.
    monkeypatch.setattr(acp_mux, "STATE_PATH", str(mux_state))
    monkeypatch.setattr(acp_mux, "REGISTRY_PATH", str(registry))
    assert acp_mux._record_session_owner(
        stale_id, str(home), "test", origin="agent", lifecycle="ephemeral"
    )
    # F3: the GC only walks lanes with positively-cleared (stale) leases.
    # Path is built against the subprocess ACP_MUX_STATE, not this process's
    # module-level STATE_PATH default.
    lease = (
        Path(str(mux_state) + ".leases")
        / f"{acp_mux._lane_fingerprint(str(home), 'test')}.lease"
    )
    lease.parent.mkdir(parents=True, exist_ok=True)
    lease.write_text(json.dumps({"at": 0.0, "mux_pid": 1}))
    log = tmp_path / "mux.log"
    proc_env = os.environ.copy()
    proc_env.update({
        "ACP_MUX_ACCOUNTS": str(registry),
        "ACP_MUX_STATE": str(mux_state),
        "ACP_MUX_LOG": str(log),
        "ACP_MUX_PAR": str(fake),
        "HOME": str(tmp_path),
        "HERMES_REAL_HOME": str(tmp_path),
        "HERMES_HOME": str(hermes_home),
        "ACP_MUX_SESSION_GC": "1",
        "ACP_MUX_F3_CUTOVER_ACK": "1",
        "ACP_MUX_F4_PROCESS_TREE_ACK": "1",
    })
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "antigravity-acp-mux.py")],
        input=request,
        text=True,
        capture_output=True,
        env=proc_env,
        timeout=10,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert not any(path.exists() for path in stale_bundle)
    assert all(path.exists() for path in active_bundle)
    assert "session-gc expired=1" in log.read_text(encoding="utf-8")


def test_nested_quota_error_quarantines_account_and_remaps_affinity(tmp_path):
    fake = tmp_path / "fake_acp.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    rid = request.get('id')\n"
        "    if request.get('method') == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':rid,'result':{'ok':True}}), flush=True)\n"
        "    else:\n"
        "        print(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{'update':{'stepUpdate':{'state':'STATE_ERROR','error':{'httpCode':429,'errorMessage':'Individual quota reached'}}}}}), flush=True)\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':rid,'result':{'ok':False}}), flush=True)\n"
    )
    fake.chmod(0o755)

    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    registry = tmp_path / "accounts.json"
    registry.write_text(json.dumps({"accounts": [
        {"home": str(a), "label": "a", "priority": 0},
        {"home": str(b), "label": "b", "priority": 0},
    ]}))
    state = tmp_path / "state.json"
    log = tmp_path / "mux.log"
    affinity = "conversation-sticky"

    # Determine which account this affinity initially selects, then execute the
    # mux with that exact registry/state and emit a nested quota error.
    old_registry, old_state, old_log = acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH, acp_mux.LOG_PATH
    try:
        acp_mux.REGISTRY_PATH = str(registry)
        acp_mux.STATE_PATH = str(state)
        acp_mux.LOG_PATH = str(log)
        original = acp_mux._pick_account(now=acp_mux.time.time(), affinity=affinity)
    finally:
        acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH, acp_mux.LOG_PATH = old_registry, old_state, old_log

    proc_env = os.environ.copy()
    proc_env.update({
        "ACP_MUX_ACCOUNTS": str(registry),
        "ACP_MUX_STATE": str(state),
        "ACP_MUX_LOG": str(log),
        "ACP_MUX_PAR": str(fake),
        "HOME": str(tmp_path),
        "HERMES_REAL_HOME": str(tmp_path),
        "HERMES_HOME": str(tmp_path / ".hermes"),
        "ACP_MUX_AFFINITY": affinity,
        "ACP_MUX_AFFINITY_PIN": "1",
        "ACP_MUX_QUOTA_COOLDOWN": "900",
    })
    requests = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/prompt"}),
        "",
    ])
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "acp_mux.py")],
        input=requests,
        text=True,
        capture_output=True,
        env=proc_env,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    persisted = json.loads(state.read_text())
    original_home, original_label, _ = original
    record = persisted["accounts"][_health_key(original_label, original_home)]
    assert record["reason"] == "quota"
    assert record["failures"] == 1

    old_registry, old_state = acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH
    try:
        acp_mux.REGISTRY_PATH = str(registry)
        acp_mux.STATE_PATH = str(state)
        remapped = acp_mux._pick_account(now=record["last_failure_at"] + 1, affinity=affinity)
    finally:
        acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH = old_registry, old_state
    assert remapped[1] != original_label


def test_model_prefilter_mixed_tier_conservation_priority_and_lru(tmp_path):
    promo = tmp_path / "promo"
    pro = tmp_path / "pro"
    ultra = tmp_path / "ultra"
    for d in (promo, pro, ultra):
        d.mkdir()
    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    registry.write_text(
        json.dumps(
            {
                "strategy": "priority",
                "accounts": [
                    {"home": str(ultra), "label": "ultra", "priority": 0},
                    {"home": str(pro), "label": "pro", "priority": 0},
                    {"home": str(promo), "label": "promo", "priority": 0},
                ],
            }
        )
    )
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("ultra", ultra): {
                        "models": [
                            "fake-model-shared",
                            "fake-model-pro",
                            "fake-model-ultra",
                        ],
                        "models_observed_at": 100.0,
                    },
                    _health_key("pro", pro): {
                        "models": ["fake-model-shared", "fake-model-pro"],
                        "models_observed_at": 100.0,
                    },
                    _health_key("promo", promo): {
                        "models": ["fake-model-shared"],
                        "models_observed_at": 100.0,
                    },
                },
                "affinities": {},
            }
        )
    )

    old_registry, old_state = acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH
    try:
        acp_mux.REGISTRY_PATH = str(registry)
        acp_mux.STATE_PATH = str(state)

        # Priority strategy conserves higher-tier lanes for tier-exclusive models.
        _, label_shared, _ = acp_mux._pick_account(
            now=200.0, model="fake-model-shared"
        )
        assert label_shared == "promo"

        _, label_pro, _ = acp_mux._pick_account(now=201.0, model="fake-model-pro")
        assert label_pro == "pro"

        _, label_ultra, _ = acp_mux._pick_account(
            now=202.0, model="fake-model-ultra"
        )
        assert label_ultra == "ultra"

        # Empty/unset model preserves legacy priority round-robin without filtering.
        _, label_unset, reason_unset = acp_mux._pick_account(now=203.0, model="")
        assert label_unset == "ultra"
        assert reason_unset == "round-robin"

        # LRU strategy skips unsupported lanes and breaks idle-time ties toward smaller model sets.
        registry.write_text(
            json.dumps(
                {
                    "strategy": "lru",
                    "accounts": [
                        {"home": str(ultra), "label": "ultra", "priority": 0},
                        {"home": str(pro), "label": "pro", "priority": 0},
                        {"home": str(promo), "label": "promo", "priority": 0},
                    ],
                }
            )
        )
        state.write_text(
            json.dumps(
                {
                    "version": 1,
                    "cursor": {},
                    "accounts": {
                        _health_key("ultra", ultra): {
                            "models": [
                                "fake-model-shared",
                                "fake-model-pro",
                                "fake-model-ultra",
                            ],
                            "models_observed_at": 100.0,
                        },
                        _health_key("pro", pro): {
                            "models": ["fake-model-shared", "fake-model-pro"],
                            "models_observed_at": 100.0,
                        },
                        _health_key("promo", promo): {
                            "models": ["fake-model-shared"],
                            "models_observed_at": 100.0,
                        },
                    },
                    "affinities": {},
                }
            )
        )
        _, lru_first, lru_reason = acp_mux._pick_account(
            now=204.0, model="fake-model-pro"
        )
        assert lru_first == "pro"
        assert lru_reason == "lru"
        _, lru_second, _ = acp_mux._pick_account(now=205.0, model="fake-model-pro")
        assert lru_second == "ultra"
    finally:
        acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH = old_registry, old_state


def test_model_prefilter_preserves_affinity_failover_and_cooldown_probe(tmp_path):
    promo = tmp_path / "promo"
    pro = tmp_path / "pro"
    promo.mkdir()
    pro.mkdir()
    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    registry.write_text(
        json.dumps(
            {
                "accounts": [
                    {"home": str(promo), "label": "promo", "priority": 0},
                    {"home": str(pro), "label": "pro", "priority": 0},
                ]
            }
        )
    )
    digest = acp_mux._affinity_digest("conv-119")
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("promo", promo): {
                        "models": ["fake-model-shared"],
                        "models_observed_at": 100.0,
                    },
                    _health_key("pro", pro): {
                        "models": ["fake-model-shared", "fake-model-pro"],
                        "models_observed_at": 100.0,
                    },
                },
                "affinities": {
                    digest: {
                        "account_key": _health_key("promo", promo),
                        "selected_key": _health_key("promo", promo),
                        "updated_at": 100.0,
                    }
                },
            }
        )
    )

    old_registry, old_state = acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH
    try:
        acp_mux.REGISTRY_PATH = str(registry)
        acp_mux.STATE_PATH = str(state)

        # Pinned affinity stays on promo when promo supports the requested model.
        _, label_keep, reason_keep = acp_mux._pick_account(
            now=150.0,
            affinity="conv-119",
            pin_affinity=True,
            model="fake-model-shared",
        )
        assert label_keep == "promo"
        assert reason_keep == "affinity"

        # Switching to a model promo does not support fails over to pro cleanly.
        _, label_failover, reason_failover = acp_mux._pick_account(
            now=151.0,
            affinity="conv-119",
            pin_affinity=True,
            model="fake-model-pro",
        )
        assert label_failover == "pro"
        assert reason_failover == "affinity-failover"

        # All-cooldown fallback still probes, preferring lanes known to support the model.
        state.write_text(
            json.dumps(
                {
                    "version": 1,
                    "cursor": {},
                    "accounts": {
                        _health_key("promo", promo): {
                            "cooldown_until": 500.0,
                            "models": ["fake-model-shared"],
                            "models_observed_at": 100.0,
                        },
                        _health_key("pro", pro): {
                            "cooldown_until": 600.0,
                            "models": ["fake-model-shared", "fake-model-pro"],
                            "models_observed_at": 100.0,
                        },
                    },
                    "affinities": {},
                }
            )
        )
        _, probe_label, probe_reason = acp_mux._pick_account(
            now=200.0, model="fake-model-pro"
        )
        assert probe_label == "pro"
        assert probe_reason == "cooldown-probe"
    finally:
        acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH = old_registry, old_state


def test_legacy_state_compat_and_stalest_probe_for_new_model(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    registry.write_text(
        json.dumps(
            {
                "accounts": [
                    {"home": str(a), "label": "a", "priority": 0},
                    {"home": str(b), "label": "b", "priority": 0},
                ]
            }
        )
    )
    # Legacy state format without models / models_observed_at fields.
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {"0": 0},
                "accounts": {
                    _health_key("a", a): {"cooldown_until": 9999.0},
                },
                "affinities": {},
            }
        )
    )

    old_registry, old_state = acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH
    try:
        acp_mux.REGISTRY_PATH = str(registry)
        acp_mux.STATE_PATH = str(state)
        _, legacy_label, _ = acp_mux._pick_account(now=100.0, model="fake-model-new")
        assert legacy_label == "b"

        # Both lanes cached without fake-model-new: probe the stalest observed lane.
        state.write_text(
            json.dumps(
                {
                    "version": 1,
                    "cursor": {},
                    "accounts": {
                        _health_key("a", a): {
                            "models": ["fake-model-shared"],
                            "models_observed_at": 250.0,
                        },
                        _health_key("b", b): {
                            "models": ["fake-model-shared"],
                            "models_observed_at": 120.0,
                        },
                    },
                    "affinities": {},
                }
            )
        )
        _, probe_label, probe_reason = acp_mux._pick_account(
            now=300.0, model="fake-model-new"
        )
        assert probe_label == "b"
        assert probe_reason == "model-probe"
    finally:
        acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH = old_registry, old_state


def test_collapsed_base_id_matches_effort_sibling_group(env):
    sib = env / "sib"
    plain = env / "plain"
    single = env / "single"
    for d in (sib, plain, single):
        d.mkdir()
    _registry(env, [
        {"home": str(sib), "label": "sib", "priority": 0},
        {"home": str(plain), "label": "plain", "priority": 0},
        {"home": str(single), "label": "single", "priority": 0},
    ])
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {},
        "accounts": {
            _health_key("sib", sib): {
                "models": [
                    "fake-model-shared",
                    "fake-model-a-low",
                    "fake-model-a-medium",
                    "fake-model-a-high",
                ],
                "models_observed_at": 100.0,
            },
            _health_key("plain", plain): {
                "models": ["fake-model-shared"],
                "models_observed_at": 100.0,
            },
            _health_key("single", single): {
                "models": ["fake-model-shared", "fake-model-b-low"],
                "models_observed_at": 100.0,
            },
        },
        "affinities": {},
    }))

    # A collapsed base id matches the lane holding 2+ effort siblings of that base.
    _, label, reason = acp_mux._pick_account(now=200.0, model="fake-model-a")
    assert label == "sib"
    assert reason == "priority"

    # A singleton suffixed family is not a group: the request keeps the legacy probe path.
    _, _, singleton_reason = acp_mux._pick_account(now=201.0, model="fake-model-b")
    assert singleton_reason == "model-probe"


def test_collapsed_base_id_keeps_exact_match_and_suffixed_id_semantics(env):
    exact = env / "exact"
    sib = env / "sib"
    for d in (exact, sib):
        d.mkdir()
    _registry(env, [
        {"home": str(exact), "label": "exact", "priority": 0},
        {"home": str(sib), "label": "sib", "priority": 0},
    ])
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {},
        "accounts": {
            _health_key("exact", exact): {
                # The server offers the bare base itself: a real model, never a collapsed group.
                "models": ["fake-model-a", "fake-model-a-low", "fake-model-a-high"],
                "models_observed_at": 100.0,
            },
            _health_key("sib", sib): {
                "cooldown_until": 9999.0,
                "models": ["fake-model-a-low", "fake-model-a-high"],
                "models_observed_at": 100.0,
            },
        },
        "affinities": {},
    }))

    # The verbatim-base lane supports the request through exact membership; the cooling
    # sibling-only lane cannot interfere.
    _, label, reason = acp_mux._pick_account(now=200.0, model="fake-model-a")
    assert label == "exact"
    assert reason == "priority"

    # An effort-suffixed request id is an explicit composite choice: it is never
    # reinterpreted as a collapsed base, so the legacy probe path still answers it.
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {},
        "accounts": {
            _health_key("exact", exact): {
                "models": ["fake-model-a-high-low", "fake-model-a-high-medium"],
                "models_observed_at": 100.0,
            },
            _health_key("sib", sib): {
                "models": ["fake-model-shared"],
                "models_observed_at": 100.0,
            },
        },
        "affinities": {},
    }))
    _, _, suffixed_reason = acp_mux._pick_account(now=201.0, model="fake-model-a-high")
    assert suffixed_reason == "model-probe"


def test_collapsed_base_id_preserves_affinity_pin(env):
    sib = env / "sib"
    pro = env / "pro"
    for d in (sib, pro):
        d.mkdir()
    _registry(env, [
        {"home": str(sib), "label": "sib", "priority": 0},
        {"home": str(pro), "label": "pro", "priority": 0},
    ])
    digest = acp_mux._affinity_digest("conv-collapse")
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {},
        "accounts": {
            _health_key("sib", sib): {
                "models": ["fake-model-shared", "fake-model-a-low", "fake-model-a-high"],
                "models_observed_at": 100.0,
            },
            _health_key("pro", pro): {
                "models": ["fake-model-shared", "fake-model-pro"],
                "models_observed_at": 100.0,
            },
        },
        "affinities": {
            digest: {
                "account_key": _health_key("sib", sib),
                "selected_key": _health_key("sib", sib),
                "updated_at": 100.0,
            }
        },
    }))

    # Multi-turn: the pinned conversation keeps its lane while a collapsed base id is
    # requested — sibling matching feeds the affinity branch instead of degrading every
    # spawn to model-probe.
    for turn, now in enumerate((150.0, 151.0), start=1):
        _, label, reason = acp_mux._pick_account(
            now=now, affinity="conv-collapse", pin_affinity=True, model="fake-model-a",
        )
        assert label == "sib", turn
        assert reason == "affinity", turn

    # A model the pinned lane does not support still fails over cleanly.
    _, failover_label, failover_reason = acp_mux._pick_account(
        now=152.0, affinity="conv-collapse", pin_affinity=True, model="fake-model-pro",
    )
    assert failover_label == "pro"
    assert failover_reason == "affinity-failover"


def test_collapsed_base_id_rotates_by_lru_not_model_probe(env):
    a = env / "a"
    b = env / "b"
    for d in (a, b):
        d.mkdir()
    _registry_strategy(env, [
        {"home": str(a), "label": "a", "priority": 0},
        {"home": str(b), "label": "b", "priority": 0},
    ], "lru")
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {},
        "accounts": {
            _health_key("a", a): {
                "models": ["fake-model-shared", "fake-model-a-low", "fake-model-a-high"],
                "models_observed_at": 100.0,
            },
            _health_key("b", b): {
                "models": ["fake-model-shared", "fake-model-a-medium", "fake-model-a-xhigh"],
                "models_observed_at": 100.0,
            },
        },
        "affinities": {},
    }))

    picks = [
        acp_mux._pick_account(now=100.0 + index, model="fake-model-a")[1:]
        for index in range(2)
    ]
    # Both lanes match the collapsed base through sibling groups; lru ranks by
    # last_selected (idle tie breaks by registry order) instead of probing.
    assert picks == [("a", "lru"), ("b", "lru")]


def test_collapsed_base_cooldown_probe_prefers_sibling_lane(env):
    sib = env / "sib"
    none = env / "none"
    for d in (sib, none):
        d.mkdir()
    _registry(env, [
        {"home": str(sib), "label": "sib", "priority": 0},
        {"home": str(none), "label": "none", "priority": 0},
    ])
    Path(acp_mux.STATE_PATH).write_text(json.dumps({
        "version": 1,
        "cursor": {},
        "accounts": {
            _health_key("sib", sib): {
                # Later cooldown, but the sibling group proves support: the all-cooling
                # probe must rank known-supported lanes ahead of known-unsupported ones.
                "cooldown_until": 900.0,
                "models": ["fake-model-a-low", "fake-model-a-high"],
                "models_observed_at": 100.0,
            },
            _health_key("none", none): {
                "cooldown_until": 500.0,
                "models": ["fake-model-shared"],
                "models_observed_at": 100.0,
            },
        },
        "affinities": {},
    }))

    _, label, reason = acp_mux._pick_account(now=200.0, model="fake-model-a")
    assert label == "sib"
    assert reason == "cooldown-probe"


def test_evict_collapsed_base_id_stays_consistent_with_sibling_cache(env):
    a = env / "a"
    b = env / "b"
    for d in (a, b):
        d.mkdir()
    home_a, home_b = str(a), str(b)

    def _state(accounts: dict) -> None:
        Path(acp_mux.STATE_PATH).write_text(json.dumps({
            "version": 1,
            "cursor": {},
            "accounts": accounts,
            "affinities": {},
        }))

    def _record(label: str, home: str) -> dict:
        return json.loads(Path(acp_mux.STATE_PATH).read_text())["accounts"][_health_key(label, home)]

    _state({
        _health_key("a", home_a): {
            "models": ["fake-model-a-low", "fake-model-a-high", "fake-model-a-xhigh"],
            "models_observed_at": 100.0,
        },
        _health_key("b", home_b): {
            "models": ["fake-model-b-low"],
            "models_observed_at": 100.0,
        },
    })

    # A synthetic collapsed base id is not a real server model: an unsupported error
    # naming only the base must not leave exclusion noise against the sibling cache.
    assert acp_mux._evict_account_model(
        home_a, "a", "fake-model-a",
        detail="model 'fake-model-a' is not supported", now=200.0,
    ) is False
    rec = _record("a", home_a)
    assert rec["models"] == ["fake-model-a-low", "fake-model-a-high", "fake-model-a-xhigh"]
    assert not rec.get("excluded_models")
    assert "skipped synthetic" in Path(acp_mux.LOG_PATH).read_text()

    # When the error names a cached sibling, that real model is evicted instead and
    # the base stays matchable while 2+ siblings remain.
    assert acp_mux._evict_account_model(
        home_a, "a", "fake-model-a",
        detail="model 'fake-model-a-high' is not supported", now=201.0,
    ) is True
    rec = _record("a", home_a)
    assert rec["models"] == ["fake-model-a-low", "fake-model-a-xhigh"]
    assert rec["excluded_models"] == ["fake-model-a-high"]

    _registry(env, [
        {"home": home_a, "label": "a", "priority": 0},
        {"home": home_b, "label": "b", "priority": 0},
    ])
    _, label, reason = acp_mux._pick_account(now=300.0, model="fake-model-a")
    assert label == "a"
    assert reason != "model-probe"

    # Genuinely unknown and singleton-family ids keep the legacy exclusion recording.
    assert acp_mux._evict_account_model(home_a, "a", "fake-model-new", detail="", now=400.0) is True
    assert acp_mux._evict_account_model(home_b, "b", "fake-model-b", detail="", now=401.0) is True
    accounts = json.loads(Path(acp_mux.STATE_PATH).read_text())["accounts"]
    assert "fake-model-new" in accounts[_health_key("a", home_a)]["excluded_models"]
    assert "fake-model-b" in accounts[_health_key("b", home_b)]["excluded_models"]


def test_doctor_refresh_models_warms_cache_and_prefilters_first_request(tmp_path):
    promo = tmp_path / "promo"
    pro = tmp_path / "pro"
    promo.mkdir()
    pro.mkdir()
    spawn_log = tmp_path / "spawns.jsonl"
    fake = tmp_path / "fake_acp_tier.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"LOG = {str(spawn_log)!r}\n"
        "home = os.environ.get('HOME', '')\n"
        "with open(LOG, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'home': home, 'has_mux_model': 'ACP_MUX_MODEL' in os.environ}) + '\\n')\n"
        "models = ['fake-model-shared'] if home.endswith('promo') else ['fake-model-shared', 'fake-model-pro']\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    rid = req.get('id')\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': 1}}), flush=True)\n"
        "    elif method == 'session/new':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {\n"
        "            'sessionId': 's-warm',\n"
        "            'configOptions': [{'id': 'model', 'category': 'model', 'currentValue': models[0], 'options': [{'value': m} for m in models]}],\n"
        "            'models': {'availableModels': [{'modelId': m} for m in models]},\n"
        "        }}), flush=True)\n"
        "    elif method == 'session/prompt':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'stopReason': 'end_turn', 'served_by': os.path.basename(home)}}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    log = tmp_path / "mux.log"
    registry.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "default_home": str(promo),
                "accounts": [
                    {"home": str(promo), "label": "promo-secret-label", "priority": 0},
                    {"home": str(pro), "label": "pro-secret-label", "priority": 0},
                ],
            }
        )
    )
    env = os.environ.copy()
    env.update(
        {
            "ACP_MUX_ACCOUNTS": str(registry),
            "ACP_MUX_STATE": str(state),
            "ACP_MUX_LOG": str(log),
            "ACP_MUX_PAR": str(fake),
            "ACP_MUX_HOME": str(tmp_path),
            "HOME": str(tmp_path),
            "HERMES_REAL_HOME": str(tmp_path),
            "HERMES_HOME": str(tmp_path / ".hermes"),
        }
    )

    # Plain doctor remains strictly read-only.
    plain = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "acp_mux.py"), "doctor"],
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert plain.returncode == 0, plain.stderr
    assert not state.exists()
    assert not spawn_log.exists()

    # doctor --refresh-models warms acp-mux-state.json via official ACP handshake.
    warm = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "acp_mux.py"),
            "doctor",
            "--refresh-models",
        ],
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert warm.returncode == 0, warm.stdout + warm.stderr
    assert "promo-secret-label" not in warm.stdout
    assert "pro-secret-label" not in warm.stdout
    assert "models-refreshed=1" in warm.stdout
    assert "models-refreshed=2" in warm.stdout

    persisted = json.loads(state.read_text(encoding="utf-8"))
    assert persisted["accounts"][_health_key("promo-secret-label", promo)]["models"] == [
        "fake-model-shared"
    ]
    assert persisted["accounts"][_health_key("pro-secret-label", pro)]["models"] == [
        "fake-model-shared",
        "fake-model-pro",
    ]
    assert persisted["accounts"][_health_key("pro-secret-label", pro)][
        "models_observed_at"
    ] > 0

    spawn_log.unlink()
    env["ACP_MUX_MODEL"] = "fake-model-pro"
    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/prompt"}),
            "",
        ]
    )
    routed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "acp_mux.py")],
        input=requests,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert routed.returncode == 0, routed.stderr
    spawns = [
        json.loads(line)
        for line in spawn_log.read_text(encoding="utf-8").splitlines()
    ]
    assert spawns == [{"home": str(pro), "has_mux_model": False}]
    responses = [
        json.loads(line)
        for line in routed.stdout.splitlines()
        if line.strip()
    ]
    prompt_res = [r for r in responses if r.get("id") == 3]
    assert prompt_res[0]["result"]["served_by"] == "pro"


def test_relay_passive_refresh_and_selective_model_eviction_without_quarantine(
    tmp_path,
):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    fake = tmp_path / "fake_acp_evict.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    rid = req.get('id')\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': 1}}), flush=True)\n"
        "    elif method == 'session/new':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {\n"
        "            'sessionId': 's-1',\n"
        "            'configOptions': [{'id': 'model', 'category': 'model', 'currentValue': 'fake-model-shared', 'options': [{'value': 'fake-model-shared'}, {'value': 'fake-model-retired'}]}],\n"
        "        }}), flush=True)\n"
        "    elif method == 'session/set_model':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32602, 'message': 'unsupported model'}}), flush=True)\n"
        "    elif method == 'session/prompt':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {\n"
        "            'sessionUpdate': 'config_option_update',\n"
        "            'configOptions': [{'id': 'model', 'category': 'model', 'currentValue': 'fake-model-shared', 'options': [{'value': 'fake-model-shared'}, {'value': 'fake-model-added'}]}],\n"
        "        }}}), flush=True)\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'stopReason': 'end_turn'}}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    log = tmp_path / "mux.log"
    registry.write_text(
        json.dumps(
            {
                "accounts": [
                    {"home": str(a), "label": "a", "priority": 0},
                    {"home": str(b), "label": "b", "priority": 1},
                ]
            }
        )
    )
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("a", a): {
                        "models": ["fake-model-shared", "fake-model-retired"],
                        "models_observed_at": 100.0,
                    },
                    _health_key("b", b): {
                        "models": ["fake-model-shared", "fake-model-retired"],
                        "models_observed_at": 100.0,
                    },
                },
                "affinities": {},
            }
        )
    )

    env = os.environ.copy()
    env.update(
        {
            "ACP_MUX_ACCOUNTS": str(registry),
            "ACP_MUX_STATE": str(state),
            "ACP_MUX_LOG": str(log),
            "ACP_MUX_PAR": str(fake),
            "ACP_MUX_HOME": str(tmp_path),
            "HOME": str(tmp_path),
            "HERMES_REAL_HOME": str(tmp_path),
            "HERMES_HOME": str(tmp_path / ".hermes"),
            "ACP_MUX_MODEL": "fake-model-retired",
        }
    )

    # First run: a is chosen; session/set_model rejects fake-model-retired -> evict without quarantine.
    requests_evict = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_model",
                    "params": {"sessionId": "s-1", "modelId": "fake-model-retired"},
                }
            ),
            "",
        ]
    )
    res_evict = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "acp_mux.py")],
        input=requests_evict,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert res_evict.returncode == 0, res_evict.stderr
    persisted = json.loads(state.read_text(encoding="utf-8"))
    rec_a = persisted["accounts"][_health_key("a", a)]
    assert "fake-model-retired" not in rec_a["models"]
    assert "fake-model-retired" in rec_a["excluded_models"]
    assert rec_a.get("cooldown_until", 0) == 0

    old_registry, old_state = acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH
    try:
        acp_mux.REGISTRY_PATH = str(registry)
        acp_mux.STATE_PATH = str(state)
        # Subsequent request for fake-model-retired routes to b.
        _, next_retired, _ = acp_mux._pick_account(
            now=acp_mux.time.time(), model="fake-model-retired"
        )
        assert next_retired == "b"
        # Lane a remains healthy for fake-model-shared.
        _, next_shared, _ = acp_mux._pick_account(
            now=acp_mux.time.time(), model="fake-model-shared"
        )
        assert next_shared == "a"
    finally:
        acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH = old_registry, old_state

    # Second run on lane a: passive config_option_update refreshes models list.
    env["ACP_MUX_MODEL"] = "fake-model-shared"
    requests_update = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/prompt"}),
            "",
        ]
    )
    res_update = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "acp_mux.py")],
        input=requests_update,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert res_update.returncode == 0, res_update.stderr
    persisted2 = json.loads(state.read_text(encoding="utf-8"))
    rec_a2 = persisted2["accounts"][_health_key("a", a)]
    assert "fake-model-added" in rec_a2["models"]


def _union_fixture(tmp_path, observed_at):
    """Two-lane registry; lane b holds a fresh cached capability set, lane a is live."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    fake = tmp_path / "fake_acp_union.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "MODEL_OPTION = {'id': 'model', 'category': 'model', 'currentValue': 'fake-model-local',\n"
        "                'options': [{'value': 'fake-model-local', 'name': 'Fake Model Local'}]}\n"
        "MODELS = {'currentModelId': 'fake-model-local', 'availableModels':\n"
        "          [{'modelId': 'fake-model-local', 'name': 'Fake Model Local'}]}\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    rid = req.get('id')\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': 1}}), flush=True)\n"
        "    elif method == 'session/new':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {\n"
        "            'sessionId': 's-1', 'configOptions': [MODEL_OPTION], 'models': MODELS,\n"
        "        }}), flush=True)\n"
        "    elif method == 'session/prompt':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'stopReason': 'end_turn'}}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    registry.write_text(
        json.dumps(
            {
                "accounts": [
                    {"home": str(a), "label": "a", "priority": 0},
                    {"home": str(b), "label": "b", "priority": 0},
                ]
            }
        )
    )
    state.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("b", b): {
                        "models": ["fake-model-shared", "fake-model-remote"],
                        "model_names": {
                            "fake-model-shared": "Fake Model Shared",
                            "fake-model-remote": "Fake Model Remote",
                        },
                        "models_observed_at": observed_at,
                    }
                },
                "affinities": {},
            }
        )
    )
    env = os.environ.copy()
    env.update(
        {
            "ACP_MUX_ACCOUNTS": str(registry),
            "ACP_MUX_STATE": str(state),
            "ACP_MUX_LOG": str(tmp_path / "mux.log"),
            "ACP_MUX_PAR": str(fake),
            "ACP_MUX_HOME": str(tmp_path),
            "HOME": str(tmp_path),
            "HERMES_REAL_HOME": str(tmp_path),
            "HERMES_HOME": str(tmp_path / ".hermes"),
        }
    )
    return env, state


def _session_new_response(stdout: str) -> dict:
    for line in stdout.splitlines():
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict) and payload.get("id") == 2:
            return payload
    raise AssertionError(f"no session/new response in stdout: {stdout!r}")


@pytest.mark.parametrize(
    "entry_script",
    ["acp_mux.py", "antigravity-acp-mux.py"],
)
def test_session_new_picker_surface_widened_to_fleet_union(tmp_path, entry_script):
    env, state = _union_fixture(tmp_path, time.time())
    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new"}),
            "",
        ]
    )
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / entry_script)],
        input=requests,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    resp = _session_new_response(res.stdout)
    option = next(
        opt
        for opt in resp["result"]["configOptions"]
        if opt.get("category") == "model"
    )
    values = [entry["value"] for entry in option["options"]]
    assert values[0] == "fake-model-local"
    assert {"value": "fake-model-shared", "name": "Fake Model Shared"} in option["options"]
    assert {"value": "fake-model-remote", "name": "Fake Model Remote"} in option["options"]
    assert option["currentValue"] == "fake-model-local"
    available = {
        entry["modelId"]: entry for entry in resp["result"]["models"]["availableModels"]
    }
    assert available["fake-model-remote"]["name"] == "Fake Model Remote"
    assert resp["result"]["models"]["currentModelId"] == "fake-model-local"
    persisted = json.loads(state.read_text(encoding="utf-8"))
    bound = next(
        record
        for key, record in persisted["accounts"].items()
        if record.get("model_names", {}).get("fake-model-local")
    )
    assert bound["model_names"]["fake-model-local"] == "Fake Model Local"


def test_fleet_model_union_skips_cooldown_stale_and_excluded(env):
    now = 1_000_000.0
    state_path = Path(acp_mux.STATE_PATH)
    homes = {name: str(env / name) for name in ("fresh", "cooling", "stale", "mix")}
    state_path.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("fresh", homes["fresh"]): {
                        "models": ["fake-model-fresh"],
                        "model_names": {"fake-model-fresh": "Fresh One"},
                        "models_observed_at": now - 60,
                    },
                    _health_key("cooling", homes["cooling"]): {
                        "models": ["fake-model-cooling"],
                        "models_observed_at": now - 60,
                        "cooldown_until": now + 300,
                    },
                    _health_key("stale", homes["stale"]): {
                        "models": ["fake-model-stale"],
                        "models_observed_at": (
                            now - acp_mux.MODEL_CAPABILITY_STALE_SECONDS - 1
                        ),
                    },
                    _health_key("mix", homes["mix"]): {
                        "models": ["fake-model-kept", "fake-model-dropped"],
                        "excluded_models": ["fake-model-dropped"],
                        "models_observed_at": now - 10,
                    },
                },
                "affinities": {},
            }
        )
    )
    union = dict(acp_mux._fleet_model_union(now))
    assert set(union) == {"fake-model-fresh", "fake-model-kept"}
    assert union["fake-model-fresh"] == "Fresh One"
    assert acp_mux._evict_account_model(homes["fresh"], "fresh", "fake-model-fresh", now=now)
    record = json.loads(state_path.read_text(encoding="utf-8"))["accounts"][
        _health_key("fresh", homes["fresh"])
    ]
    assert "fake-model-fresh" not in record.get("model_names", {})


def test_rewrite_session_new_models_preserves_live_surface(env):
    now = 1_000_000.0
    cached_home = str(env / "cached")
    Path(acp_mux.STATE_PATH).write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("cached", cached_home): {
                        "models": ["fake-model-extra"],
                        "model_names": {"fake-model-extra": "Extra One"},
                        "models_observed_at": now - 5,
                    }
                },
                "affinities": {},
            }
        )
    )
    payload = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "sessionId": "s-1",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "fake-model-local",
                    "options": [{"value": "fake-model-local", "name": "Local One"}],
                }
            ],
        },
    }
    rewritten = acp_mux._rewrite_session_new_models(payload, now)
    assert rewritten is not None
    option = json.loads(rewritten)["result"]["configOptions"][0]
    assert option["currentValue"] == "fake-model-local"
    assert option["options"][0]["value"] == "fake-model-local"
    assert {"value": "fake-model-extra", "name": "Extra One"} in option["options"]
    untouched = {
        "jsonrpc": "2.0",
        "id": 3,
        "result": {"stopReason": "end_turn"},
    }
    assert acp_mux._rewrite_session_new_models(untouched, now) is None


def test_model_capability_relay_discards_errored_session_new_id(env):
    now = time.time()
    cached_home = str(env / "cached")
    Path(acp_mux.STATE_PATH).write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("cached", cached_home): {
                        "models": ["fake-model-extra"],
                        "model_names": {"fake-model-extra": "Extra One"},
                        "models_observed_at": now - 5,
                    }
                },
                "affinities": {},
            }
        )
    )
    relay = acp_mux._ModelCapabilityRelay()
    relay.before({"jsonrpc": "2.0", "id": 42, "method": "session/new", "params": {}})
    err_line = json.dumps(
        {"jsonrpc": "2.0", "id": 42, "error": {"code": -32000, "message": "failed"}}
    ) + "\n"
    assert relay.after(err_line, str(env / "live"), "live") == err_line
    assert 42 not in relay._new_session_ids

    # A subsequent non-session/new response reusing id=42 must not be rewritten.
    relay.before({"jsonrpc": "2.0", "id": 42, "method": "session/load", "params": {}})
    follow_line = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "result": {
                "configOptions": [
                    {
                        "id": "model",
                        "category": "model",
                        "currentValue": "fake-model-local",
                        "options": [{"value": "fake-model-local"}],
                    }
                ]
            },
        }
    ) + "\n"
    out = relay.after(follow_line, str(env / "live"), "live")
    assert out == follow_line
    opts = json.loads(out)["result"]["configOptions"][0]["options"]
    assert [entry["value"] for entry in opts] == ["fake-model-local"]


def test_rewrite_session_new_models_deduplicates_config_options_groups(env):
    now = 1_000_000.0
    cached_home = str(env / "cached")
    Path(acp_mux.STATE_PATH).write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("cached", cached_home): {
                        "models": ["fake-model-grouped", "fake-model-missing"],
                        "model_names": {
                            "fake-model-grouped": "Grouped One",
                            "fake-model-missing": "Missing One",
                        },
                        "models_observed_at": now - 5,
                    }
                },
                "affinities": {},
            }
        )
    )
    payload = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "sessionId": "s-1",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "fake-model-local",
                    "options": [{"value": "fake-model-local", "name": "Local One"}],
                    "groups": [
                        {
                            "group": "grouped",
                            "options": [
                                {"value": "fake-model-grouped", "name": "Grouped One"}
                            ],
                        }
                    ],
                }
            ],
        },
    }
    rewritten = acp_mux._rewrite_session_new_models(payload, now)
    assert rewritten is not None
    option = json.loads(rewritten)["result"]["configOptions"][0]
    values = [entry["value"] for entry in option["options"]]
    assert values == ["fake-model-local", "fake-model-missing"]
    assert "fake-model-grouped" not in values
    assert option["groups"][0]["options"] == [
        {"value": "fake-model-grouped", "name": "Grouped One"}
    ]


def test_fleet_union_survives_entitlement_flap_via_seen_at(env):
    # Regression invariant 1: flap durability via per-id freshness sidecar.
    t0 = 1_000_000.0
    home_a = str(env / "lane-a")
    surfaces_full = acp_mux._extract_session_model_surfaces(
        {
            "sessionId": "s-1",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "fake-model-a",
                    "options": [{"value": "fake-model-a", "name": "Fake Model A"}],
                }
            ],
            "models": {
                "currentModelId": "fake-model-a-high",
                "availableModels": [
                    {"modelId": "fake-model-a-high", "name": "Fake Model A (High)"},
                    {"modelId": "fake-model-a-low", "name": "Fake Model A (Low)"},
                ],
            },
        }
    )
    assert surfaces_full is not None
    acp_mux._record_extracted_surfaces(home_a, "lane-a", surfaces_full, now=t0)

    # Entitlement flap shrinks lane-a down to base-only inside the freshness window.
    t1 = t0 + 120.0
    surfaces_flapped = acp_mux._extract_session_model_surfaces(
        {
            "sessionId": "s-2",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "fake-model-a",
                    "options": [{"value": "fake-model-a", "name": "Fake Model A"}],
                }
            ],
            "models": {"currentModelId": "", "availableModels": []},
        }
    )
    assert surfaces_flapped is not None
    acp_mux._record_extracted_surfaces(home_a, "lane-a", surfaces_flapped, now=t1)

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    rec = state["accounts"][_health_key("lane-a", home_a)]
    assert rec["models"] == ["fake-model-a"]
    assert rec["model_names_seen_at"]["fake-model-a-high"] == t0
    assert rec["model_names_seen_at"]["fake-model-a-low"] == t0
    assert rec["model_names_seen_at"]["fake-model-a"] == t1

    union = dict(acp_mux._fleet_model_union(t1))
    assert union == {
        "fake-model-a": "Fake Model A",
        "fake-model-a-high": "Fake Model A (High)",
        "fake-model-a-low": "Fake Model A (Low)",
    }

    # Widening restores the flapped legacy tier rows to models.availableModels.
    flapped_payload = {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "sessionId": "s-2",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "fake-model-a",
                    "options": [{"value": "fake-model-a", "name": "Fake Model A"}],
                }
            ],
            "models": {"currentModelId": "", "availableModels": []},
        },
    }
    rewritten = acp_mux._rewrite_session_new_models(flapped_payload, t1)
    assert rewritten is not None
    widened = json.loads(rewritten)["result"]
    assert [m["modelId"] for m in widened["models"]["availableModels"]] == [
        "fake-model-a-high",
        "fake-model-a-low",
    ]
    assert [o["value"] for o in widened["configOptions"][0]["options"]] == [
        "fake-model-a"
    ]


def test_fleet_union_excludes_stale_and_untracked_sidecar_entries(env):
    # Regression invariant 2: ghost prevention for expired or missing sidecar entries.
    now = 1_000_000.0
    home = str(env / "lane")
    state_path = Path(acp_mux.STATE_PATH)
    state_path.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("lane", home): {
                        "models": ["fake-model-live"],
                        "model_names": {
                            "fake-model-live": "Live Model",
                            "fake-model-stale-sidecar": "Stale Ghost",
                            "fake-model-pre-migration": "Pre-Migration Ghost",
                        },
                        "model_names_seen_at": {
                            "fake-model-live": now - 10.0,
                            "fake-model-stale-sidecar": (
                                now - acp_mux.MODEL_CAPABILITY_STALE_SECONDS - 1.0
                            ),
                        },
                        "models_observed_at": now - 10.0,
                    }
                },
                "affinities": {},
            }
        ),
        encoding="utf-8",
    )

    union = dict(acp_mux._fleet_model_union(now))
    assert union == {"fake-model-live": "Live Model"}

    # Subsequent recording prunes expired sidecar entries and orphaned ghost metadata.
    acp_mux._record_account_models(
        home,
        "lane",
        ["fake-model-live"],
        names={"fake-model-live": "Live Model"},
        config_models=["fake-model-live"],
        now=now,
    )
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    rec = persisted["accounts"][_health_key("lane", home)]
    assert set(rec["model_names_seen_at"]) == {"fake-model-live"}
    assert set(rec["model_names"]) == {"fake-model-live"}


def test_routing_ignores_union_and_eviction_clears_sidecar(env):
    # Regression invariant 3: routing/pre-filter never consumes union or sidecar;
    # eviction removes target from models, model_names, and model_names_seen_at.
    now = 1_000_000.0
    homes = {"a": str(env / "a"), "b": str(env / "b")}
    _registry(
        env,
        [
            {"home": homes["a"], "label": "a", "priority": 0},
            {"home": homes["b"], "label": "b", "priority": 0},
        ],
    )
    state_path = Path(acp_mux.STATE_PATH)
    state_path.write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("a", homes["a"]): {
                        "models": ["fake-model-base"],
                        "model_surfaces": {
                            "config": ["fake-model-base"],
                            "legacy": [],
                        },
                        "model_names": {
                            "fake-model-base": "Base",
                            "fake-model-tier": "Tier",
                        },
                        "model_names_seen_at": {
                            "fake-model-base": now - 10.0,
                            "fake-model-tier": now - 50.0,
                        },
                        "model_origins": {
                            "fake-model-base": ["config"],
                            "fake-model-tier": ["legacy"],
                        },
                        "models_observed_at": now - 10.0,
                    },
                    _health_key("b", homes["b"]): {
                        "models": ["fake-model-base", "fake-model-tier"],
                        "model_surfaces": {
                            "config": ["fake-model-base"],
                            "legacy": ["fake-model-tier"],
                        },
                        "model_names": {
                            "fake-model-base": "Base",
                            "fake-model-tier": "Tier",
                        },
                        "model_names_seen_at": {
                            "fake-model-base": now - 10.0,
                            "fake-model-tier": now - 10.0,
                        },
                        "model_origins": {
                            "fake-model-base": ["config"],
                            "fake-model-tier": ["legacy"],
                        },
                        "models_observed_at": now - 10.0,
                    },
                },
                "affinities": {},
            }
        ),
        encoding="utf-8",
    )

    # Lane a has fake-model-tier only in model_names_seen_at -> routing skips a, picks b.
    _, label, _ = acp_mux._pick_account(now=now, model="fake-model-tier")
    assert label == "b"

    # Evicting fake-model-tier from b removes it from models, model_names, and sidecar.
    assert acp_mux._evict_account_model(
        homes["b"], "b", "fake-model-tier", now=now + 1.0
    )
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    rec_b = persisted["accounts"][_health_key("b", homes["b"])]
    assert "fake-model-tier" not in rec_b["models"]
    assert "fake-model-tier" not in rec_b.get("model_names", {})
    assert "fake-model-tier" not in rec_b.get("model_names_seen_at", {})
    assert "fake-model-tier" not in rec_b.get("model_surfaces", {}).get("legacy", [])
    assert "fake-model-tier" not in rec_b.get("model_origins", {})
    assert "fake-model-tier" in rec_b["excluded_models"]

    # Now neither lane has fake-model-tier in models (only a's sidecar) -> model-probe
    # picks the lane without excluded_models (a), proving sidecar does not satisfy cap_info.
    _, probe_label, probe_reason = acp_mux._pick_account(
        now=now + 2.0, model="fake-model-tier"
    )
    assert probe_label == "a"
    assert probe_reason == "model-probe"


def test_fleet_union_skips_excluded_sidecar_only_ids(env):
    # Regression invariant 4: excluded_models skips sidecar-only ids too.
    now = 1_000_000.0
    home = str(env / "lane")
    Path(acp_mux.STATE_PATH).write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("lane", home): {
                        "models": ["fake-model-kept"],
                        "model_names": {
                            "fake-model-kept": "Kept",
                            "fake-model-sidecar-excluded": "Excluded",
                        },
                        "model_names_seen_at": {
                            "fake-model-kept": now - 10.0,
                            "fake-model-sidecar-excluded": now - 10.0,
                        },
                        "excluded_models": ["fake-model-sidecar-excluded"],
                        "models_observed_at": now - 10.0,
                    }
                },
                "affinities": {},
            }
        ),
        encoding="utf-8",
    )
    union = dict(acp_mux._fleet_model_union(now))
    assert union == {"fake-model-kept": "Kept"}


def test_fleet_union_ignores_sidecar_on_cooldown_or_stale_lanes(env):
    # Regression invariant 5: cooldown or stale lanes contribute neither models nor sidecar.
    now = 1_000_000.0
    cooling = str(env / "cooling")
    stale = str(env / "stale")
    Path(acp_mux.STATE_PATH).write_text(
        json.dumps(
            {
                "version": 1,
                "cursor": {},
                "accounts": {
                    _health_key("cooling", cooling): {
                        "models": ["fake-model-cool-active"],
                        "model_names": {
                            "fake-model-cool-active": "Cool Active",
                            "fake-model-cool-sidecar": "Cool Sidecar",
                        },
                        "model_names_seen_at": {
                            "fake-model-cool-active": now - 5.0,
                            "fake-model-cool-sidecar": now - 5.0,
                        },
                        "models_observed_at": now - 5.0,
                        "cooldown_until": now + 300.0,
                    },
                    _health_key("stale", stale): {
                        "models": ["fake-model-stale-active"],
                        "model_names": {
                            "fake-model-stale-active": "Stale Active",
                            "fake-model-stale-sidecar": "Stale Sidecar",
                        },
                        "model_names_seen_at": {
                            "fake-model-stale-active": now - 5.0,
                            "fake-model-stale-sidecar": now - 5.0,
                        },
                        "models_observed_at": (
                            now - acp_mux.MODEL_CAPABILITY_STALE_SECONDS - 1.0
                        ),
                    },
                },
                "affinities": {},
            }
        ),
        encoding="utf-8",
    )
    assert acp_mux._fleet_model_union(now) == []


def test_fleet_union_retains_nameless_models_across_flap(env):
    # Regression invariant 6: unnamed ids are tracked in model_names_seen_at and
    # appended as id-only rows after a flap.
    t0 = 1_000_000.0
    home = str(env / "lane")
    surfaces_initial = acp_mux._extract_session_model_surfaces(
        {
            "sessionId": "s-1",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "fake-model-base",
                    "options": [{"value": "fake-model-base", "name": "Base"}],
                }
            ],
            "models": {
                "currentModelId": "fake-model-nameless",
                "availableModels": [{"modelId": "fake-model-nameless"}],
            },
        }
    )
    assert surfaces_initial is not None
    acp_mux._record_extracted_surfaces(home, "lane", surfaces_initial, now=t0)

    state = json.loads(Path(acp_mux.STATE_PATH).read_text(encoding="utf-8"))
    rec = state["accounts"][_health_key("lane", home)]
    assert "fake-model-nameless" in rec["model_names_seen_at"]
    assert "fake-model-nameless" not in rec.get("model_names", {})

    # Re-observe after flap dropping the unnamed model from models.
    t1 = t0 + 30.0
    surfaces_flapped = acp_mux._extract_session_model_surfaces(
        {
            "sessionId": "s-2",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "fake-model-base",
                    "options": [{"value": "fake-model-base", "name": "Base"}],
                }
            ],
            "models": {"currentModelId": "", "availableModels": []},
        }
    )
    assert surfaces_flapped is not None
    acp_mux._record_extracted_surfaces(home, "lane", surfaces_flapped, now=t1)

    union = dict(acp_mux._fleet_model_union(t1))
    assert union == {"fake-model-base": "Base", "fake-model-nameless": ""}

    rewritten = acp_mux._rewrite_session_new_models(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "sessionId": "s-2",
                "configOptions": [
                    {
                        "id": "model",
                        "category": "model",
                        "currentValue": "fake-model-base",
                        "options": [{"value": "fake-model-base", "name": "Base"}],
                    }
                ],
                "models": {"currentModelId": "", "availableModels": []},
            },
        },
        t1,
    )
    assert rewritten is not None
    available = json.loads(rewritten)["result"]["models"]["availableModels"]
    assert available == [{"modelId": "fake-model-nameless"}]


@pytest.mark.parametrize(
    "entry_script",
    ["acp_mux.py", "antigravity-acp-mux.py"],
)
def test_partial_config_surface_updates_do_not_wipe_legacy_models(
    tmp_path, entry_script
):
    # Regression invariant 7: configOptions-only session/set_config_option response
    # and config_option_update notification do not strip legacy tier ids.
    lane = tmp_path / "lane"
    lane.mkdir()
    fake = tmp_path / "fake_acp_partial.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "CFG_BASE = [{'id': 'model', 'category': 'model', 'currentValue': 'fake-model-b',\n"
        "             'options': [{'value': 'fake-model-b', 'name': 'Fake B'}]}]\n"
        "CFG_UPDATED = [{'id': 'model', 'category': 'model', 'currentValue': 'fake-model-b',\n"
        "                'options': [{'value': 'fake-model-b', 'name': 'Fake B'},\n"
        "                            {'value': 'fake-model-c', 'name': 'Fake C'}]}]\n"
        "LEGACY = [{'modelId': 'fake-model-b-high', 'name': 'Fake B (High)'},\n"
        "          {'modelId': 'fake-model-b-low', 'name': 'Fake B (Low)'}]\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    rid = req.get('id')\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': 1}}), flush=True)\n"
        "    elif method == 'session/new':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {\n"
        "            'sessionId': 's-1', 'configOptions': CFG_BASE,\n"
        "            'models': {'currentModelId': 'fake-model-b-high', 'availableModels': LEGACY},\n"
        "        }}), flush=True)\n"
        "    elif method == 'session/set_config_option':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {\n"
        "            'configOptions': CFG_BASE,\n"
        "        }}), flush=True)\n"
        "    elif method == 'session/prompt':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': {\n"
        "            'sessionUpdate': 'config_option_update', 'configOptions': CFG_UPDATED,\n"
        "        }}}), flush=True)\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'stopReason': 'end_turn'}}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    registry.write_text(
        json.dumps({"accounts": [{"home": str(lane), "label": "lane", "priority": 0}]})
    )
    env = os.environ.copy()
    env.update(
        {
            "ACP_MUX_ACCOUNTS": str(registry),
            "ACP_MUX_STATE": str(state),
            "ACP_MUX_LOG": str(tmp_path / "mux.log"),
            "ACP_MUX_PAR": str(fake),
            "ACP_MUX_HOME": str(tmp_path),
            "HOME": str(tmp_path),
            "HERMES_REAL_HOME": str(tmp_path),
            "HERMES_HOME": str(tmp_path / ".hermes"),
        }
    )

    # Phase 1: session/new + session/set_config_option (configOptions-only response).
    req1 = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_config_option",
                    "params": {
                        "sessionId": "s-1",
                        "configId": "model",
                        "value": "fake-model-b",
                    },
                }
            ),
            "",
        ]
    )
    res1 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / entry_script)],
        input=req1,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert res1.returncode == 0, res1.stderr
    persisted1 = json.loads(state.read_text(encoding="utf-8"))
    rec1 = persisted1["accounts"][_health_key("lane", lane)]
    assert set(rec1["models"]) == {
        "fake-model-b",
        "fake-model-b-high",
        "fake-model-b-low",
    }

    # Phase 2: session/prompt emits config_option_update notification (configOptions-only).
    req2 = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/prompt"}),
            "",
        ]
    )
    res2 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / entry_script)],
        input=req2,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
    persisted2 = json.loads(state.read_text(encoding="utf-8"))
    rec2 = persisted2["accounts"][_health_key("lane", lane)]
    assert set(rec2["models"]) == {
        "fake-model-b",
        "fake-model-c",
        "fake-model-b-high",
        "fake-model-b-low",
    }

    old_registry, old_state = acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH
    try:
        acp_mux.REGISTRY_PATH = str(registry)
        acp_mux.STATE_PATH = str(state)
        union = dict(acp_mux._fleet_model_union(time.time()))
        assert {"fake-model-b-high", "fake-model-b-low", "fake-model-c"} <= set(union)
        _, picked, _ = acp_mux._pick_account(
            now=time.time(), model="fake-model-b-high"
        )
        assert picked == "lane"
    finally:
        acp_mux.REGISTRY_PATH, acp_mux.STATE_PATH = old_registry, old_state


@pytest.mark.parametrize(
    "entry_script",
    ["acp_mux.py", "antigravity-acp-mux.py"],
)
def test_widening_preserves_rpc_axis_for_both_client_engines(
    tmp_path, monkeypatch, entry_script
):
    # Regression invariant 8: widened legacy composite tier ids stay out of
    # configOptions and resolve to session/set_model in both client engines.
    lane_a = tmp_path / "lane-a"
    lane_b = tmp_path / "lane-b"
    lane_a.mkdir()
    lane_b.mkdir()
    fake = tmp_path / "fake_acp_axis.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "is_b = os.environ.get('HOME', '').endswith('lane-b')\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    rid = req.get('id')\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': 1}}), flush=True)\n"
        "    elif method == 'session/new':\n"
        "        if is_b:\n"
        "            result = {\n"
        "                'sessionId': 's-b',\n"
        "                'configOptions': [{'id': 'model', 'category': 'model', 'currentValue': 'fake-model-b',\n"
        "                                   'options': [{'value': 'fake-model-b', 'name': 'Fake Model B'}]}],\n"
        "                'models': {'currentModelId': 'fake-model-b-high', 'availableModels': [\n"
        "                    {'modelId': 'fake-model-b-high', 'name': 'Fake Model B (High)'},\n"
        "                    {'modelId': 'fake-model-b-low', 'name': 'Fake Model B (Low)'},\n"
        "                ]},\n"
        "            }\n"
        "        else:\n"
        "            result = {\n"
        "                'sessionId': 's-a',\n"
        "                'configOptions': [{'id': 'model', 'category': 'model', 'currentValue': 'fake-model-a',\n"
        "                                   'options': [{'value': 'fake-model-a', 'name': 'Fake Model A'}]}],\n"
        "                'models': {'currentModelId': 'fake-model-a-high', 'availableModels': [\n"
        "                    {'modelId': 'fake-model-a-high', 'name': 'Fake Model A (High)'},\n"
        "                ]},\n"
        "            }\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': result}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    registry = tmp_path / "accounts.json"
    state = tmp_path / "state.json"
    registry.write_text(
        json.dumps(
            {
                "accounts": [
                    {"home": str(lane_b), "label": "lane-b", "priority": 0},
                    {"home": str(lane_a), "label": "lane-a", "priority": 1},
                ]
            }
        )
    )
    env = os.environ.copy()
    env.update(
        {
            "ACP_MUX_ACCOUNTS": str(registry),
            "ACP_MUX_STATE": str(state),
            "ACP_MUX_LOG": str(tmp_path / "mux.log"),
            "ACP_MUX_PAR": str(fake),
            "ACP_MUX_HOME": str(tmp_path),
            "HOME": str(tmp_path),
            "HERMES_REAL_HOME": str(tmp_path),
            "HERMES_HOME": str(tmp_path / ".hermes"),
        }
    )

    session_req = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new"}),
            "",
        ]
    )

    # Run 1 binds lane-b (priority 0) and records its config vs legacy origins.
    res_b = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / entry_script)],
        input=session_req,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert res_b.returncode == 0, res_b.stderr

    # Promote lane-a to priority 0 so Run 2 binds lane-a while lane-b stays healthy.
    registry.write_text(
        json.dumps(
            {
                "accounts": [
                    {"home": str(lane_a), "label": "lane-a", "priority": 0},
                    {"home": str(lane_b), "label": "lane-b", "priority": 1},
                ]
            }
        )
    )
    res_a = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / entry_script)],
        input=session_req,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert res_a.returncode == 0, res_a.stderr

    session_result = _session_new_response(res_a.stdout)["result"]
    config_values = [
        opt["value"]
        for opt in session_result["configOptions"][0]["options"]
    ]
    legacy_ids = [
        row["modelId"]
        for row in session_result["models"]["availableModels"]
    ]
    assert config_values == ["fake-model-a", "fake-model-b"]
    assert "fake-model-b-high" not in config_values
    assert "fake-model-b-low" not in config_values
    assert legacy_ids == [
        "fake-model-a-high",
        "fake-model-b-high",
        "fake-model-b-low",
    ]
    assert "fake-model-b" not in legacy_ids

    # Verify Replay client._model_selection_request routing on the widened surface.
    import types

    class _FakeProviderProfile:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    providers = types.ModuleType("providers")
    providers.register_provider = lambda _p: None
    providers_base = types.ModuleType("providers.base")
    providers_base.ProviderProfile = _FakeProviderProfile
    monkeypatch.setitem(sys.modules, "providers", providers)
    monkeypatch.setitem(sys.modules, "providers.base", providers_base)
    file_safety = types.ModuleType("agent.file_safety")
    file_safety.get_nt_namespace_error = lambda path, verb=None: None
    file_safety.get_read_block_error = lambda path: None
    monkeypatch.setitem(sys.modules, "agent.file_safety", file_safety)
    redact = types.ModuleType("agent.redact")
    redact.redact_sensitive_text = lambda text, force=True: text
    monkeypatch.setitem(sys.modules, "agent.redact", redact)

    plugin_dir = ROOT / "hermes-plugin" / "antigravity-acp"
    pkg_name = "antigravity_acp_axis_test"
    for name in list(sys.modules):
        if name == pkg_name or name.startswith(pkg_name + "."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    pkg_spec = importlib.util.spec_from_file_location(
        pkg_name,
        plugin_dir / "__init__.py",
        submodule_search_locations=[str(plugin_dir)],
    )
    assert pkg_spec is not None and pkg_spec.loader is not None
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    monkeypatch.setitem(sys.modules, pkg_name, pkg_mod)
    pkg_spec.loader.exec_module(pkg_mod)
    replay_client = importlib.import_module(pkg_name + ".client")
    parked_session = importlib.import_module(pkg_name + ".parked.session")

    assert replay_client._model_selection_request(session_result, "fake-model-b-low") == (
        "session/set_model",
        {"sessionId": "s-a", "modelId": "fake-model-b-low"},
    )
    assert replay_client._model_selection_request(session_result, "fake-model-b") == (
        "session/set_config_option",
        {"sessionId": "s-a", "configId": "model", "value": "fake-model-b"},
    )

    # Verify Parked-MCP parked.session._set_model routing on the widened surface.
    sent: list[tuple[str, dict]] = []

    class _FakeConn:
        def request(self, method: str, params: dict, timeout: float = 30.0) -> dict:
            sent.append((method, params))
            return {}

    parked_session._set_model(_FakeConn(), "s-a", session_result, "fake-model-b-low")
    parked_session._set_model(_FakeConn(), "s-a", session_result, "fake-model-b")
    assert sent == [
        ("session/set_model", {"sessionId": "s-a", "modelId": "fake-model-b-low"}),
        (
            "session/set_config_option",
            {"sessionId": "s-a", "configId": "model", "value": "fake-model-b"},
        ),
    ]
