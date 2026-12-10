# Agent instructions

Before editing anything, read and apply the
[working agreement](https://github.com/MaudeCode/.github/blob/main/REPOSITORIES.md#working-agreement). This file adds
only what is local to this repository. A change to a shared rule goes to that page, not here.

**Tracker.** Kanvil project `HAP`. Scopes:
- `plugin`: provider plugin code, installers, runtime scripts, and tests (`hermes-plugin/`, `antigravity_acp/`, `scripts/`, `tests/`)
- `tooling`: CI, release workflows, hooks, packaging, and documentation (`.github/`, `.githooks/`, `docs/`, `AGENTS.md`, `package.json`)

**Components.**
- `hermes-plugin/antigravity-acp/` is the Hermes Agent model-provider plugin (`name: hermes-antigravity-provider`). Keep the plugin source stdlib-only and free of personal host paths, credentials, or third-party dependencies.
- Preserve MIT attribution to the upstream project in `LICENSE` and `NOTICE.md`.

**Validation.** Run `pnpm install --frozen-lockfile`, then:
- `pnpm exec maudecode-ci rules --config .github/test-rules.json`
- `uv run --python 3.12 --with pytest==9.1.1 --with pytest-asyncio==1.4.0 --with ruff==0.15.10 ruff check scripts hermes-plugin tests`
- `python3 scripts/audit_public_tree.py`
- `uv run --python 3.12 --with pytest==9.1.1 --with pytest-asyncio==1.4.0 --with pytest-timeout==2.4.0 pytest -q tests --ignore=tests/test_upstream_hermes_runtime_contracts.py` (on macOS, also `--ignore=tests/test_issue25_cgroup_containment_seam.py`)
- `git config core.hooksPath .githooks` turns on the pre-push hook.
