# Tests

Run credential-free regressions with:

```bash
uv run --python 3.12 --with pytest==9.1.1 --with pytest-asyncio==1.4.0 --with pytest-timeout==2.4.0 pytest -q tests --ignore=tests/test_upstream_hermes_runtime_contracts.py
```

(On macOS, add `--ignore=tests/test_issue25_cgroup_containment_seam.py` because Linux `/proc/self/cgroup` is absent.)

- Every test owns disposable `tmp_path` state and never depends on live Google credentials, live OAuth sessions, or real `~/.hermes` state.
- Use fake ACP child scripts and `threading.Event` / queue synchronization instead of `time.sleep` polling loops.
- Run `pnpm exec maudecode-ci rules --config .github/test-rules.json` before pushing; fix any new rule violation rather than raising the baseline.
- Every test stays within the per-test budget in `.github/test-durations.json`.
