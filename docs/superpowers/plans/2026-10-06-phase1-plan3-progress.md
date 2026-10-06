# Plan 3 progress (OpenCode delegation)

Implementer: OpenCode `zai-coding-plan/glm-5.3-flash`. Orchestrator reviews, re-runs gates, commits.
Branch: `feat/phase1-plan3` (from `master` @ `616c687`).

| Task | Status | Commit |
|---|---|---|
| 1 Manifest + validation | committed | see log |
| 2 record.sh + collect CLI | in progress | |
| 3 Streaming local ingest | queued | |
| 4 Streaming stores / vectorised windows / caps | queued | |
| 5 False alarms per hour | queued | |
| 6 Ranks / rank matrix / top-k | queued | |
| 7 E3C + L2 | queued | |
| 8 L1 + shuffled-label self-test | queued | |
| 9 E4 + alias map | queued | |
| 10 L3 | queued | |
| 11 L4 | queued | |
| 12 HTML report | queued | |
| 13 Plan 3 e2e smoke | queued | |
| 14 Sessions + E3/E3C/L1–L4 (M3) | blocked — LID-DS download, ≥ 5 sessions | |
| 15 E4 + final report (M4) | blocked — E1 | |

## Review notes

- **Task 1** — `hids/collect/{manifest,validate}.py`, `collect/validate_session.py`, `hids collect validate`, `sysdig_text` (podman `--entrypoint sysdig` now precedes the image, so the image's dkms entrypoint no longer pollutes stdout); config `drop_warn_pct`, `profile`. Plan text fixed: SPEC §3.4 has 16 manifest keys, not 17. Accepted as delivered. 426 passed, 2 xfailed (re-run by orchestrator).

## Needs your eyes
