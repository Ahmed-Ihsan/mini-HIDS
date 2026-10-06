# Plan 3 progress (OpenCode delegation)

Implementer: OpenCode `zai-coding-plan/glm-5.3-flash`. Orchestrator reviews, re-runs gates, commits.
Branch: `feat/phase1-plan3` (from `master` @ `616c687`).

| Task | Status | Commit |
|---|---|---|
| 1 Manifest + validation | committed | see log |
| 2 record.sh + collect CLI | committed (live check pending — needs sudo) | see log |
| 3 Streaming local ingest | committed | see log |
| 4 Streaming stores / vectorised windows / caps | in progress | |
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
- **Task 2** — `collect/record.sh`, `record_argv`, `hids collect probe|record`, config `capture_file_mb`, SPEC §4.2 naming/ownership notes; shellcheck clean. Orchestrator fixes: rotated captures are named `capture.scap.gz0`, `…gz1`, … by sysdig `-C` (counter appended directly, per `sysdig --help`), so the rename now globs `capture.scap.gz*` and sorts by numeric suffix (the delivered glob `capture.scap.gz.*` would have matched nothing); `hids collect probe|record` resolve the scripts from the source checkout, not `--root`. 432 passed, 2 xfailed. **Step 5 live check still open** (needs sudo): `sudo collect/record.sh session_900 --activities smoke --minutes 1`.
- **Task 3** — `parse_sysdig_batch` (vectorised twin of `parse_sysdig_line`, which stays as the test oracle), `iter_merged_batches` (holds each tid's trailing entry across batches and capture files), `iter_local` writes `<session>.part-NNNNN.parquet` through `write_trace_part`; `trace_event_files`; config `ingest_batch_lines`; SPEC §5.1 footnote (local `event_idx` = merged stream order). Two existing local tests changed from global-timestamp-sort to stream-order semantics (accepted: rotated capture files are time-sequential, sysdig output is time-ordered). Orchestrator tweak: field-shape check counts tabs instead of splitting every line into 9 strings. 440 passed, 2 xfailed.

## Needs your eyes
