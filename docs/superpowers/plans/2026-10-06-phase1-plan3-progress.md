# Plan 3 progress (OpenCode delegation)

Implementer: OpenCode `zai-coding-plan/glm-5.3-flash`. Orchestrator reviews, re-runs gates, commits.
Branch: `feat/phase1-plan3` (from `master` @ `616c687`).

| Task | Status | Commit |
|---|---|---|
| 1 Manifest + validation | committed | see log |
| 2 record.sh + collect CLI | committed (live check pending — needs sudo) | see log |
| 3 Streaming local ingest | committed | see log |
| 4 Streaming stores / vectorised windows / caps | committed | see log |
| 5 False alarms per hour | committed | see log |
| 6 Ranks / rank matrix / top-k | committed | see log |
| 7 E3C + L2 | committed | see log |
| 8 L1 + shuffled-label self-test | committed | see log |
| 9 E4 + alias map | committed | see log |
| 10 L3 | in progress | |
| 11 L4 | queued | |
| 12 HTML report | queued | |
| 13 Plan 3 e2e smoke | queued | |
| 14 Sessions + E3/E3C/L1–L4 (M3) | blocked — LID-DS download, ≥ 5 sessions | |
| 15 E4 + final report (M4) | blocked — E1 | |

## Review notes

- **Task 1** — `hids/collect/{manifest,validate}.py`, `collect/validate_session.py`, `hids collect validate`, `sysdig_text` (podman `--entrypoint sysdig` now precedes the image, so the image's dkms entrypoint no longer pollutes stdout); config `drop_warn_pct`, `profile`. Plan text fixed: SPEC §3.4 has 16 manifest keys, not 17. Accepted as delivered. 426 passed, 2 xfailed (re-run by orchestrator).
- **Task 2** — `collect/record.sh`, `record_argv`, `hids collect probe|record`, config `capture_file_mb`, SPEC §4.2 naming/ownership notes; shellcheck clean. Orchestrator fixes: rotated captures are named `capture.scap.gz0`, `…gz1`, … by sysdig `-C` (counter appended directly, per `sysdig --help`), so the rename now globs `capture.scap.gz*` and sorts by numeric suffix (the delivered glob `capture.scap.gz.*` would have matched nothing); `hids collect probe|record` resolve the scripts from the source checkout, not `--root`. 432 passed, 2 xfailed. **Step 5 live check still open** (needs sudo): `sudo collect/record.sh session_900 --activities smoke --minutes 1`.
- **Task 3** — `parse_sysdig_batch` (vectorised twin of `parse_sysdig_line`, which stays as the test oracle), `iter_merged_batches` (holds each tid's trailing entry across batches and capture files), `iter_local` writes `<session>.part-NNNNN.parquet` through `write_trace_part`; `trace_event_files`; config `ingest_batch_lines`; SPEC §5.1 footnote (local `event_idx` = merged stream order). Two existing local tests changed from global-timestamp-sort to stream-order semantics (accepted: rotated capture files are time-sequential, sysdig output is time-ordered). Orchestrator tweak: field-shape check counts tabs instead of splitting every line into 9 strings. 440 passed, 2 xfailed.
- **Task 4** — `write_store` (two-pass, per-trace into `open_memmap`; same layout and content hash as `save_store(build_store())`), `link_store` for datasets with identical trace sets, `cap_windows → (df, caps)` + `w=<w>.caps.parquet`, `load_windows(dataset=)` used by workers. Orchestrator follow-up (same OpenCode session): `make_windows` first version still built ~21 Python lists with one object per window (>10 GB for E3's ~1.8e7 pre-cap local windows) — now one polars frame per sequence from numpy arrays via `window_positions_array`; dropped use of numpy's private `_mmap`. Real data: E2 window counts 49,212 / 18,312 / 8,867 / 4,395 and store hash `e39e07ad…` unchanged; `stale_windows(E2)` all False, so M2a results stay valid. 448 passed, 2 xfailed.
- **Task 5** — `merge_alarms` (vectorised cum-max per `(trace_id, tid)`), `false_alarms_per_hour` (10-min epoch blocks, hours × cap coverage, block bootstrap via `bootstrap_ratio`), `RunContext.caps`, four `fa_per_hour_*` result keys. Accepted rulings: zero total hours → null; FA bootstrap unit `(trace, block)`. Orchestrator fix (Task 4 gap found in review): `cap_windows` now caps per `(dataset, session_id, split)` and `caps` carries `dataset`, because L3's datasets share sessions — capping per session across the whole window file would have shared one cap among them; identical results for E1–E3 (one dataset per session). FA coverage joins caps of the run's dataset only (`test_runner_fa_coverage_from_own_dataset_caps`, `test_cap_is_per_dataset`). E2 windows regenerated: counts unchanged, `stale_windows` all False. 457 passed, 2 xfailed.
- **Task 6** — `hids/report/ranks.py` (`group_ranks`, `rank_matrix`, `top_k_models`, `best_config`), config `top_k_models`. Accepted as delivered. Its full-suite run exposed a Task 5 defect: `fa_per_hour_at_fpr_ci_high` differed between identical runs (e2e `test_smoke_reproducible`) because block order out of `group_by`/join is unstable and the bootstrap resamples by position — fixed by sorting blocks, pinned by `test_fa_per_hour_ci_independent_of_row_order` (fails 3/3 without the sort). Separate `fix(bench)` commit.
- **Task 7** — `assign_splits("E3C")` (LID-DS attacks dropped, control → role attack), `relabel_control` before capping, `hids/bench/leakage.py::l2_table`, `hids leak l2` → `results/leakage/l2.parquet`, `host_leak_score`/`leak_flag` result keys filled by `compact_results` (also in `runs_history.parquet`). Planted-leak self-test: E3C ROC-AUC 1.0 with the marker → flagged; without → 0.5 → not flagged. Accepted rulings: an ok E3 run with null ROC-AUC is flagged (unverifiable); `L2_FILE` constant in runner. Note: re-running E3 creates new run_ids, so `hids leak l2` must be re-run after any E3 rerun. 467 passed, 2 xfailed.
- **Task 8** — `l1_fold_scores` / `l1_table` (GroupKFold by trace, fold-local `build_features`, scaler by sparsity, balanced LR), `hids leak l1` → `results/leakage/l1.parquet` (mean rows have `fold = null`), config `l1_folds`. Planted marker → ROC-AUC 1.0; identical distributions → 0.5; train-only fitting checked by a `build_features` spy. Shuffled-label self-test on a new `big_ctx` fixture (302 test windows, prevalence 0.44): `sk_logreg_l2` and `pyod_iforest` within 0.1 of prevalence. OpenCode's manual CLI smoke caught a missing import in `l1_table` (fixed). 472 passed, 2 xfailed; suite wall-clock rose to ~9 min.
- **Task 9** — `configs/syscall_alias_map.yaml` (34 entries), `load_alias_map` in `hids/config.py`, `assign_splits("E4")` (`lidds_to_adfa`, `adfa_to_lidds`; control excluded; disjoint), alias applied by `write_store` for E4 only, `--top-k` (E4: union of top-k per modality over E1+E2; `--models` overrides), SPEC §9.1 paragraph. OpenCode's error-path test caught `[] or list(REGISTRY)` swallowing an empty top-k selection (fixed). Accepted as delivered. 477 passed, 2 xfailed.

## Needs your eyes
