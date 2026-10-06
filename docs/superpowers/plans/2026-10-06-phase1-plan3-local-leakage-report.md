# Phase 1 · Plan 3 — Local Machine, Leakage Checks, Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record and ingest local workstation sessions at real volume, run E3 (local + LID-DS), its control rerun E3C, the cross-dataset E4, the leakage checks L1–L4, and produce the Phase 1 HTML report and rank matrix (milestones M3, M4).

**Architecture:** Collection is a root-only bash recorder (`collect/record.sh`) plus Python manifest/validation helpers in a new `hids/collect/` package. Local ingest and the sequence store become streaming: sysdig text is read in bounded batches, and stores are written trace by trace into memory-mapped `.npy` files, so a 30-minute desktop session (≈35–130 M syscalls) never has to fit in RAM. E3C, E4 and L3 are ordinary experiments built by the splitter, so the existing scheduler/runner executes them unchanged. Leakage checks and rankings are post-processing over `results/` in `hids/bench/leakage.py` and `hids/report/ranks.py`. `hids report` writes CSVs and a static `reports/index.html`.

**Tech Stack:** Python 3.12, uv, polars, numpy, scikit-learn, PyOD, PyTorch, sysdig 0.41.4 in rootful Podman, bash, `shellcheck-py` (new dev dependency), pytest.

**Spec:** [docs/SPEC.md](../../SPEC.md) (with [ADR](../../ADR.md), [HLD](../../HLD.md), [PRD](../../PRD.md)); builds on [Plan 2](2026-10-04-phase1-plan2-full-benchmark.md), its [progress notes](2026-10-04-phase1-plan2-progress.md) and the [M2a run notes](../../runs/2026-10-05-m2-e2.md).

## Global Constraints

- Everything in Plans 1–2's Global Constraints still holds (Python 3.12/uv, names-only syscalls, event schema, train-only fitting, validation-only thresholds, git-ignored data, `uv run …` from the repo root, 82-model registry, out-of-the-box defaults).
- Branch `feat/phase1-plan3` from `master` @ `616c687`. One commit per task, made by the orchestrator, message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Gates for every task: `uv run pytest -q` (full suite, ≈4 min) and, for tasks touching `collect/*.sh`, `uv run shellcheck collect/*.sh`.
- Experiment ids: `E1`, `E2`, `E3` (existing), **`E3C`** (E3-ctrl for L2), **`E4`**, **`L3`**. Dataset ids: E3 and E3C `e3`; E4 `lidds_to_adfa` and `adfa_to_lidds`; L3 `l3_<session_id>` (e.g. `l3_session_004`).
- Default feature sets: E3 and E3C `F1–F5`; E4 `F1–F4` (SPEC §9.1). L3 runs use each model's best E3 configuration (Task 10).
- Leak flag: `leak_flag = host_leak_score > leak_flag_abs (0.6) or host_leak_score ≥ E3 ROC-AUC − leak_flag_margin (0.1)` (SPEC §9.2). An ok E3 run with no ok E3C counterpart gets `host_leak_score = null`, `leak_flag = true` (unverified counts as flagged).
- Ranking (used by E4 model selection, L3, the rank matrix): within each leaderboard group `(experiment, dataset, modality, window_size, feature_set)`, ok runs with non-null PR-AUC ranked by PR-AUC descending, `rank` method `min` (1 = best). Rank-matrix cell = median rank of a model over window sizes × feature sets of one `(experiment, dataset)`. Top-k per modality = the k models with the lowest median over their rank-matrix cells for the chosen experiments; ties by model name.
- Report wording: **"standardized out-of-the-box benchmark under a fixed protocol"** (ADR-0008); no single "best overall" figure (SPEC §11).
- Captures and anything derived from them never leave the machine; session directories `0700`, files `0600`, owned by the invoking user (`$SUDO_UID:$SUDO_GID`) after recording.
- New config keys (added by the task that first needs them): `capture_file_mb: 1000`, `drop_warn_pct: 1.0`, `ingest_batch_lines: 5000000`, `top_k_models: 10`, `l1_folds: 5`, `profile: workstation-default`.

## Review Focus

1. **A thread blocked in one syscall across an ingest batch boundary** (e.g. `poll` entered in batch 1, exits in batch 7): one merged row with the exit's `ret`, no duplicate entry/exit rows. → Task 3 `test_pair_split_across_batches_merges_once`.
2. **A local session whose windows were capped** (W=100 of a busy session keeps ≈10% of windows): false alarms/hour is computed over the covered fraction of the session's hours, not the full duration. → Task 5 `test_fa_per_hour_scales_hours_by_cap_coverage`.
3. **A held-out L3 session that is the only one recorded on its day / the earliest session**: the remaining sessions still yield ≥1 train and ≥1 val session, or the split raises a clear error naming the session count. → Task 10 `test_l3_split_every_session_held_out_once`, `test_l3_needs_three_sessions`.
4. **An E4 trace whose syscall only exists under its i386 name** (`mmap2`, `_llseek`, `socketcall`): aliased names map to the x86_64 name; unmapped ones (`socketcall`) pass through unchanged and land in F1's UNK bucket at test time rather than crashing. → Task 9 `test_alias_map_passthrough_unmapped`.
5. **`hids report` on a results directory where only some experiments/leak checks ran**: every section renders, missing ones say "not run", nothing crashes. → Task 12 `test_report_partial_results`.

## Human-Gated Actions (start now)

1. **Download LID-DS 2021** into `data/raw/lidds/<scenario>/…` (Plan 2 Task 14 — still pending). E3, E3C, E4, L1–L3 all need it.
2. **Record ≥ 5 valid local sessions** (target 10) across ≥ 3 different days and activity mixes once Task 2 lands: `uv run hids collect record session_NNN --activities "browsing,coding"` (prompts for sudo). Do not run benchmark steps while recording.

## File Structure

```
configs/benchmark.yaml              + capture_file_mb, drop_warn_pct, ingest_batch_lines, top_k_models, l1_folds, profile
configs/syscall_alias_map.yaml      E4-only alias map (Task 9)
collect/record.sh                   root-only recorder (FR-2..4)
collect/validate_session.py         thin wrapper → hids.collect.validate.main
hids/collect/__init__.py
hids/collect/manifest.py            build/write manifest, hostname hash, drop-stat parsing
hids/collect/validate.py            excluded-event counting, validation result, CLI main
hids/datasets/local.py              streaming batches, held-back entries, multi-part event files
hids/datasets/common.py             + write_trace_part, trace_event_files
hids/features/store.py              + write_store (streaming, mmap), link_store
hids/features/windows.py            vectorised make_windows; cap_windows → (df, caps); relabel_control
hids/lineage.py                     + caps_file
hids/bench/splits.py                + E3C, E4, L3 assignment
hids/bench/metrics.py               + alarm merging, false_alarms_per_hour
hids/bench/bootstrap.py             + bootstrap_ratio
hids/bench/runner.py                + FA/hour keys, host_leak_score/leak_flag keys, caps in RunContext
hids/bench/worker.py                dataset-filtered window loading, caps
hids/bench/leakage.py               L1, L2, L3, L4
hids/report/ranks.py                group ranks, rank matrix, top-k, best config
hids/report/leaderboard.py          + leak marker
hids/report/html.py                 reports/index.html
hids/cli.py                         collect, leak, E3C/E4/L3, --top-k
tests/collect/…, tests/bench/test_leakage*.py, tests/report/…, tests/e2e/test_plan3.py
```

---

### Task 1: Session manifest and post-capture validation

**Files:**
- Create: `hids/collect/__init__.py`, `hids/collect/manifest.py`, `hids/collect/validate.py`, `collect/validate_session.py`
- Modify: `hids/datasets/local.py` (generalise `scap_to_text`), `hids/cli.py` (`hids collect validate`), `configs/benchmark.yaml` + `hids/config.py` (`drop_warn_pct: 1.0`, `profile: workstation-default`)
- Test: `tests/collect/__init__.py`, `tests/collect/test_manifest.py`, `tests/collect/test_validate.py`

**Interfaces:**
- Produces:
  - `sysdig_text(path: Path, image: str, fmt: str) -> Iterator[str]` in `hids/datasets/local.py`; `scap_to_text(path, image)` becomes `sysdig_text(path, image, SYSDIG_FORMAT)` (same behaviour, rootless podman, `--entrypoint sysdig`).
  - `hostname_hash(name: str) -> str` → `"sha256:<hex>"`.
  - `parse_drop_stats(stderr: str) -> dict` → `{"total_events": int|None, "dropped": int|None, "drop_pct": float|None}`; reads sysdig's `Driver Events:<n>` / `Driver Drops:<n>` lines (any order, surrounding text allowed); all `None` if absent.
  - `build_manifest(*, session_id, start_time, end_time, activities: list[str], profile, hostname, kernel_version, sysdig_version, container_image, driver, snaplen: int, exclusion_filter, recorder_container_id, files: list[str], drops: dict) -> dict` — exactly the SPEC §3.4 keys; `validation = {"status": "pending", "excluded_events_found": None, "checked_at": None}`.
  - `write_manifest(session_dir: Path, manifest: dict) -> Path` — atomic (tmp + `os.replace`), mode `0600`.
  - `python -m hids.collect.manifest write --session-dir D --start ISO --end ISO --activities a,b --profile P --image I --image-digest DIG --kernel K --sysdig-version V --snaplen N --filter F --container-id C --stderr-file S` — used by `record.sh`; `container_image` stored as `"<image-repo>@<digest>"`; `files` = sorted `capture-*.scap.gz` names in D.
  - `VALIDATE_FORMAT = "%proc.name\t%container.id\t%proc.exepath"`; `EXCLUDED_PROCS = frozenset({"sysdig", "conmon", "podman", "crun"})`.
  - `count_excluded(lines: Iterable[str], recorder_cid: str, venv_prefix: str) -> int` — a line counts once if `proc.name ∈ EXCLUDED_PROCS`, or `container.id == recorder_cid[:12]` (sysdig prints the 12-char short id), or `exepath.startswith(venv_prefix)`.
  - `validate_session(session_dir: Path, cfg: Config, venv_prefix: str, read=sysdig_text) -> dict` — reads every capture file with `VALIDATE_FORMAT`, updates `manifest["validation"] = {"status", "excluded_events_found", "checked_at", "warnings": [...]}`; status `invalid` if excluded > 0 else `valid`; warning `high_drops` if `drop_pct > cfg.drop_warn_pct`, `drops_unknown` if `drop_pct is None`; rewrites the manifest atomically; returns it.
  - `hids collect validate SESSION` → exit 0 if valid, 1 if invalid; prints status, count, warnings.

- [ ] **Step 1: Write failing tests** — `test_manifest.py`: `test_build_manifest_has_spec_keys` (key set equals SPEC §3.4's 16 keys; `hostname_hash` starts with `sha256:` and does not contain the hostname); `test_parse_drop_stats` (`"Driver Events:2000\nDriver Drops:30\n"` → `{2000, 30, 1.5}`; `""` → all `None`; `"Driver Events:0\nDriver Drops:0"` → `drop_pct 0.0`); `test_write_manifest_mode_0600` (`stat.S_IMODE == 0o600`). `test_validate.py`: `test_count_excluded` (lines for `bash`/`firefox` → 0; one `conmon`, one line with container id = first 12 of a 64-hex cid, one with exepath under `/p/.venv/` → 3; a line matching two rules counts once); `test_synthetic_capture_with_excluded_process_is_invalid` (SPEC §12.8 collection test: fake `read` yielding one `sysdig` line → manifest status `invalid`, `excluded_events_found == 1`); `test_clean_capture_valid_with_high_drops_warning` (drop_pct 1.5 → `valid`, `"high_drops"` in warnings); `test_unknown_drops_warns` (drops all `None` → `"drops_unknown"`); `test_cli_collect_validate_exit_codes` (0 valid / 1 invalid, using monkeypatched `sysdig_text`).
- [ ] **Step 2: Run** `uv run pytest tests/collect -q` → FAIL (`ModuleNotFoundError: hids.collect`).
- [ ] **Step 3: Implement** the interfaces above. `collect/validate_session.py` is `from hids.collect.validate import main; raise SystemExit(main())` with `main(argv) ` taking `SESSION_DIR`.
- [ ] **Step 4: Run** `uv run pytest tests/collect tests/datasets/test_local.py -q` → PASS; full suite → PASS.
- [ ] **Step 5: Commit** — `feat(collect): session manifest and post-capture validation`

---

### Task 2: Recorder script and `hids collect probe|record`

**Files:**
- Create: `collect/record.sh` (mode 0755)
- Modify: `hids/cli.py`, `pyproject.toml` (dev dependency `shellcheck-py`), `configs/benchmark.yaml` + `hids/config.py` (`capture_file_mb: 1000`), `docs/SPEC.md` §4.2 (file naming, ownership, short container id)
- Test: `tests/collect/test_scripts.py`

**Interfaces:**
- Consumes: `python -m hids.collect.manifest write …`, `python -m hids.collect.validate` (Task 1).
- Produces:
  - `collect/record.sh SESSION --activities LIST [--minutes N] [--file-mb N] [--snaplen N] [--image IMG] [--profile P]` (defaults 30 / 1000 / 1 / `docker.io/sysdig/sysdig:0.41.4` / `workstation-default`). Exit codes: 64 usage error (session name must match `^session_[0-9]{3}$`; `--activities` required); 2 not root; 3 session directory already exists; non-zero capture failure.
  - `record_argv(cfg: Config, root: Path, session: str, activities: str) -> list[str]` in `hids/cli.py` → `["sudo", "<root>/collect/record.sh", session, "--activities", activities, "--minutes", str(cfg.session_minutes), "--file-mb", str(cfg.capture_file_mb), "--snaplen", str(cfg.sysdig_snaplen), "--image", cfg.sysdig_image, "--profile", cfg.profile]`.
  - `hids collect probe` → runs `sudo collect/probe_test.sh <cfg.sysdig_image>`; `hids collect record SESSION --activities A` → runs `record_argv(...)` with inherited stdio, returns its exit code.

Script behaviour (in order): usage text states *do not run miniHids benchmark steps while recording*; validate args (64); root check (2); refuse an existing `data/raw/local/SESSION` (3); `umask 077`, `mkdir -m 0700`; record `uname -r`, image digest (`podman image inspect`), `sysdig --version`, ISO start time; `cid=$(podman run -d --name hids-sysdig --privileged --pid=host --entrypoint sysdig -v /proc:/host/proc:ro -v /dev:/host/dev -v "$DIR":/out:Z IMAGE --modern-bpf -s SNAPLEN -M $((MINUTES*60)) -z -C FILE_MB -w /out/capture.scap.gz "$FILTER")` with `FILTER='not container.name = hids-sysdig and not proc.name in (sysdig, conmon, podman, crun) and not proc.exepath startswith "<abs project>/.venv/"'`; `trap` on INT/TERM → `podman stop -t 10 hids-sysdig` then continue to finalise; `podman wait`; `podman logs hids-sysdig > "$DIR/sysdig.stderr"`; EXIT trap `podman rm -f hids-sysdig`; ISO end time; rename capture files to `capture-000.scap.gz`, `capture-001.scap.gz`, … in numeric-suffix order; write manifest via `"$PROJECT/.venv/bin/python" -m hids.collect.manifest write …`; `chmod 0600` files, `chown -R "$SUDO_UID:$SUDO_GID"`; run validation as the invoking user: `sudo -u "#$SUDO_UID" "$PROJECT/.venv/bin/python" -m hids.collect.validate "$DIR"` and exit with its status.

- [ ] **Step 1: Write failing tests** — `test_shellcheck_clean` (`shellcheck collect/probe_test.sh collect/record.sh` → returncode 0); `test_record_usage_errors` (non-root: no args → 64; `bad_name --activities x` → 64; `session_001` without `--activities` → 64); `test_record_requires_root` (non-root, valid args → 2, nothing created under `data/raw/local`); `test_record_argv_from_config` (exact list above for the default config).
- [ ] **Step 2: Run** `uv add --dev shellcheck-py && uv run pytest tests/collect/test_scripts.py -q` → FAIL (script missing).
- [ ] **Step 3: Implement** `collect/record.sh`, `record_argv`, the `collect` subcommands.
- [ ] **Step 4: Run** `uv run shellcheck collect/*.sh` → clean; `uv run pytest tests/collect -q` → PASS; full suite → PASS.
- [ ] **Step 5: Live check (orchestrator + human, needs sudo):** `sudo collect/record.sh session_900 --activities smoke --minutes 1` → exit 0; manifest `validation.status = valid`; files `0600` owned by the user; record in the progress file whether `sysdig.stderr` contained drop statistics (if not, drops stay `null` + `drops_unknown`; note it as a deviation in ADR-0003). Delete `session_900` afterwards.
- [ ] **Step 6: Commit** — `feat(collect): record.sh recorder and hids collect probe/record`

---

### Task 3: Streaming local ingest

**Why:** `iter_local` builds one Python dict per sysdig line and merges a whole session in memory; a real session (≈70–260 M entry+exit lines) does not fit. Ingest must stay bounded by `ingest_batch_lines`.

**Files:**
- Modify: `hids/datasets/local.py`, `hids/datasets/common.py`, `hids/datasets/ingest.py` (accept multi-part traces), `configs/benchmark.yaml` + `hids/config.py` (`ingest_batch_lines: 5000000`), `docs/SPEC.md` §5.1 footnote (local `event_idx` follows merged stream order; per-thread order is exact)
- Test: `tests/datasets/test_local.py`, `tests/datasets/test_common.py`

**Interfaces:**
- Produces:
  - `parse_sysdig_batch(lines: list[str]) -> tuple[pl.DataFrame, int]` — vectorised (polars CSV read of the joined lines, tab separator, no quoting, ragged lines tolerated) into `_RAW_SCHEMA` + `dir`; returns `(rows, n_malformed)` with exactly the acceptance rules of today's `parse_sysdig_line` (same nine fields, `<NA>`/empty → null, required ts/pid/tid/syscall, dir ∈ {`>`,`<`}, integer parse failures → malformed). `parse_sysdig_line` stays as the reference oracle in tests.
  - `iter_merged_batches(lines: Iterable[str], drop: frozenset[str], batch_lines: int) -> Iterator[tuple[pl.DataFrame, IngestStats]]` — per batch: parse, filter non-syscall, prepend the previous batch's held-back rows, then hold back each tid's trailing row if it is an unpaired entry `>` (it may pair with an exit in a later batch), `merge_entry_exit` the rest; yields merged rows (no `dir`) and the batch's stat deltas. At end of stream held-back entries are emitted as unmatched entries.
  - `write_trace_part(paths, df: pl.DataFrame, part: int) -> Path` → `events/<source>/<scenario>/<session_id>.part-<part:05d>.parquet`.
  - `trace_event_files(paths, source, scenario, session_id) -> list[Path]` → `[<session_id>.parquet]` if it exists, else the sorted `.part-*.parquet` files (glob `*.parquet` in `read_events` already matches both).
  - `iter_local(root, drop, to_text, batch_lines, write_part: Callable[[pl.DataFrame, int], Path])` — `ingest_source` passes `functools.partial(write_trace_part, stage_paths)`; yields one `TraceData` per session whose `events` is `None` and whose parts were already written through `write_part`; `TraceData` gains `parts_written: int = 0`. `event_idx` is a running counter across batches, `label`/`label_source`/ids as today; trace `n_events`, `start_ts` from the parts.
  - `ingest_source(..., to_text=...)` treats `parts_written > 0` as success (counts events from the stats).

- [ ] **Step 1: Write failing tests** — `test_parse_sysdig_batch_matches_line_parser` (a list mixing valid lines, 8-field, 10-field, non-integer pid, `<NA>` exe, empty ret, `dir="x"` → same rows and malformed count as mapping `parse_sysdig_line`); `test_pair_split_across_batches_merges_once` (tid 7 `poll >` in batch 1, eight lines of other tids, `poll <` ret 1 in batch 2, `batch_lines=4` → exactly one `poll` row for tid 7 with `ret == 1`, `merged_pairs` total 1, `unmatched_entries == 0`); `test_streaming_equals_in_memory` (300-line fake session run with `batch_lines` ∈ {7, 50, 10_000} → identical concatenated `(tid, syscall, ret, timestamp)` per tid sequence and identical total stats); `test_trailing_entry_at_eof_is_unmatched`; `test_trace_event_files_single_and_parts`; `test_local_ingest_writes_parts` (via `ingest_source("local", …, to_text=fake)` with `ingest_batch_lines=50` → `>1` part file per session, `read_events` returns `event_idx` 0..n-1 unique per trace, traces row has `n_events == n`).
- [ ] **Step 2: Run** `uv run pytest tests/datasets -q` → FAIL.
- [ ] **Step 3: Implement.** Batches come from `itertools.islice` over `to_text(cap)` for each capture file in order (a pending entry may pair across capture files too). Keep `merge_entry_exit` unchanged.
- [ ] **Step 4: Run** `uv run pytest tests/datasets tests/e2e -q` → PASS; full suite → PASS.
- [ ] **Step 5: Commit** — `feat(datasets): streaming local ingest in bounded batches`

---

### Task 4: Streaming stores, vectorised windows, cap bookkeeping

**Why:** `build_store` collects a whole dataset into one DataFrame (E3 pools every local session with all of LID-DS) and `make_windows` builds one Python dict per window. Both must scale to ≈10⁹ events and ≈10⁷ windows.

**Files:**
- Modify: `hids/features/store.py`, `hids/features/windows.py`, `hids/lineage.py`, `hids/cli.py` (`_cmd_window`), `hids/bench/worker.py`
- Test: `tests/features/test_store.py`, `tests/features/test_windows.py`, `tests/bench/test_scheduler.py` (worker loading)

**Interfaces:**
- Produces:
  - `write_store(paths: Paths, trace_ids: Collection[str], d: Path, alias: Mapping[str, str] | None = None) -> str` — two passes: (1) codebook = sorted unique (aliased) syscall names over the traces' event files (lazy scan); (2) total length from the files' row counts, `np.lib.format.open_memmap` for `codes/labels/event_idx/ts`, then trace by trace (sorted `trace_id`; files via `trace_event_files` and `traces.parquet`) read, alias, sort by `(tid→-1 if null, event_idx)`, encode, fill. Writes `index.parquet` and `meta.json` exactly as `save_store` does and returns the same `content_hash` that `save_store(build_store(...))` returns for the same input (hash the arrays in chunks in the same order). Peak memory = one trace.
  - `link_store(src: Path, dst: Path) -> None` — replaces `dst` with a relative symlink to `src`; `save_store` and `write_store` unlink a symlinked `d` instead of `rmtree`.
  - `make_windows(store, splits, w, cfg) -> pl.DataFrame` — same schema, rows, order and `window_id`s as today, built per sequence with numpy (`window_positions` for starts; label = `(cumsum[e] − cumsum[s]) > 0`).
  - `cap_windows(windows, max_per_session, seed) -> tuple[pl.DataFrame, pl.DataFrame]` — same kept rows as today plus `caps` with columns `dataset, session_id, split, pre_cap, kept` (one row per local `(dataset, session_id, split)`; the cap is applied per dataset so L3's datasets, which share sessions, are capped independently).
  - `caps_file(paths, experiment, w) -> Path` → `windows/<experiment>/w=<w>.caps.parquet`; written next to the window file by `_cmd_window`.
  - `load_windows(paths, experiment, w, dataset: str | None = None)` — lazy scan filtered to `dataset` when given; `load_worker_context` passes the run's dataset.
  - `_cmd_window` uses `write_store` (+ `load_store`) and, when two datasets of the experiment have identical trace-id sets, writes the store once and `link_store`s the others.

- [ ] **Step 1: Write failing tests** — `test_write_store_matches_build_save` (fixture events with two traces, null tids, aliases `None` → identical `content_hash` and identical loaded arrays); `test_write_store_applies_alias` (`{"mmap2": "mmap"}` → codebook has `mmap`, not `mmap2`); `test_link_store_and_resave` (link then `save_store` to the link path works and leaves `src` intact); `test_vectorised_make_windows_equals_reference` (keep the current implementation as `_make_windows_reference` inside the test module; random store with partial tails, short sequences and labels → `assert_frame_equal`); `test_cap_windows_reports_pre_cap_counts` (3 sessions × 2 splits, cap 5 → `caps.pre_cap` true counts, `kept == min(pre_cap, 5)`, kept rows identical to the old function); `test_load_windows_filters_dataset`.
- [ ] **Step 2: Run** `uv run pytest tests/features -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** full suite → PASS. Real-data check: `uv run hids window --experiment E2` → same window counts as M2a (49,212 / 18,312 / 8,867 / 4,395) and `stale_windows` false for E2 (store hashes unchanged, so E2 results stay valid).
- [ ] **Step 5: Commit** — `perf(features): streaming store build, vectorised windowing, cap counts`

---

### Task 5: False alarms per hour (E3)

**Files:**
- Modify: `hids/bench/metrics.py`, `hids/bench/bootstrap.py`, `hids/bench/runner.py` (keys, `RunContext.caps`), `hids/bench/worker.py` (load caps)
- Test: `tests/bench/test_metrics.py`, `tests/bench/test_bootstrap.py`, `tests/bench/test_runner.py`

**Interfaces:**
- Consumes: `caps_file` (Task 4); `traces.parquet` `start_ts`, `duration_s` for local traces.
- Produces:
  - `merge_alarms(flagged: pl.DataFrame) -> pl.DataFrame` — input columns `trace_id, tid, start_pos, end_pos, start_ts`; windows of one `(trace_id, tid)` sorted by `start_pos` merge while `next.start_pos ≤ current_end` (overlap or adjacent); output one row per alarm with `trace_id, start_ts` (of its first window).
  - `false_alarms_per_hour(test: pl.DataFrame, scores, thr: float, sessions: pl.DataFrame, n: int, seed: int) -> dict` → `{"fa_per_hour": float|None, "ci_low": float|None, "ci_high": float|None}`. Uses only `source == "local"` test windows with `label == 0`; `sessions` has `trace_id, start_ts, duration_s, coverage` (coverage = `kept / pre_cap` for that session's test split, 1.0 if uncapped). Blocks = 10-minute epoch blocks (same `_LOCAL_BLOCK_NS` as `bootstrap_groups`); block hours = overlap of `[start_ts, start_ts + duration_s]` with the block × coverage; each alarm belongs to the block of its `start_ts`. Point = Σ alarms / Σ hours; CI = `bootstrap_ratio` over blocks. All `None` when there are no local test windows.
  - `bootstrap_ratio(num: np.ndarray, den: np.ndarray, n: int, seed: int) -> tuple[float|None, float|None]` — resample indices with replacement; 2.5/97.5 percentiles of `Σnum/Σden` over resamples with `Σden > 0`.
  - Result keys (appended to `RESULT_KEYS`, Float64): `fa_per_hour_at_fpr`, `fa_per_hour_at_f1`, `fa_per_hour_at_fpr_ci_low`, `fa_per_hour_at_fpr_ci_high`.

- [ ] **Step 1: Write failing tests** — `test_merge_alarms` (windows `[0,100) [50,150) [150,250) [400,500)` same tid → 2 alarms; same positions on another tid → separate); `test_fa_per_hour_basic` (one 30-min session, coverage 1, 3 merged alarms → 6.0/h); `test_fa_per_hour_scales_hours_by_cap_coverage` (coverage 0.1 → 60.0/h); `test_fa_per_hour_ignores_non_local_and_attack_windows`; `test_fa_per_hour_none_without_local`; `test_bootstrap_ratio_brackets_point` (point inside CI; constant ratio → CI equals it); `test_runner_reports_fa_keys` (E3-shaped in-memory context with local test windows → `fa_per_hour_at_fpr` not null; E2-shaped → null).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** full suite → PASS.
- [ ] **Step 5: Commit** — `feat(bench): false alarms per hour with block-bootstrap CI`

---

### Task 6: Ranks, rank matrix, top-k selection

**Files:**
- Create: `hids/report/ranks.py`
- Modify: `configs/benchmark.yaml` + `hids/config.py` (`top_k_models: 10`)
- Test: `tests/report/test_ranks.py`

**Interfaces:**
- Produces:
  - `group_ranks(runs: pl.DataFrame) -> pl.DataFrame` — ok runs with non-null `pr_auc`, column `rank` (Int64, method `min`) within `GROUP = ["experiment", "dataset", "modality", "window_size", "feature_set"]`.
  - `rank_matrix(runs: pl.DataFrame) -> pl.DataFrame` — long form `model, modality, experiment, dataset, median_rank` (median over window sizes × feature sets).
  - `top_k_models(runs, experiments: list[str], k: int) -> dict[str, list[str]]` — `{"tabular": [...], "sequence": [...]}` per the Global Constraints rule.
  - `best_config(runs, experiment: str, model: str) -> tuple[str, int] | None` — `(feature_set, window_size)` of the model's highest-PR-AUC ok run in that experiment; ties → smaller window, then feature-set name.

- [ ] **Step 1: Write failing tests** — `test_group_ranks_min_method` (PR-AUCs 0.9, 0.9, 0.5 → ranks 1, 1, 3; failed and null rows excluded); `test_rank_matrix_median_over_sizes_and_sets`; `test_top_k_per_modality` (k=2, mixed modalities, tie broken by name; model with no ok runs absent); `test_best_config_tiebreak`.
- [ ] **Step 2–4:** run → FAIL, implement, run full suite → PASS.
- [ ] **Step 5: Commit** — `feat(report): group ranks, rank matrix, top-k selection`

---

### Task 7: E3C control experiment and L2

**Files:**
- Create: `hids/bench/leakage.py`
- Modify: `hids/bench/splits.py`, `hids/features/windows.py` (`relabel_control`), `hids/cli.py` (experiment `E3C`, `hids leak l2`), `hids/bench/runner.py` (`host_leak_score` Float64, `leak_flag` Boolean in `RESULT_KEYS`; `compact_results` fills them from `results/leakage/l2.parquet` by `run_id` when that file exists)
- Test: `tests/bench/test_splits.py`, `tests/features/test_windows.py`, `tests/bench/test_leakage.py`, `tests/bench/test_leakage_selftests.py`

**Interfaces:**
- Produces:
  - `assign_splits(traces, "E3C", cfg)` — E3's assignment with LID-DS `attack` traces removed and LID-DS `control` traces given `role = "attack"`; dataset `e3`.
  - `relabel_control(windows: pl.DataFrame) -> pl.DataFrame` — rows with `role == "attack"` get `label = 1`, `attack_type = "control"`, `label_source = "control"`; `_cmd_window` applies it for E3C before capping.
  - `l2_table(runs: pl.DataFrame, cfg: Config) -> pl.DataFrame` — one row per ok E3 run: `run_id` (the E3 run's), `model, feature_set, window_size, roc_auc, host_leak_score, leak_flag`; matched to E3C on `(dataset, model, feature_set, window_size, seed)`; flag rule and missing-control rule from Global Constraints.
  - `EXPERIMENTS` gains `E3C`; `DEFAULT_FEATURE_SETS["E3C"] = F1–F5`.
  - `hids leak l2` → writes `results/leakage/l2.parquet` atomically, re-compacts, prints `flagged/total`.

- [ ] **Step 1: Write failing tests** — `test_e3c_split_replaces_attacks_with_controls` (no LID-DS attack trace present; every former control trace has role `attack`; local and normal-pool rows identical to E3); `test_relabel_control`; `test_l2_flag_rule` (rows: E3 0.95/E3C 0.90 → flag; 0.95/0.50 → no flag; 0.70/0.65 → flag by margin; 0.55/0.61 → flag by abs; E3C failed → score null, flag true); `test_compact_fills_leak_columns`; **planted-leak L2 self-test** `test_planted_host_marker_is_flagged` (in-memory E3 and E3C contexts built like `tests/bench/conftest.py`: attack traces in E3 and control traces in E3C both carry a marker syscall absent from every normal-pool and local trace; `execute_run` with `sk_logreg_l2` on F1 for both → E3C ROC-AUC ≥ 0.9 and `l2_table` flags it; the same contexts without the marker → not flagged).
- [ ] **Step 2–4:** run → FAIL, implement, run full suite → PASS.
- [ ] **Step 5: Commit** — `feat(leakage): E3C control experiment and L2 host-leak flag`

---

### Task 8: L1 host separability and the shuffled-label self-test

**Files:**
- Modify: `hids/bench/leakage.py`, `hids/cli.py` (`hids leak l1`), `configs/benchmark.yaml` + `hids/config.py` (`l1_folds: 5`)
- Test: `tests/bench/test_leakage.py`, `tests/bench/test_leakage_selftests.py`

**Interfaces:**
- Consumes: E3 windows/stores (`load_windows`, `load_store`), `build_features`, `FEATURE_INPUT`.
- Produces:
  - `l1_fold_scores(windows: pl.DataFrame, store, fs: str, w: int, cfg) -> pl.DataFrame` — normal windows (`role == "normal"`, all splits) of local and LID-DS; target `source == "local"`; `GroupKFold(cfg.l1_folds)` by `trace_id`; per fold: `build_features` fit on the training fold only, `StandardScaler` (dense) / `MaxAbsScaler` (sparse), `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=cfg.seed)`; columns `feature_set, window_size, fold, balanced_accuracy, roc_auc` (ROC-AUC null when a test fold has one class).
  - `l1_table(paths, cfg, window_sizes, feature_sets=("F1","F2","F3","F5")) -> pl.DataFrame` — fold rows plus per `(feature_set, window_size)` means; `hids leak l1` writes `results/leakage/l1.parquet`.

- [ ] **Step 1: Write failing tests** — **planted-leak L1 self-test** `test_l1_detects_planted_host_feature` (local windows carry a marker code → F1 mean ROC-AUC ≥ 0.99); `test_l1_chance_without_marker` (identical code distributions → mean ROC-AUC in [0.35, 0.65]); `test_l1_fits_on_training_fold_only` (mutating the held-out fold's codes leaves the fitted F1 vocabulary of that fold unchanged); `test_l1_excludes_attack_and_control_windows`; **shuffled-label self-test** `test_shuffled_labels_give_chance_pr_auc` (in-memory E2-shaped context; permute `label` within each split with a fixed seed; `execute_run` for `sk_logreg_l2` and `pyod_iforest` on F1 → `abs(pr_auc − test prevalence) ≤ 0.1`).
- [ ] **Step 2–4:** run → FAIL, implement, run full suite → PASS.
- [ ] **Step 5: Commit** — `feat(leakage): L1 host separability; shuffled-label self-test`

---

### Task 9: E4 cross-dataset experiment with alias map

**Files:**
- Create: `configs/syscall_alias_map.yaml`
- Modify: `hids/bench/splits.py`, `hids/cli.py` (experiment `E4`, alias map in `_cmd_window`, `--top-k` on `bench plan|run`), `docs/SPEC.md` §9.1 (E4 split definition, alias list reference)
- Test: `tests/bench/test_splits.py`, `tests/test_cli.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `write_store(..., alias=)` (Task 4), `top_k_models` (Task 6).
- Produces:
  - `configs/syscall_alias_map.yaml` (E4 only, ADR-0005), mapping i386/legacy names to x86_64 names: `mmap2→mmap, _llseek→lseek, stat64→stat, lstat64→lstat, fstat64→fstat, fstatat64→newfstatat, fcntl64→fcntl, statfs64→statfs, fstatfs64→fstatfs, truncate64→truncate, ftruncate64→ftruncate, sendfile64→sendfile, fadvise64_64→fadvise64, ugetrlimit→getrlimit, _newselect→select, waitpid→wait4, open→openat`, and every `<name>32→<name>` uid/gid call (`getuid32, getgid32, geteuid32, getegid32, setuid32, setgid32, setreuid32, setregid32, setresuid32, getresuid32, setresgid32, getresgid32, getgroups32, setgroups32, chown32, fchown32, lchown32`). `socketcall` and `ipc` stay unmapped (multiplexers).
  - `load_alias_map(path: Path | None = None) -> dict[str, str]`.
  - `assign_splits(traces, "E4", cfg)` — `lidds_to_adfa`: `split_lidds` rows with split ∈ {train, val} and role ∈ {normal, attack}, plus `split_adfa` rows with split `test`; `adfa_to_lidds`: `split_adfa` rows with split ∈ {train, val}, plus `split_lidds` rows with split `test` and role ∈ {normal, attack}. No trace in both datasets.
  - `EXPERIMENTS` gains `E4`; `DEFAULT_FEATURE_SETS["E4"] = F1–F4`.
  - `_cmd_window` for E4 passes `load_alias_map()` to `write_store`.
  - `hids bench plan|run --experiment E4 [--top-k K]` — when `--models` is absent, models = union of `top_k_models(compact_results(paths), ["E1", "E2"], K or cfg.top_k_models)`; error exit 1 if E1 and E2 have no ok runs.

- [ ] **Step 1: Write failing tests** — `test_alias_keys_are_i386_names` (every key except `open`/`waitpid` is a name in `configs/syscalls_i386.csv`; no value is also a key); `test_alias_map_passthrough_unmapped` (`socketcall` unchanged through `write_store`); `test_e4_split_directions` (each dataset's train/val/test sources as above; trace sets disjoint; LID-DS control traces absent); `test_e4_plan_uses_top_k` (fake compacted results for E1/E2 with known ranks → plan's model set equals top-2 tabular ∪ top-2 sequence); `test_e4_plan_without_results_errors`.
- [ ] **Step 2–4:** run → FAIL, implement, run full suite → PASS.
- [ ] **Step 5: Commit** — `feat(bench): E4 cross-dataset experiment with alias map and top-k models`

---

### Task 10: L3 leave-one-session-out

**Files:**
- Modify: `hids/bench/splits.py`, `hids/bench/leakage.py`, `hids/cli.py` (experiment `L3`, `hids leak l3`)
- Test: `tests/bench/test_splits.py`, `tests/bench/test_leakage.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `best_config`, `top_k_models` (Task 6); store linking and dataset-filtered loading (Task 4).
- Produces:
  - `assign_splits(traces, "L3", cfg)` — for each valid local session `s`: dataset `l3_<s>`; `s` → (`test`, `normal`); the other local sessions in `start_ts` order → `train`/`val` with `allocate`-style counts for ratios `(local_split[0], local_split[1])` normalised (≥1 each; fewer than 2 remaining sessions raises `InsufficientSessions`); LID-DS rows = E3's `split_lidds` rows with split ∈ {train, val} and role ∈ {normal, attack}. Every L3 dataset therefore has the same trace set, so `_cmd_window` writes one store and links the rest.
  - `l3_runs(e3_runs: pl.DataFrame, datasets: list[str], k: int, seed: int, registry) -> list[RunSpec]` — top-k per modality over E3; one `RunSpec("L3", ds, model, fs, w, seed, paradigm, modality)` per dataset × selected model at `best_config(e3_runs, "E3", model)`.
  - `hids bench plan|run --experiment L3 [--top-k K]` uses `l3_runs`.
  - `l3_table(paths) -> pl.DataFrame` — per ok L3 run: `model, modality, feature_set, window_size, held_out_session, n_windows, fpr` where `fpr` = share of the held-out session's test windows with `score ≥ thr_fpr` (from `results/scores/<run_id>.parquet` + the L3 window file); plus a per-model summary `fpr_max, fpr_median`. `hids leak l3` writes `results/leakage/l3.parquet` and `l3_summary.parquet`.

- [ ] **Step 1: Write failing tests** — `test_l3_split_every_session_held_out_once` (5 sessions → 5 datasets; each session is `test` in exactly one; in each dataset 3 train / 1 val local sessions in time order); `test_l3_needs_three_sessions`; `test_l3_datasets_share_trace_set`; `test_l3_runs_use_best_config`; `test_l3_table_fpr` (fake scores and windows → expected fpr, max, median).
- [ ] **Step 2–4:** run → FAIL, implement, run full suite → PASS.
- [ ] **Step 5: Commit** — `feat(leakage): L3 leave-one-session-out FPR`

---

### Task 11: L4 timing contribution

**Files:**
- Modify: `hids/bench/leakage.py`, `hids/cli.py` (`hids leak l4`)
- Test: `tests/bench/test_leakage.py`

**Interfaces:**
- Produces: `l4_table(runs: pl.DataFrame, l1: pl.DataFrame | None) -> pl.DataFrame` — per E3 model with at least one ok F5 run: `model, modality, best_f5_pr_auc, best_f5_window, best_other_pr_auc, best_other_feature_set, delta = best_f5 − best_other, f5_l1_roc_auc` (L1's mean F5 ROC-AUC at `best_f5_window`, null if L1 absent). `hids leak l4` writes `results/leakage/l4.parquet`.

- [ ] **Step 1: Write failing tests** — `test_l4_delta_and_l1_join`; `test_l4_without_l1` (column null, no crash); `test_l4_skips_models_without_f5`.
- [ ] **Step 2–4:** run → FAIL, implement, run full suite → PASS.
- [ ] **Step 5: Commit** — `feat(leakage): L4 timing contribution table`

---

### Task 12: Rank matrix, leak markers and the HTML report

**Files:**
- Create: `hids/report/html.py`
- Modify: `hids/report/leaderboard.py` (`leak_marker` column `"⚠"` when `leak_flag` is true), `hids/cli.py` (`_cmd_report`)
- Test: `tests/report/test_html.py`, `tests/report/test_leaderboard.py`

**Interfaces:**
- Consumes: `rank_matrix` (Task 6); `results/leakage/l1…l4` parquet files; `splits/*.parquet`; `ingest_stats.parquet`.
- Produces:
  - `write_rank_matrix(runs, path) -> Path` → `reports/rank_matrix.csv`, wide form: rows `model, modality`; one column per `experiment|dataset`; L3 and E3C excluded.
  - `render_report(paths: Paths, runs: pl.DataFrame) -> str` and `write_report(paths, runs) -> Path` → `reports/index.html`, one self-contained file (inline CSS, no JS, no external assets), sections with these `id`s in order: `protocol` (contains the exact phrase "standardized out-of-the-box benchmark under a fixed protocol"), `datasets` (per experiment × dataset × split × role trace and window counts), `ingest` (per source sums of the ingest-stats columns, error counts), `leaderboards` (per experiment × dataset × modality: best run per model across window sizes/feature sets, top 15 by PR-AUC with CI, tie marker, ⚠; links to the CSVs), `rank-matrix`, `leakage` (L1 means table, L2 flagged counts and flagged models, L3 summary, L4 table), `compute` (per model: median PR-AUC, median inference ms/window, median train s, max peak RAM), `deviations` (ADR-0006 attack carving vs the published LID-DS protocol; local window caps and FA/hour coverage scaling; local `event_idx` stream order; E4 alias map; drops unknown if any local manifest lacks drop stats). A section with no data renders "not run". No "best overall" text.
  - `hids report` writes leaderboards, `rank_matrix.csv`, `index.html` and prints each path.

- [ ] **Step 1: Write failing tests** — `test_leaderboard_leak_marker`; `test_rank_matrix_csv_shape`; `test_report_sections_in_order` (all ids present in order; protocol phrase present; the word "best overall" absent); `test_report_partial_results` (only E2 results, no leakage files → renders, leakage section says "not run"); `test_report_escapes_html` (a model/dataset name containing `<script>` is escaped).
- [ ] **Step 2–4:** run → FAIL, implement, run full suite → PASS.
- [ ] **Step 5: Commit** — `feat(report): rank matrix, leak markers and HTML report`

---

### Task 13: Plan 3 end-to-end smoke

**Files:**
- Create: `tests/e2e/test_plan3.py`
- Modify: `tests/fixtures/synthetic.py` only if a fixture gap appears (keep `test_smoke.py` unchanged and < 2 min)

- [ ] **Step 1: Write the test** `test_plan3_end_to_end` (`@pytest.mark.e2e`): synthetic raw data → ingest all three sources (local with `ingest_batch_lines=50` via config override) → for `E3, E3C`: split, window (W=100), bench run with `SMOKE_MODELS`, `--feature-sets F1,F4`; `E1`, `E2` as in the M1 smoke; `E4`: split, window, `bench run --top-k 1`; `L3`: split, window, `bench run --top-k 1`; `hids leak l1|l2|l3|l4` → exit 0; `hids report` → exit 0. Assertions: every E3 ok row in `runs.parquet` has non-null `leak_flag`; `fa_per_hour_at_fpr` non-null for E3 ok rows; `results/leakage/l{1,2,3,4}.parquet` exist; `reports/index.html` and `reports/rank_matrix.csv` exist; L3 has one dataset per local session.
- [ ] **Step 2: Run** `uv run pytest tests/e2e -q` → PASS (fix the owning task's code, with a unit test, for any failure). Record the wall-clock in the progress file.
- [ ] **Step 3: Commit** — `test(e2e): Plan 3 pipeline smoke (E3C, E4, L1–L4, report)`

---

### Task 14: Local sessions, E3, E3C and L1–L4 (M3)

Needs: Human-Gated Actions 1 and 2 done; Plan 2 Task 14 Steps 1–3 (LID-DS verified and ingested).

**Files:**
- Create: `docs/runs/<date>-m3-e3.md`

- [ ] **Step 1: Sessions** — for each recorded session `uv run hids collect validate session_NNN` → valid; ≥ 5 valid sessions on ≥ 3 days.
- [ ] **Step 2: Ingest** — `uv run hids ingest local` → exit 0; record peak RAM (`/usr/bin/time -v`) and events per session.
- [ ] **Step 3: Size check (stop point)** — `uv run hids split --experiment E3 && uv run hids window --experiment E3`; report window counts per size and `uv run hids bench plan --experiment E3`'s run count. If W=100 has more than 5 M windows or the plan's estimated wall-clock exceeds 48 h, **stop and ask the human** before running (options: smaller LID-DS subset for E3, extra caps — both are protocol changes).
- [ ] **Step 4: Run E3** — `--only-fast` pass, inspect every `failed`, then the full run → `remaining: 0`.
- [ ] **Step 5: Run E3C** — split, window, plan, run → `remaining: 0`.
- [ ] **Step 6: Leakage** — `uv run hids leak l1 && uv run hids leak l2`; then `hids split/window/bench plan/run --experiment L3`; then `uv run hids leak l3 && uv run hids leak l4`.
- [ ] **Step 7: Report and notes** — `uv run hids report`; `docs/runs/<date>-m3-e3.md` with: sessions table (day, activities, minutes, events, drops), runs by status, top 5 per modality with CIs/ties, FA/hour of the top models, L1 table, L2 flagged models, L3 max/median FPR, L4 deltas, every non-ok run's cause.
- [ ] **Step 8: Commit** — `docs: record M3 E3 + leakage run`

---

### Task 15: E4 and the final Phase 1 report (M4)

Needs: E1 (Plan 2 Task 14) and E2 complete.

**Files:**
- Create: `docs/runs/<date>-m4-e4-report.md`

- [ ] **Step 1: E4** — `uv run hids split --experiment E4 && uv run hids window --experiment E4 && uv run hids bench plan --experiment E4` (top 10 per modality from E1 + E2; record the selected models) → run → `remaining: 0`.
- [ ] **Step 2: Report** — `uv run hids report`; open `reports/index.html` and check every SPEC §11 section has content.
- [ ] **Step 3: Acceptance (SPEC §13)** — walk criteria 1–9 and record evidence for each in the run notes (criterion 8: rerun 3 CPU + 1 GPU E3 runs).
- [ ] **Step 4: Commit** — `docs: record M4 E4 run and Phase 1 acceptance`
