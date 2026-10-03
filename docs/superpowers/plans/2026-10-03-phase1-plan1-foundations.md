# Phase 1 · Plan 1 — Foundations & Walking Skeleton Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clear the three external risk gates (environment, sysdig probe, datasets), then build a thin but complete pipeline — ingest → split → window → features → 5 models → metrics → leaderboard CSV — that passes an end-to-end synthetic smoke test (milestone M1) and runs on real ADFA-LD data.

**Architecture:** Source-specific loaders convert raw data into one canonical event table (Parquet, one file per trace) plus a `traces` index. A splitter assigns whole traces to train/val/test before windowing; an in-memory `SequenceStore` holds per-thread int-coded syscall arrays that the windower and feature transformers slice. A sequential runner executes `RunSpec`s (identity hashed with code version + data fingerprint), writes one atomic result file per run, and a reporter writes per-dataset × modality leaderboards. Plan 2 widens features/models and hardens the runner; Plan 3 adds local capture, E3/E4, leakage checks and the HTML report.

**Tech Stack:** Python 3.12, uv, polars, pyarrow, numpy, scikit-learn, PyOD 2.x, PyTorch (CUDA), XGBoost, LightGBM, CatBoost, hmmlearn, PyYAML, psutil, pytest; sysdig (container image) via Podman; shellcheck.

**Spec:** [docs/SPEC.md](../../SPEC.md) (with [PRD](../../PRD.md), [ADR](../../ADR.md), [HLD](../../HLD.md)).

## Global Constraints

- Python **3.12** in a project-local `uv` environment; `uv.lock` committed (ADR-0012).
- Syscalls are identified **by name only**; a purely numeric `syscall` value must never reach the event table (SPEC §3.1, acceptance 3).
- Event table columns, in order: `source, scenario, session_id, trace_id, source_file, event_idx, timestamp, pid, tid, ppid, comm, exe, syscall, ret, label, attack_type, label_source` (SPEC §3.1).
- `label_source ∈ {assumed_normal_local, dataset_recording, exploit_time, dataset_trace}`.
- `trace_id = "{source}:{scenario}:{session_id}"`.
- String columns are stored as `pl.String`; Parquet dictionary encoding provides the categorical compression SPEC §3.1 asks for (polars Categorical does not survive multi-file concat safely).
- Events stored at `data/processed/events/<source>/<scenario>/<session_id>.parquet`.
- Default config values (`configs/benchmark.yaml`): `seed: 42`, `window_sizes: [100, 250, 500, 1000]`, stride = W/2, partial minimum `max(10, W/4)`, `max_windows_per_session: 200000`, local split `0.6/0.2/0.2`, `min_local_sessions: 5`, attack split `0.4/0.2/0.4`, `lidds_control_ratio: 0.5`, `adfa_val_test_ratio: 0.5`, `fpr_quantile: 0.99`, `max_failed_trace_ratio: 0.01`, `ngram_top_k: 2000`, `dense_limit: 200000000`, `stide_k: 6`, `deeplog_top_g: 9`, `cpu_workers: 16`, `slow_workers: 4`, `mem_floor_gb: 2`, `timeouts_s: {fast: 900, medium: 3600, slow: 10800}`, `bootstrap_resamples: 1000`, `leak_flag_abs: 0.6`, `leak_flag_margin: 0.1`, `sysdig_snaplen: 1`, `session_minutes: 30`.
- Every feature transformer is fit **only** on the run's training rows; thresholds use validation data only (ADR-0009).
- Raw/processed data, results and reports are git-ignored; `data/` directories are created with mode `0700`, raw capture files `0600`.
- Work on branch `feat/phase1-plan1`; one commit per task, message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- All commands run from the repo root with `uv run …`.

## Review Focus

1. **LID-DS metadata written as a Python literal** (single quotes, `True`/`False`) — must parse, not crash the ingest. → Task 6 `test_metadata_python_literal_parsed`.
2. **Malformed or truncated `.sc` lines** (last line cut inside the zip, non-integer tid) — skipped and counted, rest of trace ingested. → Task 6 `test_malformed_lines_skipped_and_counted`.
3. **Empty ADFA trace file** (zero bytes or whitespace only) — skipped and counted, not a zero-length sequence. → Task 5 `test_empty_trace_skipped_and_counted`.
4. **sysdig `<NA>` field values** (kernel threads with no exe/ppid, entry events with no `rawres`) — become nulls, not strings or crashes. → Task 7 `test_na_fields_become_null`.
5. **Single-class evaluation set** (a scenario whose test split ends up with no attack windows) — metrics that need both classes are `None`; the run is still `ok`. → Task 12 `test_single_class_metrics_are_none`, Task 13 `test_execute_run_single_class_test_is_ok`.

## Human-Gated Actions (start immediately, in parallel with Stage 0/1)

These depend on the user, not on code, and must not wait until the task that consumes them:

1. **Download datasets + accept licenses** (consumed in Task 16): ADFA-LD (UNSW / Harvard Dataverse) → `data/raw/adfa/` with the three `*_Data_Master` folders directly inside; LID-DS 2021 (link in the LID-DS GitHub README) → `data/raw/lidds/<scenario>/…`. Note both licenses in PRD §10. Ask the user at the start of Task 1.
2. **Run the sysdig probe with `sudo`** (Task 2 Step 3) as soon as `collect/probe_test.sh` is committed.

## Leakage Review Checklist (reviewers of Tasks 4, 6, 9, 10, 11, 13 must check every applicable line)

Leakage bugs are silent: the code runs and produces plausible numbers. For these tasks the reviewer verifies, by reading code **and** tests:

- **Task 4 merge:** pairing is per `tid` and per syscall name; an exit never pairs with an entry of another thread or another syscall; output order is the original order; no event is duplicated or silently lost (`kept + consumed_exits == input`).
- **Task 6 labels:** label 1 iff `timestamp >= exploit_start_ns` (inclusive), computed after the merge on entry timestamps; seconds→ns normalisation only when `< 1e12`; `exploit_start_idx` is the first such merged `event_idx`.
- **Task 9 splitter:** no `trace_id` in more than one split (SPEC §13.4); ADFA attack traces of one run share a split; local split is by time, not shuffled; RNG seeded from config and applied to `trace_id`-sorted input; E1 excludes `control`.
- **Task 10 windows:** windows are built per `(trace_id, tid)` after split assignment; no window spans two traces or two threads; no window references events outside its trace's split (SPEC §13.4); stride `W/2`, tail and partial rules exactly as Task 10 tests; caps applied after windowing and inside `(session_id, split)`.
- **Task 11 features:** `fit` receives training rows only; vocabularies/UNK/PAD are learned from training rows; mutating val/test inputs leaves fitted state and the train matrix unchanged (SPEC §13.5); no statistic is computed over the concatenation of splits.
- **Task 13 runner:** unsupervised fit sees only `split=train, role=normal`; supervised fit sees only `split=train`; thresholds use validation only (`thr_fpr` from **normal** validation windows); test labels feed metrics only; `run_id` is a pure function of identity fields + `code_version` + `data_fingerprint`; results written temp-file + `os.replace`; zero numeric syscall identifiers reach the store (except `unknown_<n>`).

Tasks 1, 2, 3, 5, 7, 8, 12, 14 get the standard spec-compliance and code-quality review.

---

## File Structure

```
pyproject.toml                    deps, pytest markers, `hids` entry point
configs/benchmark.yaml            defaults (Global Constraints)
configs/non_syscall_events.yaml   event types dropped for all sources
configs/syscalls_i386.csv         number,name (ADFA)
collect/probe_test.sh             gate M0b
hids/__init__.py
hids/config.py                    Config dataclass + load_config
hids/paths.py                     Paths dataclass (all on-disk locations)
hids/datasets/common.py           EVENT_COLUMNS, SOURCE_META, TraceData, IngestStats, conform_events, I/O
hids/datasets/merge.py            filter_non_syscall, merge_entry_exit
hids/datasets/adfa.py             i386 table, iter_adfa, verify_adfa
hids/datasets/lidds.py            parse_sc_line, read_metadata, iter_lidds, verify_lidds
hids/datasets/local.py            SYSDIG_FORMAT, parse_sysdig_line, scap_to_text, iter_local
hids/datasets/ingest.py           ingest_source (writes events/traces/stats/sources)
hids/bench/splits.py              allocate, split_lidds/adfa/local, assign_splits, save/load
hids/features/store.py            SequenceStore, build_store, window_codes
hids/features/windows.py          window_positions, make_windows, cap_windows
hids/features/tabular.py          FreqVectorizer (F1)
hids/features/sequence.py         SequenceEncoder (F4)
hids/features/build.py            FEATURE_SETS, build_features
hids/models/spec.py               Detector protocol, ModelSpec
hids/models/adapters.py           SklearnSupervised, PyODDetector, make_detector
hids/models/sequence_baselines.py Stide
hids/models/registry.py           REGISTRY (5 models in Plan 1)
hids/bench/thresholds.py          threshold_fpr, threshold_f1
hids/bench/metrics.py             evaluate_scores
hids/bench/provenance.py          code_version, data_fingerprint, run_id, lib_versions
hids/bench/runner.py              RunSpec, RunContext, plan_runs, execute_run, run_batch, compact_results
hids/report/leaderboard.py        write_leaderboards
hids/cli.py                       argparse CLI, main(argv) -> int
tests/...                         mirrors hids/ ; tests/fixtures/synthetic.py ; tests/e2e/test_smoke.py
```

---

## Stage 0 — Risk gates (M0)

### Task 1: Project scaffold and environment gate

**Files:**
- Create: `pyproject.toml`, `.python-version`, `uv.lock`, `hids/__init__.py`, `tests/__init__.py`, `tests/test_env.py`, `tests/conftest.py`
- Modify: `.gitignore` (add `data/cache/`, `.pytest_cache/`)

**Interfaces:**
- Produces: importable package `hids`; console script `hids = "hids.cli:main"` (cli lands in Task 14); pytest markers `gpu`, `slow`, `e2e`.

- [ ] **Step 1: Create the branch and the uv project**

```bash
git checkout -b feat/phase1-plan1
uv python install 3.12
uv init --lib --name hids --python 3.12 --no-readme .
uv add polars pyarrow numpy scipy scikit-learn "pyod>=2" xgboost lightgbm catboost hmmlearn torch pyyaml psutil
uv add --dev pytest shellcheck-py
```

Remove any `src/` layout uv creates; the package lives at `hids/`. In `pyproject.toml` set `[tool.hatch.build.targets.wheel] packages = ["hids"]`, `[project.scripts] hids = "hids.cli:main"`, and:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["gpu: needs CUDA", "slow: > 10 s", "e2e: end-to-end"]
addopts = "--import-mode=importlib"
pythonpath = ["."]
```

- [ ] **Step 2: Write the failing environment test** — `tests/test_env.py`

```python
import importlib, pytest

LIBS = ["polars", "pyarrow", "numpy", "scipy", "sklearn", "pyod", "xgboost",
        "lightgbm", "catboost", "hmmlearn", "torch", "yaml", "psutil", "hids"]

@pytest.mark.parametrize("name", LIBS)
def test_library_imports(name):
    importlib.import_module(name)

def test_python_is_312():
    import sys
    assert sys.version_info[:2] == (3, 12)

@pytest.mark.gpu
def test_cuda_matmul_on_gpu():
    import torch
    assert torch.cuda.is_available()
    x = torch.ones(256, 256, device="cuda")
    assert float((x @ x)[0, 0]) == 256.0
```

- [ ] **Step 3: Run it** — `uv run pytest tests/test_env.py -v` → before `hids/__init__.py` exists: FAIL on `hids`. Create `hids/__init__.py` (`__version__ = "0.1.0"`).

- [ ] **Step 4: Run the gate** — `uv run pytest tests/test_env.py -v` → all PASS, including `test_cuda_matmul_on_gpu`.
  **Gate:** if any wheel fails to install or CUDA is unavailable, STOP and report to the user; ADR-0012 must be revisited before continuing.

- [ ] **Step 5: Commit** — `git add -A && git commit -m "chore: scaffold uv project and environment gate"`

---

### Task 2: sysdig probe gate

**Files:**
- Create: `collect/probe_test.sh`
- Modify: `docs/ADR.md` (ADR-0003 status line after the run)

**Interfaces:**
- Produces: script `collect/probe_test.sh [IMAGE]` → exit 0 on pass; prints `image_digest=`, `events=`, `events_per_sec=`.

- [ ] **Step 1: Write the script** with `set -euo pipefail`, run as root (exit 2 with a message if `EUID != 0`). Default `IMAGE` = `docker.io/sysdig/sysdig:<newest release tag at time of execution>` (pin the tag in the script). Steps:
  1. `podman pull "$IMAGE"`; print digest via `podman image inspect --format '{{.Digest}}'`.
  2. `OUT=$(mktemp -d)`; `trap 'rm -rf "$OUT"; podman rm -f hids-sysdig-probe >/dev/null 2>&1 || true' EXIT`.
  3. Capture 10 s: `podman run --rm --name hids-sysdig-probe --privileged --pid=host -v /proc:/host/proc:ro -v /dev:/host/dev -v "$OUT":/out:Z "$IMAGE" sysdig --modern-bpf -s 1 -M 10 -w /out/probe.scap`.
  4. Count entry events: `podman run --rm -v "$OUT":/out:Z "$IMAGE" sysdig -r /out/probe.scap "evt.dir=>" | wc -l`.
  5. Pass iff step 3 exit 0 and count ≥ 1000; print `events=` and `events_per_sec=$((count/10))`. On failure print the captured stderr and `FALLBACK: see ADR-0003 (auditd)`; exit 1.

- [ ] **Step 2: Lint** — `uv run shellcheck collect/probe_test.sh` → no output.

- [ ] **Step 3: Ask the user to run it** (needs sudo): `sudo collect/probe_test.sh` → expected `events=` ≥ 1000 and exit 0.
  **Gate:** on pass, edit ADR-0003 status to `Accepted (probe passed 2026-MM-DD, kernel <uname -r>, <events_per_sec> events/s)`. On fail, record the error in ADR-0003, set status `Superseded — auditd fallback pending`, and tell the user; Tasks 3–16 do **not** depend on this gate and continue; only the real-capture use of Task 7's `scap_to_text` (Plan 3) waits.

- [ ] **Step 4: Commit** — `git add collect/probe_test.sh docs/ADR.md && git commit -m "feat(collect): add sysdig modern_bpf probe gate"`

---

### Task 3: Config, paths, canonical schema

**Files:**
- Create: `configs/benchmark.yaml`, `configs/non_syscall_events.yaml`, `hids/config.py`, `hids/paths.py`, `hids/datasets/__init__.py`, `hids/datasets/common.py`
- Test: `tests/test_config.py`, `tests/datasets/test_common.py`

**Interfaces:**
- Produces:
  - `load_config(path: Path | None = None, **overrides) -> Config` — frozen dataclass with one attribute per key in Global Constraints (e.g. `cfg.seed`, `cfg.window_sizes`, `cfg.fpr_quantile`, `cfg.timeouts_s`), plus `cfg.non_syscall_events: frozenset[str]` loaded from `configs/non_syscall_events.yaml`.
  - `Paths(root: Path)` with properties `raw, processed, events, traces_file, ingest_stats_file, sources_file, splits, windows, cache, results, reports` and `ensure()` creating dirs `0700`.
  - `EVENT_COLUMNS: list[str]`, `EVENT_SCHEMA: dict[str, pl.DataType]` (`event_idx/timestamp/ret: Int64`, `pid/tid/ppid: Int32`, `label: Int8`, others `String`).
  - `TRACE_COLUMNS` / `TRACE_SCHEMA`: `trace_id, source, scenario, session_id, source_file, native_split (String|null: training/validation/test), kind (normal|attack), group (String|null), run (Int32|null), start_ts (Int64|null), duration_s (Float64|null), n_events (Int64), exploit_start_ts (Int64|null), exploit_start_idx (Int64|null)`.
  - `SourceMeta` dataclass + `SOURCE_META: dict[str, SourceMeta]` per SPEC §3.2.
  - `IngestStats` dataclass: `trace_id, raw_events, non_syscall_dropped, merged_pairs, unmatched_entries, unmatched_exits, malformed_lines, final_events, error: str | None`.
  - `TraceData` dataclass: `events: pl.DataFrame | None, trace: dict, stats: IngestStats`.
  - `make_trace_id(source, scenario, session_id) -> str`
  - `conform_events(df: pl.DataFrame) -> pl.DataFrame` — adds missing columns as nulls, casts to `EVENT_SCHEMA`, orders columns; raises `ValueError` on unknown `label_source` or numeric `syscall`.
  - `write_trace_events(paths: Paths, df: pl.DataFrame) -> Path`, `read_events(paths: Paths, source: str | None = None, scenario: str | None = None) -> pl.LazyFrame`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_config.py
def test_defaults_loaded():
    cfg = load_config()
    assert cfg.seed == 42 and cfg.window_sizes == [100, 250, 500, 1000]
    assert cfg.fpr_quantile == 0.99 and cfg.attack_split == (0.4, 0.2, 0.4)
    assert cfg.timeouts_s == {"fast": 900, "medium": 3600, "slow": 10800}
    assert {"switch", "procexit", "signaldeliver"} <= cfg.non_syscall_events

def test_override():
    assert load_config(window_sizes=[100]).window_sizes == [100]
```

```python
# tests/datasets/test_common.py
def test_event_columns_in_spec_order():
    assert EVENT_COLUMNS == ["source","scenario","session_id","trace_id","source_file","event_idx",
        "timestamp","pid","tid","ppid","comm","exe","syscall","ret","label","attack_type","label_source"]

def test_make_trace_id():
    assert make_trace_id("lidds", "CVE-2017-7529", "rec_1") == "lidds:CVE-2017-7529:rec_1"

def test_conform_fills_missing_and_casts():
    df = conform_events(pl.DataFrame({"source": ["adfa"], "scenario": ["adfa"], "session_id": ["t1"],
        "trace_id": ["adfa:adfa:t1"], "source_file": ["x.txt"], "event_idx": [0], "syscall": ["read"],
        "label": [0], "label_source": ["dataset_trace"]}))
    assert df.columns == EVENT_COLUMNS
    assert df.schema["tid"] == pl.Int32 and df["tid"][0] is None and df.schema["label"] == pl.Int8

@pytest.mark.parametrize("bad", [{"label_source": ["guess"]}, {"syscall": ["42"]}])
def test_conform_rejects(bad): ...  # build valid row, override with `bad`, expect ValueError

def test_events_roundtrip(tmp_path):
    p = Paths(tmp_path); p.ensure()
    df = conform_events(<valid lidds row, scenario "S1", session "r1">)
    path = write_trace_events(p, df)
    assert path == tmp_path / "data/processed/events/lidds/S1/r1.parquet"
    assert read_events(p, source="lidds").collect().equals(df)

def test_source_meta():
    assert SOURCE_META["adfa"].timestamp_available is False
    assert SOURCE_META["local"].exe_available is True and SOURCE_META["lidds"].native_split is True
```

- [ ] **Step 2: Run** — `uv run pytest tests/test_config.py tests/datasets/test_common.py -v` → FAIL (ImportError).

- [ ] **Step 3: Implement** `configs/benchmark.yaml` with exactly the Global Constraints values; `configs/non_syscall_events.yaml` as a YAML list: `switch, procexit, signaldeliver, container, notification, drop, infra, pluginevent, asyncevent`; then `hids/config.py`, `hids/paths.py` (`Paths.root/"data"` holds raw/processed/cache; `root/"results"`, `root/"reports"`), `hids/datasets/common.py` per Interfaces. `read_events` scans `events/<source or *>/<scenario or *>/*.parquet` with `pl.scan_parquet`.

- [ ] **Step 4: Run** — same command → PASS.

- [ ] **Step 5: Commit** — `git commit -am "feat(datasets): config, paths and canonical event schema"` (add new files first).

---

## Stage 1 — Canonical core

### Task 4: Non-syscall filter and entry/exit merge

**Files:**
- Create: `hids/datasets/merge.py`
- Test: `tests/datasets/test_merge.py`

**Interfaces:**
- Consumes: `cfg.non_syscall_events` (Task 3).
- Produces:
  - `filter_non_syscall(raw: pl.DataFrame, drop: frozenset[str]) -> tuple[pl.DataFrame, int]` (rows kept, rows dropped).
  - `MergeStats(merged_pairs: int, unmatched_entries: int, unmatched_exits: int)`.
  - `merge_entry_exit(raw: pl.DataFrame) -> tuple[pl.DataFrame, MergeStats]` — input needs `tid, syscall, dir ('>'|'<'), timestamp, ret` plus any passthrough columns; output has one row per call, no `dir` column, ordered by the original position of the kept row.

- [ ] **Step 1: Write failing tests** (helper `raw(rows)` builds a DataFrame from `(tid, syscall, dir, timestamp, ret)` tuples)

```python
def test_pairs_entry_and_exit():
    out, st = merge_entry_exit(raw([(1,"read",">",100,None),(1,"read","<",105,3)]))
    assert out.select("syscall","timestamp","ret").rows() == [("read",100,3)]
    assert st == MergeStats(1, 0, 0)

def test_interleaved_threads():
    out, _ = merge_entry_exit(raw([(1,"read",">",1,None),(2,"write",">",2,None),
                                   (1,"read","<",3,5),(2,"write","<",4,7)]))
    assert out.select("tid","syscall","ret").rows() == [(1,"read",5),(2,"write",7)]

def test_unmatched_entry_kept_with_null_ret():
    out, st = merge_entry_exit(raw([(1,"close",">",9,None)]))
    assert out["ret"][0] is None and st.unmatched_entries == 1

def test_unmatched_exit_kept_with_exit_timestamp():
    out, st = merge_entry_exit(raw([(1,"read","<",50,7),(1,"open",">",60,None),(1,"open","<",61,3)]))
    assert out.select("syscall","timestamp","ret").rows() == [("read",50,7),("open",60,3)]
    assert st == MergeStats(1, 0, 1)

def test_entry_then_exit_of_other_syscall_are_both_unmatched():
    out, st = merge_entry_exit(raw([(1,"read",">",1,None),(1,"write","<",2,4)]))
    assert out.height == 2 and st == MergeStats(0, 1, 1)

def test_filter_non_syscall():
    kept, dropped = filter_non_syscall(raw([(1,"switch",">",1,None),(1,"read",">",2,None)]), frozenset({"switch"}))
    assert kept["syscall"].to_list() == ["read"] and dropped == 1
```

- [ ] **Step 2: Run** — `uv run pytest tests/datasets/test_merge.py -v` → FAIL.

- [ ] **Step 3: Implement** vectorised with polars (no Python loop per event — local traces reach 10⁸ rows):

```
1. add _pos = row index
2. within each tid (sorted by _pos): nxt_dir, nxt_sys, nxt_ret = shift(-1).over("tid"); prv_dir, prv_sys = shift(1).over("tid")
3. paired_entry  = dir=='>' & nxt_dir=='<' & nxt_sys==syscall      → keep, ret := nxt_ret
4. consumed_exit = dir=='<' & prv_dir=='>' & prv_sys==syscall      → drop
5. unmatched_entry = dir=='>' & ~paired_entry ; unmatched_exit = dir=='<' & ~consumed_exit  → keep as-is
6. sort by _pos, drop helper columns and `dir`
```

- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(datasets): non-syscall filter and vectorised entry/exit merge"`

---

### Task 5: ADFA-LD loader and verifier

**Files:**
- Create: `configs/syscalls_i386.csv`, `hids/datasets/adfa.py`, `tests/fixtures/__init__.py`, `tests/fixtures/adfa.py` (`make_adfa(root: Path) -> Path`)
- Test: `tests/datasets/test_adfa.py`

**Interfaces:**
- Consumes: `conform_events`, `make_trace_id`, `TraceData`, `IngestStats` (Task 3).
- Produces:
  - `load_i386_table(path: Path | None = None) -> dict[int, str]`
  - `iter_adfa(root: Path, table: dict[int, str]) -> Iterator[TraceData]` — `root` contains `Training_Data_Master/`, `Validation_Data_Master/`, `Attack_Data_Master/<Family>_<run>/`.
  - `VerifyReport(ok: bool, counts: dict[str, int], problems: list[str])`; `verify_adfa(root: Path) -> VerifyReport` with counts keys `training, validation, attack_traces, attack_runs, attack_families`.
- Trace rows: `scenario="adfa"`, `session_id` = file stem, `native_split` = `training` / `validation` / `None` (attack), `kind`, `group` = family (attack) else `None`, `run` = int run number (attack) else `None`, timestamps `None`.
- Events: `label_source="dataset_trace"` for all ADFA rows; attack rows `label=1`, `attack_type=family`.

- [ ] **Step 1: Generate the i386 table** from the Linux source (i386 numbers are append-only, so a recent table is valid for ADFA's 2.6.38 kernel):

```bash
curl -fsSL https://raw.githubusercontent.com/torvalds/linux/v6.6/arch/x86/entry/syscalls/syscall_32.tbl \
 | awk '!/^#/ && NF>=3 {print $1","$3}' | sed '1i number,name' > configs/syscalls_i386.csv
```

- [ ] **Step 2: Write failing tests** (fixture builder `tests/fixtures/adfa.py: make_adfa(root)` writes, under `root`, `Training_Data_Master/UTD-0001.txt = "3 4 6 \n"`, `Validation_Data_Master/UVD-0001.txt = "5 6"`, `Attack_Data_Master/Adduser_1/UAD-Adduser-1-1.txt = "11 213 9999"`, `Training_Data_Master/UTD-0002.txt = "  \n"`)

```python
def test_i386_known_numbers():
    t = load_i386_table()
    assert (t[3], t[5], t[102], t[192], t[140]) == ("read", "open", "socketcall", "mmap2", "_llseek")

def test_training_trace(tmp_path):
    td = next(d for d in iter_adfa(make_adfa(tmp_path), load_i386_table()) if d.trace["session_id"] == "UTD-0001")
    assert td.events["syscall"].to_list() == ["read", "write", "close"]
    assert td.events["event_idx"].to_list() == [0, 1, 2] and td.events["timestamp"].null_count() == 3
    assert td.trace["native_split"] == "training" and td.trace["kind"] == "normal"

def test_attack_trace_labels_family_and_run(tmp_path):
    td = <the UAD trace>
    assert td.events["label"].to_list() == [1, 1, 1] and set(td.events["attack_type"]) == {"Adduser"}
    assert td.events["syscall"][2] == "unknown_9999"
    assert (td.trace["group"], td.trace["run"], td.trace["native_split"]) == ("Adduser", 1, None)

def test_empty_trace_skipped_and_counted(tmp_path):   # Review Focus 3
    td = <the UTD-0002 trace>
    assert td.events is None and td.stats.error == "empty_trace"

def test_verify_adfa(tmp_path):
    r = verify_adfa(make_adfa(tmp_path))
    assert r.ok and r.counts == {"training": 2, "validation": 1, "attack_traces": 1, "attack_runs": 1, "attack_families": 1}
    assert not verify_adfa(tmp_path / "missing").ok
```

- [ ] **Step 3: Run** — `uv run pytest tests/datasets/test_adfa.py -v` → FAIL.
- [ ] **Step 4: Implement** `hids/datasets/adfa.py`. Family/run from folder name with regex `^(.+)_(\d+)$`. Files iterated in sorted path order.
- [ ] **Step 5: Run** → PASS.
- [ ] **Step 6: Commit** — `git commit -m "feat(datasets): ADFA-LD loader, i386 table and verifier"`

---

### Task 6: LID-DS 2021 loader and verifier

**Files:**
- Create: `hids/datasets/lidds.py`, `tests/fixtures/lidds.py`
- Test: `tests/datasets/test_lidds.py`

**Interfaces:**
- Consumes: `filter_non_syscall`, `merge_entry_exit` (Task 4); Task 3 types.
- Produces:
  - `ScLine` NamedTuple `(timestamp: int, pid: int, comm: str, tid: int, syscall: str, dir: str, ret: int | None)`.
  - `parse_sc_line(line: str) -> ScLine | None` — fields by index: `0 timestamp(ns) · 1 uid · 2 pid · 3 process_name · 4 tid · 5 syscall · 6 direction · 7+ params`; `ret` = leading integer of param `res=` (e.g. `res=-2(ENOENT)` → `-2`); returns `None` for malformed lines.
  - `read_metadata(raw: str) -> dict` — `json.loads`, falling back to `ast.literal_eval`.
  - `exploit_start_ns(meta: dict) -> int | None` — min of `meta["time"]["exploit"][*]["absolute"]` when `meta["exploit"]` is true; value `< 1e12` is treated as seconds and multiplied by 1e9.
  - `iter_lidds(root: Path, drop: frozenset[str]) -> Iterator[TraceData]` — `root/<scenario>/{training,validation,test/<sub>}/*.zip`; each zip holds `<name>.sc`, `<name>.json`, `.res`, `.pcap`.
  - `verify_lidds(root: Path) -> VerifyReport` (counts per scenario: `<scenario>/training`, `/validation`, `/test_normal`, `/test_attack`).
  - `tests/fixtures/lidds.py: make_recording(dir: Path, name: str, sc_lines: list[str], meta: dict, literal: bool = False) -> Path`.
- Trace rows: `scenario` = folder name; `session_id` = zip stem; `native_split` = top folder (`training|validation|test`); `kind="attack"` iff exploit true; `group` = scenario for attacks; `exploit_start_ts`, `exploit_start_idx` (first merged `event_idx` with `timestamp ≥ exploit_start_ts`).
- Labels: normal → `0`, `dataset_recording`; attack → `timestamp ≥ exploit_start_ts` ⇒ `1` else `0`, all `exploit_time`, `attack_type = scenario` on label-1 rows.

- [ ] **Step 1: Write failing tests**

```python
L = "1631209047761484608 33 1001 apache2 1002 read > fd=9(<f>/etc/x) size=10"
def test_parse_entry_line():
    assert parse_sc_line(L) == ScLine(1631209047761484608, 1001, "apache2", 1002, "read", ">", None)

def test_parse_exit_ret_with_errno():
    assert parse_sc_line("5 0 1 a 1 open < res=-2(ENOENT) name=/x").ret == -2

def test_malformed_lines_skipped_and_counted(tmp_path):     # Review Focus 2
    rec = make_recording(tmp_path/"S1/training", "r1",
        ["1 0 1 a 1 read > fd=1", "1 0 1 a 1 read < res=1", "garbage", "2 0 1 a X read >"], {"exploit": False, "time": {}})
    td = next(iter_lidds(tmp_path, frozenset()))
    assert td.stats.malformed_lines == 2 and td.events.height == 1

def test_metadata_python_literal_parsed(tmp_path):         # Review Focus 1
    make_recording(tmp_path/"S1/training", "r1", ["1 0 1 a 1 read > fd=1"],
                   {"exploit": False, "time": {}}, literal=True)
    assert next(iter_lidds(tmp_path, frozenset())).trace["kind"] == "normal"

def test_attack_labels_by_exploit_time(tmp_path):
    lines = [f"{t} 0 1 a 1 read > fd=1" for t in (100, 200, 300)]
    make_recording(tmp_path/"S1/test/normal_and_attack", "a1", lines,
                   {"exploit": True, "time": {"exploit": [{"absolute": 200, "name": "x", "source": "y"}]}})
    td = next(iter_lidds(tmp_path, frozenset()))
    assert td.events["label"].to_list() == [0, 1, 1]
    assert set(td.events["label_source"]) == {"exploit_time"}
    assert (td.trace["exploit_start_ts"], td.trace["exploit_start_idx"], td.trace["native_split"]) == (200, 1, "test")

def test_exploit_seconds_normalised():
    assert exploit_start_ns({"exploit": True, "time": {"exploit": [{"absolute": 1.5}]}}) == 1_500_000_000

def test_merge_and_non_syscall_drop(tmp_path):
    make_recording(tmp_path/"S1/validation", "r1",
        ["1 0 1 a 1 read > fd=1", "2 0 1 a 1 switch > next=2", "3 0 1 a 1 read < res=4"], {"exploit": False, "time": {}})
    td = next(iter_lidds(tmp_path, frozenset({"switch"})))
    assert td.events.select("syscall", "ret").rows() == [("read", 4)]
    assert (td.stats.non_syscall_dropped, td.stats.merged_pairs) == (1, 1)

def test_verify_lidds(tmp_path): ...   # one zip in each of training/validation/test/normal/test/normal_and_attack → ok, counts == 1 each
```

- [ ] **Step 2: Run** — `uv run pytest tests/datasets/test_lidds.py -v` → FAIL.
- [ ] **Step 3: Implement** — read zips with `zipfile` without extracting; parse lines with `str.split(maxsplit=7)`; build the raw frame, then `filter_non_syscall` → `merge_entry_exit` → assign `event_idx` → labels → `conform_events`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Validate against one real recording** once the dataset is downloaded (Task 16 Step 1): `uv run python -c "from hids.datasets.lidds import *; ..."` printing the first 5 parsed rows of one real `.sc` and its `exploit_start_ns`. Expected: integer ns timestamps, names in column 5, plausible exploit time inside the recording's time range. If the field order differs, fix `parse_sc_line` and its test first, then update SPEC §3.2 footnote.
- [ ] **Step 6: Commit** — `git commit -m "feat(datasets): LID-DS 2021 loader with exploit-time labels"`

---

### Task 7: Local (sysdig) loader

**Files:**
- Create: `hids/datasets/local.py`
- Test: `tests/datasets/test_local.py`

**Interfaces:**
- Consumes: Task 3 types, Task 4 merge.
- Produces:
  - `SYSDIG_FORMAT = "%evt.rawtime\t%proc.pid\t%thread.tid\t%proc.ppid\t%proc.name\t%proc.exepath\t%evt.type\t%evt.dir\t%evt.rawres"` (tab-separated: names and paths may contain spaces).
  - `parse_sysdig_line(line: str) -> dict | None` — 9 tab fields → `timestamp, pid, tid, ppid, comm, exe, syscall, dir, ret`; `<NA>` or empty → `None`; else `None` (malformed).
  - `scap_to_text(path: Path, image: str) -> Iterator[str]` — `podman run --rm -v <dir>:/in:ro,Z <image> sysdig -r /in/<file> -p <SYSDIG_FORMAT>`, streaming stdout.
  - `iter_local(root: Path, drop: frozenset[str], to_text: Callable[[Path], Iterable[str]]) -> Iterator[TraceData]` — one trace per `session_NNN/`; capture files `capture-*.scap*` read in sorted order; sessions whose `manifest.json` is missing or `validation.status != "valid"` yield `TraceData(events=None, …, stats.error="invalid_session")`.
- Trace rows: `scenario="local"`, `session_id` = folder name, `native_split=None`, `kind="normal"`, `start_ts` = first event timestamp, `duration_s` = manifest `end_time − start_time` seconds. Events `label=0`, `label_source="assumed_normal_local"`.

- [ ] **Step 1: Write failing tests** (`write_session(tmp_path, "session_001", status="valid")` writes a manifest with `start_time`/`end_time` 30 min apart and an empty `capture-000.scap`; `fake_to_text` returns fixture lines)

```python
def test_parse_line():
    d = parse_sysdig_line("1700000000000000000\t10\t11\t1\tbash\t/usr/bin/bash\tread\t<\t5")
    assert d == {"timestamp": 1700000000000000000, "pid": 10, "tid": 11, "ppid": 1, "comm": "bash",
                 "exe": "/usr/bin/bash", "syscall": "read", "dir": "<", "ret": 5}

def test_na_fields_become_null():                         # Review Focus 4
    d = parse_sysdig_line("1\t2\t2\t<NA>\tkworker/0:1\t<NA>\tread\t>\t<NA>")
    assert d["ppid"] is None and d["exe"] is None and d["ret"] is None

def test_malformed_line_is_none():
    assert parse_sysdig_line("1\t2\tread") is None

def test_valid_session_ingested(tmp_path):
    write_session(tmp_path, "session_001", status="valid")
    td = next(iter_local(tmp_path, frozenset(), fake_to_text([
        "100\t1\t1\t0\tbash\t/usr/bin/bash\tread\t>\t", "105\t1\t1\t0\tbash\t/usr/bin/bash\tread\t<\t3"])))
    assert td.events.select("syscall", "ret", "label_source").rows() == [("read", 3, "assumed_normal_local")]
    assert td.trace["duration_s"] == 1800.0 and td.trace["start_ts"] == 100

@pytest.mark.parametrize("status", ["invalid", None])     # None = no manifest
def test_invalid_or_missing_manifest_skipped(tmp_path, status):
    write_session(tmp_path, "session_002", status=status)
    td = next(iter_local(tmp_path, frozenset(), fake_to_text([])))
    assert td.events is None and td.stats.error == "invalid_session"
```

- [ ] **Step 2: Run** — `uv run pytest tests/datasets/test_local.py -v` → FAIL.
- [ ] **Step 3: Implement** `hids/datasets/local.py`. `scap_to_text` is covered by Plan 3's integration test (needs a real capture); here it only needs to build the command list — add `test_scap_to_text_command` asserting the `podman run … sysdig -r /in/capture-000.scap -p <SYSDIG_FORMAT>` argv via a monkeypatched `subprocess.Popen`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(datasets): local sysdig loader with manifest gate"`

---

### Task 8: Ingest orchestration

**Files:**
- Create: `hids/datasets/ingest.py`
- Test: `tests/datasets/test_ingest.py`

**Interfaces:**
- Consumes: `iter_adfa`, `iter_lidds`, `iter_local`, `write_trace_events`, `SOURCE_META`.
- Produces:
  - `IngestSummary(source: str, traces_ok: int, traces_failed: int, events: int)`
  - `class IngestFailed(Exception)`
  - `ingest_source(source: Literal["adfa","lidds","local"], paths: Paths, cfg: Config, to_text: Callable | None = None) -> IngestSummary` — raw root = `paths.raw/<source>`; writes events per trace, **replaces** that source's rows in `traces.parquet` and `ingest_stats.parquet`, writes `sources.parquet` from `SOURCE_META`; raises `IngestFailed` when `failed / total > cfg.max_failed_trace_ratio` (`invalid_session` and `empty_trace` count as skipped, not failed).

- [ ] **Step 1: Write failing tests** (reuse `tests/fixtures/adfa.py: make_adfa`)

```python
def test_ingest_writes_all_tables(tmp_path):
    p = Paths(tmp_path); make_adfa(p.raw / "adfa")
    s = ingest_source("adfa", p, load_config())
    assert (s.traces_ok, s.traces_failed) == (3, 0)
    assert pl.read_parquet(p.traces_file).height == 3
    assert pl.read_parquet(p.ingest_stats_file).filter(pl.col("error") == "empty_trace").height == 1
    assert pl.read_parquet(p.sources_file).height == 3

def test_reingest_replaces_only_that_source(tmp_path): ...  # ingest adfa twice + lidds once → adfa rows not duplicated, lidds rows kept

def test_failure_ratio_raises(tmp_path, monkeypatch):
    # monkeypatch iter_adfa to yield 98 ok + 2 TraceData(events=None, stats.error="parse_error: x")
    with pytest.raises(IngestFailed): ingest_source("adfa", p, load_config())
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(datasets): ingest orchestration with failure-ratio gate"`

---

### Task 9: Splitter

**Files:**
- Create: `hids/bench/__init__.py`, `hids/bench/splits.py`
- Test: `tests/bench/test_splits.py`

**Interfaces:**
- Consumes: traces table (Task 8 schema), `Config`.
- Produces:
  - `allocate(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]` — `train = max(1, round(r0·n))`, `val = max(1, round(r1·n))`, `test = n − train − val`; if `test < 1`, decrement `train`; `n < 3` ⇒ `ValueError`.
  - `class InsufficientSessions(ValueError)`
  - `split_lidds(t, cfg) / split_adfa(t, cfg) / split_local(t, cfg) -> pl.DataFrame[trace_id, split, role]` with `split ∈ {train,val,test}`, `role ∈ {normal, attack, control}`; shuffling uses `numpy.random.default_rng(cfg.seed)` over `trace_id`-sorted input.
  - `assign_splits(traces: pl.DataFrame, experiment: Literal["E1","E2","E3"], cfg) -> pl.DataFrame[trace_id, split, role, dataset]` — E1: LID-DS rows with role `normal|attack`, `dataset = "lidds/<scenario>"`; E2: ADFA, `dataset="adfa"`; E3: local (normal) + LID-DS all roles incl. `control`, `dataset="e3"`.
  - `save_splits(paths, experiment, df) -> Path` (`processed/splits/<E>.parquet`), `load_splits(paths, experiment) -> pl.DataFrame`.
- Rules (SPEC §6): LID-DS normal native `training→train, validation→val, test→test`, then within each (scenario, split) the first `floor(n·(1−lidds_control_ratio))` shuffled traces are `normal`, the rest `control`; LID-DS attacks per scenario `allocate(n, attack_split)`. ADFA: training→train; validation shuffled 50/50 → val/test; attacks per family allocate **runs** (all traces of a run share a split). Local: sorted by `start_ts`, `allocate(n, local_split)`; `n < min_local_sessions` ⇒ `InsufficientSessions`.

- [ ] **Step 1: Write failing tests** (`traces_fixture(...)` builds trace rows directly)

```python
@pytest.mark.parametrize("n,r,exp", [(10,(.4,.2,.4),(4,2,4)), (3,(.4,.2,.4),(1,1,1)),
                                     (7,(.4,.2,.4),(3,1,3)), (5,(.6,.2,.2),(3,1,1)), (10,(.6,.2,.2),(6,2,2))])
def test_allocate(n, r, exp): assert allocate(n, r) == exp

def test_allocate_too_small():
    with pytest.raises(ValueError): allocate(2, (.4, .2, .4))

def test_no_trace_in_two_splits(): ...       # every split_* output: trace_id unique
def test_deterministic_and_seed_sensitive(): ...  # same cfg → equal frames; seed 43 → different
def test_local_time_ordered():                # 5 sessions → 3 earliest train, 4th val, 5th test
def test_local_needs_five_sessions():
    with pytest.raises(InsufficientSessions): split_local(<4 sessions>, load_config())
def test_adfa_runs_grouped_and_allocated():   # family with 10 runs × 2 traces → runs 4/2/4, both traces of a run same split
def test_lidds_attacks_allocated_per_scenario():  # 10 attacks in S1 → 4/2/4 ; 3 in S2 → 1/1/1
def test_lidds_control_pool_half_per_split(): # 4 training normals → 2 normal + 2 control in train
def test_e1_excludes_control_e3_includes():
    assert "control" not in assign_splits(t, "E1", cfg)["role"].to_list()
    assert "control" in assign_splits(t, "E3", cfg)["role"].to_list()
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(bench): group-level splitter with persisted assignments"`

---

### Task 10: Sequence store and windower

**Files:**
- Create: `hids/features/__init__.py`, `hids/features/store.py`, `hids/features/windows.py`
- Test: `tests/features/test_store.py`, `tests/features/test_windows.py`

**Interfaces:**
- Consumes: `read_events` (Task 3), split frame (Task 9), traces table.
- Produces:
  - `Seq` dataclass: `event_idx: np.ndarray[int64]`, `codes: np.ndarray[int32]`, `labels: np.ndarray[int8]`, `ts: np.ndarray[int64] | None`.
  - `SequenceStore` dataclass: `codebook: list[str]` (identity encoding of every name seen; carries no learned statistics — learned vocabularies live in Task 11), `seqs: dict[tuple[str, int], Seq]` keyed `(trace_id, tid)` with null tid → `-1`, `trace_meta: dict[str, dict]` (`source, scenario, session_id, attack_type, label_source` per trace).
  - `build_store(events: pl.LazyFrame, trace_ids: Collection[str]) -> SequenceStore`
  - `window_positions(n: int, w: int, min_partial: int) -> list[tuple[int, int, bool]]` — `(start, end_exclusive, is_partial)`.
  - `make_windows(store, splits: pl.DataFrame, w: int, cfg) -> pl.DataFrame` — columns SPEC §7.1 plus `dataset, start_pos, end_pos`; `window_id = f"{trace_id}|{tid}|{start_pos}|{w}"`; `label = labels[s:e].max()`; `attack_type` set only when `label == 1`.
  - `cap_windows(windows: pl.DataFrame, max_per_session: int, seed: int) -> pl.DataFrame` — only `source == "local"`, per `(session_id, split)`.
  - `window_codes(store, windows: pl.DataFrame) -> list[np.ndarray]` — array views `codes[start_pos:end_pos]`.
  - `save_windows(paths, experiment, w, df) -> Path` (`processed/windows/<E>/w=<w>.parquet`), `load_windows(paths, experiment, w)`.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("n,w,exp", [
    (1000, 500, [(0,500,False),(250,750,False),(500,1000,False)]),
    (1100, 500, [(0,500,False),(250,750,False),(500,1000,False)]),          # tail 100 < 125 → dropped
    (1200, 500, [(0,500,False),(250,750,False),(500,1000,False),(700,1200,False)]),  # tail aligned to end
    (130, 500, [(0,130,True)]), (120, 500, []), (30, 100, [(0,30,True)]), (9, 100, [])])
def test_window_positions(n, w, exp): assert window_positions(n, w, 10) == exp

def test_store_groups_by_thread_and_null_tid():
    s = build_store(<events: trace A tids 1,2 ; adfa trace B tid null>.lazy(), {"A", "B"})
    assert set(s.seqs) == {("A",1), ("A",2), ("B",-1)}
    assert [s.codebook[c] for c in s.seqs[("A",1)].codes] == <A tid1 syscalls in event_idx order>

def test_window_label_is_max_and_attack_type_only_on_positive(): ...
def test_windows_inherit_trace_split_and_never_mix(): ...   # every window's split == its trace's split
def test_window_ids_deterministic(): ...
def test_cap_only_local_per_session_split():
    out = cap_windows(<local s1 train 10 windows, lidds 10 windows>, 4, 42)
    assert out.filter(pl.col("source")=="local").height == 4 and out.filter(pl.col("source")=="lidds").height == 10
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(features): sequence store and split-respecting windower"`

---

## Stage 2 — Features, models, evaluation (thin)

### Task 11: Feature sets F1 and F4

**Files:**
- Create: `hids/features/tabular.py`, `hids/features/sequence.py`, `hids/features/build.py`
- Test: `tests/features/test_feature_sets.py`

**Interfaces:**
- Consumes: `window_codes` output (`list[np.ndarray[int32]]`).
- Produces:
  - `FreqVectorizer` (sklearn `BaseEstimator, TransformerMixin`): `fit(X: list[np.ndarray]) -> self` sets `vocab_: np.ndarray` (sorted codes seen in X); `transform(X) -> np.ndarray[float32]` shape `(n, len(vocab_)+1)`, last column = UNK; each row divided by window length.
  - `SequenceEncoder(window_size: int)`: `fit(X)` sets `index_: dict[int, int]` (codes → 2..); `transform(X) -> np.ndarray[int32]` `(n, window_size)`, `0 = PAD` (right-padded), `1 = UNK`.
  - `FEATURE_SETS: dict[str, Callable[[int], TransformerMixin]] = {"F1": lambda w: FreqVectorizer(), "F4": lambda w: SequenceEncoder(w)}`
  - `build_features(fs: str, w: int, X_train, X_val, X_test) -> tuple[Xtr, Xva, Xte, fitted]` — fits on `X_train` only.

- [ ] **Step 1: Write failing tests**

```python
A = [np.array([1,1,2], np.int32), np.array([2,3], np.int32)]
def test_f1_relative_frequency_and_unk():
    v = FreqVectorizer().fit(A)
    assert v.vocab_.tolist() == [1, 2, 3]
    np.testing.assert_allclose(v.transform([np.array([1,9], np.int32)]), [[0.5, 0, 0, 0.5]])
    np.testing.assert_allclose(v.transform(A).sum(axis=1), 1.0)

def test_f4_pad_and_unk():
    e = SequenceEncoder(4).fit(A)
    out = e.transform([np.array([2,9], np.int32)])
    assert out.dtype == np.int32 and out[0,1] == 1 and out[0,2:].tolist() == [0, 0] and out[0,0] >= 2

@pytest.mark.parametrize("fs", ["F1", "F4"])
def test_train_only_fitting(fs):                  # acceptance 5
    val1, val2 = [np.array([1,2], np.int32)], [np.array([7,8,9], np.int32)]
    a = build_features(fs, 4, A, val1, val1); b = build_features(fs, 4, A, val2, val2)
    np.testing.assert_array_equal(a[0], b[0])     # train matrix unchanged
    assert a[1].shape[1] == b[1].shape[1]          # no new columns from val/test
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(features): F1 frequency and F4 sequence encoders, train-only fit"`

---

### Task 12: Model spec, adapters, STIDE, 5-model registry, thresholds and metrics

**Files:**
- Create: `hids/models/__init__.py`, `hids/models/spec.py`, `hids/models/adapters.py`, `hids/models/sequence_baselines.py`, `hids/models/registry.py`, `hids/bench/thresholds.py`, `hids/bench/metrics.py`
- Test: `tests/models/test_registry.py`, `tests/models/test_stide.py`, `tests/bench/test_metrics.py`

**Interfaces:**
- Produces:
  - `Detector` Protocol: `fit(X, y: np.ndarray | None = None) -> Detector`; `score(X) -> np.ndarray[float64]` (higher = more anomalous).
  - `ModelSpec` frozen dataclass — fields exactly SPEC §8.1: `name, family, paradigm, modality, inputs: frozenset[str], dense_only, needs_scaling, needs_pca, supports_class_weight, device, cost, train_cap: int | None, factory: Callable[[int], object]`.
  - `make_detector(spec: ModelSpec, seed: int) -> tuple[Detector, str]` — returns detector and `preprocessing` string (`"standard_scaler"` when `needs_scaling`, `"pca50"` appended when `needs_pca`, else `"none"`); wraps sklearn estimators in `SklearnSupervised` (score = `predict_proba[:,1]`, else `decision_function`) and PyOD in `PyODDetector` (score = `decision_function`).
  - `Stide(k: int)` — `fit(X int32[n,w])` stores the set of k-grams containing no PAD (0); `score` = fraction of the window's PAD-free k-grams absent from the set (0.0 if the window has none).
  - `get_registry(cfg: Config) -> dict[str, ModelSpec]` and module-level `REGISTRY = get_registry(load_config())`, with exactly: `sk_logreg_l2` (LogisticRegression `max_iter=1000`, `class_weight="balanced"`; scaling; inputs `{F1,F2,F3,F5}`), `sk_random_forest` (n_estimators 100, balanced, `n_jobs=1`; inputs `{F1,F2,F3,F5}`), `pyod_iforest` (IForest; `{F1,F5}`), `pyod_ecod` (ECOD; `{F1,F5}`), `seq_stide` (`Stide(cfg.stide_k)`; unsupervised; sequence; `{F4}`). Supervised specs use `class_weight="balanced"` (`supports_class_weight=True`); `random_state=seed` wherever the estimator accepts it.
  - `threshold_fpr(normal_val_scores: np.ndarray, q: float) -> float` — `np.quantile(scores, q)`.
  - `threshold_f1(scores, labels) -> float | None` — `None` if no positive label; else the threshold from `precision_recall_curve` maximising F1.
  - `evaluate_scores(scores, labels, thr: float | None) -> dict` — keys `pr_auc, roc_auc` (`None` if labels single-class), and if `thr` is not `None`: `tpr, fpr, precision, f1` (`None` when undefined); `degenerate` = `np.ptp(scores) == 0`.

- [ ] **Step 1: Write failing tests**

```python
def test_registry_plan1_models():
    assert set(REGISTRY) == {"sk_logreg_l2", "sk_random_forest", "pyod_iforest", "pyod_ecod", "seq_stide"}

@pytest.mark.parametrize("name", list(REGISTRY))
def test_contract_fit_score_finite(name):          # grows to 82 in Plan 2
    spec = REGISTRY[name]; rng = np.random.default_rng(0)
    X = rng.integers(2, 12, (60, 20)).astype(np.int32) if spec.modality == "sequence" else rng.random((60, 8))
    y = np.r_[np.zeros(50), np.ones(10)]
    det, _ = make_detector(spec, 42)
    det.fit(X, y if spec.paradigm == "supervised" else None)
    s = det.score(X); assert s.shape == (60,) and np.isfinite(s).all()

def test_stide_fraction():
    st = Stide(2).fit(np.array([[1,2,3,4]], np.int32))
    assert st.score(np.array([[1,2,4,4]], np.int32)).tolist() == [pytest.approx(2/3)]
    assert st.score(np.array([[1,2,3,0]], np.int32)).tolist() == [0.0]   # PAD k-grams ignored

def test_threshold_fpr():
    assert threshold_fpr(np.arange(100.0), 0.99) == pytest.approx(98.01)

def test_threshold_f1():
    assert threshold_f1(np.array([.1,.4,.35,.8]), np.array([0,0,1,1])) == pytest.approx(0.35)
    assert threshold_f1(np.array([.1,.2]), np.array([0,0])) is None

def test_metrics_match_sklearn():
    rng = np.random.default_rng(1); s = rng.random(200); y = (rng.random(200) < .2).astype(int)
    m = evaluate_scores(s, y, 0.5)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, s)) and m["roc_auc"] == pytest.approx(roc_auc_score(y, s))
    assert m["tpr"] == pytest.approx(((s >= .5) & (y == 1)).sum() / y.sum())

def test_single_class_metrics_are_none():          # Review Focus 5
    m = evaluate_scores(np.array([.1, .2]), np.array([0, 0]), 0.15)
    assert m["pr_auc"] is None and m["roc_auc"] is None and m["tpr"] is None and m["fpr"] == 0.5
```

- [ ] **Step 2: Run** — `uv run pytest tests/models tests/bench/test_metrics.py -v` → FAIL.
- [ ] **Step 3: Implement** the seven modules per Interfaces.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(models): ModelSpec, adapters, STIDE, 5-model registry, thresholds and metrics"`

---

### Task 13: Provenance and sequential runner

**Files:**
- Create: `hids/bench/provenance.py`, `hids/bench/runner.py`
- Test: `tests/bench/test_provenance.py`, `tests/bench/test_runner.py`

**Interfaces:**
- Consumes: Tasks 9–12.
- Produces:
  - `code_version(repo: Path) -> tuple[str, bool]` — `git rev-parse HEAD`; if `git status --porcelain` is non-empty: `f"{head}+{sha256(git diff HEAD)[:12]}"`, `True`.
  - `data_fingerprint(files: Sequence[Path]) -> str` — sha256 over file bytes in sorted path order.
  - `run_id(spec: RunSpec, code_version: str, fingerprint: str) -> str` — sha256 hex (first 16) of the JSON of identity fields + both strings.
  - `lib_versions() -> dict[str, str]`.
  - `RunSpec` frozen dataclass: `experiment, dataset, model, feature_set, window_size, seed, paradigm, modality`.
  - `RunContext` dataclass: `paths, cfg, store: SequenceStore, windows: dict[int, pl.DataFrame], registry, code_version, is_dirty, fingerprint`.
  - `plan_runs(experiment, datasets: list[str], registry, feature_sets: list[str], window_sizes: list[int], seed) -> list[RunSpec]` — keeps combos with `fs in spec.inputs`.
  - `execute_run(spec: RunSpec, ctx: RunContext) -> tuple[dict, pl.DataFrame | None]` — result row + scores frame (`window_id, score`); train rows: supervised = split `train`, roles `normal|attack`, window labels as y; unsupervised = split `train`, role `normal`; val/test = roles `normal|attack`; `skipped_insufficient_data` for supervised when the dataset has < 3 attack traces or no label-1 training windows; any exception ⇒ `status="failed"`, `error = f"{type}: {msg}\n" + last 20 traceback lines`.
  - Result row keys (Plan 1 subset of SPEC §10.4): `run_id, experiment, dataset, scenario, modality, paradigm, family, model, feature_set, window_size, seed, status, error, degenerate_scores, attempt, preprocessing, class_weight_used, n_train_samples, n_features, train_time_s, infer_time_per_window_ms, pr_auc, roc_auc, thr_fpr, thr_f1, tpr_at_fpr, fpr_val_at_fpr, fpr_test_at_fpr, precision_at_fpr, f1_at_fpr, tpr_at_f1, fpr_val_at_f1, fpr_test_at_f1, precision_at_f1, f1_at_f1, code_version, is_dirty, data_fingerprint, lib_versions, started_at, finished_at`.
  - `atomic_write_parquet(df: pl.DataFrame, path: Path) -> None` (write `path.with_suffix(".parquet.tmp")`, then `os.replace`).
  - `run_batch(runs: list[RunSpec], ctx, execute=execute_run) -> BatchSummary(executed: int, skipped_existing: int, failed: int)` — deletes `results/**/*.tmp` first; skips run ids whose `results/runs/<id>.parquet` exists; writes `results/runs/<id>.parquet` and `results/scores/<id>.parquet`.
  - `compact_results(paths) -> pl.DataFrame` (also writes `results/runs.parquet`).

- [ ] **Step 1: Write failing tests**

```python
def test_run_id_changes_with_code_and_data():
    s = RunSpec("E2","adfa","seq_stide","F4",100,42,"unsupervised","sequence")
    assert len({run_id(s,"a","x"), run_id(s,"b","x"), run_id(s,"a","y")}) == 3

def test_code_version_dirty_suffix(tmp_path):   # git init, commit a file → clean; modify → "+<12 hex>", True
def test_plan_filters_by_inputs():
    runs = plan_runs("E2", ["adfa"], REGISTRY, ["F1","F4"], [100], 42)
    assert {(r.model, r.feature_set) for r in runs} == {("sk_logreg_l2","F1"),("sk_random_forest","F1"),
        ("pyod_iforest","F1"),("pyod_ecod","F1"),("seq_stide","F4")}

def test_execute_run_ok(tiny_ctx):              # tiny_ctx: synthetic store + windows, attacks use distinct codes
    row, scores = execute_run(RunSpec("E2","adfa","sk_logreg_l2","F1",100,42,"supervised","tabular"), tiny_ctx)
    assert row["status"] == "ok" and row["pr_auc"] > 0.9 and scores.height == <n val+test windows>

def test_unsupervised_trains_on_normal_only(tiny_ctx, monkeypatch):   # spy detector records fit X rows → all from role normal, label 0
def test_supervised_skipped_without_attacks(tiny_ctx_no_attacks):
    assert execute_run(<logreg spec>, tiny_ctx_no_attacks)[0]["status"] == "skipped_insufficient_data"
def test_execute_run_single_class_test_is_ok(tiny_ctx_val_attacks_only):   # Review Focus 5
    row, _ = execute_run(<stide spec>, tiny_ctx_val_attacks_only)
    assert row["status"] == "ok" and row["pr_auc"] is None
def test_exception_becomes_failed_and_batch_continues(tiny_ctx):
    def boom(spec, ctx):
        if spec.model == "pyod_ecod": raise RuntimeError("x")
        return execute_run(spec, ctx)
    s = run_batch(<5 runs>, tiny_ctx, execute=boom)
    assert s.failed == 1 and compact_results(tiny_ctx.paths).filter(pl.col("status")=="failed")["error"][0].startswith("RuntimeError: x")
def test_resume_skips_finished(tiny_ctx):       # second run_batch → executed == 0, skipped_existing == 5
def test_orphan_tmp_removed(tiny_ctx):          # create results/runs/zz.parquet.tmp → gone after run_batch
```

Put the `tiny_ctx*` fixtures in `tests/bench/conftest.py`, built in memory (a `SequenceStore` with ~40 normal and ~20 attack sequences of 120 codes, attacks using codes absent from normals; splits and windows via Tasks 9–10 functions; `Paths(tmp_path)`; `code_version="test"`) — no raw files needed.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(bench): provenance, run ids and resumable sequential runner"`

---

### Task 14: Leaderboards and CLI

**Files:**
- Create: `hids/report/__init__.py`, `hids/report/leaderboard.py`, `hids/cli.py`
- Test: `tests/report/test_leaderboard.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `write_leaderboards(runs: pl.DataFrame, out_dir: Path) -> list[Path]` — `status=="ok"` rows grouped by `(experiment, dataset, modality, window_size, feature_set)`, sorted by `pr_auc` desc (nulls last), file `"{experiment}__{dataset.replace('/','_')}__{modality}__w{window_size}__{feature_set}.csv"`; plus `status_summary.csv` (counts by experiment × status).
  - `main(argv: list[str] | None = None) -> int` with `--root PATH` (default cwd) and subcommands:
    - `data verify` → prints `verify_adfa` / `verify_lidds` reports; exit 1 if any not ok.
    - `ingest {adfa,lidds,local}`
    - `split --experiment {E1,E2,E3}`
    - `window --experiment … [--window-sizes 100,250]` (applies `cap_windows` then `save_windows`)
    - `bench plan|run|status --experiment … [--models a,b] [--feature-sets F1,F4] [--window-sizes …] [--allow-dirty]` — `run` exits **2** with message `working tree is dirty; commit or pass --allow-dirty` when dirty without the flag.
    - `report` → `compact_results` + `write_leaderboards` into `reports/leaderboards/`.

- [ ] **Step 1: Write failing tests**

```python
def test_leaderboard_files_sorted_and_ok_only(tmp_path):
    runs = pl.DataFrame(<3 ok rows E2/adfa/tabular/w100/F1 pr_auc .5,.9,None + 1 failed row>)
    files = write_leaderboards(runs, tmp_path)
    lb = pl.read_csv(tmp_path / "E2__adfa__tabular__w100__F1.csv")
    assert lb["pr_auc"].to_list()[:2] == [.9, .5] and lb.height == 3
    assert (tmp_path / "status_summary.csv").exists()

def test_dataset_slash_in_filename(tmp_path): ...  # "lidds/S1" → "E1__lidds_S1__..."

def test_bench_run_refuses_dirty(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("hids.cli.code_version", lambda repo: ("abc+def", True))
    assert main(["--root", str(tmp_path), "bench", "run", "--experiment", "E2"]) == 2
    assert "--allow-dirty" in capsys.readouterr().err
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; also `uv run hids --help` prints the subcommands.
- [ ] **Step 5: Commit** — `git commit -m "feat(cli): leaderboards and hids command-line interface"`

---

## Stage 3 — Milestones

### Task 15: End-to-end synthetic smoke test (M1)

**Files:**
- Create: `tests/fixtures/synthetic.py`, `tests/e2e/test_smoke.py`

**Interfaces:**
- Produces: `make_synthetic_raw(raw_root: Path, seed: int = 0) -> None` writing:
  - ADFA: 6 training + 6 validation traces of 300 calls cycling over `[3,4,5,6,91,45]`; attacks: 2 families × 3 runs × 1 trace of 300 calls where every 5th call is `11` (execve) or `213` (setuid32).
  - LID-DS scenario `SYN-1`: training 4, validation 2, test/normal 4 normal recordings; test/normal_and_attack 3 recordings with exploit at the midpoint after which calls alternate `execve`/`setuid`; each 300 merged calls on 2 threads, ns timestamps.
  - Local: 5 sessions `session_001..005` with valid manifests on consecutive days; `fake_scap_text(session)` returns 300 normal sysdig lines per session (monkeypatched into `hids.datasets.local.scap_to_text`).

- [ ] **Step 1: Write the failing smoke test**

```python
@pytest.mark.e2e
def test_smoke_end_to_end(tmp_path, monkeypatch):
    start = time.monotonic()
    make_synthetic_raw(tmp_path / "data/raw"); monkeypatch.setattr("hids.datasets.local.scap_to_text", fake_scap_text)
    r = ["--root", str(tmp_path)]
    for src in ("adfa", "lidds", "local"): assert main(r + ["ingest", src]) == 0
    for e in ("E1", "E2", "E3"):
        assert main(r + ["split", "--experiment", e]) == 0
        assert main(r + ["window", "--experiment", e, "--window-sizes", "100"]) == 0
        assert main(r + ["bench", "run", "--experiment", e, "--window-sizes", "100", "--allow-dirty"]) == 0
    assert main(r + ["report"]) == 0
    runs = pl.read_parquet(tmp_path / "results/runs.parquet")
    assert set(runs["status"]) <= {"ok", "skipped_insufficient_data"}
    assert set(runs["model"]) == set(REGISTRY)
    lr = runs.filter((pl.col("experiment")=="E2") & (pl.col("model")=="sk_logreg_l2"))
    assert lr["pr_auc"][0] >= 0.9                      # labels flow end to end
    assert any((tmp_path / "reports/leaderboards").glob("E3__e3__*"))
    assert time.monotonic() - start < 120

@pytest.mark.e2e
def test_smoke_reproducible(tmp_path, monkeypatch):
    # run the same pipeline into two roots; compare runs.parquet minus
    # {run_id?, train_time_s, infer_time_per_window_ms, started_at, finished_at} → identical (CPU-only models)
```

- [ ] **Step 2: Run** — `uv run pytest -m e2e -v` → FAIL until fixtures exist, then iterate on any integration bug **with a unit test in the owning task's test file first**.
- [ ] **Step 3: Run the full suite** — `uv run pytest -v` → all PASS (GPU test passes on this machine).
- [ ] **Step 4: Commit** — `git commit -m "test(e2e): synthetic walking-skeleton smoke test (M1)"`

---

### Task 16: Real datasets — acquisition gate and first real run (M1b)

**Files:**
- Modify: `docs/SPEC.md` §3.2 (footnote resolved), `docs/PRD.md` §10 (assumption confirmed)
- Create: `docs/runs/2026-MM-DD-m1b.md` (short log of counts and first leaderboard)

- [ ] **Step 1: Confirm downloads are in place** (started under Human-Gated Actions) — ADFA-LD from UNSW / Harvard Dataverse into `data/raw/adfa/` (the three `*_Data_Master` folders directly inside); LID-DS 2021 via the link in the LID-DS GitHub README into `data/raw/lidds/<scenario>/…`. Confirm both licenses allow research use; note them in PRD §10.
- [ ] **Step 2: Verify** — `uv run hids data verify` → exit 0. Expected ADFA ≈ 833 training, ≈ 4,372 validation, ≈ 746 attack traces in 60 runs / 6 families; LID-DS per-scenario counts printed.
- [ ] **Step 3: Validate the LID-DS parser on real data** (Task 6 Step 5).
- [ ] **Step 4: Ingest** — `uv run hids ingest adfa && uv run hids ingest lidds` → exit 0. Check: `unknown_*` syscalls < 0.1% of ADFA events; zero numeric syscall names; `traces_failed / total ≤ 1%`.
- [ ] **Step 5: First real run — 5-model subset only** (full 82-model E1/E2 grids are Plan 2 / M2) — `uv run hids split --experiment E2 && uv run hids window --experiment E2 --window-sizes 100,500 && uv run hids bench run --experiment E2 --window-sizes 100,500 && uv run hids report`. Expected: 10 runs, all `ok`; leaderboards in `reports/leaderboards/E2__adfa__*`. Record counts, PR-AUCs and wall-clock in `docs/runs/…-m1b.md`.
- [ ] **Step 6: Commit** — `git commit -m "docs: record M1b real-data ingest and first E2 run"`

---

## Later plans (written after this plan lands)

| Plan | Scope (SPEC refs) | Milestone |
|---|---|---|
| **Plan 2 — Full benchmark** | F2/F3/F5 (§7.2) incl. sparse handling and `skipped_memory`; all 82 models (§8.2–8.3) incl. deep nets, PyOD deep, Markov/HMM/t-STIDE/DeepLog/Transformer; registry contract at 82 = 70 + 12; training caps; runner hardening (§12.2–12.4: process-per-run, single-thread env, watchdog, GPU queue, timeouts, `bench status`); **feature cache + file lock keyed by `code_version` + split-file hash + window-file hash + window size + feature set + paradigm + cap-sample hash (ADR-0014, §12.3) — its own task with a test that a code-version or window-file change forces a refit**; full metrics (§10.2 per-recording, TTD, §10.3 bootstrap + ties); E1, E2 full grids | **M2** |
| **Plan 3 — Local machine, leakage, report** | `record.sh`, `validate_session.py`, manifest (§4.2–4.4); `scap_to_text` integration; ≥ 5 sessions; E3, E3-ctrl, E4 + alias map (§9.1); L1–L4 (§9.2) with planted-leak and shuffled-label self-tests; false alarms/hour; HTML report and rank matrix (§11) | **M3, M4** |
