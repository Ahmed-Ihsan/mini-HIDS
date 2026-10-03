# HLD — miniHids Phase 1: Syscall Benchmark

| | |
|---|---|
| Version | 0.2 (draft) |
| Date | 2026-10-03 |
| Related | [PRD.md](PRD.md) · [ADR.md](ADR.md) · [SPEC.md](SPEC.md) |
| Pending | — (runner details in SPEC §12) |

---

## 1. Purpose and scope

This document describes the high-level structure of the Phase 1 system: how syscall data flows from the local
workstation and public datasets to leaderboards, which components exist, and what each one owns. Exact schemas,
algorithms and parameters are in [SPEC.md](SPEC.md).

## 2. System context

```mermaid
flowchart LR
    U[Author] -->|runs record.sh with sudo| COL[Collector<br/>sysdig modern_bpf<br/>in Podman]
    K[(Linux kernel<br/>Fedora, 7.2)] -->|eBPF events| COL
    COL --> RAW[(data/raw/local)]
    PUB1[LID-DS 2021] -->|download| RAWP[(data/raw/lidds)]
    PUB2[ADFA-LD] -->|download| RAWA[(data/raw/adfa)]
    RAW & RAWP & RAWA --> HIDS[miniHids pipeline<br/>ingest → split → window → features → models → evaluation]
    HIDS --> REP[(reports/<br/>leaderboards, rank matrix, leak checks)]
    U -->|reads| REP
```

Everything runs on one workstation (24 cores, 31 GB RAM, RTX 4060). No data leaves the machine.

## 3. Components

| # | Component | Responsibility | Input → Output |
|---|---|---|---|
| C1 | **Collector** (`collect/`) | Probe test; start/stop sysdig container; write manifest; post-capture exclusion validation | kernel events → `session_NNN/{capture*.scap.gz, manifest.json}` |
| C2 | **Loaders** (`hids/datasets/`) | One loader per source; parse, merge entry/exit, map names, apply labels, write canonical events | raw files → event table + source metadata + ingest stats |
| C3 | **Event store** (`data/processed/events/`) | Canonical, partitioned Parquet; source of truth | — |
| C4 | **Splitter** (`hids/bench/splits.py`) | Group-level split assignment per ADR-0006; persisted split files | event table → `splits/*.parquet` |
| C5 | **Windower** (`hids/features/windows.py`) | Windows per (trace, tid) inside each split, per window size; labels; per-session caps | events + splits → window tables |
| C6 | **Feature pipelines** (`hids/features/`) | F1–F5 transformers; fit on run's training rows only | windows (+events) → matrices / sequences |
| C7 | **Model registry** (`hids/models/registry.py`) | 82 `ModelSpec` entries: paradigm, modality, inputs, cost class, cap, factory | — |
| C8 | **Runner** (`hids/bench/runner.py`) | Enumerate compatible runs, schedule CPU/GPU work, isolate runs, checkpoint | experiment config → run results + scores (SPEC §12) |
| C9 | **Evaluator** (`hids/bench/metrics.py`) | Thresholds from validation; metrics; per-recording metrics; TTD; false alarms/hour; bootstrap CIs | scores + labels → metric rows |
| C10 | **Leakage checks** (`hids/bench/leakage.py`) | L1–L4 | events/windows/results → leak tables + flags |
| C11 | **Reporter** (`hids/report/`) | Leaderboards, rank matrix, leak section, compute-cost section; CSV + static HTML | results → `reports/` |
| C12 | **CLI** (`hids` entry point) | Single entry point for all steps | — |

### Component boundaries

- Loaders know source formats; nothing downstream does. Everything after C3 reads only the canonical schema and source metadata.
- The registry describes models; it does not run them. The runner does not know model internals; it only uses `ModelSpec` fields.
- The evaluator is pure: given scores, labels and grouping keys it returns metrics. It does not train anything.

## 4. Data flow

```mermaid
flowchart TD
    A[Raw sources<br/>local .scap · LID-DS .sc+.json · ADFA .txt] --> B[Loaders C2<br/>parse · merge entry/exit · names · labels]
    B --> C[(Canonical EVENT table C3)]
    C --> D[Splitter C4<br/>group split BEFORE windowing]
    D --> E[(Split assignments<br/>train / val / test · normal & attack · LID-DS control pool)]
    E --> F[Windower C5<br/>sizes 100/250/500/1000, 50% overlap, inside each split]
    F --> G[(Window tables)]
    G --> H[Feature pipeline C6<br/>fit on run's training rows only]
    H --> I[Model C7 via Runner C8]
    I --> J[Scores per window]
    J --> K[Evaluator C9<br/>validation-only thresholds · metrics · bootstrap CI]
    K --> L[(Run results)]
    L --> M[Leakage checks C10]
    L & M --> N[Reporter C11<br/>per dataset × modality leaderboards · rank matrix]
```

## 5. Experiments (logical view)

| ID | Training data | Test data | Purpose |
|---|---|---|---|
| E1 | LID-DS, one scenario at a time | Same scenario | Within-application exploit detection |
| E2 | ADFA-LD | ADFA-LD | Classic benchmark reference |
| E3 | Local normal + LID-DS normal pool (+ LID-DS attack-train for supervised) | Local test sessions + LID-DS normal-test + LID-DS attack-test | Behaviour on the author's machine; false alarms/hour |
| E3-ctrl (L2) | As E3 but attacks replaced by LID-DS control-pool normal labeled 1 | Same replacement | Host/recording leakage measurement |
| E4 | LID-DS → ADFA and ADFA → LID-DS, top 10 per modality, F1–F4, alias map | Other dataset | Generalization |

## 6. Storage layout

```
data/                         (git-ignored, 0700)
  raw/
    local/session_NNN/        capture-*.scap.gz, manifest.json
    lidds/<scenario>/...      as downloaded
    adfa/...                  as downloaded
  processed/
    events/source=*/scenario=*/part-*.parquet
    sources.parquet           availability metadata
    ingest_stats.parquet
    splits/<experiment>.parquet
    windows/<experiment>/w=<size>/part-*.parquet
results/
  runs.parquet                one row per run (schema SPEC §10)
  scores/<run_id>.parquet     window_id, score
  leakage/*.parquet
reports/
  index.html, leaderboards/*.csv, rank_matrix.csv
configs/
  benchmark.yaml              window sizes, caps, thresholds, seeds, experiment definitions
  syscalls_i386.csv           ADFA number → name
  syscall_alias_map.yaml      E4-only aliases
  non_syscall_events.yaml     event types dropped for all sources
```

## 7. Runtime view

- **Collection:** interactive, by the author, with `sudo`. One container at a time. 30-minute sessions.
- **Ingest / split / window:** batch, CPU, streaming chunk-wise through Parquet to bound memory.
- **Benchmark** (runner details in SPEC §12; ADR-0013):
  - Each run executes in a fresh worker process; CPU models are single-threaded so timings are comparable.
  - CPU pool of 16 workers, at most 4 concurrent `slow` runs; runs ordered fast → medium → slow.
  - GPU runs (15 deep models: 6 sequence nets, 7 deep OD, DeepLog-style LSTM, Transformer next-call) execute one at a time in a dedicated worker on the RTX 4060, with peak-memory reset and cache release between runs and one half-batch retry on CUDA OOM.
  - A memory watchdog kills the largest worker below 2 GB available RAM and retries that run alone; per-cost-class timeouts (15 / 60 / 180 min).
  - Fitted feature transformers are cached and shared across models (ADR-0014).
  - Each finished run is checkpointed atomically as its own result file; interrupted batches resume from the plan.
- **Reporting:** batch; regenerated from `results/` at any time without retraining.

## 8. Cross-cutting concerns

| Concern | Approach |
|---|---|
| Reproducibility | Seeds in config; persisted splits; `uv.lock`; library versions, code version and data fingerprint per run; CPU identical, GPU within ±0.005 PR-AUC (ADR-0015) |
| Leakage | Group split before windowing; train-only fitting; validation-only thresholds; L1–L4 |
| Privacy & security | Local only; git-ignored; `0600`/`0700` permissions; minimal buffer capture; recorder runs privileged only during capture and is removed afterwards |
| Observability | Ingest statistics; manifest validation results; per-run status, timings, memory |
| Error handling | Failures are recorded per run (`failed`, `timeout`, `oom`, `skipped_*`) and never stop the batch; ingest tolerates ≤ 1% unparsable traces per source; invalid sessions are excluded. Details: SPEC §12.5 |
| Testing | pytest, TDD: unit, invariant (split/window/train-only fitting), registry contract, leakage self-tests (planted leak, shuffled labels), runner, end-to-end smoke. Details: SPEC §12.8 |

## 9. Technology stack

| Layer | Choice |
|---|---|
| Capture | sysdig (`modern_bpf`) in Podman; auditd fallback |
| Language / env | Python 3.12, `uv` |
| Data | polars, pyarrow, Parquet |
| Classical ML | scikit-learn, XGBoost, LightGBM, CatBoost |
| Anomaly detection | PyOD 2.x |
| Sequence / deep | PyTorch (CUDA), hmmlearn, custom STIDE/t-STIDE/Markov |
| Reporting | CSV + static HTML |

## 10. Future phases (fit with this design)

- **Phase 2 (user behavior):** new loaders + feature sets + experiments registered against the same splitter, runner, evaluator and reporter; windows become per-user time windows instead of syscall windows.
- **Phase 3 (live detector):** reuses fitted pipelines of selected models; adds a streaming reader over sysdig output.
