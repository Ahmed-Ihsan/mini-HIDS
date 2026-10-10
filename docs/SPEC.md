# SPEC — miniHids Phase 1: Syscall Benchmark

| | |
|---|---|
| Version | 0.2 (draft) |
| Date | 2026-10-03 |
| Related | [PRD.md](PRD.md) · [ADR.md](ADR.md) · [HLD.md](HLD.md) |
| Pending | — |

All parameters marked *(config)* live in `configs/benchmark.yaml`; the values below are defaults.

---

## 1. Definitions

| Term | Meaning |
|---|---|
| Event | One syscall invocation after entry/exit merge (one row in the event table). |
| Trace | One recording unit: a local session capture, one LID-DS recording, one ADFA trace file. Identified by `trace_id`. |
| Sequence | Events of one `(trace_id, tid)` ordered by `event_idx`. ADFA traces have no tid → one sequence per trace. |
| Window | A contiguous slice of one sequence; the unit models score. |
| Run | One (experiment, dataset/scenario, window size, feature set, model, seed) training + evaluation. |
| Paradigm | `supervised` (trains on normal + attack) or `unsupervised` (trains on normal only). |
| Modality | `tabular` (fixed-length feature vectors) or `sequence` (ordered syscall ids). |

## 2. Project layout

```
miniHids/
  pyproject.toml, uv.lock          Python 3.12 (ADR-0012)
  collect/
    probe_test.sh                  FR-1
    record.sh                      FR-2, FR-3, FR-4
    validate_session.py            post-capture exclusion + drop check
  configs/                         benchmark.yaml, syscalls_i386.csv, syscall_alias_map.yaml, non_syscall_events.yaml
  hids/
    datasets/   local.py  lidds.py  adfa.py  common.py
    features/   windows.py  f1_freq.py  f2_ngram.py  f3_tfidf.py  f4_seq.py  f5_timing.py
    models/     registry.py  spec.py  sequence_baselines.py  deep.py
    bench/      splits.py  runner.py  metrics.py  thresholds.py  bootstrap.py  leakage.py
    report/     leaderboard.py  html.py
    cli.py
  tests/
  data/ results/ reports/          git-ignored outputs (data/cache/ holds the feature cache)
  docs/
```

## 3. Data model

### 3.1 Event table (`data/processed/events/`, partitioned by `source`, `scenario`)

| Column | Type | Null | Notes |
|---|---|---|---|
| `source` | category | no | `local` · `lidds` · `adfa` |
| `scenario` | string | no | local: `local`; LID-DS: scenario name (e.g. `CVE-2017-7529`); ADFA: `adfa` |
| `session_id` | string | no | local: `session_NNN`; LID-DS: recording name; ADFA: trace file stem |
| `trace_id` | string | no | `"{source}:{scenario}:{session_id}"`, unique |
| `source_file` | string | no | path relative to `data/raw/` |
| `event_idx` | int64 | no | 0-based order within the trace, after merge and filtering |
| `timestamp` | int64 (ns, epoch) | yes | entry timestamp; null for ADFA |
| `pid` | int32 | yes | null for ADFA |
| `tid` | int32 | yes | null for ADFA |
| `ppid` | int32 | yes | local only (see §3.2) |
| `comm` | category | yes | process name |
| `exe` | category | yes | executable path; local only |
| `syscall` | category | no | name, never number |
| `ret` | int64 | yes | return value from exit event |
| `label` | int8 | no | event-level label, §5 |
| `attack_type` | category | yes | null for normal |
| `label_source` | category | no | `assumed_normal_local` · `dataset_recording` · `exploit_time` · `dataset_trace` |

### 3.2 Source metadata (`data/processed/sources.parquet`)

| source | timestamp_available | ppid_available | exe_available | native_split |
|---|---|---|---|---|
| local | true | true | true | false |
| lidds | true | false¹ | false¹ | true |
| adfa | false | false | false | true |

¹ Confirm against actual LID-DS `.sc` fields at implementation; update the table if present. Features/models declare required fields and are skipped automatically where unavailable.

### 3.3 Ingest statistics (`ingest_stats.parquet`)

Per trace: raw events read, non-syscall events dropped, merged pairs, unmatched entries, unmatched exits, final events, sequences, sequences dropped as too short (per window size, computed at windowing).

### 3.4 Local session manifest (`data/raw/local/session_NNN/manifest.json`)

```json
{
  "session_id": "session_001",
  "start_time": "2026-10-04T09:00:00+03:00",
  "end_time": "2026-10-04T09:30:00+03:00",
  "activities": ["browsing", "coding", "terminal"],
  "profile": "workstation-default",
  "hostname_hash": "sha256:…",
  "kernel_version": "7.2.6-200.fc44.x86_64",
  "sysdig_version": "…",
  "container_image": "docker.io/sysdig/sysdig@sha256:…",
  "driver": "modern_bpf",
  "snaplen": 0,
  "exclusion_filter": "…",
  "recorder_container_id": "…",
  "files": ["capture-000.scap.gz", "…"],
  "drops": {"total_events": 0, "dropped": 0, "drop_pct": 0.0},
  "validation": {"status": "valid|invalid", "excluded_events_found": 0, "checked_at": "…"}
}
```

`hostname_hash` instead of plain hostname. `snaplen` is the smallest value sysdig accepts that captures no buffer payload; the probe test confirms it.

## 4. Collection

### 4.1 Probe test (`collect/probe_test.sh`)
1. Pull the pinned sysdig image; record its digest.
2. Run it privileged with `--pid=host`, host `/proc`, `/dev`, `/sys/kernel/debug`… mounts as required, with `--modern-bpf`, for 10 seconds, writing to a temp capture.
3. Pass criteria: exit 0, ≥ 1,000 syscall events read back, no driver load error. Print events/second (used to size sessions).
4. On failure: print the error and the auditd fallback note (ADR-0003); exit non-zero.

### 4.2 Recording (`collect/record.sh session_NNN --activities "…"`)
- Container name `hids-sysdig`. Duration *(config)* 30 min. Compressed output, rotated by size *(config, 1 GB)*.
- Capture filter (applied at capture):
  `not container.name = hids-sysdig and not proc.name in (sysdig, conmon, podman, crun) and not proc.exepath startswith "<project>/.venv/"`
- Do not run miniHids benchmark steps while recording (documented in the script's usage text).
- Rotated files are renamed to `capture-000.scap.gz`, `capture-001.scap.gz`, … in numeric-suffix order; the manifest lists the renamed files.
- Writes manifest; sets files `0600`, directory `0700`; removes the container on exit (including Ctrl-C via `trap`).
- After recording the session directory and its files are chowned to the invoking user (`$SUDO_UID:$SUDO_GID`); validation then runs as that user and compares sysdig's printed 12-char short container id against `recorder_container_id`.

### 4.3 Validation (`collect/validate_session.py`)
- Read back the capture; count events with `proc.name` in the excluded set, `container.id == recorder_container_id`, or `exe` under `.venv`. Any count > 0 ⇒ `invalid`.
- Drop percentage > 1% *(config)* ⇒ `valid` with warning flag `high_drops`.
- Only `valid` sessions are ingested.

### 4.4 Volume control
- Per-session window cap per window size: at most 200,000 windows *(config)*, sampled uniformly over windows with a fixed seed **after** windowing, inside the split. The cap and the pre-cap count are recorded.
- Session target: ≥ 5 valid sessions, recommended 10, spread across ≥ 3 different days and activity mixes.

## 5. Ingestion and labeling

### 5.1 Common steps (all sources)
1. Parse raw events into (timestamp?, pid?, tid?, ppid?, comm?, exe?, syscall, direction?, ret?).
2. Drop event types in `configs/non_syscall_events.yaml` (e.g. `switch`, `procexit`, `signaldeliver`, `container`, `notification`, `drop`).
3. **Entry/exit merge** (sources with directions): per `tid`, an entry event `>` is paired with the next exit `<` of the same syscall on that tid. Output row uses entry timestamp and exit `ret`. Unmatched entry ⇒ row with `ret = null`. Unmatched exit (call began before capture) ⇒ row with exit timestamp, `ret` set. Both counted in ingest stats.
4. Assign `event_idx` by (timestamp, original order) within the trace.
5. Write Parquet partitions; categorical columns for `syscall`, `comm`, `exe`.

For local traces `event_idx` follows the merged stream order (ingest runs in bounded batches): a long-blocking call's row appears where its exit was read, and per-thread order is exact.

### 5.2 Local (`sysdig -r` over each capture file)
Output format: `%evt.rawtime %proc.pid %thread.tid %proc.ppid %proc.name %proc.exepath %evt.type %evt.dir %evt.rawres`. The format string starts with `*` (sysdig otherwise skips every event lacking one of the fields — all enter events, which have no `%evt.rawres`, and part of the exits); unavailable fields print as `<NA>` and become null. Configured non-syscall event types are dropped by their type field before parsing (`switch` has no pid). Exit events of some calls (e.g. `getpid`, `madvise`) carry no result, so `ret` is null for them.
Labels: `label = 0`, `label_source = assumed_normal_local`.

### 5.3 LID-DS 2021
- Parse each recording's `.sc` syscall text file and `.json` metadata (field order validated against the dataset documentation and sample files before bulk ingest).
- Normal recordings: `label = 0`, `label_source = dataset_recording`.
- Attack recordings: events with `timestamp ≥ exploit_start` ⇒ `label = 1`, `attack_type = scenario`, `label_source = exploit_time`; earlier events ⇒ `label = 0`, `label_source = exploit_time`.

### 5.4 ADFA-LD
- Each trace file = one trace = one sequence; numbers mapped via `configs/syscalls_i386.csv`. Unknown numbers ⇒ `syscall = "unknown_<n>"` and counted.
- Training/Validation folders: `label = 0`. Attack folder: `label = 1`, `attack_type` = attack family from folder name, `label_source = dataset_trace`.

## 6. Splits (ADR-0006)

Split assignment is per `trace_id` (and per session for local), written to `data/processed/splits/<experiment>.parquet` with columns `trace_id, split ∈ {train, val, test}, role ∈ {normal, attack, control}`. Seed *(config)*.

| Source | Normal traces | Attack traces |
|---|---|---|
| LID-DS | Native training → train, validation → val, test-normal → test. Then each native split is divided 50/50 by recording into `normal` pool and `control` pool (control used only by L2). | Native test attack recordings, per scenario, 40/20/40 → train/val/test |
| ADFA-LD | Training → train; Validation → 50/50 by trace → val/test | Per attack family, by run: 4/2/4 of 10 → train/val/test |
| Local | Valid sessions sorted by `start_time`: first 60% → train, next 20% → val, last 20% → test (minimum 5 sessions ⇒ 3/1/1) | — |

Training sets by paradigm:
- `unsupervised`: normal-train only.
- `supervised`: normal-train + attack-train.
- Validation and test sets are **identical for both paradigms** within an experiment.

## 7. Windows and features

### 7.1 Windowing (`windows.py`)
- Per split, per sequence `(trace_id, tid)` ordered by `event_idx`; window size W ∈ {100, 250, 500, 1000} *(config)*, stride W/2.
- Final partial tail: emitted only if it adds ≥ W/4 new events, aligned to end at the sequence's last event.
- Sequence shorter than W: emitted as one window with `is_partial = true` if length ≥ max(10, W/4); otherwise dropped and counted.
- Window label = max event label in the window; `attack_type`, `label_source` from the labeled events (or the trace if all normal).
- Window table columns: `window_id, experiment, split, role, source, scenario, session_id, trace_id, tid, start_idx, end_idx, start_ts, end_ts, n_events, is_partial, window_size, label, attack_type, label_source`.

### 7.2 Feature sets (all fit on the run's training rows only — ADR-0009)

| ID | Definition | Output | Requires |
|---|---|---|---|
| F1 | Count of each syscall in the training vocabulary + one `UNK` bucket, divided by `n_events` | dense float32 | — |
| F2 | Counts of syscall 2-grams and 3-grams; vocabulary = top 2,000 n-grams by document frequency in training rows *(config)* | sparse CSR float32 | — |
| F3 | `TfidfTransformer` (smooth idf, l2) fit on F2 training matrix | sparse CSR float32 | — |
| F4 | Integer ids: 0 = PAD, 1 = UNK, vocabulary from training rows; right-padded to W | int32 [n, W] | — |
| F5 | From inter-call gaps Δt (ns): log1p of mean, std, min, p50, p90, p99, max; calls/second; window duration | dense float32 (9) | `timestamp_available` for every source in the experiment |

- Dense-only models receiving F2/F3: converted with `.toarray()` if rows × features ≤ 2×10⁸ *(config)*; otherwise run status `skipped_memory`.
- Model-specific preprocessing (inside the same pipeline): scale-sensitive models get `StandardScaler` (dense) or `MaxAbsScaler` (sparse); models with `needs_pca` get `PCA(n_components=50)` after scaling (dense input only). Recorded in `preprocessing`.
- Training cap: if `n_train > train_cap`, sample `train_cap` rows (seeded; stratified by label for supervised) **before** fitting the pipeline.

## 8. Model registry (ADR-0008)

### 8.1 `ModelSpec`

| Field | Meaning |
|---|---|
| `name` | unique id, e.g. `sk_logreg_l2`, `pyod_ecod`, `seq_stide` |
| `family` | linear, naive_bayes, neighbors, kernel, tree, ensemble, boosting, neural, proximity, probabilistic, ensemble_od, deep_od, hids_sequence |
| `paradigm` | supervised · unsupervised |
| `modality` | tabular · sequence |
| `inputs` | allowed feature sets, e.g. `{F1,F2,F3,F5}` or `{F4}` |
| `dense_only` | bool |
| `needs_scaling`, `needs_pca` | bool |
| `supports_class_weight` | bool |
| `device` | cpu · gpu |
| `cost` | fast · medium · slow |
| `train_cap` | int or null (slow ⇒ 20,000) |
| `factory(seed)` | returns an unfitted estimator with a uniform `fit(X[, y])` / `score(X)` (higher = more anomalous) |

### 8.2 Supervised — 40

| Family | Models | Inputs | Notes |
|---|---|---|---|
| Linear (9) | LogReg-L2, LogReg-L1 (saga), Ridge, SGD-hinge, SGD-modified-huber, Perceptron, LinearSVC, LDA, QDA | F1–F3, F5 | LDA, QDA dense-only; QDA `needs_pca` |
| Naive Bayes (4) | Gaussian, Multinomial, Complement, Bernoulli | Gaussian: F1, F5; others: F1–F3 | Multinomial/Complement: non-negative inputs, no scaler |
| Neighbors (3) | kNN-5, kNN-15 (distance), NearestCentroid | F1–F3, F5 | kNN `slow` |
| Kernel (4) | SVC-rbf, SVC-poly, NuSVC, GaussianProcess | F1–F3, F5 | all `slow`; GP dense-only, cap 5,000 |
| Trees (2) | DecisionTree, ExtraTree | F1–F3, F5 | |
| Ensembles (7) | RandomForest, ExtraTrees, AdaBoost, GradientBoosting, HistGradientBoosting, Bagging (DT), Stacking (LogReg + RF + HGB → LogReg) | F1–F3, F5 | HGB dense-only |
| Boosting libs (3) | XGBoost, LightGBM, CatBoost | F1–F3, F5 | CatBoost dense-only |
| Neural (8) | MLP-small (64), MLP-large (256,128) — *tabular*; 1D-CNN, LSTM, GRU, BiLSTM, TCN, Transformer encoder — *sequence* | MLP: F1–F3, F5; others: F4 | sequence nets on GPU |

Score: `predict_proba[:,1]`, else `decision_function`.

### 8.3 Unsupervised — 42

| Family | Models | Inputs | Notes |
|---|---|---|---|
| Proximity (10) | KNN (largest), AvgKNN, MedKNN, LOF, COF, CBLOF, SOD, ABOD (fast), LUNAR, INNE | F1, F5 (+ F2/F3 via dense where allowed) | COF, SOD, ABOD `slow` |
| Probabilistic (9) | ECOD, COPOD, HBOS, KDE, GMM, Sampling, QMCD, MCD, SOS | F1, F5 | MCD `needs_pca`; KDE, SOS `slow`; GMM is `pyod_gmm5` with `n_components=5` — a deliberate exception to library defaults (PyOD default 1) |
| Linear (4) | PCA, KernelPCA, OCSVM, LMDD | F1, F5 | KernelPCA, OCSVM, LMDD `slow` |
| Ensembles (6) | IsolationForest, DIF, LODA, FeatureBagging, SUOD, LSCP | F1, F5 | |
| Deep OD (7) | AutoEncoder, VAE, DeepSVDD, ALAD, AnoGAN, SO-GAAL, MO-GAAL | F1, F5 | GPU; GANs `slow` |
| Classic HIDS (6) | STIDE, t-STIDE, Markov chain, HMM, DeepLog-style LSTM next-call, Transformer next-call | F4 | *sequence* modality |

All PyOD models use `contamination` default (only affects PyOD's internal label, not our scores); score = `decision_function`.
Classic HIDS scores:
- **STIDE:** fraction of length-k (k=6, *config*) subsequences in the window never seen in training.
- **t-STIDE:** same, counting training n-grams with frequency < 0.001% as unseen.
- **Markov chain:** mean negative log-likelihood of transitions (add-one smoothing).
- **HMM:** negative per-event log-likelihood under a 16-state categorical HMM.
- **DeepLog / Transformer next-call:** fraction of positions where the true next call is not in the model's top-g (g=9, *config*) predictions.

**Totals:** supervised 40 (tabular 34, sequence 6) + unsupervised 42 (tabular 36, sequence 6) = **82** (tabular 70, sequence 12).

## 9. Experiments and leakage checks

### 9.1 Experiments

| ID | Datasets | Window sizes | Feature sets | Models |
|---|---|---|---|---|
| E1 | LID-DS, each scenario separately | all | F1–F5 | all compatible |
| E2 | ADFA-LD | all | F1–F4 | all compatible |
| E3 | local (normal) + LID-DS normal pool (normal) + LID-DS attacks (all scenarios pooled) | all | F1–F5 | all compatible |
| E4 | LID-DS (pooled) → ADFA test; ADFA → LID-DS test; alias map applied | all | F1–F4 | top 10 per modality by median rank over E1 scenarios and E2 |

E4 pools all LID-DS scenarios and crosses the two sources in both directions. `lidds_to_adfa` takes its train and val rows from LID-DS (train/val recordings of the normal pool and the attack recordings; the control pool is excluded) and tests on the ADFA test traces; `adfa_to_lidds` mirrors it, training on ADFA train/val and testing on the LID-DS test normal and attack recordings. No trace appears in both datasets. Stores built for E4 apply the alias map in `configs/syscall_alias_map.yaml` (i386/legacy syscall names → x86_64 names, ADR-0005); the multiplexers `socketcall` and `ipc` deliberately stay unmapped and fall through to features unchanged.

### 9.2 Leakage checks

| ID | Procedure | Output |
|---|---|---|
| L1 | Normal windows only from local + LID-DS normal pool; logistic regression (L2, balanced) predicting `source`; 5-fold `GroupKFold` by `trace_id`; per feature set (F4 excluded) and window size | balanced accuracy, ROC-AUC |
| L2 | E3 rerun with every LID-DS attack window replaced by LID-DS **control-pool** normal windows from the same split, labeled 1 | per model `host_leak_score` = control ROC-AUC; `leak_flag = score > 0.6 or score ≥ E3_ROC_AUC − 0.1` |
| L3 | Top 10 per modality from E3: leave-one-local-session-out (train on remaining sessions + same LID-DS data); FPR at τ_fpr on the held-out session | per-session FPR, max/median |
| L4 | No extra runs: per model, best F5 metric vs best F1–F4 metric in E3, shown next to F5's L1 separability | delta table |

## 10. Evaluation

### 10.1 Thresholds (ADR-0009)
- `τ_fpr` = 0.99 quantile of scores on **normal** validation windows.
- `τ_f1` = threshold maximizing F1 on labeled validation windows.
- Window is flagged if `score ≥ τ`.

### 10.2 Metrics per run

| Group | Metrics |
|---|---|
| Threshold-free | PR-AUC (primary), ROC-AUC — test windows |
| Per threshold (τ_fpr, τ_f1) | TPR (= recall), precision, F1, FPR_val_actual, FPR_test_actual, plus test-window confusion metrics: `tp`/`fp`/`tn`/`fn` counts, specificity, accuracy, balanced accuracy, MCC |
| Per recording | detection rate = attack recordings (`role = "attack"` by `trace_id`) with ≥ 1 flagged label-1 window ÷ all attack recordings; false-alarm recording rate = normal recordings (`role = "normal"`, `source ≠ "local"`) with ≥ 1 flagged window ÷ all such normal recordings; each null when its denominator is 0 |
| Time to detect | per detected attack recording: first flagged label-1 window's `end_ts − exploit_start` (s) and `end_idx − exploit_start_idx` (syscalls); median and p90. LID-DS only. |
| False alarms/hour (E3) | on local test sessions: flagged windows merged into one alarm when overlapping or adjacent within the same `(trace_id, tid)`; alarms ÷ session hours from manifest |
| Cost | `train_time_s`, `infer_time_per_window_ms`, `peak_ram_mb`, `peak_gpu_ram_mb`, `n_train_samples`, `n_features` |

### 10.3 Confidence intervals
- Grouped bootstrap, 1,000 resamples *(config)*, groups = `trace_id`; for local sessions groups = (session_id, 10-minute block).
- Reported for PR-AUC, ROC-AUC, TPR@τ_fpr, FPR_test@τ_fpr, false alarms/hour.
- Ties: model *i* is "tied with best" if `CI_upper(i) ≥ CI_lower(best)` on PR-AUC.

### 10.4 Results schema (`results/runs.parquet`, one row per run)

Identity: `run_id` (hash of identity fields + `code_version` + data fingerprint, §12.1), `experiment`, `dataset`, `scenario`, `modality`, `paradigm`, `family`, `model`, `feature_set`, `window_size`, `seed`.
Status: `status ∈ {ok, failed, skipped_incompatible, skipped_memory, skipped_insufficient_data, timeout, oom}`, `error` (e.g. `non_finite_scores` under `failed`), `degenerate_scores` (bool), `attempt` (int).
Protocol: `preprocessing`, `class_weight_used`, `train_cap_applied`, `n_train_samples`, `n_features`, `n_threads`, `batch_size_used` (GPU models; null otherwise).
Metrics: all of §10.2 with `_ci_low/_ci_high` where §10.3 applies; `thr_fpr`, `thr_f1`.
Leakage (E3 only): `host_leak_score`, `leak_flag`.
Provenance: `code_version`, `is_dirty` (bool), `data_fingerprint`, `lib_versions` (JSON), `started_at`, `finished_at`.
Scores: `results/scores/<run_id>.parquet` with `window_id, score`.

## 11. Reporting

- `reports/leaderboards/<experiment>__<dataset>__<modality>__w<size>__<featureset>.csv`, sorted by PR-AUC, with CI, tie marker, ⚠ for `leak_flag`.
- `reports/rank_matrix.csv`: model × (experiment, dataset/scenario) median rank across window sizes and feature sets.
- `reports/index.html`: protocol statement ("standardized out-of-the-box benchmark under a fixed protocol"), dataset/split summary, ingest statistics, leaderboards, rank matrix, L1–L4, compute cost (score vs inference time), known deviations (e.g. ADR-0006 attack carving vs published LID-DS protocol).
- No single "best overall" figure.

## 12. Runner, error handling and testing

### 12.1 Run plan
- `hids bench plan --experiment E…` enumerates runs into `results/plan/<experiment>.parquet` and prints run count and estimated cost.
- **Compatibility rules** (a combination is enumerated only if all hold): feature set ∈ model `inputs` (§8.1); F5 only if `timestamp_available` for every source in the experiment (§3.2, §7.2); models requiring `ppid`/`exe` only where available (§3.2). `dense_only` models on F2/F3 are enumerated and become `skipped_memory` at runtime if the dense size exceeds the limit (§7.2). Supervised runs on scenarios with < 3 attack recordings become `skipped_insufficient_data`.
- **`code_version`** = git commit hash; if the working tree is dirty (tracked changes or untracked non-ignored files), commit hash + `+` + first 12 hex of sha256 over `git diff HEAD` and each untracked file's path and bytes, and `is_dirty = true`. A full benchmark refuses to start when dirty unless `--allow-dirty`.
- **`data_fingerprint`** = sha256 over the experiment's split file, the window file of the run's window size, and their lineage sidecars, hashing each file's relative path and bytes (length-prefixed).
- **`run_id`** = sha256(identity fields, `code_version`, `data_fingerprint`). Any code or data change yields new run ids; old results are never silently reused.
- **Order:** cost class fast → medium → slow; within a class, by experiment then window size.

### 12.2 Execution (ADR-0013)
- Each run executes in a freshly spawned worker process (one `multiprocessing` spawn-context `Process` per run, so a single run can be killed on timeout or memory pressure without disturbing others).
- CPU runs are single-threaded: `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`, estimator `n_jobs = 1` (also `thread_count` / `nthread` for boosting libraries). Recorded as `n_threads = 1`.
- CPU pool: 16 workers *(config)*; at most 4 *(config)* concurrently running `slow` runs.
- **Memory watchdog** (main process, `psutil`, 2 s interval): if system available memory < 2 GB *(config)*, kill the worker with the largest RSS; mark `oom`. `oom` runs are retried once at the end of the batch with no other run active; `attempt` is incremented.
- **GPU queue:** a single worker process runs GPU models sequentially. Before each run: `torch.cuda.reset_peak_memory_stats()`; after each run: free model/tensors and `torch.cuda.empty_cache()`. On CUDA OOM: retry once with half the batch size; record `batch_size_used`; a second OOM ⇒ `oom`.
- Seeds: Python `random`, NumPy, PyTorch (`manual_seed`, `cuda.manual_seed_all`), `torch.backends.cudnn.deterministic = True`, `benchmark = False`.
- **Timeouts** per cost class *(config)*: fast 15 min, medium 60 min, slow 180 min. Exceeded ⇒ worker killed, `timeout`.

### 12.3 Feature cache (ADR-0014)
- Fitted feature transformers (F1–F5 vectorizers/vocabularies/TF-IDF) and their train/val/test outputs are cached in `data/cache/features/<key>/`.
- **Key** = sha256(`code_version`, experiment, dataset/scenario, split-file hash, window-file hash, window size, feature set, paradigm, cap-sample hash or `none`).
- Model-specific steps (scaler, PCA, dense conversion) are **not** cached; they are fit inside each run.
- Cache writes use temp + rename; concurrent workers needing the same key wait on a file lock instead of fitting twice.

### 12.4 Checkpoint and resume
- Each finished run writes `results/runs/<run_id>.parquet` (one row) and `results/scores/<run_id>.parquet` via write-to-`*.tmp` then atomic rename.
- `results/runs.parquet` is a compaction rebuilt from `results/runs/` by `hids bench status` and `hids report`.
- Startup of `hids bench run`: delete orphaned `*.tmp` files in `results/` and `data/cache/`; then schedule plan run ids that have no result file.
- Terminal statuses (not rerun by default): `ok`, `skipped_*`, `failed`, `timeout`, `oom` (after its retry). `--retry-failed` reruns `failed`, `timeout`, `oom`.
- Ctrl-C (SIGINT/SIGTERM): stop scheduling, terminate workers, write nothing for interrupted runs, exit non-zero; the next `run` resumes.

### 12.5 Error handling

| Situation | Behavior |
|---|---|
| Model raises an exception | `failed`; `error` = type + message + last 20 traceback lines; batch continues |
| Non-finite scores | `failed`, `error = non_finite_scores` |
| All test scores equal | `ok`, `degenerate_scores = true` |
| < 3 attack recordings in scenario | supervised runs `skipped_insufficient_data`; unsupervised runs proceed |
| No attack windows in validation | `thr_f1` and its metrics null; `thr_fpr` metrics computed |
| Dense conversion over limit | `skipped_memory` |
| Trace parse error at ingest | recorded in `ingest_stats` with error; ingest fails only if > 1% *(config)* of a source's traces fail |
| Session fails validation | not ingested; listed in ingest report |
| Logs | worker stdout/stderr → `results/logs/<run_id>.log`; batch progress → `results/logs/bench.jsonl` |

### 12.6 CLI

```
hids collect probe | record SESSION [--activities ...] | validate SESSION
hids ingest  local | lidds | adfa
hids split   --experiment E1|E2|E3|E4
hids window  --experiment ...
hids bench   plan | run | status  --experiment ... [--workers N] [--retry-failed] [--only-fast] [--allow-dirty]
hids leak    l1 | l2 | l3 | l4
hids report
hids gui     [--port 8731] [--no-browser]
```

`hids gui` serves a read-only results dashboard on `127.0.0.1` (leaderboards with CI ties, run health and logs, leakage checks, data and local sessions). It reads `results/runs.parquet` without compacting it, rejects requests whose Host header is not loopback, and loads nothing from the network.

### 12.7 Reproducibility tolerance (ADR-0015)
CPU runs must reproduce identical metrics. GPU runs must reproduce within ±0.005 PR-AUC; the CUDA kernels used by several models are not bit-deterministic even with fixed seeds.

### 12.8 Testing (pytest; TDD during implementation)

| Layer | Tests |
|---|---|
| Unit | sysdig text / LID-DS `.sc`+`.json` / ADFA parsers on fixture files; entry/exit merge edge cases (unmatched entry, unmatched exit, interleaved tids); i386 mapping incl. `unknown_<n>`; exploit-time labeling; windowing (stride, tail, partial, label = max); F1–F5 (UNK, top-k from train); thresholds; metrics vs scikit-learn reference; grouped bootstrap; alarm merging and false alarms/hour; TTD |
| Invariants | no `trace_id` in two splits; splits identical for same seed; no window spans events from another split; **train-only fitting**: fitted vocab/scaler/PCA identical when val/test inputs change |
| Registry contract | registry size 82 (70 tabular, 12 sequence); every model fits and scores on a small synthetic set for each allowed input; finite scores of correct shape; GPU cases skipped without CUDA |
| Leakage self-tests | planted host feature that perfectly marks attacks ⇒ L1 detects separability and L2 flags the model; shuffled labels ⇒ PR-AUC within tolerance of prevalence |
| Runner | `run_id`/cache key change when code version or data fingerprint changes; orphaned `*.tmp` cleanup; resume skips finished runs; injected exception ⇒ `failed`, batch continues; injected timeout ⇒ `timeout` |
| End-to-end smoke | 3 tiny synthetic sources, ingest → report, 5 representative models, < 2 min; second run reproduces identical rows |
| Collection | `shellcheck` on scripts; `validate_session` marks a synthetic capture with an excluded process `invalid` |

## 13. Acceptance criteria (Phase 1)

1. `probe_test.sh` passes (or auditd fallback ADR added).
2. ≥ 5 valid sessions; every ingested session has `validation.status = valid`.
3. Ingest stats present for all three sources; zero numeric syscall identifiers remain in the event table (except counted `unknown_<n>`).
4. For every experiment, split files show no `trace_id` in more than one split, and no window references events outside its split.
5. Unit tests demonstrate train-only fitting (vectorizer/vocab/scaler/PCA unchanged when val/test data change).
6. E1–E3 runs complete with status recorded for 100% of enumerated runs; E4 for the selected top 10.
7. Report contains all sections of §11; every E3 row has `leak_flag`.
8. Re-running a completed run reproduces its metrics: CPU runs identically; GPU runs within ±0.005 PR-AUC (ADR-0015).
9. The test suite in §12.8 passes, including the planted-leak and shuffled-label tests.
