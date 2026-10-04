# Phase 1 · Plan 2 — Full Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Grow the Plan 1 walking skeleton into the full Phase 1 benchmark — F2/F3/F5 features, all 82 models, a cached and process-isolated parallel runner, full metrics with grouped-bootstrap CIs — and complete the E2 (ADFA-LD) and E1 (LID-DS 2021) grids (milestone M2).

**Architecture:** `hids window` now builds one `SequenceStore` per dataset and persists it as memory-mappable `.npy` arrays, so per-run worker processes load only their dataset cheaply. Every run executes in a freshly spawned process under a scheduler that enforces CPU/slow/GPU slots, timeouts and a memory watchdog; inside the run, fitted feature transformers and their matrices come from a file-locked cache keyed by code version and data hashes (ADR-0014), while scaler/PCA/dense conversion are fit per run. The model registry is split into three catalogs (supervised tabular, unsupervised tabular, sequence) assembled into the 82-entry `REGISTRY`.

**Tech Stack:** Python 3.12, uv, polars, numpy, scipy (sparse), scikit-learn 1.9, PyOD 3.6 (+ `combo`, `suod`, `tqdm`), PyTorch 2.14 (CUDA), XGBoost, LightGBM, CatBoost, hmmlearn, psutil, pytest.

**Spec:** [docs/SPEC.md](../../SPEC.md) (with [ADR](../../ADR.md), [HLD](../../HLD.md)); builds on [Plan 1](2026-10-03-phase1-plan1-foundations.md) and its [M1b run notes](../../runs/2026-10-04-m1b.md).

## Global Constraints

- Everything in Plan 1's Global Constraints still holds (Python 3.12/uv, names-only syscalls, event schema, train-only fitting, validation-only thresholds, git-ignored data, `uv run …` from repo root).
- Branch `feat/phase1-plan2`, created from `master` after `feat/phase1-plan1` is merged. One commit per task, message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Registry totals exactly: supervised **40** (tabular 34, sequence 6) + unsupervised **42** (tabular 36, sequence 6) = **82** (tabular 70, sequence 12) (SPEC §8.2–8.3).
- Library defaults + `random_state=seed` wherever accepted. The only deliberate non-defaults: `class_weight="balanced"` (or the library's equivalent) where supported; single-thread parameters (`n_jobs=1`, `thread_count=1`, `nthread=1`); `max_iter=1000` on LogisticRegression; `pyod_gmm5` `n_components=5`; GPU `device`; and the composite/architecture choices this plan names (Stacking members, LSCP detector list, deep-net architectures). Reports use the wording **"standardized out-of-the-box benchmark under a fixed protocol"** (ADR-0008).
- Model naming: `sk_*` scikit-learn, `xgb_/lgbm_/cat_*` boosting libraries, `pyod_*` PyOD, `dl_*` our torch supervised sequence nets, `seq_*` classic HIDS sequence baselines.
- Training cap: `slow` models 20,000 windows, GaussianProcess 5,000; sampled with `cfg.seed`, stratified by label for supervised, **before** any feature fitting (SPEC §7.2, ADR-0009).
- Dense conversion limit: `rows × features ≤ dense_limit` (2×10⁸), where rows = train + val + test rows; otherwise `skipped_memory` (SPEC §7.2).
- Scaling: `StandardScaler` for dense input, `MaxAbsScaler` for sparse; `needs_pca` ⇒ `PCA(n_components=min(50, n_features, n_samples))` after scaling, dense only.
- Thread env for every worker: `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`, `torch.set_num_threads(1)`; `n_threads = 1` recorded (SPEC §12.2).
- New config keys (added by the task that first needs them): `slow_train_cap: 20000`, `gp_train_cap: 5000`, `tstide_rare_freq: 0.00001`, `hmm_states: 16`, `watchdog_interval_s: 2`, `deep: {epochs: 10, batch_size: 256, lr: 0.001, embed_dim: 64, hidden: 128}`.
- Result statuses: `ok, failed, skipped_incompatible, skipped_memory, skipped_insufficient_data, timeout, oom` (SPEC §10.4).
- Default feature sets per experiment: E1 `F1,F2,F3,F4,F5`; E2 `F1,F2,F3,F4` (SPEC §9.1). F5 is planned only if every source in the experiment has `timestamp_available` (SPEC §12.1).

## Review Focus

1. **F5 on a window whose timestamps are all equal** (duration 0, burst of calls in one tick) — features are finite, `calls_per_s = 0`. → Task 2 `test_f5_zero_duration_is_finite`.
2. **A val/test window whose n-grams are all unseen in training** — F2 row is all zeros and F3 row is all zeros, never NaN. → Task 2 `test_f3_unseen_row_is_zero`.
3. **A sequence window containing a syscall id never seen in training** (UNK or an id above the training maximum) — HMM and Markov scores stay finite; no `-inf` log-likelihood. → Task 7 `test_hmm_unseen_symbol_finite`, `test_markov_unseen_symbol_finite`.
4. **Right-padded partial windows** — a deep sequence model's score for a window does not change with the amount of padding. → Task 8 `test_scores_ignore_padding`.
5. **A worker process that dies without writing a result** (segfault in a C extension; external SIGKILL from the kernel OOM killer) — the run gets a terminal status (`failed`, or `oom` for SIGKILL not sent by us), the batch continues and nothing hangs. → Task 11 `test_worker_crash_becomes_failed`, `test_external_sigkill_becomes_oom`.

## Human-Gated Actions (start immediately)

1. **Download LID-DS 2021** (consumed in Task 14) via the link in the LID-DS GitHub README into `data/raw/lidds/<scenario>/…`; check the download size on the page first and confirm free disk space. Note the license in PRD §10. Plan 1 deferred this; Tasks 1–13 do not need it.
2. **Merge `feat/phase1-plan1` into `master`** before Task 1 creates the Plan 2 branch.

## Leakage Review Checklist (reviewers of Tasks 2, 3, 4, 8, 9, 10 must check every applicable line)

- **Task 2 features:** F2 vocabulary (top-k by document frequency) and F3 IDF come from training rows only; mutating val/test inputs leaves fitted state and the train matrix unchanged. F5 has no fitted state.
- **Task 3 cap:** the cap samples training rows only, before any feature fit; val/test are never capped by it; the sample depends only on `(window_ids, labels, seed)`.
- **Task 4 cache:** the key contains every input that changes the training rows — paradigm, cap-sample hash, split-file hash, window-file hash — plus `code_version`; scaler/PCA/dense conversion are never cached.
- **Task 8 deep nets:** `pos_weight` and vocabulary size come from training data only; no early stopping on validation or test labels.
- **Task 9 runner:** scaler/PCA fit inside the per-run pipeline on (capped) training rows; thresholds from validation only; OOM retry refits from scratch.
- **Task 10 metrics:** bootstrap resamples test groups for CIs only; thresholds stay fixed at their validation values inside resamples.

## File Structure

```
configs/benchmark.yaml              + slow_train_cap, gp_train_cap, tstide_rare_freq, hmm_states, watchdog_interval_s, deep
hids/config.py                      + matching Config fields
hids/lineage.py                     + store_dir; window lineage carries store hashes
hids/features/store.py              + save_store, load_store (mmap), window_ts
hids/features/ngram.py              NgramVectorizer (F2), TfidfNgram (F3)
hids/features/timing.py             TimingFeatures (F5)
hids/features/build.py              FEATURE_SETS F1–F5, FEATURE_INPUT
hids/features/cache.py              CacheKey, FeatureCache (file lock, atomic dirs, prune)
hids/bench/prep.py                  apply_train_cap, densify
hids/models/spec.py                 make_detector(spec, seed, sparse=False, batch_size=None)
hids/models/catalog_supervised.py   34 tabular supervised specs
hids/models/catalog_unsupervised.py 36 tabular unsupervised (PyOD) specs
hids/models/catalog_sequence.py     12 sequence specs
hids/models/sequence_baselines.py   + TStide, MarkovChain, HmmDetector
hids/models/deep.py                 torch nets, SeqClassifier, NextCallDetector, OOM-aware training
hids/models/registry.py             assembles the 82
hids/bench/bootstrap.py             grouped_bootstrap, bootstrap_groups
hids/bench/metrics.py               + time_to_detect
hids/bench/provenance.py            plan_runs (+ F5 rule, ordering), save_plan
hids/bench/runner.py                execute_run v2 (stores, cache, cap, dense, OOM retry, CIs, TTD)
hids/bench/worker.py                seed_everything, worker_main, load_worker_context
hids/bench/scheduler.py             run_parallel (slots, timeouts, watchdog, oom retry, SIGINT)
hids/report/leaderboard.py          + CI columns, tied_with_best
hids/cli.py                         bench plan/run/status flags; per-dataset windowing
```

---

## Stage 1 — Data plumbing and features

### Task 1: Persistent per-dataset sequence stores

**Files:**
- Modify: `hids/features/store.py`, `hids/features/windows.py`, `hids/lineage.py`, `hids/cli.py` (`_cmd_window`)
- Test: `tests/features/test_store.py`, `tests/features/test_windows.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Plan 1 `SequenceStore`, `Seq`, `build_store`, `make_windows`, `cap_windows`, `save_windows`.
- Produces:
  - `store_dir(paths: Paths, experiment: str, dataset: str) -> Path` = `paths.processed / "stores" / experiment / dataset.replace("/", "__")`.
  - `save_store(store: SequenceStore, d: Path) -> str` — writes `codes.npy` (int32), `labels.npy` (int8), `event_idx.npy` (int64), `ts.npy` (int64; 0 where a sequence has no ts), `index.parquet` (`trace_id, tid, offset, length, has_ts`, sorted by key), `meta.json` (`codebook`, `trace_meta`, `content_hash`). Writes into `d.parent / (d.name + ".tmp")`, then replaces `d`. Returns `content_hash` = sha256 over the four arrays' bytes, the index file and the codebook JSON.
  - `load_store(d: Path) -> SequenceStore` — arrays opened with `np.load(mmap_mode="r")`; each `Seq` holds views (no copies); `ts` is `None` when `has_ts` is false.
  - `window_ts(store: SequenceStore, windows: pl.DataFrame) -> list[np.ndarray]` — like `window_codes` but timestamp slices; raises `ValueError("window … has no timestamps")` for a sequence without ts.
  - `save_windows(paths, experiment, w, df, store_hashes: dict[str, str])` — lineage gains `"store_hashes"`; `stale_windows` also returns True when any listed store's `meta.json` `content_hash` differs or is missing.
  - `hids window` builds, saves and windows **one dataset at a time** (`build_store` on that dataset's trace ids), then concatenates per window size, caps, and saves.

- [ ] **Step 1: Write failing tests**

```python
def test_store_roundtrip_mmap(tmp_path, small_store):          # small_store: 3 traces, one without ts
    h = save_store(small_store, tmp_path / "s")
    back = load_store(tmp_path / "s")
    assert back.codebook == small_store.codebook and back.trace_meta == small_store.trace_meta
    for k, s in small_store.seqs.items():
        b = back.seqs[k]
        assert np.array_equal(b.codes, s.codes) and np.array_equal(b.labels, s.labels)
        assert (b.ts is None) == (s.ts is None)
        assert isinstance(b.codes, np.memmap)            # slices of a memmap stay memmaps (no copy)
    assert h == json.loads((tmp_path / "s/meta.json").read_text())["content_hash"]

def test_save_store_replaces_atomically(tmp_path, small_store):  # second save over existing dir works; no *.tmp left
def test_window_ts_slices_and_rejects_missing(small_store):     # ts slice equals seq.ts[s:e]; trace without ts -> ValueError
def test_per_dataset_windowing_matches_all_at_once(tmp_path):    # synthetic 2-dataset events: concatenated per-dataset windows == Plan 1 single-store windows (window_id order-insensitive)
def test_stale_when_store_changes(tmp_path):                     # rewrite a store with different codes -> stale_windows True
```

- [ ] **Step 2: Run** — `uv run pytest tests/features tests/test_cli.py -v` → new tests FAIL.
- [ ] **Step 3: Implement** per Interfaces.
- [ ] **Step 4: Run** — `uv run pytest -v` → all PASS (Plan 1 tests included).
- [ ] **Step 5: Commit** — `git commit -m "feat(features): persistent mmap sequence stores, per-dataset windowing"`

---

### Task 2: Feature sets F2, F3, F5

**Files:**
- Create: `hids/features/ngram.py`, `hids/features/timing.py`
- Modify: `hids/features/build.py`
- Test: `tests/features/test_feature_sets.py`

**Interfaces:**
- Produces:
  - `NgramVectorizer(top_k: int)` (F2) — `fit(X: list[np.ndarray])`: counts 2-grams and 3-grams per window; vocabulary = `top_k` n-grams by document frequency over training rows, ties broken by ascending n-gram key; `transform` → `scipy.sparse.csr_matrix` float32 of raw counts, columns in vocabulary order; unseen n-grams dropped. N-gram key (int64): 2-gram `(1 << 60) | a << 20 | b`, 3-gram `(2 << 60) | a << 40 | b << 20 | c`; `fit` raises if any code ≥ 2²⁰.
  - `TfidfNgram(top_k: int)` (F3) — `NgramVectorizer` followed by `TfidfTransformer(smooth_idf=True, norm="l2")` fit on the F2 training matrix; output CSR float32.
  - `TimingFeatures()` (F5) — stateless; input `list[np.ndarray]` of int64 ns timestamps; 9 columns in order: `log1p` of Δt mean, std, min, p50, p90, p99, max (Δt = `np.diff(ts)` clipped at 0); `calls_per_s = (n − 1) / duration_s` (0 if `duration_s == 0`); `duration_s = (ts[-1] − ts[0]) / 1e9`. Dense float32.
  - `FEATURE_SETS["F2"|"F3"|"F5"]`, and `FEATURE_INPUT: dict[str, str]` = `"ts"` for F5, `"codes"` otherwise. `build_features(fs, w, X_train, X_val, X_test, top_k)` passes `cfg.ngram_top_k` to F2/F3.

- [ ] **Step 1: Write failing tests**

```python
def test_f2_topk_by_document_frequency():
    tr = [np.array([1,2,1,2]), np.array([1,2,3]), np.array([3,3,3])]
    v = NgramVectorizer(top_k=2).fit(tr)
    # DF: (1,2)=2 docs, (3,3)=1, (2,1)=1, (2,3)=1, (1,2,1)=1, ... -> top-2 = (1,2) then smallest key among DF=1
    X = v.transform(tr)
    assert sp.isspmatrix_csr(X) and X.dtype == np.float32 and X.shape == (3, 2)
    assert X[0, 0] == 2 and X[1, 0] == 1 and X[2, 0] == 0

def test_f2_train_only():                       # mutate val/test lists -> vocab_ and train matrix unchanged
def test_f3_matches_sklearn_tfidf():            # == TfidfTransformer(smooth_idf=True, norm="l2").fit_transform(F2 train)
def test_f3_unseen_row_is_zero():               # Review Focus 2
    t = TfidfNgram(top_k=10).fit([np.array([1,2,3,1,2,3])])
    row = t.transform([np.array([7,8,9,7])]).toarray()
    assert np.all(row == 0) and np.isfinite(row).all()

def test_f5_values():
    ts = np.array([0, 1_000_000_000, 3_000_000_000], dtype=np.int64)    # gaps 1 s, 2 s
    f = TimingFeatures().fit([ts]).transform([ts])[0]
    assert f[0] == pytest.approx(np.log1p(1.5e9)) and f[2] == pytest.approx(np.log1p(1e9))
    assert f[7] == pytest.approx(2 / 3.0) and f[8] == pytest.approx(3.0)

def test_f5_zero_duration_is_finite():          # Review Focus 1
    f = TimingFeatures().fit([]).transform([np.full(12, 5, np.int64)])
    assert np.isfinite(f).all() and f[0, 7] == 0.0
```

- [ ] **Step 2: Run** — `uv run pytest tests/features/test_feature_sets.py -v` → FAIL.
- [ ] **Step 3: Implement** — F2 counting with `np.unique(keys, return_counts=True)` per window; build CSR from (row, col, count) triplets, no Python loop over events.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(features): F2 n-gram, F3 TF-IDF and F5 timing feature sets"`

---

### Task 3: Training cap, dense conversion, sparse-aware preprocessing

**Files:**
- Create: `hids/bench/prep.py`
- Modify: `hids/models/spec.py`, `configs/benchmark.yaml`, `hids/config.py`
- Test: `tests/bench/test_prep.py`, `tests/models/test_registry.py`

**Interfaces:**
- Produces:
  - Config: `slow_train_cap: int = 20000`, `gp_train_cap: int = 5000`.
  - `apply_train_cap(fit: pl.DataFrame, cap: int | None, seed: int, stratify: bool) -> tuple[pl.DataFrame, str | None]` — returns `(fit, None)` when `cap is None` or `fit.height <= cap`; otherwise samples exactly `cap` rows with `np.random.default_rng(seed)`; with `stratify`, per-label counts = `floor(cap × n_label / n)` with the remainder going to the largest classes, at least 1 row per present label; rows keep their original order; second value = first 16 hex of sha256 over the sorted sampled `window_id`s joined by `"\n"`.
  - `densify(mats: list, limit: int) -> list | None` — unchanged if none is sparse; `None` when `sum(rows) × n_features > limit`; else `.toarray()` on each.
  - `make_detector(spec, seed, sparse: bool = False, batch_size: int | None = None) -> tuple[Detector, str]` — scaler is `MaxAbsScaler` when `sparse` (preprocessing tag `"maxabs_scaler"`), else `StandardScaler` (`"standard_scaler"`); PCA only when not sparse; `batch_size` passed as `factory(seed, batch_size)` only for `device == "gpu"` specs.

- [ ] **Step 1: Write failing tests**

```python
def test_cap_noop_below_cap():               # 10 rows, cap 20 -> same frame, None
def test_cap_stratified_exact_and_seeded():
    fit = pl.DataFrame({"window_id": [f"w{i}" for i in range(100)], "label": [1]*10 + [0]*90})
    a, ha = apply_train_cap(fit, 20, 42, stratify=True)
    b, hb = apply_train_cap(fit, 20, 42, stratify=True)
    assert a.height == 20 and (a["label"] == 1).sum() == 2 and a.equals(b) and ha == hb and len(ha) == 16
    assert a["window_id"].to_list() == sorted(a["window_id"].to_list(), key=lambda s: int(s[1:]))
def test_cap_keeps_rare_class():             # 1 positive of 1000, cap 10 -> positive kept
def test_densify_limits():                   # sparse 10x5 + 5x5 with limit 74 -> None; limit 75 -> dense arrays
def test_make_detector_sparse_uses_maxabs(): # sk_logreg_l2, sparse=True -> "maxabs_scaler"
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `uv run pytest tests/bench/test_prep.py tests/models -v` → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(bench): training cap, dense conversion and sparse-aware scaling"`

---

### Task 4: Feature cache with file lock (ADR-0014)

**Files:**
- Create: `hids/features/cache.py`
- Test: `tests/features/test_cache.py`

**Interfaces:**
- Produces:
  - `CacheKey` frozen dataclass: `code_version, experiment, dataset, splits_hash, windows_hash, window_size, feature_set, paradigm, cap_hash` (`cap_hash = "none"` when uncapped); `digest() -> str` = sha256 of the sorted-key JSON.
  - `FeatureCache(root: Path)` (root = `paths.cache / "features"`):
    - `get_or_build(key: CacheKey, build: Callable[[], tuple[Xtr, Xva, Xte, transformer]]) -> tuple[Xtr, Xva, Xte, bool]` — the bool is True when `build` ran. Holds `fcntl.flock(LOCK_EX)` on `root/<digest>.lock` while checking and building; builds into `root/<digest>.tmp/`, then `os.replace` to `root/<digest>/`. Entry files: `X_{train,val,test}.npy` (dense) or `.npz` (`scipy.sparse.save_npz`), `transformer.pkl`, `meta.json` (the key fields).
    - `clean_tmp() -> int` — removes `*.tmp` dirs left by killed workers.
    - `prune(code_version: str) -> int` — deletes entries whose `meta.json` `code_version` differs.

- [ ] **Step 1: Write failing tests**

```python
def test_hit_does_not_rebuild(tmp_path):      # second get_or_build with same key -> built False, arrays equal
def test_code_version_change_forces_refit(tmp_path):
    c, calls = FeatureCache(tmp_path), []
    def build(): calls.append(1); return np.ones((2, 2)), np.ones((1, 2)), np.ones((1, 2)), {"v": 1}
    c.get_or_build(KEY, build); c.get_or_build(replace(KEY, code_version="other"), build)
    assert len(calls) == 2
def test_window_file_change_forces_refit(tmp_path):   # same, varying windows_hash; also paradigm and cap_hash
def test_sparse_roundtrip(tmp_path):                  # CSR in -> CSR out, equal, float32 kept
def test_concurrent_requests_build_once(tmp_path):    # 2 spawned processes, build sleeps 1 s and appends to a file -> file has 1 line
def test_lock_released_when_holder_killed(tmp_path):  # holder process SIGKILLed mid-build -> next get_or_build builds; *.tmp removed by clean_tmp
def test_prune_old_code_versions(tmp_path)
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `uv run pytest tests/features/test_cache.py -v` → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(features): file-locked feature cache keyed by code and data hashes"`

---

## Stage 2 — Models (82)

### Task 5: Supervised tabular catalog (34)

**Files:**
- Create: `hids/models/catalog_supervised.py`
- Modify: `hids/models/registry.py`
- Test: `tests/models/test_registry.py`

**Interfaces:**
- Produces: `supervised_specs(cfg: Config) -> list[ModelSpec]`, in this order (all `paradigm="supervised"`, `modality="tabular"`, `device="cpu"`; inputs `{F1,F2,F3,F5}` unless stated; `train_cap = cfg.slow_train_cap` for every `slow`, `cfg.gp_train_cap` for GP; `class_weight="balanced"` and `supports_class_weight=True` where marked **cw**; **sc** = `needs_scaling`; **do** = `dense_only`):

| name | estimator (non-default args) | flags | cost |
|---|---|---|---|
| sk_logreg_l2 | LogisticRegression(max_iter=1000) | cw sc | fast |
| sk_logreg_l1 | LogisticRegression(penalty="l1", solver="saga", max_iter=1000) | cw sc | fast |
| sk_ridge | RidgeClassifier() | cw sc | fast |
| sk_sgd_hinge | SGDClassifier(loss="hinge") | cw sc | fast |
| sk_sgd_modhuber | SGDClassifier(loss="modified_huber") | cw sc | fast |
| sk_perceptron | Perceptron() | cw sc | fast |
| sk_linear_svc | LinearSVC() | cw sc | fast |
| sk_lda | LinearDiscriminantAnalysis() | sc do | fast |
| sk_qda | QuadraticDiscriminantAnalysis() | sc do `needs_pca` | fast |
| sk_gaussian_nb | GaussianNB(); inputs `{F1,F5}` | do | fast |
| sk_multinomial_nb | MultinomialNB(); inputs `{F1,F2,F3}` | — | fast |
| sk_complement_nb | ComplementNB(); inputs `{F1,F2,F3}` | — | fast |
| sk_bernoulli_nb | BernoulliNB(); inputs `{F1,F2,F3}` | — | fast |
| sk_knn5 | KNeighborsClassifier(n_neighbors=5) | sc | slow |
| sk_knn15_dist | KNeighborsClassifier(n_neighbors=15, weights="distance") | sc | slow |
| sk_nearest_centroid | NearestCentroid() | sc | fast |
| sk_svc_rbf | SVC(kernel="rbf") | cw sc | slow |
| sk_svc_poly | SVC(kernel="poly") | cw sc | slow |
| sk_nusvc | NuSVC() | cw sc | slow |
| sk_gaussian_process | GaussianProcessClassifier() | sc do | slow |
| sk_decision_tree | DecisionTreeClassifier() | cw | fast |
| sk_extra_tree | ExtraTreeClassifier() | cw | fast |
| sk_random_forest | RandomForestClassifier(n_jobs=1) | cw | medium |
| sk_extra_trees | ExtraTreesClassifier(n_jobs=1) | cw | medium |
| sk_adaboost | AdaBoostClassifier() | — | medium |
| sk_gradient_boosting | GradientBoostingClassifier() | — | medium |
| sk_hist_gb | HistGradientBoostingClassifier() | cw do | medium |
| sk_bagging_dt | BaggingClassifier(DecisionTreeClassifier(), n_jobs=1) | — | medium |
| sk_stacking | StackingClassifier([("lr", LogisticRegression(max_iter=1000)), ("rf", RandomForestClassifier(n_jobs=1)), ("hgb", HistGradientBoostingClassifier())], final_estimator=LogisticRegression(max_iter=1000), n_jobs=1) | do | medium |
| xgb_classifier | XGBClassifier(n_jobs=1) | — | medium |
| lgbm_classifier | LGBMClassifier(n_jobs=1, verbose=-1) | cw | medium |
| cat_classifier | CatBoostClassifier(thread_count=1, verbose=0, auto_class_weights="Balanced") | cw do | medium |
| sk_mlp_small | MLPClassifier(hidden_layer_sizes=(64,)) | sc | medium |
| sk_mlp_large | MLPClassifier(hidden_layer_sizes=(256, 128)) | sc | medium |

  Families: linear (first 9), naive_bayes, neighbors, kernel, tree, ensemble (RF…Stacking), boosting, neural. `registry.get_registry` concatenates catalogs; this task keeps the existing unsupervised/sequence entries until Tasks 6–8 replace them.

- [ ] **Step 1: Write failing tests**

```python
SUP_TAB = [<the 34 names above, in order>]
def test_supervised_tabular_catalog():
    specs = supervised_specs(load_config())
    assert [s.name for s in specs] == SUP_TAB
    assert Counter(s.family for s in specs) == {"linear": 9, "naive_bayes": 4, "neighbors": 3, "kernel": 4,
        "tree": 2, "ensemble": 7, "boosting": 3, "neural": 2}
    by = {s.name: s for s in specs}
    assert {n for n, s in by.items() if s.dense_only} == {"sk_lda", "sk_qda", "sk_gaussian_nb",
        "sk_gaussian_process", "sk_hist_gb", "sk_stacking", "cat_classifier"}
    assert {n for n, s in by.items() if s.cost == "slow"} == {"sk_knn5", "sk_knn15_dist", "sk_svc_rbf",
        "sk_svc_poly", "sk_nusvc", "sk_gaussian_process"}
    assert by["sk_gaussian_process"].train_cap == 5000 and by["sk_knn5"].train_cap == 20000
    assert by["sk_qda"].needs_pca and not by["sk_multinomial_nb"].needs_scaling

@pytest.mark.parametrize("name", SUP_TAB)
def test_supervised_contract_dense_and_sparse(name):   # fit/score finite float64 (60,) on dense; also on CSR when not dense_only
def test_single_thread_params():                       # every estimator param named n_jobs/thread_count/nthread (recursively via get_params) is 1
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `uv run pytest tests/models -v` → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(models): 34-model supervised tabular catalog"`

---

### Task 6: Unsupervised tabular catalog (36, PyOD)

**Files:**
- Create: `hids/models/catalog_unsupervised.py`
- Modify: `pyproject.toml`/`uv.lock` (`uv add combo suod tqdm`), `hids/models/registry.py`, `docs/ADR.md` (ADR-0012: "PyOD 2.x" → "PyOD ≥ 2 (3.6 locked)")
- Test: `tests/models/test_registry.py`

**Interfaces:**
- Produces: `unsupervised_specs(cfg) -> list[ModelSpec]` (all `paradigm="unsupervised"`, `modality="tabular"`, `dense_only=True`, inputs `{F1,F5}` except the 10 proximity models `{F1,F2,F3,F5}`; `random_state=seed`, `n_jobs=1` where accepted; GPU models pass `device="cuda"` and `batch_size` where the constructor accepts them; **sc** = `needs_scaling`):

| family | name → PyOD class (args) | flags / cost |
|---|---|---|
| proximity | pyod_knn → KNN(method="largest"), pyod_avgknn → KNN(method="mean"), pyod_medknn → KNN(method="median"), pyod_lof → LOF, pyod_cblof → CBLOF, pyod_lunar → LUNAR, pyod_inne → INNE | sc, medium (INNE fast) |
| proximity | pyod_cof → COF, pyod_sod → SOD, pyod_abod → ABOD(method="fast") | sc, slow |
| probabilistic | pyod_ecod → ECOD, pyod_copod → COPOD, pyod_hbos → HBOS, pyod_gmm5 → GMM(n_components=5), pyod_qmcd → QMCD | fast |
| probabilistic | pyod_sampling → Sampling (sc, fast), pyod_mcd → MCD (sc, `needs_pca`, fast), pyod_kde → KDE (sc, slow), pyod_sos → SOS (sc, slow) | |
| linear | pyod_pca → PCA (fast); pyod_kpca → KPCA, pyod_ocsvm → OCSVM, pyod_lmdd → LMDD (sc, slow) | |
| ensemble_od | pyod_iforest → IForest, pyod_loda → LODA (fast); pyod_feature_bagging → FeatureBagging, pyod_suod → SUOD, pyod_lscp → LSCP([LOF(n_neighbors=k) for k in (15, 20, 25, 35)]) (medium); pyod_dif → DIF (device gpu, medium) | |
| deep_od | pyod_autoencoder → AutoEncoder, pyod_vae → VAE, pyod_deepsvdd → DeepSVDD, pyod_alad → ALAD (medium); pyod_anogan → AnoGAN, pyod_so_gaal → SO_GAAL, pyod_mo_gaal → MO_GAAL (slow) — all device gpu | |

  If DeepSVDD's constructor requires `n_features`, its factory returns a thin wrapper that constructs the PyOD object in `fit` with `n_features=X.shape[1]`. Every `slow` model gets `train_cap = cfg.slow_train_cap`. GPU factories take `(seed, batch_size=None)`; `None` keeps the library default.

- [ ] **Step 1: Write failing tests**

```python
UNSUP_TAB = [<the 36 names, in table order>]
def test_unsupervised_tabular_catalog():
    specs = unsupervised_specs(load_config())
    assert [s.name for s in specs] == UNSUP_TAB
    assert Counter(s.family for s in specs) == {"proximity": 10, "probabilistic": 9, "linear": 4,
        "ensemble_od": 6, "deep_od": 7}
    assert all(s.dense_only for s in specs)
    assert {s.name for s in specs if s.device == "gpu"} == {"pyod_dif", "pyod_autoencoder", "pyod_vae",
        "pyod_deepsvdd", "pyod_alad", "pyod_anogan", "pyod_so_gaal", "pyod_mo_gaal"}

@pytest.mark.parametrize("name", [n for n in UNSUP_TAB if REGISTRY[n].device == "cpu"])
def test_unsupervised_cpu_contract(name)               # finite float64 (60,)
@pytest.mark.gpu
@pytest.mark.parametrize("name", [n for n in UNSUP_TAB if REGISTRY[n].device == "gpu"])
def test_unsupervised_gpu_contract(name)               # skipped without CUDA
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (first `uv add combo suod tqdm`; confirm `uv run python -c "from pyod.models.suod import SUOD; from pyod.models.auto_encoder import AutoEncoder"` exits 0). **Step 4: Run** `uv run pytest tests/models -v` → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(models): 36-model unsupervised PyOD catalog"`

---

### Task 7: Classic HIDS baselines: t-STIDE, Markov chain, HMM

**Files:**
- Modify: `hids/models/sequence_baselines.py`, `configs/benchmark.yaml`, `hids/config.py`
- Test: `tests/models/test_sequence_baselines.py` (rename of `test_stide.py`)

**Interfaces:**
- Produces (all `fit(X int32[n, W])`, `score(X) -> float64[n]`, PAD = 0 ignored everywhere):
  - Config: `tstide_rare_freq: 0.00001`, `hmm_states: 16`.
  - `TStide(k: int, rare_freq: float)` — like `Stide`, but k-grams whose training count ÷ total training k-grams `< rare_freq` count as unseen.
  - `MarkovChain()` — `V = max(training id) + 1` (≥ 2); transition counts over consecutive non-PAD pairs; add-one smoothing per row; ids ≥ V map to UNK (1) at score time; score = mean −log P over the window's transitions (0.0 if none).
  - `HmmDetector(n_states: int, seed: int)` — `hmmlearn.hmm.CategoricalHMM(n_components=n_states, random_state=seed, n_features=V)` fit on the concatenated non-PAD training sequences with `lengths`; after fit, `emissionprob_ = (emissionprob_ + 1e-6)` row-renormalised; ids ≥ V map to 1; score = −`score(window)` ÷ n_non_pad.

- [ ] **Step 1: Write failing tests**

```python
def test_tstide_rare_counts_as_unseen():
    X = np.array([[2,3,2,3,2,3,2,3,4,5]], np.int32)          # (4,5) seen once among 9 2-grams
    assert TStide(2, rare_freq=0.2).fit(X).score(np.array([[4,5,0]], np.int32))[0] == 1.0
    assert TStide(2, rare_freq=0.01).fit(X).score(np.array([[4,5,0]], np.int32))[0] == 0.0
def test_markov_nll_hand_computed():                         # V=4, train [[2,3,2,3]] -> P(3|2) = (2+1)/(2+4)
    m = MarkovChain().fit(np.array([[2,3,2,3]], np.int32))
    assert m.score(np.array([[2,3]], np.int32))[0] == pytest.approx(-np.log(3/6))
def test_markov_unseen_symbol_finite():                      # Review Focus 3: id 9 never seen
def test_hmm_unseen_symbol_finite():                         # Review Focus 3
    h = HmmDetector(4, 0).fit(np.tile(np.array([2,3,4,5], np.int32), (20, 5)))
    s = h.score(np.array([[2,3,1,9,0,0]], np.int32)); assert np.isfinite(s).all()
def test_hmm_scores_anomaly_higher():                        # periodic train; shuffled window scores above an in-pattern window
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(models): t-STIDE, Markov chain and HMM sequence baselines"`

---

### Task 8: Deep sequence models and the 82-model registry

**Files:**
- Create: `hids/models/deep.py`, `hids/models/catalog_sequence.py`
- Modify: `hids/models/registry.py`, `configs/benchmark.yaml`, `hids/config.py`
- Test: `tests/models/test_deep.py`, `tests/models/test_registry.py`

**Interfaces:**
- Consumes: Task 7 baselines, `cfg.deep`.
- Produces:
  - Config `deep: {epochs: 10, batch_size: 256, lr: 0.001, embed_dim: 64, hidden: 128}` as `Config.deep: dict[str, float]`.
  - `SeqClassifier(arch: str, n_epochs, batch_size, lr, embed_dim, hidden, seed, device, max_len: int = 1000)` — supervised; `arch ∈ {"cnn1d", "lstm", "gru", "bilstm", "tcn", "transformer"}`. `Embedding(V, embed_dim, padding_idx=0)` with `V = max(train id) + 1`; ids ≥ V → 1. Bodies: `cnn1d` two `Conv1d(k=5, padding=2, hidden ch)`+ReLU; `lstm`/`gru` one layer, `bilstm` bidirectional, all via `pack_padded_sequence`, last hidden state; `tcn` three residual blocks, `Conv1d(k=3)` dilations 1, 2, 4, same padding; `transformer` 2 encoder layers, 4 heads, `d_model=embed_dim`, `dim_feedforward=hidden`, learned positions (table size `max_len` = largest configured window size), `src_key_padding_mask`. CNN/TCN re-zero activations at PAD positions after every conv layer; CNN/TCN/Transformer use masked mean-pool over non-PAD positions. No BatchNorm. Head `Linear → 1 logit`; loss `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)` from training labels; Adam; fixed epochs; score = sigmoid(logit).
  - `NextCallDetector(arch: "lstm" | "transformer", top_g, …)` — unsupervised; causal model over the window (DeepLog: 2-layer LSTM; transformer: causal mask) predicting token t from tokens < t; cross-entropy ignoring PAD targets; score = fraction of positions t ∈ [1, n) whose true id is not in the top-`top_g` logits at t (0.0 when n < 2).
  - Both: `fit` seeds torch from `seed`; attribute `batch_size`; inference in batches under `torch.no_grad()`; `torch.cuda.OutOfMemoryError` propagates (the runner retries, Task 9).
  - `sequence_specs(cfg) -> list[ModelSpec]`: supervised `dl_cnn1d, dl_lstm, dl_gru, dl_bilstm, dl_tcn, dl_transformer` (family `neural`, gpu, medium, `supports_class_weight=True`); unsupervised `seq_stide` (fast), `seq_tstide` (fast), `seq_markov` (fast), `seq_hmm` (medium, cpu), `seq_deeplog`, `seq_transformer_nc` (gpu, medium); family `hids_sequence`; all inputs `{F4}`.
  - `REGISTRY` = supervised tabular + `dl_*` + unsupervised tabular + `seq_*` (82).

- [ ] **Step 1: Write failing tests**

```python
def test_registry_is_82():
    assert len(REGISTRY) == 82
    c = Counter((s.paradigm, s.modality) for s in REGISTRY.values())
    assert c == {("supervised","tabular"): 34, ("supervised","sequence"): 6,
                 ("unsupervised","tabular"): 36, ("unsupervised","sequence"): 6}

@pytest.mark.parametrize("arch", ["cnn1d","lstm","gru","bilstm","tcn","transformer"])
def test_scores_ignore_padding(arch):                     # Review Focus 4, CPU
    m = SeqClassifier(arch, n_epochs=1, batch_size=8, lr=1e-3, embed_dim=8, hidden=8, seed=0, device="cpu")
    m.fit(<20 windows W=30 of ids 2..9>, <labels 15x0, 5x1>)
    w = np.array([2,3,4,5,6,7,8,9,2,3,4,5], np.int32)
    a = m.score(np.pad(w, (0, 18))[None]); b = m.score(np.pad(w, (0, 88))[None])   # W=30 vs W=100
    assert a[0] == pytest.approx(b[0], abs=1e-5)

def test_deeplog_learns_cycle():                          # CPU; train on 2..9 cycle; in-cycle window score < 0.2, shuffled > 0.5
def test_seed_reproducible_cpu():                         # same seed -> identical scores on CPU
@pytest.mark.gpu
@pytest.mark.parametrize("name", [<dl_* and seq_deeplog, seq_transformer_nc>])
def test_sequence_gpu_contract(name)                      # finite float64 (60,) on CUDA
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `uv run pytest tests/models -v` → PASS (GPU tests run on this machine).
- [ ] **Step 5: Commit** — `git commit -m "feat(models): deep sequence models; registry complete at 82"`

---

## Stage 3 — Runner, metrics, parallel execution

### Task 9: `execute_run` v2 and the run plan

**Files:**
- Modify: `hids/bench/runner.py`, `hids/bench/provenance.py`, `tests/bench/conftest.py`
- Test: `tests/bench/test_runner.py`, `tests/bench/test_provenance.py`

**Interfaces:**
- Consumes: Tasks 1–8.
- Produces:
  - `RunContext` fields: `paths, cfg, stores: Mapping[str, SequenceStore], windows: dict[int, pl.DataFrame], traces: pl.DataFrame, registry, code_version, is_dirty, fingerprint: dict[int, str], splits, cache: FeatureCache | None, file_hashes: dict[str, str]` (`"splits"`, `f"w{w}"` → sha256 of each file).
  - `execute_run` order: select fit/val/test → `apply_train_cap(fit, spec.train_cap, seed, stratify=supervised)` → features through `ctx.cache.get_or_build(CacheKey(...))` (direct `build_features` when `cache is None`), input chosen by `FEATURE_INPUT` → if `dense_only` and sparse: `densify(..., cfg.dense_limit)`, `None` ⇒ `skipped_memory` → `make_detector(spec, seed, sparse=issparse(Xtr))` → fit/score. GPU spec raising `torch.cuda.OutOfMemoryError`: `torch.cuda.empty_cache()`, rebuild with `batch_size = det.batch_size // 2`, retry once; second OOM ⇒ `oom`. Non-finite val or test score ⇒ `failed`, `error="non_finite_scores"`.
  - New result keys: `train_cap_applied` (bool), `n_threads` (int, 1), `batch_size_used` (int | null; GPU only), `peak_ram_mb` (`ru_maxrss / 1024`), `peak_gpu_ram_mb` (`torch.cuda.max_memory_allocated() / 2**20` if CUDA was initialised, else null).
  - `plan_runs(experiment, datasets, registry, feature_sets, window_sizes, seed, timestamps_ok: bool) -> list[RunSpec]` — drops F5 unless `timestamps_ok`; sorted by (`fast` < `medium` < `slow`, experiment, window size), stable otherwise.
  - `save_plan(paths, experiment, runs, registry, code_version, fingerprint) -> Path` — `results/plan/<experiment>.parquet`: `run_id` + RunSpec fields + `cost`, `device`.

- [ ] **Step 1: Write failing tests**

```python
def test_cap_applied_and_recorded(tiny_ctx)            # registry override with a slow spec, train_cap=10 -> n_train_samples == 10, train_cap_applied
def test_skipped_memory(tiny_ctx)                      # cfg dense_limit=1, pyod_knn on F2 -> "skipped_memory"
def test_non_finite_scores_failed(tiny_ctx)            # spec whose detector returns nan -> failed, error == "non_finite_scores"
def test_gpu_oom_retry_halves_batch(tiny_ctx)          # fake gpu spec raising OutOfMemoryError when batch_size > 8 (default 16) -> ok, batch_size_used == 8
def test_gpu_double_oom_is_oom(tiny_ctx)               # always raises -> status "oom"
def test_cache_shared_between_models(tiny_ctx_cached)  # two F1 unsupervised runs -> one cache entry, second built == False
def test_f5_dropped_without_timestamps():
    runs = plan_runs("E2", ["adfa"], REGISTRY, ["F1","F5"], [100], 42, timestamps_ok=False)
    assert {r.feature_set for r in runs} == {"F1"}
def test_plan_order_by_cost():                         # all fast before medium before slow
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (update `tiny_ctx` fixtures to the new `RunContext`; add `tiny_ctx_cached` = `tiny_ctx` with `cache=FeatureCache(tmp_path / "cache")`). **Step 4: Run** `uv run pytest tests/bench -v` → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(bench): runner with cache, training cap, dense limit and GPU OOM retry"`

---

### Task 10: Full metrics — time to detect, grouped bootstrap, ties

**Files:**
- Create: `hids/bench/bootstrap.py`
- Modify: `hids/bench/metrics.py`, `hids/bench/runner.py`, `hids/report/leaderboard.py`
- Test: `tests/bench/test_bootstrap.py`, `tests/bench/test_metrics.py`, `tests/report/test_leaderboard.py`

**Interfaces:**
- Produces:
  - `time_to_detect(test: pl.DataFrame, scores, thr, traces: pl.DataFrame) -> dict` — over `role == "attack"` recordings with non-null `exploit_start_ts`; per recording the first flagged label-1 window by `end_idx`; seconds `(end_ts − exploit_start_ts) / 1e9`, calls `end_idx − exploit_start_idx`; returns `ttd_s_median, ttd_s_p90, ttd_calls_median, ttd_calls_p90` (null when no detection or no exploit times, e.g. ADFA).
  - `bootstrap_groups(test: pl.DataFrame) -> np.ndarray` — `trace_id`; for `source == "local"` rows `f"{session_id}|{start_ts // 600_000_000_000}"`.
  - `grouped_bootstrap(scores, labels, groups, metrics: dict[str, Callable[[s, y], float | None]], n: int, seed: int) -> dict[str, tuple[float | None, float | None]]` — resample groups with replacement `n` times (`default_rng(seed)`); metric values that are `None` are skipped; 2.5 / 97.5 percentiles; `(None, None)` when fewer than 2 valid resamples.
  - Runner: `pr_auc`, `roc_auc`, `tpr_at_fpr`, `fpr_test_at_fpr` get `_ci_low`/`_ci_high` (`cfg.bootstrap_resamples`, `cfg.seed`; τ_fpr fixed); TTD keys with suffix `_at_fpr` / `_at_f1`.
  - Leaderboards add `pr_auc_ci_low, pr_auc_ci_high, tied_with_best` (`pr_auc_ci_high ≥ pr_auc_ci_low` of the top PR-AUC row in the same file).

- [ ] **Step 1: Write failing tests**

```python
def test_ttd_hand_computed():                 # one attack trace, exploit at ts=10 s / idx=50; flagged label-1 windows end at 12 s/idx 80 and 15 s/idx 99 -> 2.0 s, 30 calls
def test_ttd_null_for_adfa()                  # exploit_start_ts null -> all four keys None
def test_bootstrap_resamples_groups_not_windows():
    # 2 groups: group A all positives scored high, group B all negatives low; any resample with both groups -> AUC 1
    lo, hi = grouped_bootstrap(s, y, g, {"roc": roc_or_none}, 200, 0)["roc"]
    assert lo == hi == 1.0
def test_bootstrap_ci_contains_point_estimate()   # random data, CI brackets the full-sample PR-AUC
def test_bootstrap_seeded()                       # same seed -> same CI
def test_tied_with_best():                        # rows (0.9, ci .85–.95), (0.86, ci .80–.86), (0.7, ci .60–.80) -> [True, True, False]
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (vectorise: precompute per-group index arrays once). **Step 4: Run** `uv run pytest tests/bench tests/report -v` → PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(bench): time to detect, grouped bootstrap CIs and leaderboard ties"`

---

### Task 11: Process-per-run scheduler

**Files:**
- Create: `hids/bench/worker.py`, `hids/bench/scheduler.py`, `tests/bench/fake_exec.py`
- Modify: `configs/benchmark.yaml`, `hids/config.py` (`watchdog_interval_s: 2`), `docs/SPEC.md` §12.2 first bullet, `docs/ADR.md` ADR-0013 (see Step 3)
- Test: `tests/bench/test_scheduler.py`

**Interfaces:**
- Consumes: Task 9 `execute_run`, `_row`, `atomic_write_parquet`.
- Produces:
  - `JobContext` frozen, picklable: `root: str, experiment: str, code_version: str, is_dirty: bool, fingerprint: dict[int, str]`.
  - `seed_everything(seed: int)` — `random`, NumPy, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `torch.set_num_threads(1)`.
  - `load_worker_context(job, dataset, window_size) -> RunContext` — loads config, that dataset's store (`load_store`), that window file, traces, splits, `FeatureCache`.
  - `worker_main(spec: RunSpec, job: JobContext, execute: str, attempt: int)` — redirects fds 1/2 to `results/logs/<run_id>.log`; imports `execute` (`"module:function"`); writes `results/runs/<run_id>.parquet` (+ scores) atomically with `attempt`; exit 0.
  - `run_parallel(runs, job, cfg: Config, *, workers: int, slow_workers: int, execute: str = "hids.bench.runner:execute_run", retry_failed: bool = False, available_bytes: Callable[[], int] = <psutil available>) -> BatchSummary` — sets the thread env vars, then starts one `multiprocessing.get_context("spawn").Process` per run. Slots: ≤ `workers` CPU runs, of which ≤ `slow_workers` slow; ≤ 1 GPU run (not counted in `workers`); picks the first eligible run in plan order. Polls every `cfg.watchdog_interval_s`:
    - over `cfg.timeouts_s[cost]` ⇒ kill, row `timeout`;
    - `available_bytes() < mem_floor_gb × 2³⁰` ⇒ kill the active worker with the largest RSS, row `oom` (attempt 1), queue it; queued runs rerun at the end one at a time with nothing else active (`attempt=2`; a second kill ⇒ `oom`, final);
    - exited without a result file: exit code `-SIGKILL` not sent by us ⇒ treated as watchdog `oom`; any other ⇒ `failed`, `error = f"worker exited with code {code}"`.
  - Skips runs whose result file exists unless `retry_failed` and status ∈ {failed, timeout, oom} (rerun with `attempt + 1`). Deletes `results/**/*.tmp` and calls `FeatureCache.clean_tmp()` and `prune(code_version)` at start. Appends `{ts, run_id, model, event, status}` lines to `results/logs/bench.jsonl`.
  - SIGINT/SIGTERM: stop scheduling, terminate then kill active workers, write nothing for them, raise `KeyboardInterrupt`.
  - Rows written by the parent (timeout/oom/crash) use `_row`, which now accepts any object with `registry, code_version, is_dirty, fingerprint`.

- [ ] **Step 1: Write failing tests** — `tests/bench/fake_exec.py` holds top-level fake executors (`ok`, `sleep_forever`, `raise_error`, `segfault` via `os.kill(os.getpid(), SIGSEGV)`, `self_sigkill`, `record_interval` that appends `(model, start, end)` to a file); tests use tiny timeouts via config overrides and real model names for cost/device.

```python
def test_exception_failed_batch_continues(tmp_path)     # 3 runs, middle raises -> statuses ok, failed, ok
def test_timeout(tmp_path)                              # timeouts_s fast=1, sleep_forever -> "timeout"
def test_worker_crash_becomes_failed(tmp_path)          # Review Focus 5: segfault -> failed, "worker exited with code -11"
def test_external_sigkill_becomes_oom(tmp_path)         # Review Focus 5: self_sigkill twice -> oom, attempt 2
def test_watchdog_oom_then_solo_retry(tmp_path)         # available_bytes low for the first 2 polls -> oom row, then retry ok with attempt 2 and no overlap with other runs
def test_slow_and_gpu_limits(tmp_path)                  # 6 slow runs, slow_workers=2; 3 gpu runs -> never > 2 slow, never > 1 gpu overlapping (from record_interval)
def test_sigint_writes_nothing_and_kills_workers(tmp_path)   # run in subprocess, SIGINT after start -> exit != 0, no rows, no live children
def test_resume_and_retry_failed(tmp_path)              # rerun skips all; retry_failed reruns only failed, attempt 2
def test_cpu_rerun_reproduces_metrics(tmp_path)         # real execute_run on tiny data twice in fresh processes -> identical metric columns (SPEC §12.7)
```

- [ ] **Step 2: Run** — `uv run pytest tests/bench/test_scheduler.py -v` → FAIL.
- [ ] **Step 3: Implement.** Update SPEC §12.2 first bullet to: "Each run executes in a freshly spawned worker process (one `multiprocessing` spawn-context `Process` per run, so a single run can be killed on timeout or memory pressure without disturbing others)." Add the same sentence as an implementation note to ADR-0013.
- [ ] **Step 4: Run** → PASS; then `uv run pytest -v` → all PASS.
- [ ] **Step 5: Commit** — `git commit -m "feat(bench): process-per-run scheduler with timeouts, memory watchdog and GPU slot"`

---

### Task 12: CLI for full runs

**Files:**
- Modify: `hids/cli.py`, `tests/e2e/test_smoke.py`
- Test: `tests/test_cli.py`, `tests/e2e/test_smoke.py`

**Interfaces:**
- Consumes: Tasks 9, 11.
- Produces:
  - `DEFAULT_FEATURE_SETS = {"E1": ["F1","F2","F3","F4","F5"], "E2": ["F1","F2","F3","F4"], "E3": ["F1","F2","F3","F4","F5"]}`; `timestamps_ok` read from `sources.parquet` for the experiment's sources.
  - `hids bench plan --experiment X` — writes the plan file; prints the run count, then counts by `(cost, device)`.
  - `hids bench run --experiment X [--workers N] [--retry-failed] [--only-fast] [--allow-dirty] [--models …] [--feature-sets …] [--window-sizes …]` — `--workers` default `cfg.cpu_workers`; `--only-fast` keeps `cost == "fast"`; builds `JobContext` and calls `run_parallel`; Ctrl-C ⇒ exit 130.
  - `hids bench status --experiment X` — compacts results; prints per status counts and `remaining = planned − finished` against the plan file.

- [ ] **Step 1: Write failing tests**

```python
def test_bench_plan_writes_file_and_counts(synthetic_root, capsys)   # plan file exists; output has "runs" and per-cost lines
def test_bench_status_remaining(synthetic_root, capsys)              # after --only-fast run: remaining == planned - fast count
def test_only_fast(synthetic_root)                                    # every result row's model has cost "fast"
```

  Update the e2e smoke test to run `hids bench run … --workers 2` and assert that a second `bench run` executes 0 runs and leaves `runs.parquet` metrics identical.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `uv run pytest -v` → all PASS, including `-m e2e`.
- [ ] **Step 5: Commit** — `git commit -m "feat(cli): bench plan/run/status for parallel full-grid runs"`

---

## Stage 4 — Milestones

### Task 13: E2 full grid on ADFA-LD (M2a)

**Files:**
- Create: `docs/runs/<date>-m2-e2.md`

- [ ] **Step 1: Prepare** — clean tree; `uv run hids split --experiment E2 && uv run hids window --experiment E2` (all four window sizes) → exit 0.
- [ ] **Step 2: Plan** — `uv run hids bench plan --experiment E2` → record the run count and the `(cost, device)` breakdown.
- [ ] **Step 3: Fast pass** — `uv run hids bench run --experiment E2 --only-fast` → exit 0; `uv run hids bench status --experiment E2` shows no `failed` caused by our code (inspect every `failed` error; fix bugs with a unit test first in the owning task's test file, commit, rerun).
- [ ] **Step 4: Full run** — `uv run hids bench run --experiment E2` → exit 0; status shows `remaining: 0`.
- [ ] **Step 5: Reproducibility (acceptance 8)** — delete the result files of 3 CPU runs (one per cost class) and 1 GPU run, rerun; CPU metrics identical, GPU PR-AUC within ±0.005.
- [ ] **Step 6: Report** — `uv run hids report`; write `docs/runs/<date>-m2-e2.md`: runs by status, wall-clock, peak RAM, top 5 per modality × window size by PR-AUC with CIs and ties, every `failed`/`timeout`/`oom` with its cause, and reproducibility results.
- [ ] **Step 7: Commit** — `git commit -m "docs: record M2a E2 full-grid run (ADFA-LD)"`

---

### Task 14: LID-DS 2021 ingest and E1 full grid (M2b)

**Files:**
- Modify: `docs/SPEC.md` §3.2 (if LID-DS fields differ), `docs/PRD.md` §10 (license)
- Create: `docs/runs/<date>-m2-e1.md`

- [ ] **Step 1: Confirm download** (Human-Gated Action 1) — `uv run hids data verify` → LID-DS per-scenario counts printed, exit 0.
- [ ] **Step 2: Validate the parser on real data** (Plan 1 Task 6 Step 5) — print the first 5 parsed rows of one real `.sc` and its `exploit_start_ns`: integer ns timestamps, names in the expected column, exploit time inside the recording. If the field order differs, fix `parse_sc_line` and its test first, then update the SPEC §3.2 footnote; record whether `ppid`/`exe` exist.
- [ ] **Step 3: Ingest** — `uv run hids ingest lidds` → exit 0; `traces_failed / total ≤ 1%`; zero numeric syscall names.
- [ ] **Step 4: Split, window, plan** — `uv run hids split --experiment E1 && uv run hids window --experiment E1 && uv run hids bench plan --experiment E1`; confirm F5 is planned (LID-DS has timestamps) and supervised runs exist only for scenarios with ≥ 3 attack recordings.
- [ ] **Step 5: Run** — `--only-fast` pass first (as Task 13 Step 3), then the full run → `remaining: 0`.
- [ ] **Step 6: Report and commit** — `uv run hids report`; `docs/runs/<date>-m2-e1.md` with the same sections as M2a plus per-scenario time to detect; `git commit -m "docs: record M2b E1 full-grid run (LID-DS 2021)"`.

---

## Later plan

| Plan | Scope (SPEC refs) | Milestone |
|---|---|---|
| **Plan 3 — Local machine, leakage, report** | `record.sh`, `validate_session.py`, manifest (§4.2–4.4); `scap_to_text` integration; ≥ 5 sessions; E3, E3-ctrl, E4 + alias map (§9.1); L1–L4 (§9.2) with planted-leak and shuffled-label self-tests; false alarms/hour; HTML report and rank matrix (§11) | **M3, M4** |
