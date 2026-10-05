# Architecture Decision Records — miniHids Phase 1

Format per record: **Status · Context · Decision · Alternatives · Consequences**.
Related: [PRD.md](PRD.md) · [HLD.md](HLD.md) · [SPEC.md](SPEC.md)

| # | Decision | Status |
|---|---|---|
| 0001 | Offline benchmark first, live detection later | Accepted |
| 0002 | Attack labels from public datasets, mixed with local normal data | Accepted |
| 0003 | sysdig `modern_bpf` in a Podman container for local capture | Accepted |
| 0004 | Canonical event-level table in Parquet | Accepted |
| 0005 | Syscalls identified by name; entry/exit merged | Accepted |
| 0006 | Group split before windowing; attack recordings carved by recording | Accepted |
| 0007 | Window size is a benchmark axis | Accepted |
| 0008 | Explicit 82-model registry, out-of-the-box defaults | Accepted |
| 0009 | Train-only fitting; validation-only thresholds | Accepted |
| 0010 | Separate leaderboards per dataset × modality; no global winner | Accepted |
| 0011 | Host/recording leakage controls L1–L4 | Accepted |
| 0012 | Python 3.12 + uv toolchain | Accepted |
| 0013 | Process-per-run isolation; single-threaded models, parallel across models | Accepted |
| 0014 | Feature-transformer cache keyed by code version and data hashes | Accepted |
| 0015 | Relaxed reproducibility criterion for GPU runs | Accepted |

---

## ADR-0001 — Offline benchmark first, live detection later

- **Status:** Accepted (2026-10-03)
- **Context:** The goal is to compare 80+ models and later deploy the best. A live daemon adds streaming ingestion, state, alert handling and performance work that does not help choose a model.
- **Decision:** Phase 1 produces an offline benchmark (data → models → leaderboard + saved results). A live detector is Phase 3 and uses Phase 1 winners.
- **Alternatives:** Benchmark + live daemon together (≈2× scope, model choice not yet known).
- **Consequences:** Faster path to trustworthy model selection. Inference-time cost is still measured (ADR-0008) so deployability is visible early.

## ADR-0002 — Attack labels from public datasets, mixed with local normal data

- **Status:** Accepted
- **Context:** The local workstation produces only normal activity. Supervised models and all detection metrics need labeled attacks. Options were: simulate attacks locally, anomaly-only, or borrow attacks from public data.
- **Decision:** Use local captures as normal data and take labeled attacks from **LID-DS 2021** (modern Linux, real CVE exploits, named syscalls, timestamps, exploit start times) and **ADFA-LD** (classic benchmark). Run within-dataset experiments (E1, E2) as clean references and a mixed experiment (E3) for the local machine.
- **Alternatives:** Local attack simulation (Atomic Red Team in a VM/container) — most realistic, more setup and safety work; anomaly-only — cannot fairly score supervised models.
- **Consequences:** Fast access to labels, but attack windows come from other hosts. This creates host-identity leakage risk, handled by ADR-0011. Local attack simulation remains a possible later addition.

## ADR-0003 — sysdig `modern_bpf` in a Podman container for local capture

- **Status:** Accepted. Probe test (FR-1) passed 2026-10-04 on kernel 7.2.6-200.fc44: `sysdig/sysdig:0.41.4` (`sha256:4117fc04878dcb474573b8e19ff111d4c818065f4738ec2f1f5671250e5c3490`), 10 s captures yielded ~19k–72k entry events/s depending on desktop activity. The image entrypoint's kernel-module dkms build fails on this kernel; irrelevant for `modern_bpf`, and the scripts bypass it with `--entrypoint sysdig`.
- **Context:** LID-DS 2021 was recorded with sysdig. Capturing local data with the same tool gives the same event model and field semantics, reducing source-specific artifacts. auditd is already running but logging all syscalls on a desktop is heavy and its format differs. strace distorts behavior (10–100× slowdown).
- **Decision:**
  - Run sysdig with the CO-RE `modern_bpf` driver in a privileged Podman container named `hids-sysdig`; nothing is installed on the host.
  - Exclude the recorder container, `sysdig`, `conmon`, `podman`, `crun` and executables under the project's `.venv`; verify exclusion after every session.
  - Record **30-minute sessions** with compressed, size-rotated output, and capture minimal I/O buffer bytes.
  - Store raw captures git-ignored with `0600` permissions.
- **Alternatives:** auditd full-syscall rules (fallback if probe fails); strace (rejected); Falco/Tetragon (event model is rule-oriented, not raw sequences).
- **Consequences:** Kernel 7.2 compatibility must be verified first. Desktop volume (10⁵–10⁶ calls/s) forces short sessions and per-session window caps (SPEC §4.4). Captures may contain sensitive metadata (paths, process names), so they never leave the machine.

## ADR-0004 — Canonical event-level table in Parquet

- **Status:** Accepted
- **Context:** Sources differ (sysdig `.scap`, LID-DS `.sc` text + JSON metadata, ADFA numeric traces). Storing sequences as arrays per trace hides per-event detail and makes precise analysis (exploit-time labeling, per-thread windows, TTD) awkward.
- **Decision:** One row per syscall event with columns defined in SPEC §3.1, stored as Parquet partitioned by `source/scenario`, categorical encoding for `syscall`, `comm`, `exe`. A separate source-metadata table records field availability. Windows are a derived table, never the source of truth.
- **Alternatives:** Array-per-trace rows (compact but lossy for analysis); SQL database (slower for columnar scans at this volume).
- **Consequences:** Hundreds of millions of rows per local session are possible; mitigated by columnar compression and window caps. All downstream steps share one schema.

## ADR-0005 — Syscalls identified by name; entry/exit merged

- **Status:** Accepted
- **Context:** ADFA-LD uses i386 syscall numbers; the workstation is x86_64 — the same number means different calls. sysdig and LID-DS record both entry (`>`) and exit (`<`) events, which would double every sequence relative to ADFA. sysdig also emits non-syscall events (e.g. `switch`, `procexit`, `signaldeliver`).
- **Decision:** Map ADFA numbers to names via the i386 table shipped in the repo. Merge each entry/exit pair (same tid, same syscall) into one row: entry timestamp, exit return value. Drop a configured list of non-syscall event types identically for all sources. Keep raw names (no merging of `open`/`openat` etc.) except an **alias map applied only in cross-dataset experiment E4**.
- **Alternatives:** Keep both directions (inconsistent with ADFA); merge name variants everywhere (hides real differences).
- **Consequences:** Consistent sequences across sources. i386-only calls (`socketcall`, `mmap2`, `stat64`, `_llseek` …) remain distinct in E1–E3 and are aliased in E4.

## ADR-0006 — Group split before windowing; attack recordings carved by recording

- **Status:** Accepted
- **Context:** With 50% window overlap, a random window-level split puts near-identical windows in train and test. Separately, LID-DS training/validation folders and ADFA training/validation folders contain **normal data only**, so native splits give supervised models no attack training examples.
- **Decision:**
  - Assign splits at trace/session level **before** windowing and persist them.
  - **Normal data:** native splits where they exist (LID-DS training/validation/test; ADFA Training → train, ADFA Validation → 50/50 val/test by trace); local sessions in **time order** 60/20/20 (minimum 5 sessions).
  - **Attack data:** recordings carved by recording into attack-train / attack-val / attack-test, 40/20/40, seeded, stratified by scenario (LID-DS) or attack type (ADFA).
  - Supervised models train on normal-train + attack-train; unsupervised models on normal-train only; **both are tested on the identical test set.**
  - LID-DS normal recordings are further split 50/50 by recording into a *normal pool* and a *control pool* (control is used only by L2, ADR-0011).
- **Alternatives:** Random window split (leaks); native split only (no supervised training data); test-set-only attacks with cross-validation (complex, still needs grouping).
- **Consequences:** Fewer attack recordings in the final test set than the native protocol, so results are not directly comparable to published LID-DS numbers; this is stated in the report.

## ADR-0007 — Window size is a benchmark axis

- **Status:** Accepted
- **Context:** Window size strongly affects results; a single size could make the "best model" really the best size for that model.
- **Decision:** Window sizes {100, 250, 500, 1000}, stride = size/2, windows built per (trace, tid) **inside** each split. Every result row records its window size.
- **Alternatives:** One fixed size (500) — cheaper, but confounds model and size.
- **Consequences:** ~4× runs; leaderboards can show model stability across sizes.

## ADR-0008 — Explicit 82-model registry, out-of-the-box defaults

- **Status:** Accepted
- **Context:** Auto-discovering estimators (`all_estimators`, LazyPredict) changes the model set across library versions and includes unsuitable estimators. Tuning 82 models fairly is a separate project.
- **Decision:** A hand-written registry of 82 `ModelSpec` entries (40 supervised, 42 unsupervised) including six classic HIDS sequence baselines (STIDE, t-STIDE, Markov chain, HMM, DeepLog-style LSTM, Transformer next-call). Library defaults plus a fixed seed; `class_weight="balanced"` where the estimator supports it, recorded as `class_weight_used`. Slow models capped at 20,000 training windows, recorded as `train_cap_applied`. Each run records compute cost.
- **Alternatives:** Auto-discovery (unstable set); tuned benchmark (cost and fairness problems).
- **Consequences:** The result is a **standardized out-of-the-box benchmark under a fixed protocol** — reports must use that wording. Tuning the top 10 is future work.

## ADR-0009 — Train-only fitting; validation-only thresholds

- **Status:** Accepted
- **Context:** Fitting vectorizers, vocabularies, n-gram selection, scalers, PCA or thresholds on more than the training data leaks test information.
- **Decision:** Every run is a single pipeline fit on that run's own training rows (normal-only for unsupervised models; after any training cap is applied), then applied by `transform` to validation and test. Thresholds: τ_fpr = 99th percentile of scores on **normal validation windows**; τ_f1 = argmax F1 on labeled validation. Test labels are never used to choose anything. Actual FPR on validation and test is reported.
- **Alternatives:** Global preprocessing before split (leaks); tuning thresholds on test (invalid).
- **Consequences:** Feature matrices depend on the training rows, so caching must be keyed by the training-row definition — see ADR-0014 and SPEC §12.3.

## ADR-0010 — Separate leaderboards per dataset × modality; no global winner

- **Status:** Accepted
- **Context:** ADFA-LD, LID-DS and local data have different distributions. Sequence models see order; tabular models see counts. One pooled ranking hides these differences.
- **Decision:** Leaderboards per experiment × dataset/scenario × modality (`tabular` 70 models, `sequence` 12 models) × window size × feature set. The summary is a model × experiment rank matrix with 95% grouped-bootstrap CIs; models whose CI overlaps the leader are reported as tied.
- **Alternatives:** Single global ranking (misleading).
- **Consequences:** More tables; consistency across experiments becomes the main signal for model choice.

## ADR-0011 — Host/recording leakage controls L1–L4

- **Status:** Accepted
- **Context:** In E3, normal windows come partly from the workstation and attacks from LID-DS hosts. A model can score well by recognizing the host or recording.
- **Decision:**
  - LID-DS normal windows are included in E3's normal pool, so "LID-DS origin" does not imply "attack".
  - **L1:** host separability (logistic regression predicting source from normal windows, grouped CV, per feature set).
  - **L2:** fake-attack control — rerun E3 with LID-DS attacks replaced by control-pool LID-DS normal windows labeled 1; `host_leak_score` = control ROC-AUC; flag if > 0.6 or ≥ real ROC-AUC − 0.1. ROC-AUC is used (not PR-AUC) because its chance level (0.5) does not depend on class prevalence.
  - **L3:** leave-one-session-out FPR for the top 10 per modality.
  - **L4:** timing (F5) contribution — compare each model's best F5 result against its best F1–F4 result, alongside F5's L1 separability.
- **Alternatives:** Trust E3 scores as-is (unsafe); drop E3 (loses the local-machine view).
- **Consequences:** Flagged models stay visible with a ⚠ marker. L2 roughly doubles E3 compute.

## ADR-0012 — Python 3.12 + uv toolchain

- **Status:** Accepted
- **Context:** The system Python is 3.13 (Anaconda). Some dependencies (CUDA PyTorch, CatBoost, hmmlearn, PyOD deep models) have the most reliable wheels on 3.12.
- **Decision:** A project-local virtual environment managed by `uv`, pinned to Python 3.12, with a lockfile. Core libraries: polars + pyarrow (events/windows), numpy/scipy, scikit-learn, PyOD ≥ 2 (3.6 locked), XGBoost, LightGBM, CatBoost, hmmlearn, PyTorch (CUDA). 3.13 may be adopted once all wheels are verified.
- **Alternatives:** Anaconda base env (unpinned, shared with other work); conda env (heavier, slower resolves).
- **Consequences:** Reproducible installs via `uv.lock`; library versions recorded per run.

## ADR-0013 — Process-per-run isolation; single-threaded models, parallel across models

- **Status:** Accepted
- **Context:** The benchmark reports `train_time`, `inference_time_per_window` and `peak_ram` per model. If some estimators use all 24 cores and others one, timings are not comparable. Running several models in one process makes peak memory unattributable and lets one crash or leak affect others.
- **Decision:** Every run executes in a fresh worker process. CPU models are forced single-threaded (BLAS thread variables = 1, `n_jobs=1`, boosting-library thread counts = 1). Throughput comes from running models in parallel: 16 CPU workers, at most 4 concurrent `slow` runs, one GPU worker. A memory watchdog kills the largest worker when available RAM < 2 GB and retries that run once alone. Implementation note: each run executes in a freshly spawned worker process (one `multiprocessing` spawn-context `Process` per run, so a single run can be killed on timeout or memory pressure without disturbing others).
- **Alternatives:** Multi-threaded models run one at a time (timings depend on each library's threading quality; poorer core utilization); thread pool inside one process (no isolation, shared peak RAM).
- **Consequences:** Comparable timings and per-run peak RAM; crashes are contained. Individual large models (e.g. RandomForest on F2) train slower than they would multi-threaded; overall wall-clock stays bounded by parallelism across the 82 models.

## ADR-0014 — Feature-transformer cache keyed by code version and data hashes

- **Status:** Accepted
- **Context:** Feature fitting (vocabularies, n-gram selection, TF-IDF) is independent of the model, so 82 models can share it. A cache keyed only on logical parameters (e.g. window *size*) would silently serve stale matrices after a fix in windowing or feature code.
- **Decision:** Cache fitted transformers and their outputs under a key of `code_version`, experiment, dataset/scenario, split-file hash, window-file hash, window size, feature set, paradigm and cap-sample hash. `code_version` includes a diff hash when the tree is dirty. Model-specific scaling, PCA and dense conversion are fit inside each run and never cached. Writes are atomic; concurrent requests for one key are serialized with a file lock.
- **Alternatives:** No cache (≈82× redundant feature fitting); key without code version (stale results after code changes).
- **Consequences:** Any commit invalidates the cache — intentionally, since feature fitting is cheap relative to training and code does not change mid-benchmark.

## ADR-0015 — Relaxed reproducibility criterion for GPU runs

- **Status:** Accepted
- **Context:** Several CUDA kernels (e.g. some convolution backward passes, atomic-add reductions, cuDNN RNNs) are not bit-deterministic even with fixed seeds and `cudnn.deterministic = True`. Requiring identical metrics for GPU runs would make the acceptance criterion unachievable or force slower, partly unsupported deterministic modes.
- **Decision:** CPU runs must reproduce identical metrics. GPU runs must reproduce within ±0.005 PR-AUC. Seeds and deterministic flags are still set.
- **Alternatives:** Force fully deterministic algorithms (`torch.use_deterministic_algorithms(True)`) — errors on unsupported ops and slows training; run deep models on CPU — far too slow.
- **Consequences:** Leaderboard differences between GPU models smaller than ~0.005 PR-AUC are not meaningful; bootstrap CIs are typically wider than this anyway.
