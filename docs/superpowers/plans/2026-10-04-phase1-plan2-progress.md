# Plan 2 progress (OpenCode delegation)

Implementer: OpenCode `zai-coding-plan/glm-5.3-flash`. Orchestrator reviews, re-runs gates, commits.
Branch: `feat/phase1-plan2` (from `master` @ `1f5177f`).

| Task | Status | Commit |
|---|---|---|
| 1 Persistent per-dataset stores | committed | see log |
| 2 F2/F3/F5 | committed | see log |
| 3 Cap / dense / sparse prep | committed | see log |
| 4 Feature cache | committed | see log |
| 5 Supervised catalog (34) | committed | see log |
| 6 Unsupervised catalog (36) | committed | see log |
| 7 t-STIDE / Markov / HMM | committed | see log |
| 8 Deep sequence + registry 82 | committed | see log |
| 9 execute_run v2 + plan | committed | see log |
| 10 TTD / bootstrap / ties | committed | see log |
| 11 Scheduler | committed | see log |
| 12 CLI | committed | see log |
| 13 E2 full grid (M2a) | committed | see log |
| 14 LID-DS + E1 (M2b) | queued — needs LID-DS download | |

## Review notes

- **Task 1** — stores saved as mmap `.npy` + `index.parquet` + `meta.json`; `hids window` per dataset; `bench run` loads stores; `RunContext.store` → `stores` mapping. Verified: diff in scope, 193 passed (re-run by orchestrator).
- **Task 2** — `NgramVectorizer` (F2), `TfidfNgram` (F3), `TimingFeatures` (F5), `FEATURE_INPUT`. Orchestrator fix: `FEATURE_SETS` factories now take `(window_size, top_k)` instead of mutating `top_k` after construction. 204 passed. Runner still feeds codes to every set; switching on `FEATURE_INPUT` lands with the runner rewrite.
- **Task 3** — `apply_train_cap`, `densify` in `hids/bench/prep.py`; `make_detector(spec, seed, sparse, batch_size)`; config `slow_train_cap`, `gp_train_cap`. Scaler stays gated on `needs_scaling` (sparse only changes the scaler type) — matches SPEC §7.2. 215 passed.
- **Task 4** — `CacheKey`, `FeatureCache` (flock per key, tmp dir + `os.replace`, npy/npz, `clean_tmp`, `prune`). First run aborted when the session ended (tests only); resumed same OpenCode session. Spawn-process tests cover single build under contention and a SIGKILLed lock holder. 224 passed.
- **Task 5** — `catalog_supervised.py` (34 specs per plan table, lazy boosting imports, CatBoost `allow_writing_files=False`). Orchestrator fix: OpenCode had widened the e2e smoke test to the whole registry and tolerated `failed`; restored SPEC §12.8 — smoke runs a fixed 5-model subset (`SMOKE_MODELS`) and requires all `ok` (suite 54 s → 26 s). 290 passed, 2 xfailed.
- **Task 6** — `catalog_unsupervised.py` (36 PyOD specs), deps `combo`, `suod`, `tqdm`; ADR-0012 wording. All 36 pass the contract with library defaults (GPU ones ran on the RTX 4060). Orchestrator fix: DeepSVDD wrapper now exposes its effective `batch_size` (PyOD default 32) before `fit`, so the GPU OOM retry can halve it. 361 passed, 2 xfailed; suite now ~92 s because GPU contract tests run.
- **Task 7** — `TStide`, `MarkovChain` (vectorised `np.add.at`), `HmmDetector` (emission floor 1e-6) in `sequence_baselines.py`; config `tstide_rare_freq`, `hmm_states`; tests moved to `test_sequence_baselines.py`. Accepted as delivered. 366 passed, 2 xfailed.
- **Task 8** — `deep.py` (`SeqClassifier` ×6 archs, `NextCallDetector` lstm/transformer), `catalog_sequence.py`, config `deep`, registry = 82 (34+6 / 36+6). Padding invariance tested for all six archs. Orchestrator fixes: tokens kept int32 on the host and cast per batch (halves host memory for W=1000); next-call scoring vectorised (was one GPU sync per window) — verified equal to the loop within 3e-8. 384 passed, 2 xfailed.
- **Task 9** — runner v2: cap → cached features (`FEATURE_INPUT`) → densify/`skipped_memory` → sparse-aware `make_detector`; GPU OOM retry at half batch then `oom`; `non_finite_scores`; new keys `train_cap_applied, n_threads, batch_size_used, peak_ram_mb, peak_gpu_ram_mb`; `plan_runs(timestamps_ok)` + cost ordering; `save_plan`. Orchestrator fix: OOM retry now finds `batch_size` through the PyOD adapter (`_batch_size`), otherwise the 8 PyOD GPU models would retry at the same batch. Real-data check (ADFA E2, W=100, 4 models × F1–F4): 10/10 ok, cache populated, `sk_logreg_l2` F1 PR-AUC 0.413 = M1b value. 394 passed, 2 xfailed.
- **Task 10** — `time_to_detect` (polars, per attack trace first flagged label-1 window), `bootstrap.py` (`bootstrap_groups`, `grouped_bootstrap`), 8 CI keys + 8 TTD keys in the runner, `tied_with_best` in leaderboards. Accepted deviation: bootstrap AUCs use exact numpy implementations (`roc_auc_fast`, `pr_auc_fast`, pinned equal to sklearn by test) — 9.3 s vs 38.7 s per run at 1,000 resamples × 50k windows. 405 passed, 2 xfailed.
- **Task 11** — `worker.py` (`JobContext`, `seed_everything`, `load_worker_context`, `worker_main`), `scheduler.py` (`run_parallel`: spawn process per run, CPU/slow/GPU slots, timeouts, psutil watchdog + solo oom retry, crash → `failed`, external SIGKILL → `oom`, SIGINT clean stop); config `watchdog_interval_s`; SPEC §12.2 + ADR-0013 wording. Orchestrator fixes: reap/launch every 0.2 s with the watchdog on its own 2 s interval (was a 2 s idle per slot turnover — ~1 h over E1's ~15k runs); ADR-0013 no longer mentions `max_tasks_per_child`. 415 passed, 2 xfailed; suite now ~4 min (scheduler tests spawn ~30 processes).
- **Task 12** — `bench plan` (saves plan, prints counts by cost × device, `--verbose` listing), `bench run` via `run_parallel` (`--workers`, `--retry-failed`, `--only-fast`, Ctrl-C → 130), `bench status` (per status + `remaining` vs plan); per-experiment default feature sets. Smoke test pins `--feature-sets F1,F4` to keep its 5-model grid. Accepted as delivered. 418 passed, 2 xfailed.
- **Task 13** — E2 full grid: 672 runs, 645 ok / 22 failed / 4 timeout / 1 oom, `remaining: 0`; 4 h 34 m wall-clock. Every non-ok run traced to a library-default or hardware cause (no code defects). Reproducibility: 3 CPU + 1 GPU run re-executed bit-identically. Notes: `docs/runs/2026-10-05-m2-e2.md`.

## Needs your eyes

- Task 1: store `content_hash` includes the raw bytes of `index.parquet`, so a polars upgrade that changes parquet metadata marks windows stale (forces `hids window` rerun). Harmless; noted only.
- Task 4: `prune` also removes entries with a missing/corrupt `meta.json` (treated as stale). Kept.
- Task 5: `sk_nusvc` fails with library defaults on the tiny contract data (`specified nu is infeasible`) — xfail(strict) in the contract test; on real data it either fits or is recorded as `failed`. Not tuned (ADR-0008).
- Task 5: `n_jobs=1` on LogisticRegression triggers a sklearn 1.9 FutureWarning (param deprecated, no effect); `penalty="l1"` likewise deprecated in favour of `l1_ratio`. Both still work; revisit at the next sklearn upgrade.
- Task 6: SO_GAAL / MO_GAAL are registry `gpu` but their constructors take neither `device` nor `batch_size` — they use PyOD's own device choice and cannot get the half-batch OOM retry. ALAD/AnoGAN accept no `random_state` (seeded only via global torch seeding in the worker).
- Task 8: TCN adds a 1×1 conv stem (embed_dim → hidden) before the three dilated residual blocks so channel counts match; the plan did not pin this.
- Task 9: `peak_ram_mb` is `ru_maxrss` of the process — only per-run once the process-per-run scheduler (Task 11) lands; in the current in-process runner it is the batch high-water mark. Excluded from the e2e reproducibility comparison.
- Task 11: workers are `daemon=True` processes, so a model that tries to spawn its own child processes would fail (recorded as `failed`). None of the 82 should with `n_jobs=1`; watch the E2 run for it.
- **Decided 2026-10-06 (user): keep (a).** F1 UNK column vs PyOD PCA. F1's UNK bucket is all-zero in training rows by construction (vocabulary is learned from training), so `pyod_pca` (library defaults) hits a zero eigenvalue and returns non-finite scores for every test window on E2 F1 W=100/250 → `failed`. Options: (a) keep as `failed` (honest out-of-the-box result; current behaviour); (b) drop training-constant columns in every tabular pipeline — but that removes the unseen-syscall signal distance-based detectors (KNN/LOF/…) use at test time. `pyod_pca` on F1 stays `failed`; no constant-column dropping.
- E2: `sk_qda` fails on F1 at all window sizes (`LinAlgError`: class-1 covariance not full rank) with library defaults — recorded `failed` per ADR-0008 (no `reg_param` tuning).
