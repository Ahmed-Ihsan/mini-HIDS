# Plan 2 progress (OpenCode delegation)

Implementer: OpenCode `zai-coding-plan/glm-5.3-flash`. Orchestrator reviews, re-runs gates, commits.
Branch: `feat/phase1-plan2` (from `master` @ `1f5177f`).

| Task | Status | Commit |
|---|---|---|
| 1 Persistent per-dataset stores | committed | see log |
| 2 F2/F3/F5 | committed | see log |
| 3 Cap / dense / sparse prep | committed | see log |
| 4 Feature cache | committed | see log |
| 5 Supervised catalog (34) | at-implementer | |
| 6 Unsupervised catalog (36) | queued | |
| 7 t-STIDE / Markov / HMM | queued | |
| 8 Deep sequence + registry 82 | queued | |
| 9 execute_run v2 + plan | queued | |
| 10 TTD / bootstrap / ties | queued | |
| 11 Scheduler | queued | |
| 12 CLI | queued | |
| 13 E2 full grid (M2a) | queued | |
| 14 LID-DS + E1 (M2b) | queued — needs LID-DS download | |

## Review notes

- **Task 1** — stores saved as mmap `.npy` + `index.parquet` + `meta.json`; `hids window` per dataset; `bench run` loads stores; `RunContext.store` → `stores` mapping. Verified: diff in scope, 193 passed (re-run by orchestrator).
- **Task 2** — `NgramVectorizer` (F2), `TfidfNgram` (F3), `TimingFeatures` (F5), `FEATURE_INPUT`. Orchestrator fix: `FEATURE_SETS` factories now take `(window_size, top_k)` instead of mutating `top_k` after construction. 204 passed. Runner still feeds codes to every set; switching on `FEATURE_INPUT` lands with the runner rewrite.
- **Task 3** — `apply_train_cap`, `densify` in `hids/bench/prep.py`; `make_detector(spec, seed, sparse, batch_size)`; config `slow_train_cap`, `gp_train_cap`. Scaler stays gated on `needs_scaling` (sparse only changes the scaler type) — matches SPEC §7.2. 215 passed.
- **Task 4** — `CacheKey`, `FeatureCache` (flock per key, tmp dir + `os.replace`, npy/npz, `clean_tmp`, `prune`). First run aborted when the session ended (tests only); resumed same OpenCode session. Spawn-process tests cover single build under contention and a SIGKILLed lock holder. 224 passed.

## Needs your eyes

- Task 1: store `content_hash` includes the raw bytes of `index.parquet`, so a polars upgrade that changes parquet metadata marks windows stale (forces `hids window` rerun). Harmless; noted only.
- Task 4: `prune` also removes entries with a missing/corrupt `meta.json` (treated as stale). Kept.
