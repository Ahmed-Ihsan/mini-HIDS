# PRD — miniHids: AI-Powered HIDS Benchmark (Phase 1: Syscall Pipeline)

| | |
|---|---|
| Version | 0.2 (draft) |
| Date | 2026-10-03 |
| Status | Draft — design complete, pending implementation plan |
| Related | [ADR.md](ADR.md) · [HLD.md](HLD.md) · [SPEC.md](SPEC.md) |

---

## 1. Summary

miniHids is a research benchmark for building an AI-powered Host-based Intrusion Detection System (HIDS) on Linux.
Phase 1 records real system-call activity from the author's Fedora workstation, combines it with public labeled
attack datasets (LID-DS 2021, ADFA-LD), and evaluates **82 machine-learning models** under one standardized,
leakage-controlled protocol. The output is a set of per-dataset leaderboards that show which models detect attacks,
at what false-alarm cost, how fast, and how cheaply — and whether their scores are trustworthy.

## 2. Problem

- Choosing a detection model for a HIDS is usually done on one dataset, with one window size, a random split,
  and accuracy as the metric. Results built this way are inflated by leakage and do not transfer to a real machine.
- Data from a personal machine has no attack labels, so models cannot be scored on it alone.
- Mixing local data with public attack data creates a new risk: models can learn *which machine* produced a window
  instead of *whether it is an attack*.

## 3. Goals

| ID | Goal |
|---|---|
| G1 | Record real, validated, privacy-safe syscall data from the local workstation in repeatable sessions. |
| G2 | Convert local, LID-DS and ADFA-LD data into one canonical event-level format. |
| G3 | Evaluate 82 models (40 supervised, 42 unsupervised/anomaly) across feature sets and window sizes under a single standardized out-of-the-box protocol. |
| G4 | Control and measure leakage: group splits before windowing, train-only fitting, validation-only thresholds, host-identity checks. |
| G5 | Report per-dataset × per-modality leaderboards with confidence intervals, operational metrics (false alarms/hour, time-to-detect) and compute cost. |

## 4. Non-goals (Phase 1)

- Real-time / live detection daemon (Phase 3).
- Human/user-behavior pipeline — logins, sudo, commands, CERT dataset (Phase 2; reuses the Phase 1 harness).
- Hyperparameter tuning (a later step, top-10 models only).
- Windows hosts, network IDS, response/blocking actions.
- Declaring a single "best model overall".

## 5. Users and use cases

| User | Use case |
|---|---|
| Project author (security/ML learner-researcher) | Record normal sessions on own PC; run the benchmark; pick candidate models for a future live HIDS. |
| Reviewer / supervisor | Read the report and judge whether claims are supported (CIs, leakage flags, protocol stated). |
| Future Phase 2/3 work | Reuse the harness (registry, splits, metrics, reporting) with new datasets or live input. |

## 6. Phasing

| Phase | Content | Status |
|---|---|---|
| **1** | Benchmark harness + syscall pipeline (local sysdig capture, LID-DS, ADFA-LD), experiments E1–E4, leakage checks L1–L4 | **This PRD** |
| 2 | User-behavior pipeline (journald/auditd sessions on local PC, CERT Insider Threat dataset) on the same harness | Later |
| 3 | Live detector using Phase 1/2 winners | Later |

## 7. Functional requirements

### Collection
- **FR-1** Run a probe test that confirms sysdig's `modern_bpf` driver works in a Podman container on the host kernel; on failure, report clearly and document auditd as the fallback.
- **FR-2** Record a local session to `data/raw/local/session_NNN/` with a `manifest.json` (session id, start/end, activities, profile, sysdig version, kernel version, image digest, exclusion filter, drop statistics, validation result).
- **FR-3** Exclude the recorder (its container, `sysdig`, `conmon`, `podman`, `crun`) and the project's own Python tooling from captures, and **verify** the exclusion after each session; a session that fails validation is marked invalid and is not used.
- **FR-4** Capture no I/O buffer contents beyond the minimum sysdig allows; raw captures are stored with owner-only permissions and are git-ignored.

### Ingestion and preparation
- **FR-5** Load local captures, LID-DS 2021 and ADFA-LD into one canonical event table (see SPEC §3).
- **FR-6** Identify syscalls by name only; merge sysdig entry/exit pairs into one row per call.
- **FR-7** Record per-source availability metadata (`timestamp_available`, `ppid_available`, `exe_available`, `native_split`).
- **FR-8** Assign splits at trace/session level **before** windowing; persist split assignments to disk.
- **FR-9** Generate windows inside each split for sizes {100, 250, 500, 1000} with 50% overlap.

### Modeling and evaluation
- **FR-10** Provide an explicit registry of 82 models with paradigm, modality, accepted inputs, cost class and training cap.
- **FR-11** Provide feature sets F1–F5; every feature transform, vocabulary, scaler and PCA is fit on the run's own training rows only.
- **FR-12** Compute two thresholds from validation data only (FPR≈1% from normal validation windows; max-F1 from labeled validation) and report actual FPR on validation and test.
- **FR-13** Run experiments E1–E4 and leakage checks L1–L4 (SPEC §8–§9).
- **FR-14** Record per-run metrics, confidence intervals and compute cost (SPEC §10).
- **FR-15** Produce leaderboards per experiment × dataset/scenario × modality × window size × feature set, plus a model × experiment rank matrix; never a single global winner.

## 8. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 Reproducibility | Fixed seeds; library versions and code version recorded with every run; split files persisted. |
| NFR-2 Leakage control | No statistic, vocabulary, scaler, PCA or threshold uses test data; no window crosses splits. |
| NFR-3 Privacy | Captures stay local, are git-ignored, permission `0600`, minimal buffer capture. |
| NFR-4 Resource fit | Runs on one workstation: 24 CPU cores, 31 GB RAM, 1× RTX 4060 (8 GB). Slow models capped at 20,000 training windows. |
| NFR-5 Resumability | A crash or interruption does not lose completed runs (SPEC §12.4). |
| NFR-6 Honest reporting | Protocol is described as a *standardized out-of-the-box benchmark*, not a tuned or "fair" comparison; leak-flagged models are marked, not hidden. |
| NFR-7 Extensibility | New datasets, feature sets and models are added by registration, not by changing the runner (needed for Phase 2). |

## 9. Success criteria (Phase 1 done when)

1. Probe test passes, or the auditd fallback is selected and documented.
2. ≥ 5 valid local sessions recorded (target 10), each passing exclusion validation.
3. LID-DS 2021 and ADFA-LD ingested; ingest statistics (events, unmatched entry/exit, dropped short sequences) reported.
4. E1–E3 complete for all compatible model × feature set × window size combinations; E4 complete for the top 10 per modality.
5. L1–L4 results present in the report; every E3 row carries a leak flag value.
6. The report shows per-dataset × modality leaderboards with 95% bootstrap CIs, false alarms/hour for local data, time-to-detect, and compute cost.
7. Re-running a finished experiment with the same seed and data reproduces identical metrics.

## 10. Assumptions

- Local sessions are **assumed clean** (no real compromise during recording); label source is recorded as `assumed_normal_local`.
- LID-DS 2021 and ADFA-LD are downloadable and usable for research under their licenses.
  ADFA-LD: confirmed — Harvard Dataverse `doi:10.7910/DVN/IFTZPF`, CC0 1.0 (2026-10-04).
  LID-DS 2021: pending — not yet downloaded (official Proton Drive share, 15 scenarios, ≈ 87 GB zipped).
- sysdig `modern_bpf` supports the host kernel (7.2) — verified by FR-1 before anything else is built on it.

## 11. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Models learn host/recording identity in mixed data | Inflated E3 scores | LID-DS normal included in E3 normal pool; L1 separability; L2 fake-attack control; leak flags |
| Desktop syscall volume (10⁵–10⁶ calls/s) | Storage and compute blow-up | 30-minute sessions, compressed rotating capture, per-session window cap (SPEC §4.4) |
| sysdig event drops under load | Gaps in sequences | Drop stats in manifest; sessions above 1% drops flagged |
| Kernel 7.2 too new for sysdig probe | Collection blocked | Probe test first; auditd fallback ADR |
| i386 (ADFA) vs x86_64 syscall sets differ | Cross-dataset (E4) mismatch | Name-based identity; documented alias map applied in E4 only |
| 82 × 5 × 4 runs is large | Long wall-clock time | Compatibility filtering, CPU parallelism, GPU queue, caps, resumable runner |
| Supervised models need attack training data that native splits lack | Supervised models untrainable | Attack recordings carved into train/val/test by recording (ADR-0006) |

## 12. Open items

- None at design level. Implementation-time verifications: probe test on kernel 7.2 (FR-1), LID-DS `.sc` field order and availability (SPEC §3.2).
