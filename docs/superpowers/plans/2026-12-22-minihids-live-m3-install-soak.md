# miniHids Live, M3: One-Command Install and Soak Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `docker compose up` installs the whole watcher on a Docker host, and a soak test on real containers measures false profile alerts per hour.

**Architecture:** One small image (standard library only) runs two services: `core`, and `docker-proxy`, the only part that holds the Docker socket. Falco and Tetragon feed `core` over an internal network and a shared volume; nothing but the optional Falcosidekick can reach the outside.

**Tech Stack:** Python 3.12 standard library, pytest, Docker Compose, Falco 0.45.2, Tetragon v1.8.0, Falcosidekick 2.35.1.

**Spec:** `docs/superpowers/specs/2026-12-22-minihids-platform-design.md` (milestone M3, moved before M2)

## Global Constraints

- `hids/live/` imports the standard library only.
- Docker only. Every image pinned by digest.
- One command installs and starts: `docker compose -f deploy/compose.yaml up -d --build`.
- Default learning time 72 hours, settable with `MINIHIDS_LEARN_HOURS`.
- Success target: false profile alerts after review below one per hour (measured, not promised).
- Never store a notification secret in git: `deploy/.env` is ignored, `deploy/.env.example` holds names only.
- Run tests with `uv run pytest tests/live -q`. Commits end with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Review Focus

1. The host reboots: the stack returns by itself, resumes its read position, keeps learning clocks, and does not repeat notifications (Tasks 1, 5).
2. A large backlog after downtime: read in pieces, health still checked between them (Task 1).
3. `core` cannot read the export file or reach the proxy: a health problem, never silence (Task 5).
4. The proxy is asked for anything but one container's inspect: 404, and environment variables never leave it (Task 2).
5. The sensors' own containers: not profiled, but Falco alerts about them still arrive (Task 2).

---

### Task 1: Long-running robustness

**Files:** Modify `hids/live/sources/tetragon.py`, `hids/live/store.py`, `hids/live/engine.py`; Test `tests/live/test_tetragon.py`, `test_alerts.py`

**Produces:** `read_new(path, cursor, max_bytes: int = 8 * 1024 * 1024)` returns at most that much, ending on a line boundary; a line longer than `max_bytes` is skipped and flagged `lost`. `follow` is unchanged for callers. Every read-then-write in `Store` runs in one `BEGIN IMMEDIATE` transaction.

- [ ] **Step 1: Failing tests**

```python
def test_backlog_read_in_pieces(tmp_path): ...      # 3 lines, max_bytes fits 2 -> 2 lines, then 1
def test_backlog_across_rotation_in_pieces(tmp_path): ...   # every line once, in order
def test_endless_line_is_skipped_and_flagged(tmp_path): ...
def test_read_then_write_holds_the_lock(store, tmp_path): ...
    # inside store's transaction, a second connection's "BEGIN IMMEDIATE" raises OperationalError
```

A cursor inside a rotated file keeps that file's inode until it is drained.

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `fix(live): bounded catch-up and atomic read-then-write`.

---

### Task 2: Docker identity proxy and own containers

**Files:** Create `hids/live/proxy.py`; Modify `identity.py`, `engine.py`, `cli.py`; Test `tests/live/test_proxy.py`, `test_identity.py`, `test_engine.py`

**Produces:**
- `make_proxy(listen_path: str, docker_socket: str) -> socketserver.ThreadingUnixStreamServer`: answers only `GET /containers/<12-64 hex>/json`, with exactly `{"Name", "Image", "Config": {"Labels": {"io.minihids.component"?}}}`; socket mode 0666 (the volume is the boundary)
- `Container(name, image_id, ignored: bool = False)`; `ignored` does not take part in equality; set when the label `io.minihids.component` is present
- Command `minihids docker-proxy --listen PATH`

- [ ] **Step 1: Failing tests**

```python
def test_only_name_image_and_own_label():    # FakeDocker with Env and other labels -> absent
@pytest.mark.parametrize("path", ["/containers/json", "/containers/<id>/logs", "/info",
                                  "/containers/<id>/json/../x", "/containers/<id>/json?size=1"])
def test_everything_else_is_404(path): ...   # FakeDocker saw no request
def test_post_is_refused(): ...
def test_resolver_through_proxy(): ...       # same Container as directly
def test_own_container_not_profiled():       # no profile, no profile alert
def test_own_container_falco_alert_kept():   # one falco alert
```

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `feat(live): docker identity proxy, own containers ignored`.

---

### Task 3: `approve --all` and `rate`

**Files:** Modify `engine.py`, `store.py`, `cli.py`; Test `tests/live/test_engine.py`, `test_cli.py`

**Produces:**
- `minihids approve --all`: every profile in `review`; prints each name and its alert count. `approve` sends notifications when `MINIHIDS_NOTIFY_URL` is set
- `check_health` adds the time since its previous call (capped at 60 s) to the meta value `watched_s`; `approve` records `watched_s` per profile
- `Engine.rates(now) -> list[tuple[Container, float, int, int]]`: container, watched hours since approval, profile alerts first seen after approval and not marked dangerous, falco alerts in the same period
- `minihids rate`: one line per watched container and a total, as alerts per watched hour; under 1 hour watched prints `too soon`

- [ ] **Step 1: Failing tests**

```python
def test_approve_all_only_review():
def test_rate_counts_watched_time_only():    # 2 h watched, 10 h stopped -> 2.0 h
def test_rate_excludes_review_and_dangerous_alerts():
def test_rate_too_soon():
```

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `feat(live): approve all and measure the alert rate`.

---

### Task 4: Settings from the environment

**Files:** Create `hids/live/__main__.py`; Modify `cli.py`, `server.py`; Test `tests/live/test_cli.py`

**Produces:**
- `python -m hids.live` equals `minihids`
- Environment defaults for the options: `MINIHIDS_DATA`, `_DOCKER_SOCKET`, `_TETRAGON_LOG`, `_NOTIFY_URL`, `_FALCO_HEALTH`, `_LEARN_HOURS`, `_LISTEN`, `_PORT`; a flag wins over its variable
- `run --falco-config PATH --falco-url BASE` (`MINIHIDS_FALCO_CONFIG`, `MINIHIDS_FALCO_URL`): writes, mode 0600 and atomically, a Falco config enabling `json_output`, `http_output` to `BASE/ingest/falco/<token>` and the webserver

- [ ] **Step 1: Failing tests**

```python
def test_environment_sets_defaults(monkeypatch):
def test_flag_wins(monkeypatch):
def test_falco_config_written_private(tmp_path):   # url ends with /ingest/falco/<token>, 0600
def test_module_runs():                            # python -m hids.live --help exits 0
```

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `feat(live): configure by environment and hand Falco its settings`.

---

### Task 5: Image and compose install

Needs the user: new downloads (`python:3.12-slim` 43 MB, `falcosidekick:2.35.1` 61 MB) and privileged containers.

**Files:** Create `deploy/{Dockerfile,compose.yaml,.env.example,minihids,check.sh,README.md}`; Move `deploy/probe/policies/` to `deploy/policies/` (probe compose points there); Modify `.gitignore`, `README.md`

**Produces:**

| Service | Network | Holds | Notes |
|---|---|---|---|
| `docker-proxy` | none | Docker socket | our image, root |
| `core` | `internal` | data volume | our image, uid 65532, healthy once the Falco config exists |
| `falco` | `internal` | Docker socket, host `/proc`, `/etc` | copies the written config into `config.d`, then starts |
| `tetragon` | none | export volume | `--export-file-perm 644`, `--server-address ""`, `--health-server-address ""`, 100 MB × 5 |
| `falcosidekick` | `internal` + `egress` | `.env` | profile `notify` only |

All `restart: unless-stopped`, all labelled `io.minihids.component`. `deploy/minihids` runs `docker compose exec core python -m hids.live "$@"`.

- [ ] **Step 1:** Write the files. The image copies only `hids/__init__.py` and `hids/live/`, and installs nothing.
- [ ] **Step 2:** `check.sh` (needs a running stack): all services up; `status` shows no problems; a probe container is learned; `docker inspect` of `core` shows no Docker socket; the token is absent from `ps` output; a POST from `core` to the outside fails. Run it; expected `ok`.
- [ ] **Step 3:** Restart the Docker stack (`docker compose restart`); expected: same profiles, no new alerts for old behaviour.
- [ ] **Step 4:** Commit `feat(deploy): one-command compose install`.

---

### Task 6: Soak test

**Files:** Create `docs/runs/2026-12-22-m3-soak.md`; Modify `nots.md`

- [ ] **Step 1:** Start the stack with `MINIHIDS_LEARN_HOURS=24` on the development host's running containers. Record start time and containers **by count, not by name** (the repository is public).
- [ ] **Step 2:** After 24 hours, with the user: `status`, `show`, then `approve --all`.
- [ ] **Step 3:** After at least 24 more watched hours: `rate` and `alerts`. The user says which alerts were real.
- [ ] **Step 4:** Record the rate, the main causes of false alarms, CPU and memory of each service, and pass or fail against one per hour.
- [ ] **Step 5:** Commit `docs: soak test result`.
