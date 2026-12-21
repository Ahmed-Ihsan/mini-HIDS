# miniHids Live, M0 + M1: Sensor Probe and Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove Falco and Tetragon work on the development host, then build a headless core that learns per-container behaviour and raises alerts.

**Architecture:** Sensors produce JSON; `hids/live/` parses it, resolves the container, turns events into profile keys, and keeps profiles and alerts in SQLite. M1 is driven from the command line; the dashboard (M2) and compose install (M3) get their own plan.

**Tech Stack:** Python 3.12 standard library (`sqlite3`, `http.server`, `http.client`, `ipaddress`), pytest, Docker, Falco, Tetragon.

**Spec:** `docs/superpowers/specs/2026-12-22-minihids-platform-design.md`

## Global Constraints

- `hids/live/` imports the standard library only: no benchmark modules, no third-party packages.
- Entry point `minihids`; `hids` and `hids gui` stay unchanged.
- Docker only in v0.1.
- Default learning time: 72 hours. States: `learning`, `review`, `watching`.
- A profile belongs to (container name, image ID).
- Alert statuses: `open`, `normal`, `dangerous`. Sources: `falco`, `profile`.
- Sensor images are pinned by digest.
- Run tests with `uv run pytest tests/live -q`.
- Commits end with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Review Focus

1. A container that exits before it can be inspected: its events are counted as `unresolved`, nothing crashes, other containers are unaffected (Task 7).
2. A half-written line, or a rotated export file: no event is lost or read twice (Task 2).
3. Attacker-chosen paths and arguments (spaces, newlines, non-UTF-8, 10 000 characters): stored and printed safely, truncated at 4096 characters (Tasks 2, 8).
4. A restart during `learning`: the profile keeps its start time and keys (Task 5).
5. Real captures contain host activity and secrets: only lines of the probe containers are committed (Task 1).

## File Structure

| File | Responsibility |
|---|---|
| `deploy/probe/compose.yaml`, `deploy/probe/policies/*.yaml`, `deploy/probe/run.sh` | M0 probe |
| `hids/live/events.py` | `Event`, `FalcoAlert`, `ParseError` |
| `hids/live/sources/tetragon.py`, `sources/falco.py` | Parse sensor output |
| `hids/live/normalize.py` | Profile keys, secret masking |
| `hids/live/store.py` | All SQL |
| `hids/live/profile.py`, `alerts.py` | Lifecycle and alert rules |
| `hids/live/identity.py`, `notify.py`, `health.py` | Docker lookup, outbound, sensor health |
| `hids/live/engine.py`, `server.py`, `cli.py` | Wiring and process |
| `tests/live/` | One test file per module, plus `fixtures/` |

---

### Task 1 (M0): Sensor probe

Needs the user: image downloads (ask first, naming image and size) and a privileged run. **Stop after this task and report**; if Tetragon does not give a container ID, revisit the spec's fallback before Task 2.

**Files:** Create `deploy/probe/{compose.yaml,run.sh}`, `deploy/probe/policies/{connect,listen,write}.yaml`, `tests/live/fixtures/{tetragon,falco}.jsonl`, `docs/runs/2026-12-22-m0-probe.md`

**Produces:** real fixture lines for Tasks 2, 3 and 8.

- [ ] **Step 1:** Look up the latest stable Falco and Tetragon releases and their current install docs; write `compose.yaml` with images pinned by digest: `tetragon` (privileged, host PID and cgroup namespaces, BTF mounted, `--export-filename /var/log/tetragon/tetragon.log`), `falco` (modern eBPF, Docker socket, `json_output=true`, `http_output` to a local receiver, webserver on 8765), `target` (`nginx`, container name `minihids-probe`).
- [ ] **Step 2:** Write the three tracing policies, checking field names against the installed Tetragon version. Hooks: `tcp_connect` (arg 0 `sock`); `inet_csk_listen_start` (arg 0 `sock`); `security_file_permission` (arg 0 `file`, arg 1 `int`, matched to `2`, i.e. write). Example:

```yaml
apiVersion: cilium.io/v1alpha1
kind: TracingPolicy
metadata: {name: minihids-write}
spec:
  kprobes:
  - call: security_file_permission
    syscall: false
    args: [{index: 0, type: file}, {index: 1, type: int}]
    selectors:
    - matchArgs: [{index: 1, operator: Equal, values: ["2"]}]
```

- [ ] **Step 3:** Write `run.sh`: start the stack, then in `minihids-probe` run `sh -c 'echo x > /tmp/probe'`, `cat /etc/shadow`, `curl -s https://example.com`; recreate the container once; collect output; keep only lines whose container ID is a probe container's.
- [ ] **Step 4:** Run it. Expected: each of the four Tetragon event kinds and at least one Falco alert, each carrying a container ID.
- [ ] **Step 5:** Read every fixture line for host paths, user names and secrets; remove them.
- [ ] **Step 6:** Record in `docs/runs/2026-12-22-m0-probe.md`: kernel, versions and digests, which fields carry identity, events per second per policy, how each sensor reports dropped events, CPU and memory of both sensors (`docker stats`), licences, and go / no-go.
- [ ] **Step 7:** Commit `chore(live): probe Falco and Tetragon on Docker`.

---

### Task 2: Events and Tetragon source

**Files:** Create `hids/live/{__init__.py,events.py}`, `hids/live/sources/{__init__.py,tetragon.py}`; Test `tests/live/test_tetragon.py`

**Produces:**
- `Event(kind: str, container_id: str, binary: str, time: datetime, parent: str = "", args: str = "", path: str = "", ip: str = "", port: int = 0, proto: str = "")`, frozen; `kind` in `exec|connect|listen|write`
- `ParseError(ValueError)`
- `parse_line(line: str) -> Event | None` (`None`: host process or an ignored event type)
- `Cursor(inode: int = 0, offset: int = 0)`; `read_new(path: Path, cursor: Cursor) -> tuple[list[str], Cursor]`

JSON shape assumed (correct it from Task 1 fixtures, which win): `{"process_exec":{"process":{"binary","arguments","docker"},"parent":{"binary"}},"time"}` and `{"process_kprobe":{"process",…,"function_name","args":[{"sock_arg":{"saddr","daddr","sport","dport","protocol"}}|{"file_arg":{"path"}}]},"time"}`.

- [ ] **Step 1: Failing tests**

```python
def test_exec():
    e = parse_line(json.dumps({"time": "2026-12-22T10:00:00Z", "process_exec": {
        "process": {"binary": "/usr/bin/curl", "arguments": "-s x", "docker": "abc123"},
        "parent": {"binary": "/bin/sh"}}}))
    assert (e.kind, e.container_id, e.binary, e.parent, e.args) == (
        "exec", "abc123", "/usr/bin/curl", "/bin/sh", "-s x")

def test_host_process_ignored():          # no "docker" field
    assert parse_line('{"time":"2026-12-22T10:00:00Z","process_exec":{"process":{"binary":"/bin/ls"}}}') is None

def test_garbage_raises():
    with pytest.raises(ParseError):
        parse_line("{not json")

def test_long_argument_truncated(): ...   # 10_000-char arguments -> len(e.args) == 4096
def test_partial_line_left_for_next_read(tmp_path): ...
    # write "a\nb" -> (["a"], cur); append "\n" -> (["b"], cur2)
def test_rotation_drains_old_file(tmp_path): ...
    # read "a"; append "b\n"; rename to tetragon-1.log; new file "c\n" -> ["b", "c"]
def test_truncated_file_restarts(tmp_path): ...   # size < offset -> read from 0
def test_real_fixtures_parse():
    events = [parse_line(l) for l in FIXTURE.read_text().splitlines()]
    assert {e.kind for e in events if e} == {"exec", "connect", "listen", "write"}
```

- [ ] **Step 2:** Run; expect import failure.
- [ ] **Step 3:** Implement. Non-UTF-8 bytes decode with `errors="replace"`. On a changed inode, find the old file by inode in the same directory and drain it first.
- [ ] **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit `feat(live): parse and follow Tetragon events`.

---

### Task 3: Falco source

**Files:** Modify `hids/live/events.py`; Create `hids/live/sources/falco.py`; Test `tests/live/test_falco.py`

**Produces:** `FalcoAlert(container_id: str | None, rule: str, priority: str, output: str, time: datetime)`; `parse_message(body: bytes) -> FalcoAlert`.

- [ ] **Step 1: Failing tests**

```python
def test_container_alert():
    a = parse_message(json.dumps({"rule": "Terminal shell in container", "priority": "Notice",
        "output": "shell", "time": "2026-12-22T10:00:00Z",
        "output_fields": {"container.id": "abc123"}}).encode())
    assert (a.rule, a.priority, a.container_id) == ("Terminal shell in container", "Notice", "abc123")

def test_host_alert_has_no_container():   # container.id == "host" or missing -> None
def test_missing_rule_raises():           # ParseError
def test_real_fixtures_parse():           # every fixture line parses
```

- [ ] **Step 2:** Run; expect FAIL. **Step 3:** Implement. **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit `feat(live): parse Falco alerts`.

---

### Task 4: Profile keys and masking

**Files:** Create `hids/live/normalize.py`; Test `tests/live/test_normalize.py`

**Consumes:** `Event`. **Produces:** `ProfileKey(kind: str, parts: tuple[str, ...])` (frozen); `profile_key(e: Event) -> ProfileKey`; `generalize_dir(path: str) -> str`; `mask_secrets(text: str) -> str`.

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize("path,want", [
    ("/tmp/probe", "/tmp"),
    ("/var/run/1234/x", "/var/run/*"),
    ("/c/550e8400-e29b-41d4-a716-446655440000/f", "/c/*"),
    ("/c/deadbeef01/f", "/c/*"),
    ("/usr/share/cafe/f", "/usr/share/cafe"),
])
def test_generalize_dir(path, want): assert generalize_dir(path) == want

def test_keys():
    # exec    -> (binary, parent)
    # connect 203.0.113.77:443 -> (binary, "203.0.113.0/24", "443")
    # connect 2001:db8:1:2::9  -> "2001:db8:1:2::/64"
    # connect ::ffff:10.0.0.5  -> "10.0.0.0/24"
    # listen  -> (binary, proto, port); write -> (binary, generalize_dir(path))

@pytest.mark.parametrize("raw", ["--password=hunter2", "--token hunter2", "API_KEY=hunter2",
    "https://bob:hunter2@host/x", "Authorization: Bearer hunter2"])
def test_masked(raw): assert "hunter2" not in mask_secrets(raw) and "***" in mask_secrets(raw)
```

A directory name is "generated" if it is all digits, a UUID, or at least 8 hex characters containing a digit.

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `feat(live): profile keys and secret masking`.

---

### Task 5: Store and profile lifecycle

**Files:** Create `hids/live/{store.py,identity.py,profile.py}` (`identity.py` holds only the dataclass here); Test `tests/live/test_profile.py`

**Consumes:** `ProfileKey`. **Produces:**
- `Container(name: str, image_id: str)` (frozen)
- `Store(path: Path)`: SQLite, safe to use from several threads
- `Profiles(store: Store, learn_for: timedelta = timedelta(hours=72))`
  - `observe(c: Container, key: ProfileKey, now: datetime) -> str`: `learned` (learning), `pending` (review, unknown), `known`, `new` (watching, unknown)
  - `state(c, now) -> str`; `keys(c, status: str = "learned") -> list[ProfileKey]`
  - `approve(c, now) -> list[ProfileKey]`: moves to watching, returns the pending keys (the caller alerts on them); raises `ValueError` while learning
  - `accept(c, key) -> None`; `remove(c, key) -> None`; `list(now) -> list[tuple[Container, str]]`

- [ ] **Step 1: Failing tests** (T0 = 2026-12-22 00:00 UTC)

```python
def test_lifecycle(profiles):
    assert profiles.observe(C, A, T0) == "learned"
    assert profiles.observe(C, A, T0 + H) == "known"
    assert profiles.state(C, T0 + 72 * H) == "review"
    assert profiles.observe(C, B, T0 + 73 * H) == "pending"
    assert profiles.approve(C, T0 + 74 * H) == [B]
    assert profiles.observe(C, B, T0 + 75 * H) == "new"
    profiles.accept(C, B)
    assert profiles.observe(C, B, T0 + 76 * H) == "known"

def test_approve_while_learning_raises(profiles): ...
def test_new_image_starts_learning(profiles): ...   # same name, other image_id -> "learned"
def test_survives_restart(tmp_path): ...            # new Store on same file: same start time and keys
def test_removed_key_alerts_again(profiles): ...
```

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `feat(live): profile lifecycle in SQLite`.

---

### Task 6: Alerts

**Files:** Create `hids/live/alerts.py`; Modify `store.py`; Test `tests/live/test_alerts.py`

**Consumes:** `Store`, `Profiles`, `Container`, `ProfileKey`. **Produces:**
- `Alert(id, source, severity, container: Container, reason, evidence, count, first_seen, last_seen, status, key: ProfileKey | None)`
- `Alerts(store, profiles)`: `add(source, severity, container, reason, evidence, now, key=None) -> tuple[Alert, bool]` (`True` = first occurrence); `mark(alert_id: int, status: str) -> None`; `list(status: str | None = None) -> list[Alert]`

Repeats merge on (source, container, reason) into an alert that is `open` or `dangerous`; after `normal`, the next occurrence is a new alert.

- [ ] **Step 1: Failing tests**

```python
def test_repeat_merges():                 # second add -> is_new False, count 2
def test_normal_on_profile_alert_accepts_key():   # observe() then returns "known"
def test_normal_on_falco_alert_only_closes():     # next add -> new id, is_new True
def test_dangerous_keeps_key_out():               # observe() still "new"; repeats merge
def test_bad_status_raises():                     # ValueError
```

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `feat(live): merged alerts with user verdicts`.

---

### Task 7: Docker identity, notifications, health

**Files:** Modify `hids/live/identity.py`; Create `notify.py`, `health.py`; Test `tests/live/test_identity.py`, `test_notify.py`, `test_health.py`

**Produces:**
- `DockerResolver(socket_path: str = "/var/run/docker.sock")`: `resolve(container_id: str) -> Container | None`, `GET /containers/{id}/json` (`Name` without `/`, `Image`); successes cached, failures retried after 60 s; an id that is not hex returns `None` without a request
- `Notifier(url: str | None)`: `send(alert: Alert) -> None` returns immediately; a worker thread POSTs Falco-format JSON (`rule, priority, output, time, output_fields`), 3 retries, bounded queue of 1000, drops counted in `.dropped`; `close()` flushes
- `Health(silent_after: timedelta = timedelta(minutes=10))`: `seen(source, now)`, `count(name)`, `problems(now) -> list[str]`, `.counters`

Tetragon is silent if no line arrives for `silent_after`. Falco is quiet when nothing is wrong, so its liveness is its `/healthz` endpoint, never the absence of alerts.

The Docker socket is root-equivalent. M1 runs on the host; M3 must put a read-only socket proxy in front of it.

- [ ] **Step 1: Failing tests**

```python
def test_resolve():                  # fake unix-socket server -> Container("web", "sha256:1")
def test_gone_container_is_none():   # 404 -> None, then retried after 60 s
def test_bad_id_no_request():        # "../x" -> None
def test_notify_does_not_block():    # receiver sleeps 2 s; send() returns < 0.1 s
def test_notify_retries_then_drops():   # always 500 -> 4 attempts, dropped == 1
def test_silent_tetragon_reported():    # seen at T0, problems(T0 + 11 min) names "tetragon"
```

- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit `feat(live): docker identity, notifications, sensor health`.

---

### Task 8: Engine, service and CLI

**Files:** Create `hids/live/{engine.py,server.py,cli.py}`; Modify `pyproject.toml` (`minihids = "hids.live.cli:main"`); Test `tests/live/test_engine.py`, `test_server.py`, `test_cli.py`

**Consumes:** everything above. **Produces:**
- `Engine(resolver, profiles, alerts, notifier, health)`: `handle_event(e: Event, now)`, `handle_falco(a: FalcoAlert, now)`, `approve(name: str, now)`
- `make_ingest_server(engine, token: str, host="127.0.0.1", port=8732)`: `POST /ingest/falco/<token>`, body ≤ 64 KiB. The token is in the path because Falco's HTTP output is assumed unable to add headers (confirm in Task 1)
- `minihids run --data DIR --tetragon-log FILE [--notify-url URL] [--falco-health URL] [--learn-hours 72] [--port 8732]`; `minihids status`; `minihids show NAME`; `minihids approve NAME`; `minihids forget NAME NUMBER` (removes the key with that number in `show`); `minihids alerts`; `minihids mark ID normal|dangerous`

`status` runs in another process, so `run` stores counters and current health problems through `Store`. `run` checks health every 30 s, polls `--falco-health`, and sends each new problem once as a notification. A new image ID for a known container name raises one `info` alert. Falco output is masked like other evidence.

Profile alerts: severity `warning`, reason `new <kind>: <key parts>`, evidence = masked binary, parent, arguments or path. Falco alerts: reason = rule name; host alerts use `Container("host", "")`. A Falco event-drop message counts as a health problem, not a container alert. The token is generated once into `DIR/token` (mode 0600). Printed text has control characters escaped. The read cursor is saved after the lines are handled.

- [ ] **Step 1: Failing tests**

```python
def test_learn_review_watch_flow():    # fake resolver; exec learned, approve, new exec -> 1 alert, 1 notification
def test_unresolved_counted():         # resolver -> None: no alert, counters["unresolved"] == 1
def test_bad_line_counted_not_fatal(): # counters["unparsed"] == 1, next event handled
def test_ingest_requires_token():      # wrong token 404, right token 200, 65 KiB body 413
def test_cli_escapes_control_chars():  # path with "\x1b[2J\n" never printed raw
def test_live_imports_stdlib_only():   # fresh interpreter: import hids.live.cli; no polars/numpy/yaml/hids.bench in sys.modules
def test_forget_key():                  # removed key alerts again when watching
def test_new_image_notice():           # same name, new image id -> one info alert
def test_health_notified_once():       # silent tetragon -> one notification over two checks; status shows it
def test_falco_drop_is_health():       # drop message -> counter and problem, no container alert
def test_replay_fixtures():            # Task 1 fixtures end to end: learning, approve, one unseen exec -> exactly 1 profile alert
```

- [ ] **Step 2–4:** Fail, implement, pass; then `uv run pytest -q` for the whole repository, expect no new failures.
- [ ] **Step 5:** Live check with the Task 1 stack and `--learn-hours 0.05`: learn, approve, run `docker exec minihids-probe sh -c 'id'`, expect one alert naming the container. Record it in the M0 run note.
- [ ] **Step 6:** Commit `feat(live): minihids engine, service and commands`.
