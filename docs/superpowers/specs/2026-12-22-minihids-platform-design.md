# miniHids Platform v0.1: behaviour-learning HIDS for container hosts

| | |
|---|---|
| Date | 2026-12-22 |
| Status | Approved (2026-12-22) |
| Related | [PRD](../../PRD.md) (this is an early, different form of its Phase 3) |

## 1. Goal

An open-source tool that people actually use, built by one developer, shipped small and then improved.

It learns what each container on a Linux host normally does, and alerts when a container does
something new. Known attacks are covered by an existing rule engine.

Who it is for: whoever runs one Linux server with containers, without Kubernetes.

## 2. Scope

**In v0.1:** one host; Docker; Falco alerts; behaviour profiles built from Tetragon events; a web
dashboard; outbound notifications through Falcosidekick.

**Not in v0.1:**
- Multiple servers and log search (v0.2, with Grafana Loki).
- Podman (after v0.1, once the sensors are shown to report Podman container identity).
- Blocking or killing processes.
- Kubernetes (Kubescape already covers learn-then-alert there).
- File integrity, vulnerability scanning, compliance (Wazuh does this for us).
- Syscall-sequence models. The 82-model benchmark stays as it is and may become an extra sensor later.

## 3. Architecture

```
 Falco ──(HTTP JSON)──────────┐
                              ├─► miniHids core ─► Falcosidekick ─► Telegram / Slack / email
 Tetragon ─(JSON export file)─┘        │
                                       ├─► SQLite (profiles, alerts, read offsets)
                                       └─► web dashboard (loopback only)
```

All components run from one `docker compose` file. Image versions are pinned by digest, because the
sensors run privileged.

### 3.1 Units

Code lives in `hids/live/`, with its own entry point `minihids`. It must not import the benchmark
code: it depends only on the standard library and `pyyaml`, so the image stays small.

| Unit | Does | Depends on |
|---|---|---|
| `sources.falco` | Turns a Falco JSON message into an `Alert` | event types |
| `sources.tetragon` | Follows the export file and yields `Event`s | event types |
| `identity` | Container ID to (name, image ID), through the Docker API | none |
| `health` | Sensor liveness and loss counters | none |
| `normalize` | Turns an `Event` into a profile key (section 4.2) | event types |
| `profile` | Learns keys, answers "is this new?" | store |
| `alerts` | Merges repeats, sets status | store |
| `notify` | Sends new alerts to Falcosidekick in Falco JSON format | alerts |
| `store` | SQLite access; the only unit that writes SQL | none |
| `web` | Dashboard and API | alerts, profile |

Adding a sensor means adding one `sources.*` module; nothing else changes.

The existing `hids gui` (benchmark results, read-only) stays unchanged. The new dashboard reuses its
approach (standard-library server, strict headers, Host check) but is a separate server, because it
accepts changes.

## 4. Behaviour

### 4.1 Profile lifecycle

A profile belongs to (container name, image ID).

`learning` → `review` → `watching`

- `learning`: for a set time (default 72 hours). Keys are recorded; no profile alerts. Falco alerts
  are still raised.
- `review`: the user sees what was learned, removes anything suspicious, and approves. Keys not yet
  in the profile are collected as pending, so nothing is silently accepted.
- `watching`: a key that is not in the profile raises an alert.
- A new image ID starts a new profile in `learning`, with a visible notice.

A profile holds at most 5000 keys; a full profile is reported as a health problem.

### 4.2 Profile keys

| Kind | Key |
|---|---|
| exec | binary path, parent binary path |
| connect | binary, destination network (/24 for IPv4, /64 for IPv6), port |
| listen | binary, protocol, port |
| write | binary, parent directory of the file |

Directory names that look generated (long hex, UUIDs, digits only) are replaced by `*`.
These rules are the main lever against false alarms and will be tuned with real data.

Known limit: destinations are addresses, not DNS names, so services behind CDNs can be noisy.

### 4.3 Alerts

Fields: source (`falco` or `profile`), severity, container, reason, evidence, count, first seen,
last seen, status (`open`, `normal`, `dangerous`).

- The same reason on the same container is one alert with a counter. Only its first occurrence
  sends a notification.
- At most 30 new profile alerts per container per minute; the rest are counted on one summary
  alert, so that unique names cannot fill the disk or the user's phone.
- **Normal** on a profile alert adds the key to the profile. On a Falco alert it only closes the
  alert; Falco rules are not changed.
- **Dangerous** keeps the alert on record and does not add the key.

## 5. Failures

A security tool must not go blind silently.

- No data from Tetragon for a set time, a failing Falco health endpoint (Falco is silent when
  nothing is wrong), or dropped events reported by a sensor: dashboard banner and
  a notification.
- Unparseable events are counted and shown, never fatal.
- The read position in the Tetragon file is stored, and file rotation is followed, so a restart
  resumes where it stopped.
- Falco messages sent while the core is down are lost. Accepted for v0.1.
- Notification failure is retried and never blocks event processing.

## 6. Security

- Process names, arguments and paths are attacker-controlled. The dashboard treats them as text only.
- Arguments are not part of profile keys. In alert evidence, values that look like secrets are masked.
- The dashboard binds to loopback. Changes require a token and reject cross-site requests.
- The Falco ingest endpoint requires a token.
- Looking up containers needs the Docker socket, which is root-equivalent. In the packaged
  install the core never holds it: a small proxy of our own answers one question, a
  container's name, image ID and own-component label, so environment variables never reach the
  core. Falco, already privileged, holds the socket too.
- Out of scope: an attacker who already has root on the host can disable the sensors.

## 7. Testing and success

- Unit tests use recorded Falco and Tetragon JSON as fixtures; no privileges needed.
- End-to-end: a web container, a scripted attack (shell inside it, write a file, connect out).
- Soak: run against a real service for at least 24 hours and count false alarms.

v0.1 is done when:
1. One command installs and starts it on a fresh Docker host.
2. The scripted attack produces alerts that name the container, the process and the reason.
3. False profile alerts after review are below one per hour in the soak test (a target to measure,
   not a promise).

## 8. Milestones

| | Content |
|---|---|
| M0 | Probe: do Falco and Tetragon run on the development host and report container identity? |
| M1 | Core: parse, profile, alerts, from recorded fixtures |
| M3 | Compose install, notifications, attack demo, soak test (done before M2: the false-alarm rate decides what a dashboard should show) |
| M2 | Dashboard: review a profile, handle alerts |

## 9. To verify in M0

- Both sensors load on the development kernel.
- Tetragon outside Kubernetes reports a usable Docker container ID, and how to get name and image ID.
- Which tracing policies are needed for connect, listen and write events, and their CPU cost.
- Licences of the exact versions shipped.

If Tetragon fails on any of these, the fallback is to feed profiles from Falco rules that emit the
same events. That needs its own design note.

## 10. Licence

Apache-2.0. The repository has no LICENSE file yet; it is added with the first release work.
