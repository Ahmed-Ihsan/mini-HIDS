# M2: the dashboard

> Execution: superpowers:executing-plans (inline, TDD), then one independent review of the branch.

**Goal:** the operations console approved as `docs/design/dashboard-v3.html`, on real data.

**Architecture:** `minihids dashboard` is its own process and compose service. It reads the same
SQLite database as the watcher and writes only through `Engine` (mark, approve, forget). The
watcher is not changed, so a running soak test is not disturbed.

**Spec:** `docs/superpowers/specs/2026-12-22-minihids-platform-design.md` (sections 3.1, 4, 5, 6)

## Global constraints

- Standard library only; no build step and no third-party scripts or fonts in the page.
- Published on the host's loopback only. Every `/api/*` request needs the dashboard token (not the
  Falco one); the Host header is checked; changes need a JSON content type and a same origin.
- Everything that came from a container is shown as text, never as markup.
- The dashboard container has no Docker socket and cannot reach the internet.
- Nothing is shown that the backend does not know: no links between containers, no sensor timings.
- Arabic (default) and English; dark (default) and light.

## Tasks

1. `store`: record when each key was first learned (a trigger, so a running watcher records it
   too). `dashboard/state.py`: `overview(engine, now)`, `container(engine, name, now)`.
   Tests: one container per name (latest image); states; open alert counts; public destinations
   only; curve counts older keys from the start; rate.
2. `dashboard/server.py`: `make_dashboard_server(engine, token, host, port, public_port)`;
   `GET /api/state`, `GET /api/container?name=`, `POST /api/mark|approve|forget`.
   Tests: 401 without token, 403 wrong Host, cross-origin and non-JSON changes refused, actions
   change the database, bad input is 400, security headers, no path reaches outside the three files.
3. `dashboard/static/`: the v3 page on the API. Checked in a browser.
4. CLI `dashboard`, `dashboard-url`; compose service on a network without masquerading;
   `check.sh` asserts 401 without token, 200 with it, and no internet. Docs.
5. Start only the new service beside the running soak; verify on its real data.

## Review focus

1. A process or path name containing HTML or script is inert on every page.
2. Another web page in the user's browser, or another local user, can neither read nor change.
3. Approve or mark while the watcher is writing: nothing lost, no crash.
4. Thousands of alerts or keys: the page stays usable.
5. Watcher stopped or problems standing: the page says so, never "calm".
