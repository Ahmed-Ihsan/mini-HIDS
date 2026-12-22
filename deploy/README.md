# Installing miniHids on a Docker host

Alerts when a container does something it did not do while you watched it learn.
Needs Linux with BTF (`/sys/kernel/btf/vmlinux`), Docker and Compose.

```bash
docker compose -f deploy/compose.yaml up -d --build
```

Then open the dashboard. This prints its address, with the key it needs:

```bash
deploy/minihids dashboard-url
```

It listens on this host only (port 833). From another computer, forward it over SSH with
`ssh -L 8833:127.0.0.1:833 your-server`, then open the same address with 8833 in it.

Treat the address like a password: whoever has it can approve behaviour. If it leaked:

```bash
deploy/minihids dashboard-url --new-key
docker compose -f deploy/compose.yaml restart dashboard
```

Rootless Docker cannot publish a port under 1024: set `MINIHIDS_DASHBOARD_PORT` in `.env`, and
know that another user of the host could then take the port over while the dashboard is down.

Or use the command line:

| Command | |
|---|---|
| `deploy/minihids status` | is it watching, and what needs you |
| `deploy/minihids show NAME` | what was learned about a container |
| `deploy/minihids forget NAME NUMBER` | remove something that should not have been learned |
| `deploy/minihids approve NAME` or `approve --all` | start alerting, after learning (72 h by default) |
| `deploy/minihids alerts` | list alerts |
| `deploy/minihids mark ID normal\|dangerous` | say what an alert was |
| `deploy/minihids rate` | alerts per watched hour |
| `deploy/check.sh` | test the install with a throwaway container |

Settings and notifications: copy `.env.example` to `.env`.

## What you are trusting

- Falco and Tetragon run **privileged**, which is root on the host. Falco also holds the
  Docker socket.
- Our own services hold as little as possible: only `docker-proxy` has the Docker socket, and it
  answers one question, a container's name and image.
- The dashboard has no Docker socket and no way out to the internet. It is published on
  `127.0.0.1` and asks for its key.
- Nothing can reach the outside except `falcosidekick`, which runs only if you enable it.
- Whoever already has root on the host can switch all of this off.

## Removing

```bash
docker compose -f deploy/compose.yaml --profile notify down        # keeps what was learned
docker compose -f deploy/compose.yaml --profile notify down -v     # forgets everything
```
