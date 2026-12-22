#!/usr/bin/env bash
# minihids against the real sensors: learn a throwaway nginx, approve it, then do
# something new in it and stop Falco. Everything it records stays in data/.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
work=data/live-check
rm -rf "$work" data/probe/tetragon
mkdir -p "$work" data/probe/tetragon

uv run minihids run --data "$work" --tetragon-log data/probe/tetragon/tetragon.log \
  --falco-health http://127.0.0.1:8765/healthz --learn-hours 0.02 >"$work/run.log" 2>&1 &
watcher=$!
until [ -s "$work/token" ]; do sleep 1; done
MINIHIDS_TOKEN=$(cat "$work/token")
export MINIHIDS_TOKEN
compose=(docker compose -f deploy/probe/compose.yaml -f deploy/probe/live.yaml)
trap '"${compose[@]}" down --volumes >/dev/null 2>&1; kill "$watcher" 2>/dev/null' EXIT

"${compose[@]}" up -d falco tetragon
sleep 30
"${compose[@]}" up -d target
sleep 5
docker exec minihids-probe sh -c true          # learned: a shell may run here
sleep 90                                       # learning ends
uv run minihids approve minihids-probe --data "$work"
docker exec minihids-probe sh -c id >/dev/null              # new program
docker exec -t minihids-probe cat /etc/shadow >/dev/null    # Falco's rule
sleep 10
echo "--- status"; uv run minihids status --data "$work"
echo "--- alerts for the probe"
uv run minihids alerts --data "$work" | grep -A1 ' minihids-probe ' | cut -c1-200

"${compose[@]}" stop falco >/dev/null 2>&1
sleep 75   # two failed health checks
echo "--- status with Falco stopped"; uv run minihids status --data "$work" | head -4
echo "--- watcher log"; tail -5 "$work/run.log"
