#!/usr/bin/env bash
# M0 probe: start Falco and Tetragon next to a throwaway nginx, provoke the four
# event kinds, and keep the lines that belong to that nginx.
# Raw logs (they include host activity) stay in data/probe, which git ignores.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
out=../../data/probe
mkdir -p "$out"
trap 'docker compose down --volumes >/dev/null 2>&1' EXIT

exercise() {
  docker exec -t minihids-probe sh -c 'echo x > /tmp/probe'
  docker exec -t minihids-probe cat /etc/shadow >/dev/null
  docker exec minihids-probe curl -s -o /dev/null https://example.com
}

docker compose up -d falco tetragon
sleep 30
ids=()
for _ in 1 2; do
  docker compose up -d --force-recreate target
  sleep 5
  exercise
  ids+=("$(docker inspect -f '{{.Id}}' minihids-probe)")
done
sleep 10

mapfile -t sensors < <(docker compose ps -q falco tetragon)
docker stats --no-stream "${sensors[@]}" | tee "$out/stats.txt"
docker compose logs --no-log-prefix falco >"$out/falco.raw"
docker compose exec -T tetragon sh -c 'cat /var/log/tetragon/*.log' >"$out/tetragon.raw"
docker compose logs --no-log-prefix tetragon >"$out/tetragon.stderr"

for sensor in falco tetragon; do
  python3 -I filter.py "${ids[@]}" <"$out/$sensor.raw" >"$out/$sensor.jsonl"
  printf '%s: %s lines, %s from the probe containers\n' "$sensor" \
    "$(wc -l <"$out/$sensor.raw")" "$(wc -l <"$out/$sensor.jsonl")"
done
