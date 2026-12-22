#!/usr/bin/env bash
# Is the installed stack really watching? Run after `up`. It starts one throwaway
# container, provokes a Falco rule in it, and removes it.
set -euo pipefail
cd "$(dirname "$0")"
compose=(docker compose -f compose.yaml)
probe=minihids-check
image=nginx:1.28@sha256:146adea4768b83c607d0bdfa4188464e3da6e0a3ad4475db1d1d8f64f27c29cc
trap 'docker rm -f "$probe" >/dev/null 2>&1 || true' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
minihids() { ./minihids "$@" </dev/null; }

running=$("${compose[@]}" ps --status running --services)
for service in docker-proxy core dashboard falco tetragon; do
  grep -qx "$service" <<<"$running" || fail "$service is not running"
done

docker run -d --name "$probe" "$image" >/dev/null
sleep 5
docker exec "$probe" true
docker exec "$probe" cat /etc/shadow >/dev/null
docker exec "$probe" sh -c 'echo x > /tmp/written; curl -s -o /dev/null http://127.0.0.1/'
sleep 40   # one health check cycle

status=$(minihids status)
grep -q '^watcher: running' <<<"$status" || fail "the watcher is not running"
grep -q 'problem:' <<<"$status" && fail "status reports a problem:
$status"
grep -q "^$probe " <<<"$status" || fail "no events from $probe (Tetragon or the proxy)"
grep -q '^minihids-' <<<"$(grep -v "^$probe " <<<"$status")" &&
  fail "our own containers are being profiled"
learned=$(minihids show "$probe")
grep -q 'write .* /tmp$' <<<"$learned" || fail "no write event: is the write policy loaded?"
grep -q 'connect .* 127.0.0.0/24' <<<"$learned" || fail "no connect event: is its policy loaded?"
minihids alerts | grep "$probe" | grep -q 'Read sensitive file' || fail "no Falco alert arrived"

board="http://$("${compose[@]}" port dashboard 8733)"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$board/api/state")" = 401 ] ||
  fail "the dashboard answers without its key"
key=$(minihids dashboard-url | sed 's/.*#key=//' | tr -d '\r')
curl -sf -H @- -o /dev/null "$board/api/state" <<<"Authorization: Bearer $key" ||
  fail "the dashboard does not answer with its key"
"${compose[@]}" exec -T dashboard python -c \
  "import socket; socket.create_connection(('1.1.1.1', 443), 3)" >/dev/null 2>&1 &&
  fail "the dashboard can reach the internet"

core=$("${compose[@]}" ps -q core)
docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$core" | grep -q docker.sock &&
  fail "core holds the Docker socket"
token=$("${compose[@]}" exec -T core cat /var/lib/minihids/token)
# shellcheck disable=SC2009  # pgrep would put the token on its own command line
ps -eo args | grep -qF -f <(printf '%s\n' "$token") && fail "the token shows in ps"
"${compose[@]}" exec -T core python -c \
  "import socket; socket.create_connection(('1.1.1.1', 443), 3)" >/dev/null 2>&1 &&
  fail "core can reach the internet"
echo ok
