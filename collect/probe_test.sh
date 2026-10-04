#!/usr/bin/env bash
# Probe gate: prove sysdig's modern_bpf driver can capture syscalls on this
# host kernel from inside a privileged rootful Podman container (ADR-0003).
#
# Usage:  sudo collect/probe_test.sh [IMAGE]
#   IMAGE  optional override of the pinned sysdig image.
#
# PASS (exit 0): a 10 s capture succeeds and yields >= 1000 entry events.
#                Prints image_digest=, events=, events_per_sec=.
# FAIL (exit 1): capture failed or too few events; captured stderr is printed
#                with a pointer to the fallback (auditd) in ADR-0003.
# Exit 2: not run as root (rootful podman is required).
set -euo pipefail

IMAGE="${1:-docker.io/sysdig/sysdig:0.41.4}"
CONTAINER=hids-sysdig-probe
DURATION=10
MIN_EVENTS=1000

if [[ ${EUID} -ne 0 ]]; then
  echo "probe_test.sh: must run as root (rootful podman): sudo collect/probe_test.sh [IMAGE]" >&2
  exit 2
fi

OUT=$(mktemp -d)
trap 'rm -rf "$OUT"; podman rm -f "$CONTAINER" >/dev/null 2>&1 || true' EXIT

fail() {
  echo "probe FAILED: $1" >&2
  if [[ -s "$OUT/stderr.txt" ]]; then
    echo "--- captured stderr ---" >&2
    cat "$OUT/stderr.txt" >&2
  fi
  echo "FALLBACK: see ADR-0003 (auditd)" >&2
  exit 1
}

podman pull "$IMAGE"
echo "image_digest=$(podman image inspect --format '{{.Digest}}' "$IMAGE")"

# --entrypoint sysdig skips the image's scap-driver-loader, which tries (and
# fails) to dkms-build the kernel-module driver; modern_bpf needs no module,
# and the loader's stdout would otherwise be counted as events below.
capture_rc=0
podman run --rm --name "$CONTAINER" --privileged --pid=host --entrypoint sysdig \
  -v /proc:/host/proc:ro -v /dev:/host/dev -v "$OUT":/out:Z \
  "$IMAGE" --modern-bpf -s 1 -M "$DURATION" -w /out/probe.scap \
  2>"$OUT/stderr.txt" || capture_rc=$?
[[ $capture_rc -eq 0 ]] || fail "capture exited with status $capture_rc"

count_rc=0
count=$(podman run --rm --entrypoint sysdig -v "$OUT":/out:Z "$IMAGE" \
  -r /out/probe.scap "evt.dir=>" 2>>"$OUT/stderr.txt" | wc -l) || count_rc=$?
[[ $count_rc -eq 0 ]] || fail "reading capture failed (status $count_rc)"

echo "events=$count"
echo "events_per_sec=$((count / DURATION))"
[[ $count -ge $MIN_EVENTS ]] || fail "only $count events (< $MIN_EVENTS)"
echo "probe PASSED"
