#!/usr/bin/env bash
# Recorder: capture a local workstation session with sysdig (modern_bpf) in a
# privileged rootful Podman container (ADR-0003).
#
# Usage:  sudo collect/record.sh SESSION --activities LIST
#               [--minutes N] [--file-mb N] [--snaplen N] [--image IMG] [--profile P]
#   SESSION       session name, session_NNN (e.g. session_001)
#   --activities  comma-separated description of the session's activities
#   --minutes     recording duration in minutes (default 30)
#   --file-mb     capture rotation size in MB (default 1000)
#   --snaplen     capture snaplen in bytes (default 1)
#   --image       sysdig container image (default docker.io/sysdig/sysdig:0.41.4)
#   --profile     activity profile stored in the manifest (default workstation-default)
#
# Do NOT run miniHids benchmark steps while recording: they would either end up
# in the capture or steal CPU from it.
#
# Exit codes: 0 recorded and validated ok, 1 capture failed, a recorder container
# is already running, or the session did not validate, 2 not run as root, 3 session directory already exists, 64
# usage error.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: record.sh SESSION --activities LIST [--minutes N] [--file-mb N]
                    [--snaplen N] [--image IMG] [--profile P]

Records a local workstation syscall session with sysdig (modern_bpf) in a
privileged rootful Podman container (ADR-0003). SESSION must be named
session_NNN; the capture lands in data/raw/local/SESSION/.

Do NOT run miniHids benchmark steps while recording.
EOF
}

usage_error() {
  usage >&2
  echo "record.sh: $1" >&2
  exit 64
}

SESSION=
ACTIVITIES=
MINUTES=30
FILE_MB=1000
SNAPLEN=1
IMAGE=docker.io/sysdig/sysdig:0.41.4
PROFILE=workstation-default

while [[ $# -gt 0 ]]; do
  case $1 in
    --activities)
      [[ $# -ge 2 ]] || usage_error "--activities needs a value"
      ACTIVITIES=$2
      shift 2
      ;;
    --minutes|--file-mb|--snaplen|--image|--profile)
      [[ $# -ge 2 ]] || usage_error "$1 needs a value"
      case $1 in
        --minutes) MINUTES=$2 ;;
        --file-mb) FILE_MB=$2 ;;
        --snaplen) SNAPLEN=$2 ;;
        --image) IMAGE=$2 ;;
        --profile) PROFILE=$2 ;;
      esac
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --*)
      usage_error "unknown option $1"
      ;;
    *)
      [[ -z $SESSION ]] || usage_error "unexpected argument $1"
      SESSION=$1
      shift
      ;;
  esac
done

[[ $SESSION =~ ^session_[0-9]{3}$ ]] \
  || usage_error "session name must match session_NNN (got '${SESSION:-<none>}')"
[[ -n $ACTIVITIES ]] || usage_error "--activities is required"

if [[ ${EUID} -ne 0 ]]; then
  echo "record.sh: must run as root (rootful podman): sudo collect/record.sh $SESSION --activities $ACTIVITIES" >&2
  exit 2
fi
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "$SCRIPT_DIR/.." && pwd)
DIR=$PROJECT/data/raw/local/"$SESSION"

# Owner of everything the recorder creates. Without sudo (su, pkexec) fall back to
# the project's owner rather than root, which would lock the user out of the data.
SUDO_UID=${SUDO_UID:-$(stat -c %u "$PROJECT")}
SUDO_GID=${SUDO_GID:-$(stat -c %g "$PROJECT")}

if [[ -e $DIR ]]; then
  echo "record.sh: session directory already exists: $DIR" >&2
  exit 3
fi

# A leftover recorder would make `podman run --name hids-sysdig` fail; checking first
# also means the cleanup below can only ever remove this run's container.
if podman container exists hids-sysdig; then
  echo "record.sh: a hids-sysdig container already exists (another recording?); remove it with: sudo podman rm -f hids-sysdig" >&2
  exit 1
fi

# Create data/raw/local as the invoking user: a root-owned 0700 parent would lock the
# user out of every session (validation and ingest run unprivileged).
sudo -u "#${SUDO_UID}" mkdir -p "$PROJECT/data/raw/local"
# chown also repairs a parent left root-owned by an earlier version of this script
chown "${SUDO_UID}:${SUDO_GID}" "$PROJECT/data/raw/local"
chmod 0700 "$PROJECT/data/raw/local"

umask 077
mkdir -p "$DIR"
chmod 0700 "$DIR"

# On every exit, failed captures included, remove the recorder container (once this
# run may have created it) and hand the session dir back to the user, so
# sysdig.stderr stays readable and a failed session can be removed without sudo.
STARTED=0
cleanup() {
  if [[ $STARTED -eq 1 ]]; then
    podman rm -f hids-sysdig >/dev/null 2>&1 || true
  fi
  chown -R "${SUDO_UID}:${SUDO_GID}" "$DIR" 2>/dev/null || true
}
trap cleanup EXIT

KERNEL=$(uname -r)
podman image inspect "$IMAGE" >/dev/null 2>&1 || podman pull "$IMAGE" >/dev/null
DIGEST=$(podman image inspect --format '{{.Digest}}' "$IMAGE")
SYSVER=$(podman run --rm --entrypoint sysdig "$IMAGE" --version)
START_TIME=$(date --iso-8601=seconds)

FILTER="not container.name = hids-sysdig and not proc.name in (sysdig, conmon, podman, crun) and not proc.exepath startswith \"$PROJECT/.venv/\""

# Set before the run: a Ctrl-C while `podman run -d` starts the container must still
# remove it (no other hids-sysdig can exist, see the check above).
STARTED=1
# --entrypoint sysdig skips the image's scap-driver-loader (see probe_test.sh):
# the loader would try to dkms-build the kernel module, which modern_bpf does
# not need, and delay (or break) the start of the capture.
CID=$(podman run -d --name hids-sysdig --privileged --pid=host --entrypoint sysdig \
  -v /proc:/host/proc:ro -v /dev:/host/dev -v "$DIR":/out:Z \
  "$IMAGE" --modern-bpf -s "$SNAPLEN" -M "$((MINUTES * 60))" -z -C "$FILE_MB" \
  -w /out/capture.scap.gz "$FILTER") || {
    echo "record.sh: failed to start the recorder container" >&2
    exit 1
  }
echo "record.sh: recording $SESSION for $MINUTES minutes (Ctrl-C stops early and finalises)"

INTERRUPTED=0
# On INT/TERM stop the container (sysdig then finalises the capture) and let
# the script continue to the normal finalisation below.
trap 'INTERRUPTED=1; podman stop -t 10 hids-sysdig >/dev/null 2>&1 || true' INT TERM

# `podman wait` exits 0 whatever the container's exit code and prints that code
# on stdout, so the code must be read from stdout. If podman wait itself fails
# or prints anything but a plain integer (Ctrl-C reaches podman wait too, via
# the INT trap above), the code is unknown and must not pass as success.
WAIT_RC=1
if WAIT_OUT=$(podman wait hids-sysdig) && [[ $WAIT_OUT =~ ^[0-9]+$ ]]; then
  WAIT_RC=$WAIT_OUT
fi
podman logs hids-sysdig >"$DIR/sysdig.stderr" 2>&1 || true
END_TIME=$(date --iso-8601=seconds)

if [[ $WAIT_RC -ne 0 && $INTERRUPTED -eq 0 ]]; then
  echo "record.sh: capture failed (sysdig exited with $WAIT_RC); stderr saved to $DIR/sysdig.stderr" >&2
  exit 1
fi

# With -C sysdig appends a counter directly to the -w name (capture.scap.gz0,
# capture.scap.gz1, ...); normalise to capture-NNN.scap.gz in numeric order.
shopt -s nullglob
RAW=("$DIR"/capture.scap.gz*)
shopt -u nullglob
CAPS=()
if [[ ${#RAW[@]} -gt 0 ]]; then
  mapfile -t CAPS < <(for f in "${RAW[@]}"; do
    s=${f##*/capture.scap.gz}
    printf '%s\t%s\n' "${s:--1}" "$f"
  done | sort -n -k1,1 | cut -f2-)
fi
i=0
for f in "${CAPS[@]}"; do
  mv "$f" "$DIR/capture-$(printf '%03d' "$i").scap.gz"
  i=$((i + 1))
done

# A run without a capture file (sysdig failed to write one, even after a clean
# exit) must never reach validation: the manifest would mark it valid.
if [[ ${#CAPS[@]} -eq 0 ]]; then
  echo "record.sh: no capture file was written; stderr saved to $DIR/sysdig.stderr" >&2
  exit 1
fi

"$PROJECT/.venv/bin/python" -m hids.collect.manifest write \
  --session-dir "$DIR" \
  --start "$START_TIME" \
  --end "$END_TIME" \
  --activities "$ACTIVITIES" \
  --profile "$PROFILE" \
  --image "$IMAGE" \
  --image-digest "$DIGEST" \
  --kernel "$KERNEL" \
  --sysdig-version "$SYSVER" \
  --snaplen "$SNAPLEN" \
  --filter "$FILTER" \
  --container-id "$CID" \
  --stderr-file "$DIR/sysdig.stderr"

find "$DIR" -maxdepth 1 -type f -exec chmod 0600 {} +
chown -R "${SUDO_UID}:${SUDO_GID}" "$DIR"

VALIDATION_RC=0
sudo -u "#${SUDO_UID}" "$PROJECT/.venv/bin/python" -m hids.collect.validate "$DIR" \
  || VALIDATION_RC=$?
exit "$VALIDATION_RC"
