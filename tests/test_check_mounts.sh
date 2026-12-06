#!/bin/bash
# Exercises scripts/check_mounts.sh against stubbed findmnt/sudo/sshfs/fusermount.
# Run directly: bash tests/test_check_mounts.sh
set -euo pipefail

GUARD="$(cd "$(dirname "$0")/.." && pwd)/scripts/check_mounts.sh"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

fail() { echo "[FAIL] $*" >&2; exit 1; }

FAKE="$T/fake"       # mount state: $FAKE/mounted.<name>, $FAKE/<name>_heals
BIN="$T/bin"
mkdir -p "$FAKE" "$BIN" "$T/state" "$T/qnap" "$T/sshfs"

# findmnt -rn --mountpoint <path>: "mounted" iff the fake flag for that path exists.
cat > "$BIN/findmnt" <<EOF
#!/bin/bash
mp="\${@: -1}"
case "\$mp" in
  "$T/qnap")  [[ -e "$FAKE/mounted.qnap" ]] ;;
  "$T/sshfs") [[ -e "$FAKE/mounted.sshfs" ]] ;;
  *) exit 1 ;;
esac
EOF
# A successful mount makes the flag and the sentinel appear; a failed one prints an error.
cat > "$BIN/sudo" <<EOF
#!/bin/bash
echo "sudo \$*" >> "$FAKE/calls"
if [[ -e "$FAKE/qnap_heals" ]]; then touch "$FAKE/mounted.qnap"; mkdir -p "$T/qnap/aircc_archive"; exit 0; fi
echo "mount error(112): Host is down"; exit 32
EOF
cat > "$BIN/sshfs" <<EOF
#!/bin/bash
echo "sshfs \$*" >> "$FAKE/calls"
if [[ -e "$FAKE/sshfs_heals" ]]; then touch "$FAKE/mounted.sshfs"; mkdir -p "$T/sshfs/projects/ares"; exit 0; fi
echo "read: Connection reset by peer"; exit 1
EOF
cat > "$BIN/fusermount" <<EOF
#!/bin/bash
echo "fusermount \$*" >> "$FAKE/calls"
rm -f "$FAKE/mounted.sshfs"; rm -rf "$T/sshfs/projects"
EOF
chmod +x "$BIN"/*

run_guard() {
    set +e
    PATH="$BIN:$PATH" \
    MOUNT_GUARD_STATE_DIR="$T/state" \
    MOUNT_GUARD_QNAP_ROOT="$T/qnap" \
    MOUNT_GUARD_SSHFS_MOUNT="$T/sshfs" \
    MOUNT_GUARD_NOTIFY_LOG="$T/notify" \
    MOUNT_GUARD_PROBE_TIMEOUT=5 \
    "$GUARD" > "$T/out" 2>&1
    RC=$?
    set -e
}
reset_notify() { : > "$T/notify"; : > "$FAKE/calls"; }
count() { grep -c -- "$1" "$T/notify" || true; }

healthy_both() {
    touch "$FAKE/mounted.qnap" "$FAKE/mounted.sshfs"
    mkdir -p "$T/qnap/aircc_archive" "$T/sshfs/projects/ares"
}

# 1. Both healthy: exit 0, no mail, no mount attempts.
healthy_both; reset_notify
run_guard
[[ $RC -eq 0 ]] || fail "healthy: rc=$RC"
[[ ! -s "$T/notify" ]] || fail "healthy: unexpected mail: $(cat "$T/notify")"
[[ ! -s "$FAKE/calls" ]] || fail "healthy: unexpected mount calls: $(cat "$FAKE/calls")"

# 2. After a "reboot" both are down, and both remounts work: exit 0, two normal "healed" notes.
rm -f "$FAKE/mounted."*; rm -rf "$T/qnap/aircc_archive" "$T/sshfs/projects"
touch "$FAKE/qnap_heals" "$FAKE/sshfs_heals"; reset_notify
run_guard
[[ $RC -eq 0 ]] || fail "heal: rc=$RC; $(cat "$T/out")"
[[ $(count "^normal	botero-mount-healed:qnap") -eq 1 ]] || fail "heal: qnap note missing: $(cat "$T/notify")"
[[ $(count "^normal	botero-mount-healed:sshfs") -eq 1 ]] || fail "heal: sshfs note missing"
[[ $(count "^urgent") -eq 0 ]] || fail "heal: should not be urgent"
grep -q "^sudo -n mount $T/qnap$" "$FAKE/calls" || fail "heal: wrong qnap mount call: $(cat "$FAKE/calls")"
grep -q "BatchMode=yes" "$FAKE/calls" || fail "heal: sshfs must run with BatchMode"

# 3. QNAP down and cannot be mounted: urgent once, silent on the next run, recovered note after.
rm -f "$FAKE/qnap_heals" "$FAKE/mounted.qnap"; rm -rf "$T/qnap/aircc_archive"; reset_notify
run_guard
[[ $RC -eq 1 ]] || fail "down: rc=$RC"
[[ $(count "^urgent	botero-mount-down:qnap") -eq 1 ]] || fail "down: urgent mail missing: $(cat "$T/notify")"
[[ -e "$T/state/.mount_down.qnap" ]] || fail "down: state flag not written"
grep -q "Host is down" "$T/out" || fail "down: mount error not logged"
run_guard
[[ $RC -eq 1 ]] || fail "down again: rc=$RC"
[[ $(count "^urgent") -eq 1 ]] || fail "down again: re-mailed: $(cat "$T/notify")"
healthy_both
run_guard
[[ $RC -eq 0 ]] || fail "recover: rc=$RC"
[[ $(count "^normal	botero-mount-recovered:qnap") -eq 1 ]] || fail "recover: note missing: $(cat "$T/notify")"
[[ ! -e "$T/state/.mount_down.qnap" ]] || fail "recover: state flag not cleared"

# 4. Wrong share: mounted but the sentinel is missing -> treated as down.
healthy_both; rm -rf "$T/qnap/aircc_archive"; reset_notify
run_guard
[[ $RC -eq 1 ]] || fail "sentinel: rc=$RC"
grep -q "aircc_archive missing" "$T/out" || fail "sentinel: reason not logged: $(cat "$T/out")"
rm -f "$T/state/.mount_down."*

# 5. Hung sshfs (mounted, sentinel gone): lazily detached before remounting.
healthy_both; rm -rf "$T/sshfs/projects"; touch "$FAKE/sshfs_heals"; reset_notify
run_guard
[[ $RC -eq 0 ]] || fail "hung: rc=$RC; $(cat "$T/out")"
grep -q "^fusermount -uz $T/sshfs$" "$FAKE/calls" || fail "hung: no lazy unmount: $(cat "$FAKE/calls")"
head -1 "$FAKE/calls" | grep -q "^fusermount" || fail "hung: unmount must precede sshfs"

echo "[OK] check_mounts.sh: all cases pass"
