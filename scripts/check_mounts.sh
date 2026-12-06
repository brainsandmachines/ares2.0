#!/bin/bash
# Botero mount guard: keeps the two network mounts the crons depend on up, and mails the
# moment one is down and cannot be brought back -- instead of the next consumer failing.
#
#   /mnt/botero     QNAP CIFS share (fstab, `nofail`). Read/written by the weekly backup
#                   routes (backup_slurm_models.sh Sun 09:00, ms_weekly_sync.sh Mon 09:00).
#   ~/slurm_mount   read-only sshfs of the cluster home. Read by the 06:00 status check.
#
# Why this exists: on 2026-12-02 Botero rebooted while the QNAP was unreachable. `nofail` let
# the boot continue with /mnt/botero unmounted, the sshfs mount (manual-only) never came back,
# and nothing said so until the 06:00 status check failed four days running (spooled into the
# digest) and the Sunday backup aborted.
#
# Per mount, each run:
#   - healthy                      -> nothing (a recovery after a reported outage is noted)
#   - down / hung                  -> try to remount
#       - remount worked           -> normal-urgency note (lands in the digest)
#       - still down               -> URGENT mail, once per outage (state file below),
#                                     silent on later runs until it recovers
#
# The QNAP needs root to mount. The remount uses `sudo -n mount /mnt/botero`, which only works
# with this one sudoers line (sudo visudo -f /etc/sudoers.d/botero-mount):
#   tomer_a ALL=(root) NOPASSWD: /usr/bin/mount /mnt/botero
# Without it the guard still detects and mails; it just cannot heal the QNAP side itself.
#
# Install (Botero crontab -e):
#   @reboot sleep 180 && /home/tomer_a/Documents/ares/scripts/check_mounts.sh >> /home/tomer_a/Documents/ares/slurm_job_manager/logs/check_mounts.log 2>&1
#   5 * * * * /home/tomer_a/Documents/ares/scripts/check_mounts.sh >> /home/tomer_a/Documents/ares/slurm_job_manager/logs/check_mounts.log 2>&1
#
# Exit: 0 = both mounts healthy at the end of the run, 1 = at least one still down.

set -u -o pipefail

REPO_ROOT="${ARES_REPO:-/home/tomer_a/Documents/ares}"
STATE_DIR="${MOUNT_GUARD_STATE_DIR:-$REPO_ROOT/slurm_job_manager/logs}"
LOCK_FILE="$STATE_DIR/.check_mounts.lock"

QNAP_ROOT="${MOUNT_GUARD_QNAP_ROOT:-/mnt/botero}"
# Same sentinel as backup_slurm_models.sh: a mountpoint test alone passes on a wrong share.
QNAP_SENTINEL="${MOUNT_GUARD_QNAP_SENTINEL:-$QNAP_ROOT/aircc_archive}"

SSHFS_MOUNT="${MOUNT_GUARD_SSHFS_MOUNT:-$HOME/slurm_mount}"
SSHFS_REMOTE="${MOUNT_GUARD_SSHFS_REMOTE:-slurm:/home/ashtomer}"
# Same options as the `mount-slurm` alias in ~/.bashrc, plus BatchMode so cron never hangs on
# a password/host-key prompt.
SSHFS_OPTS="${MOUNT_GUARD_SSHFS_OPTS:-follow_symlinks,ro,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,BatchMode=yes,ConnectTimeout=20}"
# Something that only exists on the right remote tree; also the hung-mount probe.
SSHFS_SENTINEL="${MOUNT_GUARD_SSHFS_SENTINEL:-$SSHFS_MOUNT/projects/ares}"

PROBE_TIMEOUT="${MOUNT_GUARD_PROBE_TIMEOUT:-30}"
MOUNT_TIMEOUT="${MOUNT_GUARD_MOUNT_TIMEOUT:-90}"
# Tests set this to capture alerts in a file instead of mailing.
NOTIFY_LOG="${MOUNT_GUARD_NOTIFY_LOG:-}"

mkdir -p -m 0755 "$STATE_DIR"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[mounts] $(date -Is) SKIP: another run holds $LOCK_FILE" >&2
    exit 0
fi

log() { echo "[mounts] $(date -Is) $*"; }

notify() {
    local subject="$1" body="$2" dedup="$3" urgent="${4:-}"
    if [[ -n "$NOTIFY_LOG" ]]; then
        printf '%s\t%s\t%s\n' "${urgent:-normal}" "$dedup" "$subject" >> "$NOTIFY_LOG"
        return 0
    fi
    PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" python3 - "$subject" "$body" "$dedup" "$urgent" <<'PYEOF'
import sys
from aircc.aircc_job_manager.notify import make_emailer

subject, body, dedup, urgent = sys.argv[1:5]
emailer = make_emailer(source="botero.mounts")
if emailer is None:
    print(f"[notify] no emailer configured; would send: {subject}", file=sys.stderr)
else:
    emailer(subject, body, dedup_key=dedup or None, urgent=bool(urgent))
PYEOF
}

# is_mounted reads the mount table rather than stat-ing the path (what `mountpoint` does):
# stat on the root of a dead sshfs can block indefinitely.
is_mounted() {
    findmnt -rn --mountpoint "$1" >/dev/null 2>&1
}

# healthy <mountpoint> <sentinel>: mounted AND the sentinel answers within the timeout.
healthy() {
    is_mounted "$1" && timeout "$PROBE_TIMEOUT" test -d "$2"
}

remount_qnap() {
    timeout "$MOUNT_TIMEOUT" sudo -n mount "$QNAP_ROOT" 2>&1
}

remount_sshfs() {
    # A hung sshfs is still a mountpoint; detach it lazily first or sshfs refuses the target.
    if is_mounted "$SSHFS_MOUNT"; then
        fusermount -uz "$SSHFS_MOUNT" 2>&1 || true
    fi
    timeout "$MOUNT_TIMEOUT" sshfs "$SSHFS_REMOTE" "$SSHFS_MOUNT" -o "$SSHFS_OPTS" 2>&1
}

# guard <name> <mountpoint> <sentinel> <remount-fn> <hint>
# Returns 0 if the mount is healthy at the end, 1 otherwise.
guard() {
    local name="$1" mnt="$2" sentinel="$3" remount="$4" hint="$5"
    local down_flag="$STATE_DIR/.mount_down.$name"

    if healthy "$mnt" "$sentinel"; then
        if [[ -e "$down_flag" ]]; then
            log "$name: recovered (was reported down since $(cat "$down_flag"))"
            notify "[botero] $name mount recovered" \
"$mnt is healthy again. It was first reported down at $(cat "$down_flag")." \
                "botero-mount-recovered:$name"
            rm -f "$down_flag"
        fi
        return 0
    fi

    local why="not mounted"
    is_mounted "$mnt" && why="mounted but $sentinel missing or not answering within ${PROBE_TIMEOUT}s"
    log "$name: DOWN ($why) -- trying to remount"
    local out rc
    out="$($remount)"
    rc=$?

    if healthy "$mnt" "$sentinel"; then
        log "$name: remounted OK"
        notify "[botero] $name was down and has been remounted" \
"$mnt was $why. The mount guard remounted it and $sentinel answers again.

If this follows a reboot, the boot left it unmounted." \
            "botero-mount-healed:$name"
        rm -f "$down_flag"
        return 0
    fi

    log "$name: still DOWN after remount attempt (rc=$rc): $out"
    if [[ -e "$down_flag" ]]; then
        log "$name: already reported at $(cat "$down_flag"); not mailing again"
        return 1
    fi
    date -Is > "$down_flag"
    notify "[botero] $name mount is DOWN" \
"$mnt is $why, and the automatic remount failed (rc=$rc):

$out

$hint

This is mailed once per outage; the guard keeps retrying hourly and mails again when it recovers." \
        "botero-mount-down:$name" urgent
    return 1
}

status=0
guard qnap "$QNAP_ROOT" "$QNAP_SENTINEL" remount_qnap \
"Until it is back, the Sunday 09:00 slurm backup and the Monday 09:00 model sync will abort.
Fix: sudo mount $QNAP_ROOT  (if it says 'Host is down', the QNAP itself is unreachable)." \
    || status=1
guard sshfs "$SSHFS_MOUNT" "$SSHFS_SENTINEL" remount_sshfs \
"Until it is back, the 06:00 sjm status check fails.
Fix: mount-slurm  (if it fails, check: ssh slurm true)." \
    || status=1

[[ "$status" -eq 0 ]] && log "ok: qnap and sshfs healthy"
exit "$status"
