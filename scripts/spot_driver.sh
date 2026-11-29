#!/usr/bin/env bash
# Keep a Spot TPU slice alive until the suite for that slice is done. Run it from
# Cloud Shell (or any machine with gcloud) inside nohup or tmux:
#   SLICE=v6e-4 ZONES="europe-west4-a us-east5-a" nohup scripts/spot_driver.sh > driver.log 2>&1 &
# On each pass it (re)creates the VM if it is missing or preempted, trying the zones in
# order, bootstraps it, pushes the results it already has so sweep.py skips finished runs,
# starts the sweep, and pulls results every few minutes. It deletes the VM when the sweep
# ends with every run present, or when MAX_HOURS is reached.
set -uo pipefail

SLICE="${SLICE:-v6e-4}"
ZONES="${ZONES:-europe-west4-a us-east5-a us-east5-b us-central1-a us-east1-d asia-northeast1-b}"
MAX_HOURS="${MAX_HOURS:-20}"
SWEEP_FLAGS="${SWEEP_FLAGS:---budget-minutes 600}"
POLL="${POLL:-180}"
export TPU_VM="tpu-$SLICE" TPU_USER="${TPU_USER:-$USER}" TPU_MODE=spot
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TPU="$ROOT/scripts/tpu.sh"
KEY="${TPU_KEY:-$HOME/.ssh/google_compute_engine}"
[ -f "$KEY" ] || ssh-keygen -t rsa -b 3072 -N "" -f "$KEY" -q
DEADLINE=$(( $(date +%s) + MAX_HOURS * 3600 ))
ZONE_FILE="$ROOT/.driver_zone"

log() { echo "$(date '+%F %T') $*"; }

state_in() { TPU_ZONE="$1" "$TPU" status 2>/dev/null | awk '{print $1}'; }

# Prints the zone of a live VM, creating one if needed. Returns 1 if no zone has capacity.
ensure_vm() {
  local z s
  if [ -f "$ZONE_FILE" ]; then
    z="$(cat "$ZONE_FILE")"
    s="$(state_in "$z")"
    if [ "$s" = READY ]; then echo "$z"; return 0; fi
    if [ -n "$s" ]; then
      log "VM in $z is $s; deleting" >&2
      TPU_ZONE="$z" "$TPU" delete >&2 || true
    fi
    rm -f "$ZONE_FILE"
  fi
  for z in $ZONES; do
    log "creating $TPU_VM in $z" >&2
    if TPU_ZONE="$z" "$TPU" create >&2 2>"$ROOT/.create_err"; then
      echo "$z" > "$ZONE_FILE"
      echo "$z"; return 0
    fi
    grep -oE 'message.{0,120}' "$ROOT/.create_err" | head -1 >&2
    # A failed create can leave a node record behind.
    TPU_ZONE="$z" "$TPU" delete >/dev/null 2>&1 || true
  done
  return 1
}

all_done() {
  python3 - "$ROOT" "$SLICE" <<'EOF'
import json, sys
from pathlib import Path
root, sl = Path(sys.argv[1]), sys.argv[2]
suite = json.loads((root / "benchmarks/suite.json").read_text())
names = [n for n, r in suite["runs"].items() if sl in r.get("slices", [])]
done = [n for n in names if (root / "results" / sl / f"{n}.json").exists()]
print(f"{len(done)}/{len(names)} runs recorded", file=sys.stderr)
sys.exit(0 if len(done) == len(names) else 1)
EOF
}

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  ZONE="$(ensure_vm)" || { log "no capacity anywhere; retrying in 5 min"; sleep 300; continue; }
  export TPU_ZONE="$ZONE"
  if ! "$TPU" run "test -f ~/.bootstrapped" 2>/dev/null; then
    log "bootstrapping in $ZONE"
    "$TPU" bootstrap || { log "bootstrap failed"; continue; }
    "$TPU" run "touch ~/.bootstrapped"
  fi
  # Push finished results so sweep.py skips them after a preemption.
  if [ -d "$ROOT/results/$SLICE" ]; then
    "$TPU" run "mkdir -p results/$SLICE"
    scp -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile="$HOME/.ssh/known_hosts_tpu" -q -r \
      "$ROOT/results/$SLICE/." "$TPU_USER@$("$TPU" status | awk '{print $2}'):sprint/results/$SLICE/" || true
  fi
  if [ "$("$TPU" run "pgrep -f '[s]weep.py' | wc -l" 2>/dev/null)" = 0 ]; then
    log "starting sweep: $SWEEP_FLAGS"
    "$TPU" run "bash scripts/run_suite.sh $SLICE $SWEEP_FLAGS"
  fi
  while sleep "$POLL"; do
    [ "$(state_in "$ZONE")" = READY ] || { log "VM no longer READY (preempted?)"; break; }
    "$TPU" pull >/dev/null 2>&1 || true
    "$TPU" run "tail -2 results/sweep-$SLICE.log" 2>/dev/null | sed 's/^/  sweep: /'
    if [ "$("$TPU" run "pgrep -f '[s]weep.py' | wc -l" 2>/dev/null)" = 0 ]; then
      "$TPU" pull >/dev/null 2>&1 || true
      if all_done; then
        log "suite complete; deleting VM"
        "$TPU" delete; rm -f "$ZONE_FILE"; exit 0
      fi
      log "sweep exited before every run finished; see results/sweep-$SLICE.log"
      "$TPU" delete; rm -f "$ZONE_FILE"; exit 1
    fi
  done
done
log "MAX_HOURS reached; deleting VM"
[ -f "$ZONE_FILE" ] && TPU_ZONE="$(cat "$ZONE_FILE")" "$TPU" delete
exit 1
