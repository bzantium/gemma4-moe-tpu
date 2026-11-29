#!/usr/bin/env bash
# Detach the sweep from the SSH session and log to results/. Waits for any
# download or sweep already running, because both would compete for the TPU.
#   scripts/run_suite.sh <slice> [sweep.py flags...]
set -uo pipefail

SLICE="$1"; shift
mkdir -p results
BUSY=$(pgrep -f '[d]ownload_models.sh|[s]weep.py' | tr '\n' ' ')
WAIT=""
for pid in $BUSY; do
    WAIT+="tail --pid=$pid -f /dev/null; "
done
nohup bash -c "$WAIT exec \$HOME/venv/bin/python benchmarks/sweep.py --suite benchmarks/suite.json --slice $SLICE $*" \
    >> "results/sweep-$SLICE.log" 2>&1 < /dev/null &
echo "sweep queued: $!"
