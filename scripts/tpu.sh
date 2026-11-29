#!/usr/bin/env bash
# Run from your machine. Code stays local and the TPU VM only executes it.
#
#   export TPU_VM=tpu-v6e-4 TPU_ZONE=us-east1-d TPU_PROJECT=my-project
#   ./scripts/tpu.sh create       create a Spot VM named after its accelerator
#                                 (TPU_MODE=flex: a flex-start Compute Engine VM instead)
#   ./scripts/tpu.sh bootstrap    wait for SSH, sync, install, download models
#   ./scripts/tpu.sh sync         copy this project to ~/sprint on the VM
#   ./scripts/tpu.sh run CMD      run CMD in ~/sprint on the VM
#   ./scripts/tpu.sh pull         copy VM results to ./results
#   ./scripts/tpu.sh watch        pull until the sweep ends or the VM stops
#   ./scripts/tpu.sh status       show VM state and IP
#   ./scripts/tpu.sh delete       delete the VM and stop billing
#
# TPU_MODE=flex asks for flex-start capacity on Compute Engine (v6e-4 and v6e-8 only). Spot
# VMs can be preempted. A flex-start VM runs until --max-run-duration and cannot be stopped,
# only deleted, so delete it as soon as the results are copied off.
#   TPU_MODE=flex TPU_VM=tpu-v6e-4 TPU_ZONE=us-east5-a ./scripts/tpu.sh create
#   FLEX_MAX_RUN=8h  FLEX_DISK=300GB  FLEX_WAIT_MIN=120  DRY_RUN=1 (print the command only)
set -euo pipefail

MODE="${TPU_MODE:-spot}"
VM="${TPU_VM:-tpu-v6e-1}"
ZONE="${TPU_ZONE:-us-east1-d}"
PROJECT="${TPU_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
SSH_USER="${TPU_USER:-tpu}"
KEY="${TPU_KEY:-$HOME/.ssh/google_compute_engine}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15
  -o ServerAliveInterval=30 -o StrictHostKeyChecking=no
  -o UserKnownHostsFile="$HOME/.ssh/known_hosts_tpu")

describe() {
  if [ "$MODE" = flex ]; then
    gcloud compute instances describe "$VM" --zone="$ZONE" --project="$PROJECT" "$@"
  else
    gcloud compute tpus tpu-vm describe "$VM" --zone="$ZONE" --project="$PROJECT" "$@"
  fi
}

vm_ip() {
  if [ "$MODE" = flex ]; then
    describe --format='value(networkInterfaces[0].accessConfigs[0].natIP)'
  else
    describe --format='value(networkEndpoints[0].accessConfig.externalIp)'
  fi
}

# The state field and its healthy value differ between the two APIs.
vm_state() {
  if [ "$MODE" = flex ]; then describe --format='value(status)'
  else describe --format='value(state)'; fi
}
READY=READY
[ "$MODE" = flex ] && READY=RUNNING

# A flex-start request can wait for capacity before the VM exists. Never delete it while
# it waits, because that cancels the request.
wait_running() {
  local deadline state
  deadline=$(( $(date +%s) + ${FLEX_WAIT_MIN:-120} * 60 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    state="$(vm_state 2>/dev/null)" || {
      echo "VM not found; the request may have expired" >&2
      return 1
    }
    [ "$state" = "$READY" ] && return 0
    echo "$(date +%T) waiting for capacity: ${state:-unknown}"
    sleep 30
  done
  echo "no capacity within ${FLEX_WAIT_MIN:-120} min; the request is still queued" >&2
  return 1
}

create_flex() {
  local chips="${VM##*-}"
  case "$chips" in
    4 | 8) ;;
    *) echo "flex mode supports tpu-v6e-4 and tpu-v6e-8, got $VM" >&2; exit 2 ;;
  esac
  local cmd=(gcloud compute instances create "$VM"
    --project="$PROJECT" --zone="$ZONE" --machine-type="ct6e-standard-${chips}t"
    --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e
    --image-project=ubuntu-os-accelerator-images
    --boot-disk-size="${FLEX_DISK:-300GB}"
    --provisioning-model=FLEX_START
    --max-run-duration="${FLEX_MAX_RUN:-8h}"
    --request-valid-for-duration="${FLEX_WAIT_MIN:-120}m"
    --instance-termination-action=DELETE --maintenance-policy=TERMINATE
    --metadata="ssh-keys=$SSH_USER:$(cat "$KEY.pub")" --quiet)
  # ct6e-standard-8t needs one thread per core.
  [ "$chips" = 8 ] && cmd+=(--threads-per-core=1)
  if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    "${cmd[@]}"
  fi
}

remote() {
  ssh "${SSH_OPTS[@]}" "$SSH_USER@$(vm_ip)" "cd ~/sprint && $*"
}

sync_project() {
  local ip
  ip="$(vm_ip)"
  ssh "${SSH_OPTS[@]}" "$SSH_USER@$ip" "mkdir -p ~/sprint"
  tar -czf - -C "$ROOT" --exclude=.git --exclude=results --exclude=data . |
    ssh "${SSH_OPTS[@]}" "$SSH_USER@$ip" "tar -xzf - -C ~/sprint"
}

pull_results() {
  mkdir -p "$ROOT/results"
  scp "${SSH_OPTS[@]}" -r "$SSH_USER@$(vm_ip):sprint/results/*" "$ROOT/results"
}

case "${1:-status}" in
  create)
    if [ "$MODE" = flex ]; then create_flex; exit 0; fi
    gcloud compute tpus tpu-vm create "$VM" --zone="$ZONE" --project="$PROJECT" \
      --accelerator-type="${VM#tpu-}" --version=v2-alpha-tpuv6e --spot \
      --metadata="ssh-keys=$SSH_USER:$(cat "$KEY.pub")" --quiet
    ;;
  bootstrap)
    [ "$MODE" = flex ] && wait_running
    # A READY VM can be unreachable and still bill, so give up early.
    for _ in $(seq 18); do
      ssh "${SSH_OPTS[@]}" "$SSH_USER@$(vm_ip)" true 2>/dev/null && break
      sleep 10
    done
    ssh "${SSH_OPTS[@]}" "$SSH_USER@$(vm_ip)" true || {
      "$0" delete
      echo "VM never became reachable; deleted it" >&2
      exit 1
    }
    sync_project
    remote "bash scripts/setup_vm.sh && bash scripts/download_models.sh"
    ;;
  sync) sync_project ;;
  run) shift; remote "$*" ;;
  pull) pull_results ;;
  watch)
    while sleep 180; do
      [ "$(vm_state)" = "$READY" ] || { echo "VM stopped"; break; }
      pull_results >/dev/null
      [ "$(remote "pgrep -f '[s]weep.py' | wc -l")" = 0 ] && { echo "sweep finished"; break; }
    done
    ;;
  status)
    if [ "$MODE" = flex ]; then
      echo "$(vm_state) $(vm_ip)"
    else
      describe --format='value(state,networkEndpoints[0].accessConfig.externalIp)'
    fi
    ;;
  delete)
    if [ "$MODE" = flex ]; then
      gcloud compute instances delete "$VM" --zone="$ZONE" --project="$PROJECT" --quiet
    else
      gcloud compute tpus tpu-vm delete "$VM" --zone="$ZONE" --project="$PROJECT" --quiet
    fi
    ;;
  *) echo "unknown command: $1" >&2; exit 2 ;;
esac
