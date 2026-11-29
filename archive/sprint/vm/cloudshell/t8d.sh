# Main v6e-8 watcher: pull every 5 min; recreate via r8.sh only on an explicit PREEMPTED/TERMINATED/NOT_FOUND state (not on transient errors); delete after Q11DONE.
N=tpu-v6e-8s
while ! grep -q Q11DONE ~/pull8/res/status 2>/dev/null; do sleep 300; z=$(cat ~/z8); s=$(gcloud compute tpus tpu-vm describe $N --zone=$z --format='value(state)' 2>&1); echo "$(date +%T) $s"
case "$s" in *PREEMPTED*|*TERMINATED*|*NOT_FOUND*|*"not found"*) gcloud compute tpus tpu-vm delete $N --zone=$z --quiet; bash ~/r8.sh; continue;; esac
gcloud compute tpus tpu-vm scp --recurse $N:res ~/pull8/ --zone=$z >/dev/null 2>&1; done
gcloud compute tpus tpu-vm delete $N --zone=$(cat ~/z8) --quiet
