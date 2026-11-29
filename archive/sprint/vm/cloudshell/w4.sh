# Cloud Shell watcher for the v6e-4 sweep: create (mk9.sh = mk.sh copying run4w/p/q9/boot9 and ~/pull4/res),
# pull ~/res every 5 min, recreate on preemption (q9.sh resumes), delete the node after Q9DONE.
bash ~/mk9.sh; while ! grep -q Q9DONE ~/pull4/res/status 2>/dev/null; do sleep 300; z=$(cat ~/vm_zone)
s=$(gcloud compute tpus tpu-vm describe tpu-v6e-4 --zone=$z --format='value(state)' 2>&1); echo "$(date +%T) $s"
[ "$s" = READY ] || { gcloud compute tpus tpu-vm delete tpu-v6e-4 --zone=$z --quiet; bash ~/mk9.sh; continue; }
gcloud compute tpus tpu-vm scp --recurse tpu-v6e-4:res ~/pull4/ --zone=$z >/dev/null 2>&1; done
gcloud compute tpus tpu-vm delete tpu-v6e-4 --zone=$(cat ~/vm_zone) --quiet
