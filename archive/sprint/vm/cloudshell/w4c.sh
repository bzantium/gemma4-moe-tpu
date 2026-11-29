while ! grep -q Q12DONE ~/pull4/res/status 2>/dev/null; do sleep 300; z=$(cat ~/vm_zone)
s=$(gcloud compute tpus tpu-vm describe tpu-v6e-4 --zone=$z --format='value(state)' 2>&1); echo "$(date +%T) $s"
[ "$s" = READY ] || { gcloud compute tpus tpu-vm delete tpu-v6e-4 --zone=$z --quiet; bash ~/mk9.sh; continue; }
gcloud compute tpus tpu-vm scp --recurse tpu-v6e-4:res ~/pull4/ --zone=$z >/dev/null 2>&1; done
gcloud compute tpus tpu-vm delete tpu-v6e-4 --zone=$(cat ~/vm_zone) --quiet
