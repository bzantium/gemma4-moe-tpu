# Takes over the swept v6e-8 node: copy scripts, boot (boot8b.sh = boot.sh running q8b.sh), pull every 5 min, delete at the end or on preemption.
N=tpu-v6e-8s; z=us-east1-d; mkdir -p ~/pull8
gcloud compute tpus tpu-vm scp ~/run.sh ~/run4w.sh ~/p.sh ~/q8b.sh ~/boot8b.sh ~/tab.py $N: --zone=$z || exit 1
gcloud compute tpus tpu-vm ssh $N --zone=$z --command='setsid nohup bash ~/boot8b.sh > ~/boot.log 2>&1 < /dev/null & echo BOOT_STARTED'
for i in $(seq 72); do sleep 300; s=$(gcloud compute tpus tpu-vm describe $N --zone=$z --format='value(state)'); echo "$(date +%T) $s"; [ "$s" = READY ] || break
gcloud compute tpus tpu-vm scp --recurse $N:res ~/pull8/ --zone=$z >/dev/null 2>&1; grep -q QUEUE8_DONE ~/pull8/res/status 2>/dev/null && break; done
gcloud compute tpus tpu-vm delete $N --zone=$z --quiet
