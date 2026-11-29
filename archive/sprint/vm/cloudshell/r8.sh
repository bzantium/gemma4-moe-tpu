# Recreate the main v6e-8 node after preemption (called by t8d.sh): sweep zones, copy scripts + pulled results (so done runs are skipped), boot.
N=tpu-v6e-8s; K=~/.ssh/google_compute_engine; ZS='us-east1-d europe-west4-a us-central1-b us-south1-a asia-northeast1-b southamerica-east1-c us-east5-b us-east5-a'
while true; do for z in $ZS; do echo "$(date +%T) try $z"
gcloud compute tpus tpu-vm create $N --zone=$z --accelerator-type=v6e-8 --version=v2-alpha-tpuv6e --spot --metadata="ssh-keys=$USER:$(cat $K.pub)" --quiet >/dev/null 2>&1 && { echo $z > ~/z8; break 2; }
gcloud compute tpus tpu-vm delete $N --zone=$z --quiet >/dev/null 2>&1; done; sleep 600; done
z=$(cat ~/z8); echo "$(date +%T) created in $z"; sleep 60
gcloud compute tpus tpu-vm scp --recurse ~/run.sh ~/run4w.sh ~/run4wb.sh ~/p.sh ~/q8b.sh ~/q11.sh ~/boot8b.sh ~/tab.py ~/pull8/res $N: --zone=$z
gcloud compute tpus tpu-vm scp ~/q10b.sh $N:q10.sh --zone=$z
gcloud compute tpus tpu-vm ssh $N --zone=$z --command='setsid nohup bash ~/boot8b.sh > ~/boot.log 2>&1 < /dev/null & echo BOOT_STARTED'
