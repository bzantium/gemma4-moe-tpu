# Run from Cloud Shell: recreate the v6e-4 Spot VM in the first zone with capacity, push the
# scripts and the results pulled so far (~/pull/res), and start boot.sh in the background.
K=~/.ssh/google_compute_engine; rm -f ~/vm_zone
for z in europe-west4-a us-east5-a us-east5-b us-central1-a us-east1-d asia-northeast1-b; do echo "== $z"
  gcloud compute tpus tpu-vm create tpu-v6e-4 --zone=$z --accelerator-type=v6e-4 --version=v2-alpha-tpuv6e --spot --metadata="ssh-keys=$USER:$(cat $K.pub)" --quiet && { echo $z > ~/vm_zone; break; }
  gcloud compute tpus tpu-vm delete tpu-v6e-4 --zone=$z --quiet >/dev/null 2>&1; done
z=$(cat ~/vm_zone) || exit 1; sleep 30
gcloud compute tpus tpu-vm scp --recurse ~/run.sh ~/queue4.sh ~/boot.sh ~/tab.py ~/pull/res tpu-v6e-4: --zone=$z
gcloud compute tpus tpu-vm ssh tpu-v6e-4 --zone=$z --command='setsid nohup bash ~/boot.sh > ~/boot.log 2>&1 < /dev/null & echo BOOT_STARTED'
