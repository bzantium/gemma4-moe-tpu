K=~/.ssh/google_compute_engine; rm -f ~/vm_zone
for z in europe-west4-a us-east5-a us-east5-b us-central1-a us-east1-d asia-northeast1-b; do echo "== $z"
  gcloud compute tpus tpu-vm create tpu-v6e-4 --zone=$z --accelerator-type=v6e-4 --version=v2-alpha-tpuv6e --spot --metadata="ssh-keys=$USER:$(cat $K.pub)" --quiet && { echo $z > ~/vm_zone; break; }
  gcloud compute tpus tpu-vm delete tpu-v6e-4 --zone=$z --quiet >/dev/null 2>&1; done
z=$(cat ~/vm_zone) || exit 1; sleep 30
gcloud compute tpus tpu-vm scp --recurse ~/run.sh ~/run4w.sh ~/p.sh ~/q9.sh ~/q10.sh ~/q12.sh ~/run4x.sh ~/boot9.sh ~/tab.py ~/pull4/res tpu-v6e-4: --zone=$z
gcloud compute tpus tpu-vm ssh tpu-v6e-4 --zone=$z --command='setsid nohup bash ~/boot9.sh > ~/boot.log 2>&1 < /dev/null & echo BOOT_STARTED'
