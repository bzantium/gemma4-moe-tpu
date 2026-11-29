# Direct v6e-8 Spot create sweep across zones every 10 min. Won tpu-v6e-8s in us-east1-d at 03:07 UTC 2026-11-28.
# Bug (fixed in Cloud Shell copy): `pkill -f w8.sh` also matched sw8.sh and killed this script after it won.
N=tpu-v6e-8s; K=~/.ssh/google_compute_engine; ZS='europe-west4-a us-east1-d us-central1-b us-south1-a asia-northeast1-b southamerica-east1-c'
while [ ! -f ~/vm_zone8 ]; do for z in $ZS; do [ -f ~/vm_zone8 ] && break 2; echo "$(date +%T) $z"
gcloud compute tpus tpu-vm create $N --zone=$z --accelerator-type=v6e-8 --version=v2-alpha-tpuv6e --spot --metadata="ssh-keys=$USER:$(cat $K.pub)" --quiet >/dev/null 2>&1 \
 && { echo $z > ~/vm_zone8; echo "$N $z" > ~/sw8_won; break 2; }
gcloud compute tpus tpu-vm delete $N --zone=$z --quiet >/dev/null 2>&1; done; sleep 600; done
[ -f ~/sw8_won ] || exit 0; pkill -f "bash $HOME/w8.sh"; z=$(cat ~/vm_zone8); sleep 60
