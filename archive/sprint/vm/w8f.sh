# v6e-8 flex-start through the Cloud TPU queued-resources API (not gated by GPUS_ALL_REGIONS here):
#   gcloud alpha compute tpus queued-resources create qr8f --node-id=tpu-v6e-8f --zone=us-east5-a \
#     --accelerator-type=v6e-8 --runtime-version=v2-alpha-tpuv6e --provisioning-model=flex-start \
#     --max-run-duration=4h --valid-until-duration=8h --metadata="ssh-keys=$USER:$(cat ~/.ssh/google_compute_engine.pub)"
# Whichever of qr8 (Spot, w8.sh) and qr8f becomes ACTIVE first is used; the other request is deleted.
z=us-east5-a; N=tpu-v6e-8f; until [ "$(gcloud alpha compute tpus queued-resources describe qr8f --zone=$z --format='value(state.state)')" = ACTIVE ]; do [ -f ~/vm_zone8 ] && { gcloud alpha compute tpus queued-resources delete qr8f --zone=$z --force --quiet; exit 0; }; sleep 120; done
echo "ACTIVE $(date)"; pkill -f w8.sh; gcloud alpha compute tpus queued-resources delete qr8 --zone=us-east5-b --force --quiet; sleep 60
gcloud compute tpus tpu-vm scp ~/run.sh ~/queue8.sh ~/boot8.sh ~/tab.py $N: --zone=$z
gcloud compute tpus tpu-vm ssh $N --zone=$z --command='setsid nohup bash ~/boot8.sh > ~/boot.log 2>&1 < /dev/null & echo BOOT_STARTED'
mkdir -p ~/pull8; for i in $(seq 45); do sleep 300; gcloud compute tpus tpu-vm scp --recurse $N:res ~/pull8 --zone=$z >/dev/null 2>&1; grep -q QUEUE8_DONE ~/pull8/res/status 2>/dev/null && break; done
gcloud alpha compute tpus queued-resources delete qr8f --zone=$z --force --quiet; echo W8F_DONE
