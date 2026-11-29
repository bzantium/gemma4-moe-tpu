# Run from Cloud Shell after queueing the v6e-8 Spot request:
#   gcloud alpha compute tpus queued-resources create qr8 --node-id=tpu-v6e-8 --zone=us-east5-b \
#     --accelerator-type=v6e-8 --runtime-version=v2-alpha-tpuv6e --provisioning-model=spot \
#     --valid-until-duration=12h --metadata="ssh-keys=$USER:$(cat ~/.ssh/google_compute_engine.pub)"
# Plain Spot creates failed for lack of capacity in 16 zones on 2026-11-28; the queue waits instead.
z=us-east5-b; until [ "$(gcloud alpha compute tpus queued-resources describe qr8 --zone=$z --format='value(state.state)')" = ACTIVE ]; do sleep 120; done
echo "ACTIVE $(date)"; echo $z > ~/vm_zone8; sleep 60
gcloud compute tpus tpu-vm scp ~/run.sh ~/queue8.sh ~/boot8.sh ~/tab.py tpu-v6e-8: --zone=$z
gcloud compute tpus tpu-vm ssh tpu-v6e-8 --zone=$z --command='setsid nohup bash ~/boot8.sh > ~/boot.log 2>&1 < /dev/null & echo BOOT_STARTED'
mkdir -p ~/pull8; while sleep 300; do gcloud compute tpus tpu-vm scp --recurse tpu-v6e-8:res ~/pull8 --zone=$z >/dev/null 2>&1; done
