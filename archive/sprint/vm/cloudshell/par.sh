# par.sh NAME ACC QFILE MAIN MAINZONEFILE PULLDIR
# Grab an extra Spot node, run QFILE there (runs taken from the END of the main queue), and after each pull copy
# "<run> done" lines into the main node's ~/res/status so the main queue skips them. Gives up (deletes) on preemption.
N=$1; A=$2; Q=$3; MN=$4; MZ=$5; P=$6; K=~/.ssh/google_compute_engine; mkdir -p $P/res; touch $P/res/status
ZS='us-east1-d europe-west4-a us-central1-b us-south1-a asia-northeast1-b southamerica-east1-c us-east5-b us-east5-a'
while true; do for z in $ZS; do echo "$(date +%T) try $z"
gcloud compute tpus tpu-vm create $N --zone=$z --accelerator-type=$A --version=v2-alpha-tpuv6e --spot --metadata="ssh-keys=$USER:$(cat $K.pub)" --quiet >/dev/null 2>&1 && break 2
gcloud compute tpus tpu-vm delete $N --zone=$z --quiet >/dev/null 2>&1; done; sleep 600; done
echo "$(date +%T) got $z"; echo $z > $P/zone; sleep 60
sed 's#bash ~/q8b.sh#bash ~/qp.sh#' ~/boot8b.sh > $P/bootp.sh; cp $Q $P/qp.sh
gcloud compute tpus tpu-vm scp --recurse ~/run.sh ~/run4w.sh ~/run4wb.sh ~/p.sh ~/tab.py $P/res $P/qp.sh $P/bootp.sh $N: --zone=$z
gcloud compute tpus tpu-vm ssh $N --zone=$z --command='setsid nohup bash ~/bootp.sh > ~/boot.log 2>&1 < /dev/null & echo BOOT_STARTED'
while true; do sleep 300; s=$(gcloud compute tpus tpu-vm describe $N --zone=$z --format='value(state)' 2>&1); echo "$(date +%T) $s"
case "$s" in *PREEMPTED*|*TERMINATED*|*NOT_FOUND*|*"not found"*) echo LOST; gcloud compute tpus tpu-vm delete $N --zone=$z --quiet; exit 1;; esac
gcloud compute tpus tpu-vm scp --recurse $N:res $P/ --zone=$z >/dev/null 2>&1
C=$(grep ' done$' $P/res/status | awk '{printf "grep -qx \"%s done\" ~/res/status || echo \"%s done\" >> ~/res/status; ", $1, $1}')
[ -n "$C" ] && gcloud compute tpus tpu-vm ssh $MN --zone=$(cat $MZ) --command="$C" >/dev/null 2>&1
grep -q PDONE $P/res/status && break; done
gcloud compute tpus tpu-vm delete $N --zone=$z --quiet
