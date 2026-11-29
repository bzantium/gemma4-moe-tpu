# Runs every v6e-4 configuration once; reruns skip the ones marked done in ~/res/status,
# so after a Spot preemption copy ~/res back and start this again.
R(){ grep -q "^$1 done" ~/res/status 2>/dev/null || bash ~/run.sh "$@"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
until grep -q PIP_OK ~/setup.log; do sleep 20; done; export HF_XET_HIGH_PERFORMANCE=1
for m in RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic google/gemma-4-26B-A4B-it-assistant; do ~/venv/bin/hf download $m >/dev/null 2>>~/dl.err; done; echo DL_OK >> ~/setup.log
R tp4-ep --tensor-parallel-size 4 --enable-expert-parallel
R tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP"
R tp4 --tensor-parallel-size 4
R dp4-ep --data-parallel-size 4 --enable-expert-parallel
R dp2-tp2-ep --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE_DONE >> ~/res/status
