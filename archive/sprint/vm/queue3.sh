# Reruns with --gpu-memory-utilization 0.8: at the default, tp4-mtp4 failed to reserve 1 GiB HBM
# for the sampler program after the KV cache was allocated.
until grep -q QUEUE2_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$1 done" ~/res/status || bash ~/run.sh "$@"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R tp4 --tensor-parallel-size 4
R tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP"
echo QUEUE3_DONE >> ~/res/status
