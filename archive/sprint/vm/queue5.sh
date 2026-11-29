# MTP retries with more HBM headroom: at --gpu-memory-utilization 0.8 the drafter path
# still failed to reserve 4 GiB (1.7 GiB free). The later flag on the command line wins.
until grep -q QUEUE4_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R Q=1 tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP" --gpu-memory-utilization 0.6
R Q=1 tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP" --gpu-memory-utilization 0.5
R USE_MOE_SPARSE_CORE=0 tp4-ep-mtp4 --tensor-parallel-size 4 --enable-expert-parallel --speculative-config "$SP" --gpu-memory-utilization 0.6
echo QUEUE5_DONE >> ~/res/status
