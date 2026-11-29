# Clean rerun after the boot disk filled up: ~/.cache/vllm grew to 55 GB across configs and
# later servers died before logging anything. run.sh now clears that cache when < 25 GB is free.
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
SP='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R Q=1 tp4 --tensor-parallel-size 4
R Q=1 tp4-mtp4 --tensor-parallel-size 4 --speculative-config "$SP"
R USE_MOE_SPARSE_CORE=0 tp4-ep-nosc --tensor-parallel-size 4 --enable-expert-parallel
R RAGGED_GATHER_REDUCE_VERSION=v3 tp4-ep-v3 --tensor-parallel-size 4 --enable-expert-parallel
R USE_MOE_SPARSE_CORE=0 dp4-ep-nosc --data-parallel-size 4 --enable-expert-parallel
R USE_MOE_SPARSE_CORE=0 dp2-tp2-ep-nosc --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE4_DONE >> ~/res/status
