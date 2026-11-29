# DP retries: dp4-ep-nosc timed out at the default VLLM_ENGINE_READY_TIMEOUT_S=600 while four
# engines compiled in parallel.
until grep -q QUEUE5_DONE ~/res/status; do sleep 30; done
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }; E="USE_MOE_SPARSE_CORE=0 VLLM_ENGINE_READY_TIMEOUT_S=3600"
R "$E" dp2-tp2-ep-nosc --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
R "$E" dp4-ep-nosc --data-parallel-size 4 --enable-expert-parallel
echo QUEUE6_DONE >> ~/res/status
