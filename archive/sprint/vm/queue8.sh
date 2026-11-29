# v6e-8 runs, with the fixes learned on v6e-4: SparseCore MoE off for EP, a long engine-ready
# timeout for DP, and no MTP (0 accepted draft tokens on v6e-4).
R(){ grep -q "^$2 done" ~/res/status || env $1 bash ~/run.sh "${@:2}"; }
R Q=1 tp8 --tensor-parallel-size 8
R USE_MOE_SPARSE_CORE=0 tp8-ep-nosc --tensor-parallel-size 8 --enable-expert-parallel
R "USE_MOE_SPARSE_CORE=0 VLLM_ENGINE_READY_TIMEOUT_S=3600" dp2-tp4-ep-nosc --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel
echo QUEUE8_DONE >> ~/res/status
