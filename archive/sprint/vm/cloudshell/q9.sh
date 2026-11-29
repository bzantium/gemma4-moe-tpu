# v6e-4 MTP layout sweep (warm pass). Skips runs already marked done in ~/res/status.
mkdir -p ~/res; bash ~/p.sh > ~/res/patch9.txt 2>&1
S4='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run4w.sh "${@:2}"; }; E=USE_MOE_SPARSE_CORE=0; D="$E VLLM_ENGINE_READY_TIMEOUT_S=3600"; M="--gpu-memory-utilization 0.6 --speculative-config"
S2='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":2}'
R $E w4-tp4-ep --tensor-parallel-size 4 --enable-expert-parallel
R $E w4-tp4-ep-mtp4 --tensor-parallel-size 4 --enable-expert-parallel $M "$S4"
R Q=1 w4-tp4-mtp4 --tensor-parallel-size 4 $M "$S4"
R $E w4-tp4-ep-mtp2 --tensor-parallel-size 4 --enable-expert-parallel $M "$S2"
R "$D" w4-dp2-tp2-ep-mtp4 --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel $M "$S4"
R "$D" w4-dp4-ep-mtp4 --data-parallel-size 4 --enable-expert-parallel $M "$S4"
echo Q9DONE >> ~/res/status
