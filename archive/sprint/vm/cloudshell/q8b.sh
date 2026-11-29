# v6e-8 sweep (warm pass), run on tpu-v6e-8s by boot8b.sh.
mkdir -p ~/res; bash ~/p.sh > ~/res/patch9.txt 2>&1
S4='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run4w.sh "${@:2}"; }; E=USE_MOE_SPARSE_CORE=0; D="$E VLLM_ENGINE_READY_TIMEOUT_S=3600"; M="--gpu-memory-utilization 0.6 --speculative-config"
S2='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":2}'
R $E w8-tp8-ep --tensor-parallel-size 8 --enable-expert-parallel
R $E w8-tp8-ep-mtp4 --tensor-parallel-size 8 --enable-expert-parallel $M "$S4"
R "$D" w8-dp2-tp4-ep --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel
R "$D" w8-dp2-tp4-ep-mtp4 --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel $M "$S4"
R Q=1 w8-tp8 --tensor-parallel-size 8
echo QUEUE8_DONE >> ~/res/status
