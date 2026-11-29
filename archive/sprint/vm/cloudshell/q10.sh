# Stage 2 on v6e-4 (chained after q9.sh by appending `bash ~/q10.sh`): option sweep on the best layout, TP4+EP+MTP.
S4='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run4w.sh "${@:2}"; }; E=USE_MOE_SPARSE_CORE=0; D="$E VLLM_ENGINE_READY_TIMEOUT_S=3600"; M="--gpu-memory-utilization 0.6 --speculative-config"
S2='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":2}'
S1=${S2/:2\}/:1\}}; S3=${S2/:2\}/:3\}}
R $E w4-tp4-ep-mtp1 --tensor-parallel-size 4 --enable-expert-parallel $M "$S1"
R $E w4-tp4-ep-mtp3 --tensor-parallel-size 4 --enable-expert-parallel $M "$S3"
R $E w4-tp4-ep-mtp2-mbt8k --tensor-parallel-size 4 --enable-expert-parallel $M "$S2" --max-num-batched-tokens 8192
R $E w4-tp4-ep-mtp2-gmu07 --tensor-parallel-size 4 --enable-expert-parallel $M "$S2" --gpu-memory-utilization 0.7
R $E w4-tp4-ep-mtp2-kvbf16 --tensor-parallel-size 4 --enable-expert-parallel $M "$S2" --kv-cache-dtype auto
echo Q10DONE >> ~/res/status
