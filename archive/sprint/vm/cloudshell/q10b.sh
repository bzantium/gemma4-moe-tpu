# Stage 2 on v6e-8 (copied to the node as ~/q10.sh, chained after q8b.sh): MTP k sweep on TP8+EP.
S4='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run4w.sh "${@:2}"; }; E=USE_MOE_SPARSE_CORE=0; D="$E VLLM_ENGINE_READY_TIMEOUT_S=3600"; M="--gpu-memory-utilization 0.6 --speculative-config"
S2='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":2}'
S1=${S2/:2\}/:1\}}; S3=${S2/:2\}/:3\}}
R $E w8-tp8-ep-mtp2 --tensor-parallel-size 8 --enable-expert-parallel $M "$S2"
R $E w8-tp8-ep-mtp1 --tensor-parallel-size 8 --enable-expert-parallel $M "$S1"
R $E w8-tp8-ep-mtp3 --tensor-parallel-size 8 --enable-expert-parallel $M "$S3"
echo Q10DONE >> ~/res/status
