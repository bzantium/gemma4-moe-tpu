# Stage 3 on v6e-8 (chained after q10.sh): planned-but-missing runs. DP without MTP, then the official-recipe BF16 baseline.
S4='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":4}'
R(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run4w.sh "${@:2}"; }; E=USE_MOE_SPARSE_CORE=0; D="$E VLLM_ENGINE_READY_TIMEOUT_S=3600"; M="--gpu-memory-utilization 0.6 --speculative-config"
S2='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":2}'
S1=${S2/:2\}/:1\}}; S3=${S2/:2\}/:3\}}
RB(){ grep -q "^$2 done" ~/res/status 2>/dev/null || env $1 bash ~/run4wb.sh "${@:2}"; }   # run4wb.sh = run4w.sh with M=google/gemma-4-26B-A4B-it (BF16), still --kv-cache-dtype fp8
R $E w8-tp8-ep-mtp3 --tensor-parallel-size 8 --enable-expert-parallel $M "$S3"
R "$D" w8-dp4-tp2-ep --tensor-parallel-size 2 --data-parallel-size 4 --enable-expert-parallel
R "$D" w8-dp8-ep --data-parallel-size 8 --enable-expert-parallel
# Disk: 97 GB boot disk, 41 GB free with the FP8 checkpoint cached; the BF16 checkpoint is ~49 GB, so drop FP8 first.
rm -rf ~/.cache/huggingface/hub/models--RedHatAI--gemma-4-26B-A4B-it-FP8-dynamic; HF_XET_HIGH_PERFORMANCE=1 ~/venv/bin/hf download google/gemma-4-26B-A4B-it > ~/res/bf16_dl.txt 2>&1; df -h ~ | tail -1 >> ~/res/bf16_dl.txt
RB Q=1 w8-bf16-tp8 --tensor-parallel-size 8
RB $E w8-bf16-tp8-ep --tensor-parallel-size 8 --enable-expert-parallel
RB $E w8-bf16-tp8-ep-mtp2 --tensor-parallel-size 8 --enable-expert-parallel $M "$S2"
echo Q11DONE >> ~/res/status
