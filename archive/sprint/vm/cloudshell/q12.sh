# Stage 3 on v6e-4 (chained after q10.sh): 4k prompts + chunked-prefill budget, ShareGPT sampled vs greedy (temperature 0), FP8 vs BF16.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
E=USE_MOE_SPARSE_CORE=0; M="--gpu-memory-utilization 0.6 --speculative-config"; T="--tensor-parallel-size 4 --enable-expert-parallel"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
X $E "in4k sg sgt0" w4x-tp4-ep $T
X $E "in4k sg sgt0" w4x-tp4-ep-mtp1 $T $M "${S}1}"
X $E "in4k" w4x-tp4-ep-mtp1-mbt1k $T $M "${S}1}" --max-num-batched-tokens 1024
X $E "in4k" w4x-tp4-ep-mtp1-mbt8k $T $M "${S}1}" --max-num-batched-tokens 8192
X $E "sg sgt0" w4x-tp4-ep-mtp2 $T $M "${S}2}"
X $E "sg sgt0" w4x-tp4-ep-mtp4 $T $M "${S}4}"
grep -q "^bf16 ready" ~/res/status || { rm -rf ~/.cache/huggingface/hub/models--RedHatAI--gemma-4-26B-A4B-it-FP8-dynamic; HF_XET_HIGH_PERFORMANCE=1 ~/venv/bin/hf download google/gemma-4-26B-A4B-it > ~/res/bf16_dl4.txt 2>&1 && echo "bf16 ready" >> ~/res/status; }
X "$E MODEL=google/gemma-4-26B-A4B-it" "r256 sg" w4x-bf16-tp4-ep $T
X "$E MODEL=google/gemma-4-26B-A4B-it" "r256 sg" w4x-bf16-tp4-ep-mtp1 $T $M "${S}1}"
echo Q12DONE >> ~/res/status
