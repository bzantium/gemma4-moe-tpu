# VM1 after q1b: BF16 GSM8K first (VM2 is not back), then INT8 (FP8 requantized) + MTP k=2/4.
until grep -q Q1BDONE ~/res/status; do sleep 60; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
X "$BF" "gsm" w4x-bf16-tp4-ep-q $EP
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp2 $EP $M "${S}2}"
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp4 $EP $M "${S}4}"
echo Q1CDONE >> ~/res/status
