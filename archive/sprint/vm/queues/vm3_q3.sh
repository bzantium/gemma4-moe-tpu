# VM3 (spot v6e-4, tpu-v6e-4q): BF16 layout and long-input rows moved off VM2 to finish sooner.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
X "$BF" "r256" w4x-bf16-dp2-tp2-ep --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
X "$BF" "r256" w4x-bf16-dp4-ep --data-parallel-size 4 --enable-expert-parallel
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep $EP
X "$BF" "in4k sgt0" w4x-bf16-tp4-ep-mtp1 $EP $M "${S}1}"
echo Q3DONE >> ~/res/status
