# VM4 (spot v6e-4, tpu-v6e-4r): INT8 + MTP rows moved off VM1 (requantized FP8 k=4, then the AMD INT8 checkpoint k=2/4).
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp4 $EP $M "${S}4}"
rm -rf ~/.cache/huggingface/hub/models--RedHatAI--gemma-4-26B-A4B-it-FP8-dynamic
X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp2 $EP $M "${S}2}"
X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp4 $EP $M "${S}4}"
echo Q4DONE >> ~/res/status
