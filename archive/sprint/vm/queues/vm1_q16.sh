# VM1 stage 7 (reordered 21:05): INT8 checkpoint + quality first, then INT8 + MTP, then BF16 quality. Runs after q15.
until grep -q Q15DONE ~/res/status; do sleep 60; done
cp ~/run4x.new ~/run4x.sh
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
H=~/.cache/huggingface/hub; EP="--tensor-parallel-size 4 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
Q="MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
I8A="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors $Q"
I8R="USE_MOE_SPARSE_CORE=0 $Q"
FP8="USE_MOE_SPARSE_CORE=0"
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
# 1. INT8 checkpoint: speed + GSM8K
X "$I8A" "r256 sg gsm" w4x-i8ckpt-tp4-ep $EP
# 2. GSM8K for the FP8 checkpoint served as FP8 and requantized to INT8
X "$I8R" "gsm" w4x-int8all-tp4-ep-q $EP
X "$FP8" "gsm" w4x-tp4-ep-q $EP
# 2b. Existing knob: FP8 dense linears as W8A16 (bf16 activations x FP8 weights) for buckets up to 512 rows.
X "$FP8 TPU_FP8_LINEAR_W8A16_MAX_ROWS=512" "r256" w4x-fp8w8a16-tp4-ep $EP
# 3. INT8 + MTP (the requantized FP8 checkpoint, already on disk; the AMD rows follow if the patch works)
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp1 $EP $M "${S}1}"
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp2 $EP $M "${S}2}"
X "$I8R" "r256 sg" w4x-int8all-tp4-ep-mtp4 $EP $M "${S}4}"
rm -rf $H/models--RedHatAI--gemma-4-26B-A4B-it-FP8-dynamic
if grep -q "^w4x-i8ckpt-tp4-ep done" ~/res/status; then
  X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp2 $EP $M "${S}2}"
  X "$I8A" "r256 sg" w4x-i8ckpt-tp4-ep-mtp4 $EP $M "${S}4}"
fi
rm -rf $H/models--amd--gemma-4-26B-A4B-it-w8a8-llmcompressor
# 4. BF16 GSM8K (the reference)
X "$BF" "gsm" w4x-bf16-tp4-ep-q $EP
echo Q16DONE >> ~/res/status
