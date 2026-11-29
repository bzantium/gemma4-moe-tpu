# v6e-8 (spot) redo with BF16 and INT8: the earlier v6e-8 rows all used the FP8 checkpoint, which v6e runs in software.
# INT8 = amd/gemma-4-26B-A4B-it-w8a8-llmcompressor through patch_int8_ckpt.py. Rows already marked done are skipped,
# so the keeper can restart this after a preemption.
~/venv/bin/python ~/patch_int8_ckpt.py > ~/patch_int8.log 2>&1 || echo "INT8_PATCH_FAIL" >> ~/res/status
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
H=~/.cache/huggingface/hub; EP="--tensor-parallel-size 8 --enable-expert-parallel"
M="--gpu-memory-utilization 0.6 --speculative-config"
S='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":'
I8="USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
BF="USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it"
# 1. INT8 (the recommended format on v6e)
X "$I8" "r256 sg" w8x-i8-tp8-ep $EP
X "$I8" "r256 sg" w8x-i8-tp8-ep-mtp2 $EP $M "${S}2}"
X "$I8" "r256" w8x-i8-tp8-ep-mtp1 $EP $M "${S}1}"
X "$I8" "r256" w8x-i8-tp8-ep-mtp4 $EP $M "${S}4}"
X "$I8" "r256" w8x-i8-dp2-tp4-ep --tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel
X "$I8" "r256" w8x-i8-tp8 --tensor-parallel-size 8
rm -rf $H/models--amd--gemma-4-26B-A4B-it-w8a8-llmcompressor
# 2. BF16 reference
X "$BF" "r256 sg" w8x-bf16-tp8-ep $EP
X "$BF" "r256 sg" w8x-bf16-tp8-ep-mtp2 $EP $M "${S}2}"
echo Q8XDONE >> ~/res/status
