# VM1: end-to-end check of the #3872 review follow-up (private package copy via PYTHONPATH): AMD W8A8 INT8 checkpoint, no env vars, GSM8K + r256.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
X "PYTHONPATH=$HOME/pt/pkg USE_MOE_SPARSE_CORE=0 MODEL=amd/gemma-4-26B-A4B-it-w8a8-llmcompressor HF_DL_ARGS=--exclude=model.safetensors" "gsm r256" w4x-i8pr2-tp4-ep $EP
echo Q1EDONE >> ~/res/status
