# VM1 after the sweep: the decode block-size fix (8192,512) checked for accuracy, on ShareGPT, with MTP k=1, and on BF16.
until grep -q Q1KDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
M="--gpu-memory-utilization 0.6 --speculative-config"
SPEC='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":1}'
RB="TPU_RPA_DECODE_BLOCKS=8192,512"
X "$K $RB" "gsm sg" w4k-i8-rpa $EP
X "$K $RB" "r256 sg" w4k-i8-rpa-mtp1 $EP $M "$SPEC"
X "PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MODEL=google/gemma-4-26B-A4B-it $RB" r256 w4k-bf16-rpa $EP
echo Q1MDONE >> ~/res/status
