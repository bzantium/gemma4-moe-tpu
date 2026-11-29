# VM1 after q1m: the two wins together (decode block fix + skip padded MoE tokens), accuracy and both datasets, then with MTP k=1.
until grep -q Q1SDONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8"
M="--gpu-memory-utilization 0.6 --speculative-config"
SPEC='{"method":"mtp","model":"google/gemma-4-26B-A4B-it-assistant","num_speculative_tokens":1}'
RB="TPU_RPA_DECODE_BLOCKS=8192,512"
X "$K $RB TPU_MOE_SKIP_PADDED_TOKENS=1" "gsm r256 sg" w4k-i8-rpa-skip $EP
X "$K $RB TPU_MOE_SKIP_PADDED_TOKENS=1" "r256 sg" w4k-i8-rpa-skip-mtp1 $EP $M "$SPEC"
echo Q1NDONE >> ~/res/status
