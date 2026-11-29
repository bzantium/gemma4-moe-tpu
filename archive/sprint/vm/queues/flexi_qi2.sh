# Flex i after qi1: MTP k=7 and k=1 with all three fixes (see flexh_qh3.sh). Marker: QI2DONE.
until grep -q QI1DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "o1k sg" w4k-i8-best-mtp7 $EP $M "$(S 7)"
X "$B" "r256 sg" w4k-i8-best-mtp1 $EP $M "$(S 1)"
echo QI2DONE >> ~/res/status
