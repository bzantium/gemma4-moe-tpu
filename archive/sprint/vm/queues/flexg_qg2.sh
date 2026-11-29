# Flex g after qg1: no-MTP 1k-output row without the sampler switch, on this VM, to check the one-request
# gap between w4k-i8-best (255) and w4k-i8-fix on the first flex (292). Marker: QG2DONE.
until grep -q QG1DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
B="FAST_START=1 USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
X "PYTHONPATH=$HOME/kp/pkg $B" "o1k" w4k-i8-fixb-o --tensor-parallel-size 4 --enable-expert-parallel
echo QG2DONE >> ~/res/status
