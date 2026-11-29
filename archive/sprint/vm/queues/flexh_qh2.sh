# Flex h after qh1: the final configuration again, on this VM. On flex g it was ~11% slower than the
# no-sampler-switch baseline at one request (250 vs 281); flex g's TPU failed right after. Marker: QH2DONE.
until grep -q QH1DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
B="FAST_START=1 USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
X "PYTHONPATH=$HOME/kp/pkg $B TPU_SAMPLER_TOPK_CANDIDATES=128" "r256 sg" w4k-i8-best-h --tensor-parallel-size 4 --enable-expert-parallel
echo QH2DONE >> ~/res/status
