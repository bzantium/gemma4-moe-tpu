# Flex h after qh3: the final configuration on 1k output, on a healthy VM (flex g's row was taken just before
# its TPU failed, and its other rows read low). Marker: QH4DONE.
until grep -q QH3DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
X "$B" "o1k" w4k-i8-best-ho --tensor-parallel-size 4 --enable-expert-parallel
echo QH4DONE >> ~/res/status
