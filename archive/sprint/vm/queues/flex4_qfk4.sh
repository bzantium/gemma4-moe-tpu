# Flex after qfk3: the final configuration, all three fixes (decode blocks 8192,512 + skip padded MoE tokens +
# sampler top-k candidates 128, exact for Gemma's default top_k=64), accuracy and both datasets.
until grep -q QFK3DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
X "$K" "gsm r256 sg" w4k-i8-best $EP
echo QFK4DONE >> ~/res/status
