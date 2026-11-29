# Flex h after qh2: MTP with all three fixes. The profile of MTP k=3 at 64 requests showed 9.6 of 31 ms per
# step in the rejection sampler's full-vocab top-k/top-p bisection; the earlier MTP rows ran without
# TPU_SAMPLER_TOPK_CANDIDATES, which the rejection sampler also honors. Marker: QH3DONE.
until grep -q QH2DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B="FAST_START=1 PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "gsm r256 sg o1k" w4k-i8-best-mtp3 $EP $M "$(S 3)"
echo QH3DONE >> ~/res/status
