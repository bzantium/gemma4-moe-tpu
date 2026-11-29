# Flex h: MTP k=3 with all three fixes, WITHOUT FAST_START. Every MTP server started with FAST_START
# (compile peer replay) accepted 0% of drafts while the target stayed correct (GSM8K 96.44%).
# Replaces qh3; signals QH3DONE so qh4 still follows.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B0="USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
B="PYTHONPATH=$HOME/kp/pkg $B0 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "r256 sg o1k" w4k-i8-best-mtp3n $EP $M "$(S 3)"
echo QH3DONE >> ~/res/status
