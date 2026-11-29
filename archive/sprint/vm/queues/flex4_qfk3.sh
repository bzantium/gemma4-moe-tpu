# Flex after qfk2: MTP depth with the kernel fixes (decode blocks 8192,512 + skip padded MoE tokens).
# k+1 = 4 or 8 fills the token-padding buckets (16, 32, ..., 2048) at c=32/64; k=4 (5 tokens/seq) pads 320 -> 512 at c=64.
# o1k = random 256 in / 1024 out: longer decodes. Long rows stay on the flex VM (not preemptible); VM1 runs k=7 short rows.
until grep -q QFK2DONE ~/res/status; do sleep 30; done
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
K="PYTHONPATH=$HOME/kp/pkg USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$K" o1k w4k-i8-fix $EP
X "$K" "r256 sg o1k" w4k-i8-fix-mtp3 $EP $M "$(S 3)"
X "$K" o1k w4k-i8-fix-mtp7-o $EP $M "$(S 7)"
X "$K" "o1k" w4k-i8-fix-mtp1 $EP $M "$(S 1)"
X "$K" "o1k" w4k-i8-fix-mtp4 $EP $M "$(S 4)"
echo QFK3DONE >> ~/res/status
