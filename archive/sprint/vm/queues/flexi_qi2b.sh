# Flex i: MTP rows WITHOUT FAST_START (see flexh_qh3b.sh). Replaces qi2. Marker: QI2DONE.
X(){ grep -q "^$3 done" ~/res/status 2>/dev/null || env $1 "K=$2" bash ~/run4x.sh "${@:3}"; }
EP="--tensor-parallel-size 4 --enable-expert-parallel"
B0="USE_MOE_SPARSE_CORE=0 MOE_REQUANTIZE_WEIGHT_DTYPE=int8 REQUANTIZE_WEIGHT_DTYPE=int8 TPU_RPA_DECODE_BLOCKS=8192,512 TPU_MOE_SKIP_PADDED_TOKENS=1"
B="PYTHONPATH=$HOME/kp/pkg $B0 TPU_SAMPLER_TOPK_CANDIDATES=128"
M="--gpu-memory-utilization 0.6 --speculative-config"
S(){ echo "{\"method\":\"mtp\",\"model\":\"google/gemma-4-26B-A4B-it-assistant\",\"num_speculative_tokens\":$1}"; }
X "$B" "o1k sg" w4k-i8-best-mtp7n $EP $M "$(S 7)"
X "PYTHONPATH=$HOME/kp2/pkg $B0 TPU_SPEC_STATIC_VERIFY_Q_LEN=4" "r256 sg" w4k-i8-fix-mtp3-svn $EP $M "$(S 3)"
X "$B" "r256 sg" w4k-i8-best-mtp1n $EP $M "$(S 1)"
echo QI2DONE >> ~/res/status
